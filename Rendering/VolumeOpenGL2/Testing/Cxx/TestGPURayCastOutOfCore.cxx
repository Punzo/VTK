// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause
// Out-of-core rendering of vtkOpenGLGPUVolumeRayCastMapper compared with
// in-core rendering of the same volume, on a synthetic spectral cube (noise,
// rotating disks, NaN-blanked region).
//
// - With a screen-space error small enough to select only full-resolution
//   bricks, out-of-core images must match in-core images (composite, shading,
//   nearest interpolation, camera inside the volume, parallel projection,
//   clipping planes, high transparent threshold that skips most bricks).
// - Progressive refinement: with a small upload budget the first frames are
//   coarse, the mapper asks for more renders, and the last frame matches.
// - With a small memory budget the selected bricks fit in it, and with one
//   smaller than any brick the root brick is drawn.
// - Automatic mode, and switching out-of-core rendering off and on.
// - The brick tree is built in a worker thread: nothing is drawn meanwhile,
//   newer data replaces a running build, and deleting the mapper during a
//   build cancels it.
// - Without enough host memory for the tree, the build fails with one message
//   and nothing is drawn; it is tried again when the data change.
// - When the GPU refuses a brick, the bricks are kept within what it holds.
// - The interpolation can be changed while the bricks are on the GPU.
// - Two views of the same volume share the brick tree, also while it is built,
//   and the memory budget.

#include "vtkActor.h"
#include "vtkCallbackCommand.h"
#include "vtkCamera.h"
#include "vtkColorTransferFunction.h"
#include "vtkCommand.h"
#include "vtkFloatArray.h"
#include "vtkImageData.h"
#include "vtkMath.h"
#include "vtkNew.h"
#include "vtkOpenGLGPUVolumeRayCastMapper.h"
#include "vtkOpenGLRenderWindow.h"
#include "vtkOpenGLVolumeLookupTable.h"
#include "vtkPiecewiseFunction.h"
#include "vtkPlane.h"
#include "vtkPlaneCollection.h"
#include "vtkPointData.h"
#include "vtkPolyDataMapper.h"
#include "vtkProperty.h"
#include "vtkRenderWindow.h"
#include "vtkRenderer.h"
#include "vtkSphereSource.h"
#include "vtkTestErrorObserver.h"
#include "vtkTextureObject.h"
#include "vtkUnsignedCharArray.h"
#include "vtkVolume.h"
#include "vtkVolumeBrickPyramid.h"
#include "vtkVolumeProperty.h"
#include "vtkVolumeTexture.h"
#include "vtkWeakPointer.h"
#include "vtkWindowToImageFilter.h"
#include "vtk_glad.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace
{
int Failures = 0;

#define CHECK(cond)                                                                                \
  do                                                                                               \
  {                                                                                                \
    if (!(cond))                                                                                   \
    {                                                                                              \
      std::cerr << __LINE__ << ": check failed: " #cond << std::endl;                              \
      ++Failures;                                                                                  \
    }                                                                                              \
  } while (false)

//------------------------------------------------------------------------------
// A normal deviate (Box-Muller). Not std::normal_distribution: its algorithm
// depends on the standard library, so the noise, and the images compared, would
// differ between the platforms.
double Normal(std::mt19937& rng)
{
  const double u = (rng() + 0.5) / 4294967296.0;
  const double v = (rng() + 0.5) / 4294967296.0;
  return std::sqrt(-2.0 * std::log(u)) * std::cos(2.0 * vtkMath::Pi() * v);
}

//------------------------------------------------------------------------------
vtkSmartPointer<vtkImageData> MakeCube(int nx, int ny, int nz)
{
  auto image = vtkSmartPointer<vtkImageData>::New();
  image->SetDimensions(nx, ny, nz);
  image->SetSpacing(1.0, 1.0, 1.5);
  image->SetOrigin(-0.5 * (nx - 1), -0.5 * (ny - 1), -0.75 * (nz - 1));
  vtkNew<vtkFloatArray> values;
  values->SetName("flux");
  values->SetNumberOfTuples(static_cast<vtkIdType>(nx) * ny * nz);
  // Noise correlated over a beam of 3 voxels (FWHM) in x and y, as radio
  // cubes sample their beam (3 to 5 pixels per FWHM), scaled to unit
  // standard deviation.
  const size_t count = static_cast<size_t>(nx) * ny * nz;
  std::vector<double> noise(count), smoothed(count);
  {
    std::mt19937 rng(7);
    for (double& n : noise)
    {
      n = Normal(rng);
    }
    const double sigma = 3.0 / 2.3548;
    const int radius = 4;
    std::vector<double> kernel(2 * radius + 1);
    for (int t = -radius; t <= radius; ++t)
    {
      kernel[t + radius] = std::exp(-0.5 * t * t / (sigma * sigma));
    }
    for (int axis = 0; axis < 2; ++axis)
    {
      const size_t stride = axis == 0 ? 1 : static_cast<size_t>(nx);
      const int length = axis == 0 ? nx : ny;
      for (size_t id = 0; id < count; ++id)
      {
        const int c = axis == 0 ? static_cast<int>(id % nx) : static_cast<int>((id / nx) % ny);
        double sum = 0.0;
        for (int t = -radius; t <= radius; ++t)
        {
          const int q = std::min(std::max(c + t, 0), length - 1);
          sum += kernel[t + radius] * noise[id + (q - c) * static_cast<std::ptrdiff_t>(stride)];
        }
        smoothed[id] = sum;
      }
      std::swap(noise, smoothed);
    }
    double sumSquares = 0.0;
    for (double n : noise)
    {
      sumSquares += n * n;
    }
    const double norm = 1.0 / std::sqrt(sumSquares / count);
    for (double& n : noise)
    {
      n *= norm;
    }
  }
  // Disks: centre, radius, velocity gradient, amplitude.
  struct Disk
  {
    double x, y, z, r, dv, a;
  };
  const Disk disks[3] = { { 0.3 * nx, 0.35 * ny, 0.5 * nz, 0.12 * nx, 0.25, 12.0 },
    { 0.7 * nx, 0.6 * ny, 0.35 * nz, 0.08 * nx, -0.3, 9.0 },
    { 0.55 * nx, 0.25 * ny, 0.7 * nz, 0.05 * nx, 0.2, 7.0 } };
  vtkIdType id = 0;
  for (int k = 0; k < nz; ++k)
  {
    for (int j = 0; j < ny; ++j)
    {
      for (int i = 0; i < nx; ++i, ++id)
      {
        double v = noise[id];
        for (const Disk& d : disks)
        {
          const double dx = i - d.x, dy = j - d.y;
          const double r2 = (dx * dx + dy * dy) / (d.r * d.r);
          if (r2 < 9.0)
          {
            const double vz = d.z + d.dv * dx; // rotation: velocity along x
            const double dz = k - vz;
            v += d.a * std::exp(-0.5 * r2) * std::exp(-0.5 * dz * dz / 9.0);
          }
        }
        if (i < nx / 5 && j > ny - ny / 4)
        {
          v = std::numeric_limits<double>::quiet_NaN();
        }
        values->SetValue(id, static_cast<float>(v));
      }
    }
  }
  image->GetPointData()->SetScalars(values);
  return image;
}

//------------------------------------------------------------------------------
struct Scene
{
  vtkNew<vtkRenderWindow> Window;
  vtkNew<vtkRenderer> Renderer;
  vtkNew<vtkOpenGLGPUVolumeRayCastMapper> Mapper;
  vtkNew<vtkVolume> Volume;
  vtkNew<vtkVolumeProperty> Property;
  vtkNew<vtkPiecewiseFunction> Opacity;
  vtkNew<vtkColorTransferFunction> Color;
  int Updates = 0;

  explicit Scene(vtkImageData* image)
  {
    this->Window->SetSize(256, 256);
    this->Window->SetMultiSamples(0);
    this->Window->AddRenderer(this->Renderer);
    this->Renderer->SetBackground(0.0, 0.0, 0.0);
    this->Mapper->SetInputData(image);
    this->Mapper->SetAutoAdjustSampleDistances(0);
    this->Mapper->SetSampleDistance(0.5);
    this->Mapper->SetUseJittering(0);
    this->SetThreshold(2.0);
    this->Color->AddRGBPoint(-3.0, 0.0, 0.0, 0.3);
    this->Color->AddRGBPoint(3.0, 0.2, 0.6, 1.0);
    this->Color->AddRGBPoint(12.0, 1.0, 1.0, 0.6);
    this->Property->SetScalarOpacity(this->Opacity);
    this->Property->SetColor(this->Color);
    this->Property->SetInterpolationTypeToLinear();
    this->Property->ShadeOff();
    this->Volume->SetMapper(this->Mapper);
    this->Volume->SetProperty(this->Property);
    this->Renderer->AddVolume(this->Volume);
    this->Renderer->ResetCamera();
    this->Renderer->GetActiveCamera()->Azimuth(30.0);
    this->Renderer->GetActiveCamera()->Elevation(20.0);
    this->Renderer->ResetCameraClippingRange();

    auto callback = vtkSmartPointer<vtkCallbackCommand>::New();
    callback->SetClientData(this);
    callback->SetCallback([](vtkObject*, unsigned long, void* clientData, void*)
      { ++static_cast<Scene*>(clientData)->Updates; });
    this->Mapper->AddObserver(vtkCommand::UpdateDataEvent, callback);
  }

  void SetThreshold(double sigma)
  {
    this->Opacity->RemoveAllPoints();
    this->Opacity->AddPoint(-5.0, 0.0);
    this->Opacity->AddPoint(sigma, 0.0);
    this->Opacity->AddPoint(sigma + 4.0, 0.08);
    this->Opacity->AddPoint(16.0, 0.6);
  }

  // Opaque below -sigma, for minimum intensity projections.
  void SetLowThreshold(double sigma)
  {
    this->Opacity->RemoveAllPoints();
    this->Opacity->AddPoint(-6.0, 0.8);
    this->Opacity->AddPoint(-sigma, 0.0);
    this->Opacity->AddPoint(16.0, 0.0);
  }

  vtkSmartPointer<vtkUnsignedCharArray> Render()
  {
    this->Window->Render();
    vtkNew<vtkWindowToImageFilter> grab;
    grab->SetInput(this->Window);
    grab->SetInputBufferTypeToRGB();
    grab->ReadFrontBufferOff();
    grab->ShouldRerenderOff();
    grab->Update();
    auto pixels = vtkSmartPointer<vtkUnsignedCharArray>::New();
    pixels->DeepCopy(grab->GetOutput()->GetPointData()->GetScalars());
    return pixels;
  }

  // Render until the out-of-core mapper has uploaded every selected brick.
  // The mapper must not report the refinement done before the image is
  // final: the next frame is the same.
  vtkSmartPointer<vtkUnsignedCharArray> RenderRefined(int& frames);
};

//------------------------------------------------------------------------------
// A GPU that holds a given number of bytes of volume textures: glTexImage3D is
// replaced by a function that runs out of memory for a texture beyond it.
struct FullGPU
{
  static PFNGLTEXIMAGE3DPROC Original;
  static PFNGLGETERRORPROC OriginalGetError;
  static std::vector<vtkVolumeTexture*> Textures;
  static size_t Capacity;
  static int Refusals;
  static bool OutOfMemory;

  static size_t GetUsedMemory()
  {
    size_t bytes = 0;
    for (vtkVolumeTexture* texture : FullGPU::Textures)
    {
      bytes += texture->GetOutOfCoreResidentBytes() + texture->GetInCoreBytes();
    }
    return bytes;
  }

  static void GLAD_API_PTR TexImage3D(GLenum target, GLint level, GLint internalFormat,
    GLsizei width, GLsizei height, GLsizei depth, GLint border, GLenum format, GLenum type,
    const void* pixels)
  {
    const size_t bytes = static_cast<size_t>(width) * height * depth * (format == GL_RG ? 2 : 1) *
      (type == GL_FLOAT ? 4 : 2);
    if (target == GL_TEXTURE_3D && FullGPU::GetUsedMemory() + bytes > FullGPU::Capacity)
    {
      ++FullGPU::Refusals;
      FullGPU::OutOfMemory = true;
      return;
    }
    FullGPU::Original(
      target, level, internalFormat, width, height, depth, border, format, type, pixels);
  }

  static GLenum GLAD_API_PTR GetError()
  {
    if (FullGPU::OutOfMemory)
    {
      FullGPU::OutOfMemory = false;
      return GL_OUT_OF_MEMORY;
    }
    return FullGPU::OriginalGetError();
  }

  static void Install(const std::vector<vtkVolumeTexture*>& textures, size_t capacity)
  {
    FullGPU::Original = glad_glTexImage3D;
    FullGPU::OriginalGetError = glad_glGetError;
    FullGPU::Textures = textures;
    FullGPU::Capacity = capacity;
    FullGPU::Refusals = 0;
    glad_glTexImage3D = &FullGPU::TexImage3D;
    glad_glGetError = &FullGPU::GetError;
  }

  static void Remove()
  {
    glad_glTexImage3D = FullGPU::Original;
    glad_glGetError = FullGPU::OriginalGetError;
    FullGPU::Textures.clear();
  }
};
PFNGLTEXIMAGE3DPROC FullGPU::Original = nullptr;
PFNGLGETERRORPROC FullGPU::OriginalGetError = nullptr;
std::vector<vtkVolumeTexture*> FullGPU::Textures;
size_t FullGPU::Capacity = 0;
int FullGPU::Refusals = 0;
bool FullGPU::OutOfMemory = false;

// Waits until the limit learned from a full GPU ends (SetOutOfCoreRetryDelay,
// doubled at each refusal): the next frame tries more memory.
bool WaitForRetry(vtkVolumeTexture* texture)
{
  for (int i = 0; i < 3000; ++i)
  {
    if (texture->GetOutOfCoreMemoryLimit() == std::numeric_limits<size_t>::max())
    {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return false;
}

//------------------------------------------------------------------------------
vtkSmartPointer<vtkUnsignedCharArray> Scene::RenderRefined(int& frames)
{
  frames = 0;
  vtkSmartPointer<vtkUnsignedCharArray> pixels;
  vtkSmartPointer<vtkUnsignedCharArray> next;
  bool memoryChanged = false;
  do
  {
    do
    {
      pixels = this->Render();
      ++frames;
    } while (this->Mapper->GetOutOfCoreRefinementPending() && frames < 1000);
    // A frame can come after the delay of a full GPU, when more memory is tried
    // again (SetOutOfCoreRetryDelay; at any frame on a slow computer): the
    // bricks are others then, and refined again.
    vtkVolumeTexture* texture = this->Mapper->GetVolumeTexture();
    const size_t limit = texture->GetOutOfCoreMemoryLimit();
    const int refusals = FullGPU::Refusals;
    next = this->Render();
    memoryChanged = texture->GetOutOfCoreMemoryLimit() != limit || FullGPU::Refusals != refusals;
  } while (memoryChanged && frames < 1000);
  if (this->Mapper->GetOutOfCoreRefinementPending())
  {
    std::cerr << "the refinement does not end" << std::endl;
    ++Failures;
  }
  bool same = next->GetNumberOfValues() == pixels->GetNumberOfValues();
  for (vtkIdType i = 0; same && i < pixels->GetNumberOfValues(); ++i)
  {
    same = next->GetValue(i) == pixels->GetValue(i);
  }
  if (!same)
  {
    std::cerr << "the image changed after the refinement was reported done" << std::endl;
    ++Failures;
  }
  return pixels;
}

//------------------------------------------------------------------------------
// Renders the views as an application does: the ones that asked for it (the
// event of the mapper), until none does. The number of frames, 1000 at most.
int RenderAsRequested(const std::vector<Scene*>& views)
{
  int frames = 0;
  bool requested = true;
  while (requested && frames < 1000)
  {
    requested = false;
    for (Scene* view : views)
    {
      if (view->Updates > 0)
      {
        view->Updates = 0;
        view->Window->Render();
        ++frames;
        requested = true;
      }
    }
  }
  if (frames >= 1000)
  {
    std::cerr << "the views never stop asking for a render" << std::endl;
    ++Failures;
  }
  return frames;
}

//------------------------------------------------------------------------------
struct Difference
{
  double Mean = 0.0;
  int Max = 0;
  double FractionAbove8 = 0.0;
  double MeanLevel = 0.0; // mean pixel value of the reference
};

Difference Compare(vtkUnsignedCharArray* a, vtkUnsignedCharArray* b)
{
  Difference d;
  const vtkIdType n = a->GetNumberOfValues();
  if (n != b->GetNumberOfValues() || n == 0)
  {
    d.Mean = d.Max = 255;
    return d;
  }
  vtkIdType above = 0;
  for (vtkIdType i = 0; i < n; ++i)
  {
    const int diff = std::abs(int(a->GetValue(i)) - int(b->GetValue(i)));
    d.Mean += diff;
    d.Max = std::max(d.Max, diff);
    above += diff > 8;
    d.MeanLevel += a->GetValue(i);
  }
  d.Mean /= n;
  d.MeanLevel /= n;
  d.FractionAbove8 = double(above) / n;
  return d;
}

void Report(const std::string& name, const Difference& d)
{
  std::cout << name << ": mean level " << d.MeanLevel << ", mean diff " << d.Mean << ", max diff "
            << d.Max << ", pixels > 8: " << 100.0 * d.FractionAbove8 << "%" << std::endl;
}

// In-core and out-of-core images of the same scene must match.
void CheckMatch(
  const std::string& name, Scene& scene, double maxMean = 0.15, double maxFraction = 0.0005)
{
  scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOff);
  auto reference = scene.Render();
  CHECK(!scene.Mapper->GetOutOfCoreActive());

  scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn);
  int frames = 0;
  auto outOfCore = scene.RenderRefined(frames);
  CHECK(scene.Mapper->GetOutOfCoreActive());
  CHECK(!scene.Mapper->GetOutOfCoreRefinementPending());

  const Difference d = Compare(reference, outOfCore);
  vtkVolumeTexture* texture = scene.Mapper->GetVolumeTexture();
  std::cout << "[" << name << "] frames " << frames << ", drawn bricks "
            << texture->GetOutOfCoreNumberOfDrawnBricks() << ", resident "
            << texture->GetOutOfCoreResidentBytes() / 1024 << " KiB" << std::endl;
  Report("  in-core vs out-of-core", d);
  CHECK(d.MeanLevel > 1.0); // something is drawn
  CHECK(d.Mean <= maxMean);
  CHECK(d.FractionAbove8 <= maxFraction);
  if (d.Mean > maxMean || d.FractionAbove8 > maxFraction)
  {
    std::cerr << "  [" << name << "] images differ" << std::endl;
  }
}

//------------------------------------------------------------------------------
// The smoothing of the deviation rows of the transfer function tables against
// a direct convolution with a normal kernel, of the values interpolated
// linearly, with the end values beyond the ends: exact up to 8 samples, within
// 0.5% of the range of the input beyond.
void CheckGaussianSmooth()
{
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const int n = 700;
  std::vector<double> in(n), out(n);
  for (int i = 0; i < n; ++i)
  {
    // steps and noise, like the extinction of a transfer function
    in[i] = (i > 200 && i < 260 ? 5.0 : 0.0) + (i > 500 ? 2.0 : 0.0) + 0.3 * uniform(rng);
  }
  for (double sigma : { 0.0, 0.01, 0.1, 0.3, 1.0, 2.0, 7.9, 8.1, 30.0, 250.0, 2000.0 })
  {
    vtkOpenGLVolumeLookupTable::GaussianSmooth(in.data(), out.data(), n, sigma);
    double largest = 0.0;
    for (int i = 0; i < n; ++i)
    {
      double expected = in[i];
      if (sigma > 0.0)
      {
        double sum = 0.0, total = 0.0;
        const double step = std::min(0.02, 0.2 / sigma); // in sigmas
        for (double u = -6.0; u <= 6.0; u += step)
        {
          const double w = std::exp(-0.5 * u * u);
          const double x = std::min(std::max(i + u * sigma, 0.0), n - 1.0);
          const int below = std::min(static_cast<int>(x), n - 2);
          sum += w * (in[below] + (x - below) * (in[below + 1] - in[below]));
          total += w;
        }
        expected = sum / total;
      }
      largest = std::max(largest, std::abs(out[i] - expected));
    }
    std::cout << "Gaussian smoothing, sigma " << sigma << ": largest error " << largest
              << std::endl;
    CHECK(largest <= (sigma <= 8.0 ? 1e-3 : 0.005 * 5.3));
  }

  // The noise below the threshold of a transfer function: the expected value
  // of a ramp that starts t standard deviations above the mean.
  for (double sigma : { 5.0, 8.1, 11.3, 30.0, 250.0 })
  {
    const int size = 4096;
    const int start = 2048;
    std::vector<double> ramp(size), smooth(size);
    for (int i = 0; i < size; ++i)
    {
      ramp[i] = std::max(i - start, 0) / sigma;
    }
    vtkOpenGLVolumeLookupTable::GaussianSmooth(ramp.data(), smooth.data(), size, sigma);
    double largest = 0.0;
    for (int i = start - static_cast<int>(4.0 * sigma); i <= start; ++i)
    {
      const double t = (start - i) / sigma;
      const double expected = std::exp(-0.5 * t * t) / std::sqrt(2.0 * vtkMath::Pi()) -
        0.5 * t * std::erfc(t / std::sqrt(2.0));
      largest = std::max(largest, std::abs(smooth[i] / expected - 1.0));
    }
    std::cout << "Tail of the smoothing, sigma " << sigma << ": largest relative error " << largest
              << std::endl;
    CHECK(largest < 0.06);
  }
}

//------------------------------------------------------------------------------
// Fraction of the brightest pixels of an image (the top 1%, sources) that
// another image shows at least `fraction` as bright within `radius` pixels: a
// coarse voxel spreads a source over its projection.
double SourcesKept(vtkUnsignedCharArray* reference, vtkUnsignedCharArray* image, int size,
  int radius, double fraction)
{
  const int n = size * size;
  std::vector<int> brightness(n), other(n);
  for (int p = 0; p < n; ++p)
  {
    brightness[p] =
      reference->GetValue(3 * p) + reference->GetValue(3 * p + 1) + reference->GetValue(3 * p + 2);
    other[p] = image->GetValue(3 * p) + image->GetValue(3 * p + 1) + image->GetValue(3 * p + 2);
  }
  std::vector<int> sorted = brightness;
  std::nth_element(sorted.begin(), sorted.begin() + n / 100, sorted.end(), std::greater<int>());
  const int threshold = std::max(sorted[n / 100], 1);
  int sources = 0, kept = 0;
  for (int y = 0; y < size; ++y)
  {
    for (int x = 0; x < size; ++x)
    {
      const int value = brightness[y * size + x];
      if (value < threshold)
      {
        continue;
      }
      ++sources;
      int best = 0;
      for (int v = std::max(0, y - radius); v <= std::min(size - 1, y + radius); ++v)
      {
        for (int u = std::max(0, x - radius); u <= std::min(size - 1, x + radius); ++u)
        {
          best = std::max(best, other[v * size + u]);
        }
      }
      kept += best >= fraction * value;
    }
  }
  return sources > 0 ? static_cast<double>(kept) / sources : 1.0;
}

//------------------------------------------------------------------------------
// Images of coarse levels against in-core images: the sources (the brightest
// pixels) must be kept, and the brightness of the image (mean pixel value)
// must be in [minimumRatio, maximumRatio] times the in-core one, and their
// mean difference at most maximumMean. The test records them.
void CheckCoarseLevels(const std::string& name, Scene& scene, double errorPixels,
  double minimumRatio, double maximumRatio, double maximumMean, double minimumKept)
{
  scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOff);
  auto reference = scene.Render();
  scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn);
  scene.Mapper->SetOutOfCoreMaximumScreenSpaceError(errorPixels);
  int frames = 0;
  auto outOfCore = scene.RenderRefined(frames);
  vtkVolumeTexture* texture = scene.Mapper->GetVolumeTexture();
  const int finest = texture->GetOutOfCoreFinestDrawnLevel();
  const Difference d = Compare(reference, outOfCore);
  const double ratio = Compare(outOfCore, reference).MeanLevel / std::max(d.MeanLevel, 1e-9);
  std::cout << "[" << name << "] frames " << frames << ", finest level drawn " << finest
            << ", coarsest " << texture->GetOutOfCoreCoarsestDrawnLevel() << ", brightness ratio "
            << ratio << ", deviation lookup " << scene.Mapper->GetOutOfCoreDeviationLookup()
            << ", largest deviation " << texture->GetOutOfCoreMaximumDeviation() << std::endl;
  Report("  in-core vs coarse levels", d);
  const double kept =
    SourcesKept(reference, outOfCore, 256, static_cast<int>(std::ceil(errorPixels)), 0.8);
  std::cout << "  brightest 1% of the pixels kept (80% within " << errorPixels
            << " pixels): " << 100.0 * kept << "%" << std::endl;
  CHECK(finest >= 1);
  CHECK(ratio > minimumRatio && ratio < maximumRatio);
  CHECK(d.Mean <= maximumMean);
  CHECK(kept >= minimumKept);
  scene.Mapper->SetOutOfCoreMaximumScreenSpaceError(0.1);
}
}

//------------------------------------------------------------------------------
int TestGPURayCastOutOfCore(int, char*[])
{
  CheckGaussianSmooth();

  auto image = MakeCube(160, 144, 72);
  Scene scene(image);
  scene.Mapper->SetOutOfCoreBrickSize(32);
  scene.Mapper->SetOutOfCoreMaximumScreenSpaceError(0.1); // full resolution
  scene.Mapper->SetOutOfCoreUploadBytesPerFrame(0);
  scene.Mapper->SetMaxMemoryInBytes(vtkIdType(1) << 30);
  scene.Mapper->SetMaxMemoryFraction(1.0f);

  // Composite, perspective, outside the volume.
  CheckMatch("composite", scene);

  // The OpenGL that ran the test (a graphics card or a software renderer)
  // and the memory its driver reports, in the log.
  if (auto* glWindow = vtkOpenGLRenderWindow::SafeDownCast(scene.Window))
  {
    // the "OpenGL vendor/renderer/version string" lines (after the GLX
    // lines on X)
    const std::string capabilities = glWindow->ReportCapabilities();
    std::size_t start = 0;
    while (start < capabilities.size())
    {
      std::size_t end = capabilities.find('\n', start);
      end = end == std::string::npos ? capabilities.size() : end;
      const std::string line = capabilities.substr(start, end - start);
      if (line.rfind("OpenGL ", 0) == 0 && line.find(" string:") != std::string::npos &&
        line.find("extensions") == std::string::npos)
      {
        std::cout << line << "\n";
      }
      start = end + 1;
    }
    std::cout << "GPU memory reported by the driver: "
              << glWindow->GetGPUMemoryInBytes() / (1024 * 1024) << " MiB (0: not reported)\n";
    // A Mac without a graphics card (a virtual machine): OpenGL interprets the
    // fragment shaders, and the rest of the test takes more than 15 minutes.
    if (capabilities.find("Apple Software Renderer") != std::string::npos)
    {
      std::cout << "Skipping the rest of the test: the shaders are interpreted here.\n";
      return Failures > 0 ? EXIT_FAILURE : 125; // VTK_SKIP_RETURN_CODE of vtkTesting.h
    }
  }

  // Every brick at full resolution: the drawn bricks are level 0.
  {
    vtkVolumeTexture* texture = scene.Mapper->GetVolumeTexture();
    vtkVolumeBrickPyramid* pyramid = texture->GetBrickPyramid();
    CHECK(pyramid->GetNumberOfLevels() == 4);
    int level0 = 0;
    for (int id = 0; id < pyramid->GetNumberOfNodes(); ++id)
    {
      level0 += pyramid->GetNode(id).Level == 0;
    }
    CHECK(texture->GetOutOfCoreNumberOfDrawnBricks() > 0);
    CHECK(texture->GetOutOfCoreNumberOfDrawnBricks() <= level0);
  }

  // Shading: gradients across brick borders use the border voxels.
  scene.Property->ShadeOn();
  scene.Property->SetAmbient(0.3);
  scene.Property->SetDiffuse(0.7);
  scene.Property->SetSpecular(0.2);
  CheckMatch("shading", scene);
  scene.Property->ShadeOff();

  // Nearest interpolation.
  scene.Property->SetInterpolationTypeToNearest();
  CheckMatch("nearest", scene);
  scene.Property->SetInterpolationTypeToLinear();

  // Jittering: the ray phase comes from the noise texture, per pixel, and is
  // the same for every brick.
  scene.Mapper->SetUseJittering(1);
  CheckMatch("jittering", scene);
  scene.Mapper->SetUseJittering(0);

  // Smaller bricks: more seams along each ray.
  scene.Mapper->SetOutOfCoreBrickSize(16);
  CheckMatch("bricks of 16", scene);
  scene.Mapper->SetOutOfCoreBrickSize(32);

  // Coarse levels, composite: the noise above the threshold (2 sigma) and the
  // faint emission keep their opacity, since the transfer function is
  // applied to the distribution of the values a coarse voxel stands for
  // (ratio 1.04 here, with voxels 8 times larger). Applied to their mean, most
  // of it would vanish: the mean of 64 independent noise voxels is above 2
  // sigma with a probability of 1e-30.
  CheckCoarseLevels("coarse levels, composite", scene, 12.0, 0.9, 1.1, 1.1, 0.9);
  // Thin surfaces just above the noise, as SlicerAstro draws them: the noise
  // must not show as a haze where in-core rendering shows a few dots. The
  // distribution is that of the interpolated values the rays sample in the
  // level below. The limits: over 8 realizations of the noise, the ratio is 1.08
  // to 1.09, the mean difference 1.51 to 1.57 and the sources kept 97 to 100%;
  // that of the voxels is wider (ratio 1.15, mean difference 1.68).
  scene.Opacity->RemoveAllPoints();
  scene.Opacity->AddPoint(2.7, 0.0);
  scene.Opacity->AddPoint(3.0, 0.15);
  scene.Opacity->AddPoint(3.3, 0.0);
  scene.Opacity->AddPoint(6.3, 0.0);
  scene.Opacity->AddPoint(7.0, 0.5);
  scene.Opacity->AddPoint(7.7, 0.0);
  CheckCoarseLevels("coarse levels, surfaces", scene, 6.0, 0.9, 1.12, 1.62, 0.95);
  scene.SetThreshold(2.0);
  // Maximum intensity: coarse voxels keep the largest value, so no source is
  // lost; the noise floor is brighter (the brightest noise of the voxels a
  // coarse voxel stands for, ratio 2.7 here), never darker.
  scene.Mapper->SetBlendModeToMaximumIntensity();
  CheckCoarseLevels("coarse levels, maximum intensity", scene, 12.0, 0.95, 4.0, 3.5, 0.99);
  scene.Mapper->SetBlendModeToComposite();

  // A voxel thousands of times brighter than the noise, or as much below it,
  // must not change how the rest looks at the coarse levels: neither a haze
  // (deviations of the noise read from the row of a larger one) nor a loss of
  // precision of the values.
  {
    auto coarseImage = [](vtkImageData* input)
    {
      Scene coarse(input);
      coarse.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn);
      coarse.Mapper->SetOutOfCoreBrickSize(32);
      coarse.Mapper->SetOutOfCoreMaximumScreenSpaceError(12.0);
      coarse.Mapper->SetMaxMemoryInBytes(vtkIdType(1) << 30);
      int coarseFrames = 0;
      auto pixels = coarse.RenderRefined(coarseFrames);
      CHECK(coarse.Mapper->GetVolumeTexture()->GetOutOfCoreFinestDrawnLevel() >= 2);
      return pixels;
    };
    auto usual = coarseImage(image);
    // The picture outside the place of the voxel: a coarse voxel spreads it.
    int voxel[3] = { 3, 3, 3 };
    const double* at = image->GetPoint(image->ComputePointId(voxel));
    scene.Renderer->SetWorldPoint(at[0], at[1], at[2], 1.0);
    scene.Renderer->WorldToDisplay();
    double place[3];
    scene.Renderer->GetDisplayPoint(place);
    auto blackened = [&place](vtkUnsignedCharArray* pixels)
    {
      auto result = vtkSmartPointer<vtkUnsignedCharArray>::New();
      result->DeepCopy(pixels);
      for (vtkIdType i = 0; i < result->GetNumberOfTuples(); ++i)
      {
        if (std::hypot(i % 256 - place[0], i / 256 - place[1]) < 24.0)
        {
          for (int c = 0; c < result->GetNumberOfComponents(); ++c)
          {
            result->SetComponent(i, c, 0);
          }
        }
      }
      return result;
    };
    usual = blackened(usual);
    for (float extreme : { 300.0f, 1500.0f, 5000.0f, -300.0f, -1000.0f })
    {
      vtkNew<vtkImageData> other;
      other->DeepCopy(image);
      other->SetScalarComponentFromFloat(3, 3, 3, 0, extreme);
      auto pixels = blackened(coarseImage(other));
      const Difference d = Compare(usual, pixels);
      Report(
        "[coarse levels, a voxel of " + std::to_string(static_cast<int>(extreme)) + " sigma]", d);
      const double ratio = Compare(pixels, usual).MeanLevel / std::max(d.MeanLevel, 1e-9);
      std::cout << "  brightness ratio " << ratio << std::endl;
      // (0.92 to 1.10 over 8 realizations of the noise; a haze: mean difference
      // above 4)
      CHECK(ratio > 0.85 && ratio < 1.15);
      CHECK(d.Mean < 0.6 && d.Max <= 20);
    }
  }

  // Zoom: the level of a brick follows its size on the screen, so zooming in
  // draws finer bricks and zooming out coarser ones again, as a map does. The
  // mapper reports the levels drawn (and -1 when not out of core).
  {
    scene.Mapper->SetOutOfCoreMaximumScreenSpaceError(12.0);
    vtkCamera* camera = scene.Renderer->GetActiveCamera();
    int frames = 0;
    scene.RenderRefined(frames);
    const int far = scene.Mapper->GetOutOfCoreFinestDrawnLevel();
    CHECK(far == scene.Mapper->GetVolumeTexture()->GetOutOfCoreFinestDrawnLevel());
    CHECK(scene.Mapper->GetOutOfCoreCoarsestDrawnLevel() >= far);
    camera->Zoom(4.0);
    scene.RenderRefined(frames);
    const int near = scene.Mapper->GetOutOfCoreFinestDrawnLevel();
    camera->Zoom(0.25);
    scene.RenderRefined(frames);
    const int back = scene.Mapper->GetOutOfCoreFinestDrawnLevel();
    std::cout << "[zoom] finest level drawn: " << far << ", zoomed in 4x: " << near
              << ", zoomed out again: " << back << std::endl;
    CHECK(far >= 2);
    CHECK(near >= 0 && near <= far - 2); // 4 times larger on the screen: 2 levels finer
    CHECK(back == far);
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOff);
    scene.Render();
    CHECK(scene.Mapper->GetOutOfCoreFinestDrawnLevel() == -1);
    CHECK(scene.Mapper->GetOutOfCoreCoarsestDrawnLevel() == -1);
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn);
    scene.Mapper->SetOutOfCoreMaximumScreenSpaceError(0.1);
  }

  // Maximum and minimum intensity projections: each brick finds the extremum
  // of its segment of the ray, and the depth test of an offscreen buffer
  // keeps the brick with the largest (smallest) one. Blending the bricks
  // instead makes a pixel brighter than its maximum where two segments are
  // bright (max diff 73 on this scene).
  scene.Mapper->SetBlendModeToMaximumIntensity();
  CheckMatch("maximum intensity", scene);
  CHECK(scene.Mapper->GetExactBlockExtremum());
  scene.Mapper->SetOutOfCoreBrickSize(16);
  CheckMatch("maximum intensity, bricks of 16", scene);
  scene.Mapper->SetOutOfCoreBrickSize(32);
  scene.Mapper->SetImageSampleDistance(2.0f);
  CheckMatch("maximum intensity, image sample distance 2", scene);
  scene.Mapper->SetImageSampleDistance(1.0f);
  scene.Mapper->SetBlendModeToMinimumIntensity();
  scene.SetLowThreshold(1.5);
  CheckMatch("minimum intensity", scene);
  // A ray that crosses only blank voxels has no maximum nor minimum: nothing
  // is drawn, also with colours that are opaque for every value. The cube is
  // seen along z, its blank region as a rectangle.
  {
    Scene blank(image);
    blank.Opacity->RemoveAllPoints();
    blank.Opacity->AddPoint(-6.0, 0.8);
    blank.Opacity->AddPoint(16.0, 0.8);
    blank.Color->RemoveAllPoints();
    blank.Color->AddRGBPoint(-6.0, 0.6, 0.6, 0.6);
    blank.Color->AddRGBPoint(16.0, 0.9, 0.9, 0.9);
    blank.Renderer->GetActiveCamera()->SetPosition(0.0, 0.0, 1.0);
    blank.Renderer->GetActiveCamera()->SetFocalPoint(0.0, 0.0, 0.0);
    blank.Renderer->GetActiveCamera()->SetViewUp(0.0, 1.0, 0.0);
    blank.Renderer->GetActiveCamera()->ParallelProjectionOn();
    blank.Renderer->ResetCamera();
    // the pixels of the middle of the blank region and of the cube
    double bounds[6];
    image->GetBounds(bounds);
    auto pixel = [&blank, &bounds](double x, double y)
    {
      blank.Renderer->SetWorldPoint(
        bounds[0] + x * (bounds[1] - bounds[0]), bounds[2] + y * (bounds[3] - bounds[2]), 0.0, 1.0);
      blank.Renderer->WorldToDisplay();
      const double* display = blank.Renderer->GetDisplayPoint();
      return 3 * (static_cast<vtkIdType>(display[1]) * 256 + static_cast<vtkIdType>(display[0]));
    };
    for (int mode :
      { vtkVolumeMapper::MAXIMUM_INTENSITY_BLEND, vtkVolumeMapper::MINIMUM_INTENSITY_BLEND })
    {
      blank.Mapper->SetBlendMode(mode);
      const std::string name = mode == vtkVolumeMapper::MAXIMUM_INTENSITY_BLEND
        ? "blank voxels, maximum intensity"
        : "blank voxels, minimum intensity";
      CheckMatch(name, blank);
      blank.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOff);
      auto whole = blank.Render();
      const int blankLevel = whole->GetValue(pixel(0.1, 0.875));
      const int cubeLevel = whole->GetValue(pixel(0.5, 0.5));
      std::cout << "  blank region " << blankLevel << ", cube " << cubeLevel << std::endl;
      CHECK(blankLevel == 0);
      CHECK(cubeLevel > 100);
    }
  }
  scene.SetThreshold(2.0);
  scene.Mapper->SetBlendModeToComposite();
  scene.Render();
  CHECK(!scene.Mapper->GetExactBlockExtremum());

  // Surfaces in the volume, as those of a segmentation in a 3D view: the
  // rays stop at an opaque surface in every brick (the depth of the scene is
  // read before the bricks are drawn), and a translucent surface is blended
  // with the volume by depth peeling, the volume drawn after it.
  {
    double bounds[6];
    scene.Volume->GetBounds(bounds);
    vtkNew<vtkSphereSource> sphere;
    sphere->SetCenter(
      0.5 * (bounds[0] + bounds[1]), 0.5 * (bounds[2] + bounds[3]), 0.5 * (bounds[4] + bounds[5]));
    sphere->SetRadius(0.3 * (bounds[3] - bounds[2]));
    sphere->SetThetaResolution(48);
    sphere->SetPhiResolution(48);
    vtkNew<vtkPolyDataMapper> sphereMapper;
    sphereMapper->SetInputConnection(sphere->GetOutputPort());
    vtkNew<vtkActor> surface;
    surface->SetMapper(sphereMapper);
    surface->GetProperty()->SetColor(0.9, 0.35, 0.2);
    scene.Renderer->AddActor(surface);

    CheckMatch("opaque surface", scene);
    scene.Mapper->SetBlendModeToMaximumIntensity();
    CheckMatch("opaque surface, maximum intensity", scene);
    CHECK(scene.Mapper->GetExactBlockExtremum());
    scene.Mapper->SetBlendModeToComposite();

    surface->GetProperty()->SetOpacity(0.4);
    scene.Renderer->SetUseDepthPeeling(1);
    scene.Renderer->SetMaximumNumberOfPeels(8);
    scene.Renderer->SetOcclusionRatio(0.0);
    CheckMatch("translucent surface, depth peeling", scene);
    scene.Mapper->SetBlendModeToMaximumIntensity();
    CheckMatch("translucent surface, depth peeling, maximum intensity", scene);
    scene.Mapper->SetBlendModeToComposite();
    scene.Renderer->SetUseDepthPeeling(0);
    scene.Renderer->RemoveActor(surface);
  }

  // High threshold: only the disks are visible; most bricks are skipped.
  {
    scene.SetThreshold(5.0);
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn);
    int frames = 0;
    scene.RenderRefined(frames);
    const int drawnHigh = scene.Mapper->GetVolumeTexture()->GetOutOfCoreNumberOfDrawnBricks();
    scene.SetThreshold(-5.0);
    scene.RenderRefined(frames);
    const int drawnAll = scene.Mapper->GetVolumeTexture()->GetOutOfCoreNumberOfDrawnBricks();
    std::cout << "drawn bricks: threshold 5 sigma " << drawnHigh << ", all " << drawnAll
              << std::endl;
    CHECK(drawnHigh * 2 < drawnAll);
    scene.SetThreshold(5.0);
    CheckMatch("threshold 5 sigma", scene);
    scene.SetThreshold(2.0);
  }

  // Clipping plane through the volume.
  {
    vtkNew<vtkPlane> plane;
    plane->SetOrigin(10.0, 0.0, 0.0);
    plane->SetNormal(-1.0, 0.2, 0.0);
    vtkNew<vtkPlaneCollection> planes;
    planes->AddItem(plane);
    scene.Mapper->SetClippingPlanes(planes);
    CheckMatch("clipping plane", scene);
    scene.Mapper->RemoveAllClippingPlanes();
  }

  // Parallel projection.
  scene.Renderer->GetActiveCamera()->ParallelProjectionOn();
  scene.Renderer->ResetCamera();
  CheckMatch("parallel", scene);
  scene.Renderer->GetActiveCamera()->ParallelProjectionOff();
  scene.Renderer->ResetCamera();

  // Camera inside the volume.
  {
    vtkCamera* camera = scene.Renderer->GetActiveCamera();
    double focal[3];
    camera->GetFocalPoint(focal);
    camera->SetPosition(focal[0] + 20.0, focal[1] - 10.0, focal[2] + 5.0);
    camera->SetFocalPoint(focal[0] - 40.0, focal[1] + 10.0, focal[2]);
    scene.Renderer->ResetCameraClippingRange();
    CheckMatch("camera inside", scene, 0.4);
    scene.Renderer->ResetCamera();
    scene.Renderer->GetActiveCamera()->Azimuth(30.0);
    scene.Renderer->GetActiveCamera()->Elevation(20.0);
    scene.Renderer->ResetCameraClippingRange();
  }

  // Progressive refinement with a small upload budget.
  {
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOff);
    auto reference = scene.Render();
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn);
    scene.Mapper->SetOutOfCoreBrickSize(16); // new tree: nothing resident
    scene.Mapper->SetOutOfCoreUploadBytesPerFrame(200 * 1024);
    scene.Updates = 0;
    auto first = scene.Render();
    CHECK(scene.Mapper->GetOutOfCoreRefinementPending());
    CHECK(scene.Updates == 1);
    int frames = 0;
    auto last = scene.RenderRefined(frames);
    std::cout << "progressive: " << frames + 1 << " frames, " << scene.Updates << " update requests"
              << std::endl;
    CHECK(frames > 3);
    CHECK(scene.Updates == frames); // one request per incomplete frame
    const Difference coarse = Compare(reference, first);
    const Difference fine = Compare(reference, last);
    Report("  first frame", coarse);
    Report("  last frame", fine);
    CHECK(fine.Mean <= 0.15 && fine.FractionAbove8 <= 0.0005);
    CHECK(coarse.Mean > fine.Mean);
    scene.Mapper->SetOutOfCoreUploadBytesPerFrame(0);
    scene.Mapper->SetOutOfCoreBrickSize(32);
  }

  // Small memory budget: coarser bricks, within the budget.
  {
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOff);
    auto reference = scene.Render();
    const vtkIdType budget = 1500 * 1024;
    scene.Mapper->SetMaxMemoryInBytes(budget);
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn);
    int frames = 0;
    auto small = scene.RenderRefined(frames);
    vtkVolumeTexture* texture = scene.Mapper->GetVolumeTexture();
    CHECK(texture->GetOutOfCoreBudgetLimited());
    CHECK(texture->GetOutOfCoreResidentBytes() <= static_cast<size_t>(budget));
    const Difference d = Compare(reference, small);
    Report("small budget", d);
    CHECK(d.Mean < 2.0); // coarse but the same picture

    // A budget smaller than any brick: the root brick alone, the least that
    // can be drawn, and the refinement ends. From no brick on the GPU: in-core
    // rendering releases them.
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOff);
    scene.Render();
    scene.Mapper->SetMaxMemoryInBytes(4096);
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn);
    auto smallest = scene.RenderRefined(frames);
    const Difference root = Compare(reference, smallest);
    std::cout << "[budget of 4 KiB] frames " << frames << ", resident "
              << texture->GetOutOfCoreResidentBytes() / 1024 << " KiB, finest level drawn "
              << texture->GetOutOfCoreFinestDrawnLevel() << std::endl;
    Report("budget of 4 KiB", root);
    CHECK(texture->GetOutOfCoreBudgetLimited());
    CHECK(texture->GetOutOfCoreFinestDrawnLevel() >= 2);
    CHECK(Compare(smallest, reference).MeanLevel > 1.0);
    CHECK(root.Mean < 2.0);
    scene.Mapper->SetMaxMemoryInBytes(vtkIdType(1) << 30);
  }

  // Automatic mode: out of core only when the volume exceeds the budget.
  {
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreAuto);
    scene.Render();
    CHECK(!scene.Mapper->GetOutOfCoreActive());
    scene.Mapper->SetMaxMemoryInBytes(4 * 1024 * 1024); // the cube is 6.6 MB
    int frames = 0;
    scene.RenderRefined(frames);
    CHECK(scene.Mapper->GetOutOfCoreActive());
    scene.Mapper->SetMaxMemoryInBytes(vtkIdType(1) << 30);
    scene.Render();
    CHECK(!scene.Mapper->GetOutOfCoreActive());

    // MaxMemoryInBytes 0: the memory the driver reports.
    scene.Mapper->SetMaxMemoryInBytes(0);
    scene.Render();
    vtkOpenGLRenderWindow* window = vtkOpenGLRenderWindow::SafeDownCast(scene.Window);
    window->MakeCurrent();
    const vtkIdType reported = window->GetGPUMemoryInBytes();
    std::cout << "GPU memory reported by the driver: " << (reported >> 20) << " MiB" << std::endl;
    CHECK(scene.Mapper->GetGPUMemoryInBytes() == reported);
    CHECK(scene.Mapper->GetOutOfCoreActive() ==
      (reported > 0 && 6.6e6 > 0.75 * static_cast<double>(reported)));
    scene.Mapper->SetMaxMemoryInBytes(vtkIdType(1) << 30);
  }

  // Data change: the tree is rebuilt.
  {
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn);
    vtkFloatArray* values = vtkFloatArray::SafeDownCast(image->GetPointData()->GetScalars());
    for (vtkIdType i = 0; i < values->GetNumberOfValues(); ++i)
    {
      values->SetValue(i, values->GetValue(i) * 0.5f);
    }
    values->Modified();
    CheckMatch("data changed", scene);
  }

  // Background build: the frame that starts it draws nothing (unless the
  // build already ended), and asks for another render.
  {
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn);
    int frames = 0;
    scene.RenderRefined(frames);
    // Keep the array: replacing it below releases the image's reference.
    vtkSmartPointer<vtkFloatArray> current =
      vtkFloatArray::SafeDownCast(image->GetPointData()->GetScalars());
    vtkNew<vtkFloatArray> second;
    second->DeepCopy(current);
    for (vtkIdType i = 0; i < second->GetNumberOfValues(); ++i)
    {
      second->SetValue(i, second->GetValue(i) * 3.0f);
    }
    image->GetPointData()->SetScalars(second);
    scene.Updates = 0;
    auto first = scene.Render();
    vtkVolumeTexture* texture = scene.Mapper->GetVolumeTexture();
    const bool building = texture->GetOutOfCoreBuilding();
    const double progress = texture->GetOutOfCoreBuildProgress();
    std::cout << "background build: building " << building << ", progress " << progress
              << std::endl;
    CHECK(progress >= 0.0 && progress <= 1.0);
    if (building)
    {
      const Difference blank = Compare(first, first);
      CHECK(blank.MeanLevel == 0.0);
      CHECK(scene.Mapper->GetOutOfCoreRefinementPending());
      CHECK(scene.Updates == 1);
    }

    // Newer data before the build is collected: the build is replaced.
    vtkNew<vtkFloatArray> third;
    third->DeepCopy(current);
    for (vtkIdType i = 0; i < third->GetNumberOfValues(); ++i)
    {
      third->SetValue(i, third->GetValue(i) * 1.5f);
    }
    image->GetPointData()->SetScalars(third);
    CheckMatch("data replaced during the build", scene);
    CHECK(texture->GetBrickPyramid() && texture->GetBrickPyramid()->GetScalars() == third);
  }

  // The interpolation is changed while the bricks are on the GPU.
  {
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOff);
    auto linear = scene.Render();
    scene.Property->SetInterpolationTypeToNearest();
    auto nearest = scene.Render();
    scene.Property->SetInterpolationTypeToLinear();
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn);
    int frames = 0;
    scene.RenderRefined(frames);
    scene.Property->SetInterpolationTypeToNearest();
    const Difference toNearest = Compare(nearest, scene.RenderRefined(frames));
    scene.Property->SetInterpolationTypeToLinear();
    const Difference toLinear = Compare(linear, scene.RenderRefined(frames));
    const Difference types = Compare(linear, nearest);
    Report("interpolation, linear and nearest", types);
    Report("  changed to nearest", toNearest);
    Report("  changed to linear", toLinear);
    CHECK(types.Mean > 0.2 && types.FractionAbove8 > 0.003); // can be told apart
    CHECK(toNearest.Mean <= 0.15 && toNearest.FractionAbove8 <= 0.0005);
    CHECK(toLinear.Mean <= 0.15 && toLinear.FractionAbove8 <= 0.0005);
  }

  // Not enough host memory for the tree.
  {
    vtkVolumeTexture* texture = scene.Mapper->GetVolumeTexture();
    vtkNew<vtkTest::ErrorObserver> errors;
    texture->AddObserver(vtkCommand::ErrorEvent, errors);
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOff);
    scene.Mapper->SetBlendModeToMaximumIntensity();
    auto maximum = scene.Render();
    scene.Mapper->SetBlendModeToComposite();
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn);
    int frames = 0;
    scene.RenderRefined(frames);
    CHECK(!scene.Mapper->GetOutOfCoreBuildFailed());

    // For another blend mode: the levels of before are drawn, and the build
    // is not tried again at every frame.
    texture->SetOutOfCoreHostMemoryLimit(1);
    scene.Mapper->SetBlendModeToMaximumIntensity();
    auto previousLevels = scene.RenderRefined(frames);
    const Difference previous = Compare(maximum, previousLevels);
    Report("levels of the previous blend mode", previous);
    CHECK(errors->GetNumberOfErrors() == 1);
    CHECK(errors->GetErrorMessage().find("not enough memory") != std::string::npos);
    CHECK(scene.Mapper->GetOutOfCoreBuildFailed());
    CHECK(!scene.Mapper->GetOutOfCoreBuilding());
    CHECK(previous.MeanLevel > 0.5 && previous.Mean <= 0.15);
    scene.Mapper->SetBlendModeToComposite();
    scene.RenderRefined(frames);
    CHECK(!scene.Mapper->GetOutOfCoreBuildFailed());

    // For new data: nothing is drawn.
    errors->Clear();
    image->GetPointData()->GetScalars()->Modified();
    auto blank = scene.RenderRefined(frames);
    scene.Render();
    CHECK(errors->GetNumberOfErrors() == 1);
    CHECK(scene.Mapper->GetOutOfCoreActive() && scene.Mapper->GetOutOfCoreBuildFailed());
    CHECK(!scene.Mapper->GetOutOfCoreRefinementPending());
    CHECK(Compare(blank, blank).MeanLevel == 0.0);

    // With enough memory, it is built after the graphics resources were
    // released, or at the next change of the data.
    errors->Clear();
    texture->SetOutOfCoreHostMemoryLimit(0);
    scene.Mapper->ReleaseGraphicsResources(scene.Window);
    scene.RenderRefined(frames);
    CHECK(!scene.Mapper->GetOutOfCoreBuildFailed());
    CheckMatch("after a failed build, released", scene);
    texture->SetOutOfCoreHostMemoryLimit(1);
    image->GetPointData()->GetScalars()->Modified();
    scene.RenderRefined(frames);
    CHECK(scene.Mapper->GetOutOfCoreBuildFailed());
    errors->Clear();
    texture->SetOutOfCoreHostMemoryLimit(0);
    image->GetPointData()->GetScalars()->Modified();
    scene.RenderRefined(frames);
    CHECK(!scene.Mapper->GetOutOfCoreBuildFailed());
    CheckMatch("after a failed build", scene);
    CHECK(errors->GetNumberOfErrors() == 0);
  }

  // The GPU refuses the bricks beyond a part of the memory budget, as when
  // other applications use its memory.
  {
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOff);
    auto reference = scene.Render();
    vtkVolumeTexture* texture = scene.Mapper->GetVolumeTexture();
    vtkNew<vtkTest::ErrorObserver> messages;
    texture->AddObserver(vtkCommand::WarningEvent, messages);
    FullGPU::Install({ texture }, 1500 * 1024);
    scene.Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn);
    int frames = 0;
    auto limited = scene.RenderRefined(frames);
    const int refusals = FullGPU::Refusals;
    const Difference d = Compare(reference, limited);
    std::cout << "[full GPU] frames " << frames << ", refusals " << refusals << ", resident "
              << texture->GetOutOfCoreResidentBytes() / 1024 << " KiB, limit "
              << texture->GetOutOfCoreMemoryLimit() / 1024 << " KiB" << std::endl;
    Report("full GPU", d);
    CHECK(refusals > 0);
    CHECK(messages->GetNumberOfWarnings() == 1);                   // once, not at every refusal
    CHECK(texture->GetOutOfCoreMemoryBudget() == size_t(1) << 30); // as requested
    CHECK(texture->GetOutOfCoreMemoryLimit() < FullGPU::Capacity);
    CHECK(texture->GetOutOfCoreResidentBytes() <= texture->GetOutOfCoreMemoryLimit());
    CHECK(texture->GetOutOfCoreBudgetLimited());
    CHECK(d.Mean < 2.0); // coarse but the same picture
    // What was learned holds: another view does not ask for too much again.
    scene.Renderer->GetActiveCamera()->Azimuth(40.0);
    scene.RenderRefined(frames);
    scene.Renderer->GetActiveCamera()->Azimuth(-40.0);
    scene.RenderRefined(frames);
    CHECK(FullGPU::Refusals == refusals);

    // After a delay the whole budget is tried again: the GPU refuses again,
    // which changes little, and is not reported again.
    vtkVolumeTexture::SetOutOfCoreRetryDelay(0.3);
    scene.Mapper->SetMaxMemoryInBytes(vtkIdType(1) << 29); // learn anew
    scene.RenderRefined(frames);
    int learned = FullGPU::Refusals;
    CHECK(learned > refusals);
    const int warnings = messages->GetNumberOfWarnings();
    for (int retry = 0; retry < 2; ++retry)
    {
      CHECK(WaitForRetry(texture));
      const Difference again = Compare(reference, scene.RenderRefined(frames));
      CHECK(FullGPU::Refusals > learned);
      CHECK(again.Mean < 2.0);
      CHECK(texture->GetOutOfCoreMemoryLimit() < FullGPU::Capacity);
      learned = FullGPU::Refusals;
    }
    CHECK(messages->GetNumberOfWarnings() == warnings);
    vtkVolumeTexture::SetOutOfCoreRetryDelay(10.0);
    FullGPU::Remove();

    // The memory is free again: another budget starts anew.
    scene.Mapper->SetMaxMemoryInBytes(vtkIdType(1) << 28);
    const Difference full = Compare(reference, scene.RenderRefined(frames));
    Report("  memory free again", full);
    CHECK(!texture->GetOutOfCoreBudgetLimited());
    CHECK(full.Mean <= 0.15 && full.FractionAbove8 <= 0.0005);
    scene.Mapper->SetMaxMemoryInBytes(vtkIdType(1) << 30);
  }

  // The same volume in two views.
  {
    auto pyramidOf = [](Scene& s) { return s.Mapper->GetVolumeTexture()->GetBrickPyramid(); };
    auto residentOf = [](Scene& s)
    { return s.Mapper->GetVolumeTexture()->GetOutOfCoreResidentBytes(); };
    auto addView = [&scene](vtkImageData* input)
    {
      auto view = std::make_unique<Scene>(input);
      view->Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn);
      view->Mapper->SetOutOfCoreBrickSize(32);
      view->Mapper->SetOutOfCoreMaximumScreenSpaceError(0.1);
      view->Mapper->SetOutOfCoreUploadBytesPerFrame(0);
      view->Mapper->SetMaxMemoryInBytes(vtkIdType(1) << 30);
      view->Mapper->SetMaxMemoryFraction(1.0f);
      view->Renderer->GetActiveCamera()->DeepCopy(scene.Renderer->GetActiveCamera());
      return view;
    };
    int frames = 0;
    auto single = scene.RenderRefined(frames);
    const size_t all = residentOf(scene);

    // The tree is there already: the second view does not build it.
    auto second = addView(image);
    second->Render();
    CHECK(!second->Mapper->GetOutOfCoreBuilding());
    auto pixels = second->RenderRefined(frames);
    CHECK(pyramidOf(*second) && pyramidOf(*second) == pyramidOf(scene));
    CHECK(Compare(single, pixels).Mean <= 0.15);

    // New data: one build for both, also when the view that started it is
    // deleted meanwhile.
    image->GetPointData()->GetScalars()->Modified();
    vtkVolumeBrickPyramid* before = pyramidOf(scene);
    second->Render(); // starts it
    scene.RenderRefined(frames);
    second->RenderRefined(frames);
    CHECK(pyramidOf(scene) != before || pyramidOf(*second) != before);
    CHECK(pyramidOf(*second) == pyramidOf(scene));
    CHECK(Compare(single, scene.Render()).Mean <= 0.15);
    image->GetPointData()->GetScalars()->Modified();
    second->Render();
    scene.Render();
    const bool building = scene.Mapper->GetOutOfCoreBuilding();
    second.reset();
    CHECK(building == scene.Mapper->GetOutOfCoreBuilding());
    CHECK(Compare(single, scene.RenderRefined(frames)).Mean <= 0.15);

    // The same array in an image of another geometry has a tree of its own.
    {
      vtkNew<vtkImageData> stretched;
      stretched->ShallowCopy(image);
      stretched->SetSpacing(1.0, 1.0, 3.0);
      auto other = addView(stretched);
      other->RenderRefined(frames);
      CHECK(pyramidOf(*other) && pyramidOf(*other) != pyramidOf(scene));
    }

    // The memory budget is for both views: after a frame of each they fit in
    // it, a view that needs little leaves the rest to the other, and a view
    // alone has all of it.
    const vtkIdType budget = static_cast<vtkIdType>(1.5 * all);
    scene.Mapper->SetMaxMemoryInBytes(budget);
    scene.RenderRefined(frames);
    CHECK(residentOf(scene) == all);
    second = addView(image);
    second->Mapper->SetMaxMemoryInBytes(budget);
    second->RenderRefined(frames);
    scene.RenderRefined(frames);
    second->RenderRefined(frames);
    std::cout << "[two views] budget " << budget / 1024 << " KiB, one view needs " << all / 1024
              << " KiB, resident " << residentOf(scene) / 1024 << " + "
              << residentOf(*second) / 1024 << " KiB" << std::endl;
    CHECK(residentOf(scene) + residentOf(*second) <= static_cast<size_t>(budget));
    CHECK(residentOf(scene) > static_cast<size_t>(budget) / 3);
    CHECK(residentOf(*second) > static_cast<size_t>(budget) / 3);
    CHECK(scene.Mapper->GetVolumeTexture()->GetOutOfCoreBudgetLimited());
    second->Mapper->SetOutOfCoreMaximumScreenSpaceError(24.0); // coarse
    second->Renderer->GetActiveCamera()->Zoom(0.5);
    second->Mapper->SetMaxMemoryInBytes(budget / 16); // gives the bricks back
    second->RenderRefined(frames);
    second->Mapper->SetMaxMemoryInBytes(budget);
    second->RenderRefined(frames);
    scene.RenderRefined(frames);
    std::cout << "  the second view zoomed out: " << residentOf(scene) / 1024 << " + "
              << residentOf(*second) / 1024 << " KiB" << std::endl;
    CHECK(residentOf(scene) == all);

    // A view whose graphics resources are released leaves all the memory, and
    // needs no new build.
    second->Mapper->ReleaseGraphicsResources(second->Window);
    CHECK(residentOf(*second) == 0);
    CHECK(
      scene.Mapper->GetVolumeTexture()->GetOutOfCoreMemoryShare() == static_cast<size_t>(budget));
    second->Render();
    CHECK(!second->Mapper->GetOutOfCoreBuilding());
    CHECK(residentOf(*second) > 0);
    second.reset();
    CHECK(
      scene.Mapper->GetVolumeTexture()->GetOutOfCoreMemoryShare() == static_cast<size_t>(budget));
    scene.Mapper->SetMaxMemoryInBytes(vtkIdType(1) << 30);
  }

  // Views that render only when they are asked to, as in an application.
  {
    auto textureOf = [](Scene& s) { return s.Mapper->GetVolumeTexture(); };
    auto memoryOf = [&](Scene& s)
    { return textureOf(s)->GetOutOfCoreResidentBytes() + textureOf(s)->GetInCoreBytes(); };
    auto addView = [&](int mode, vtkIdType memory)
    {
      auto view = std::make_unique<Scene>(image);
      view->Mapper->SetOutOfCoreMode(mode);
      view->Mapper->SetOutOfCoreBrickSize(32);
      view->Mapper->SetOutOfCoreMaximumScreenSpaceError(0.1);
      view->Mapper->SetOutOfCoreUploadBytesPerFrame(size_t(1) << 20);
      view->Mapper->SetMaxMemoryInBytes(memory);
      view->Mapper->SetMaxMemoryFraction(1.0f);
      view->Renderer->GetActiveCamera()->DeepCopy(scene.Renderer->GetActiveCamera());
      view->Updates = 1;
      return view;
    };
    const int out = vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn;
    const int automatic = vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreAuto;
    int frames = 0;
    auto reference = scene.RenderRefined(frames);
    const size_t all = memoryOf(scene); // the bricks of a view, without limit
    scene.Mapper->ReleaseGraphicsResources(scene.Window);
    vtkIdType memory = static_cast<vtkIdType>(1.5 * all);

    // A second view opens: the first one, which nobody moves, gives memory
    // back while the second loads; when the second is hidden, it is refined.
    {
      auto first = addView(out, memory);
      RenderAsRequested({ first.get() });
      CHECK(memoryOf(*first) == all);
      auto second = addView(out, memory);
      size_t largest = 0;
      frames = 0;
      while ((first->Updates > 0 || second->Updates > 0) && frames < 1000)
      {
        for (Scene* view : { second.get(), first.get() })
        {
          if (view->Updates > 0)
          {
            view->Updates = 0;
            view->Window->Render();
            ++frames;
          }
        }
        largest = std::max(largest, memoryOf(*first) + memoryOf(*second));
      }
      std::cout << "[views asked] budget " << memory / 1024 << " KiB, resident "
                << memoryOf(*first) / 1024 << " + " << memoryOf(*second) / 1024 << " KiB, at most "
                << largest / 1024 << " KiB, " << frames << " frames" << std::endl;
      CHECK(frames < 1000);
      CHECK(memoryOf(*first) + memoryOf(*second) <= static_cast<size_t>(memory));
      CHECK(largest <= memory + memory / 20 + (size_t(1) << 20));
      CHECK(memoryOf(*first) > static_cast<size_t>(memory) / 3);
      CHECK(memoryOf(*second) > static_cast<size_t>(memory) / 3);
      second->Mapper->ReleaseGraphicsResources(second->Window);
      RenderAsRequested({ first.get() });
      CHECK(memoryOf(*first) == all);
      CHECK(Compare(reference, first->Render()).Mean <= 0.15);
    }

    // The GPU has less memory than the budget: the second view is refused, and
    // both end with the same part of what there is.
    {
      auto first = addView(out, vtkIdType(1) << 30);
      auto second = addView(out, vtkIdType(1) << 30);
      second->Mapper->SetOutOfCoreUploadBytesPerFrame(0);
      RenderAsRequested({ first.get() });
      vtkNew<vtkTest::ErrorObserver> messages;
      second->Window->Render(); // creates the texture
      second->Mapper->ReleaseGraphicsResources(second->Window);
      RenderAsRequested({ first.get() });
      textureOf(*first)->AddObserver(vtkCommand::AnyEvent, messages);
      textureOf(*second)->AddObserver(vtkCommand::AnyEvent, messages);
      for (double free : { 0.2, 0.0 })
      {
        const size_t capacity = static_cast<size_t>((1.0 + free) * all);
        // another budget: what the other capacity taught does not hold
        const vtkIdType budget = (vtkIdType(1) << 30) + static_cast<vtkIdType>(capacity);
        first->Mapper->SetMaxMemoryInBytes(budget);
        second->Mapper->SetMaxMemoryInBytes(budget);
        second->Mapper->ReleaseGraphicsResources(second->Window);
        first->Updates = 1;
        RenderAsRequested({ first.get() });
        CHECK(memoryOf(*first) == all);
        messages->Clear();
        FullGPU::Install({ textureOf(*first), textureOf(*second) }, capacity);
        second->Updates = 1;
        frames = RenderAsRequested({ second.get(), first.get() });
        std::cout << "[refused view] capacity " << capacity / 1024 << " KiB, resident "
                  << memoryOf(*first) / 1024 << " + " << memoryOf(*second) / 1024 << " KiB, "
                  << FullGPU::Refusals << " refusals, " << frames << " frames" << std::endl;
        CHECK(FullGPU::Refusals > 0 && FullGPU::Refusals < 10);
        CHECK(memoryOf(*first) > capacity / 3);
        CHECK(memoryOf(*second) > capacity / 3);
        CHECK(Compare(reference, first->Render()).Mean < 2.0);
        CHECK(Compare(reference, second->Render()).Mean < 2.0);
        CHECK(messages->GetNumberOfErrors() == 0);
        FullGPU::Remove();
      }
    }

    // Another application used the GPU for a moment.
    {
      auto view = addView(out, vtkIdType(1) << 31);
      view->Window->Render();
      view->Mapper->ReleaseGraphicsResources(view->Window);
      vtkVolumeTexture::SetOutOfCoreRetryDelay(0.3);
      FullGPU::Install({ textureOf(*view) }, all / 100);
      vtkNew<vtkTest::ErrorObserver> messages;
      textureOf(*view)->AddObserver(vtkCommand::WarningEvent, messages);
      view->Updates = 1;
      RenderAsRequested({ view.get() });
      CHECK(FullGPU::Refusals > 0);
      CHECK(memoryOf(*view) < all / 100);
      FullGPU::Remove();
      CHECK(WaitForRetry(textureOf(*view)));
      view->Updates = 1;
      RenderAsRequested({ view.get() });
      CHECK(memoryOf(*view) == all);
      CHECK(Compare(reference, view->Render()).Mean <= 0.15);
      vtkVolumeTexture::SetOutOfCoreRetryDelay(10.0);
    }

    // Auto: a volume that fits is rendered in-core, unless the other views and
    // volumes have the memory.
    {
      int dims[3];
      image->GetDimensions(dims);
      const size_t whole = static_cast<size_t>(dims[0]) * dims[1] * dims[2] * 4;
      memory = static_cast<vtkIdType>(1.5 * whole);
      auto first = addView(automatic, memory);
      auto second = addView(automatic, memory);
      RenderAsRequested({ first.get(), second.get() });
      std::cout << "[auto, two views] memory " << memory / 1024 << " KiB, the volume "
                << whole / 1024 << " KiB, used " << memoryOf(*first) / 1024 << " + "
                << memoryOf(*second) / 1024 << " KiB" << std::endl;
      CHECK(!first->Mapper->GetOutOfCoreActive());
      CHECK(memoryOf(*first) == whole);
      CHECK(second->Mapper->GetOutOfCoreActive());
      CHECK(memoryOf(*second) > 0);
      CHECK(memoryOf(*first) + memoryOf(*second) <= static_cast<size_t>(memory));
      first->Window->Render();
      second->Window->Render();
      CHECK(!first->Mapper->GetOutOfCoreActive());
      CHECK(second->Mapper->GetOutOfCoreActive());
      // with room for both
      first->Mapper->SetMaxMemoryInBytes(2 * memory);
      second->Mapper->SetMaxMemoryInBytes(2 * memory);
      second->Window->Render();
      CHECK(!second->Mapper->GetOutOfCoreActive());
      CHECK(memoryOf(*second) == whole);
      // from in-core to bricks: the texture of the volume is released
      vtkWeakPointer<vtkTextureObject> wholeTexture =
        textureOf(*second)->GetCurrentBlock()->TextureObject;
      CHECK(wholeTexture != nullptr);
      second->Mapper->SetMaxMemoryInBytes(static_cast<vtkIdType>(whole / 2));
      second->Updates = 1;
      RenderAsRequested({ second.get() });
      CHECK(second->Mapper->GetOutOfCoreActive());
      CHECK(textureOf(*second)->GetInCoreBytes() == 0);
      CHECK(wholeTexture == nullptr);
      first.reset();

      // The GPU has no memory for the volume, against what was expected.
      second->Mapper->ReleaseGraphicsResources(second->Window);
      FullGPU::Install({ textureOf(*second) }, whole / 2);
      vtkNew<vtkTest::ErrorObserver> messages;
      textureOf(*second)->AddObserver(vtkCommand::ErrorEvent, messages);
      second->Mapper->AddObserver(vtkCommand::ErrorEvent, messages);
      second->Mapper->SetMaxMemoryInBytes(4 * memory);
      second->Updates = 1;
      RenderAsRequested({ second.get() });
      const int refusals = FullGPU::Refusals;
      CHECK(refusals > 0);
      CHECK(second->Mapper->GetOutOfCoreActive());
      CHECK(Compare(reference, second->Render()).Mean < 2.0);
      second->Window->Render();
      CHECK(FullGPU::Refusals == refusals);
      CHECK(messages->GetNumberOfErrors() == 0);
      FullGPU::Remove();
    }

    // The levels did not fit in the RAM for one view, and another built them.
    {
      image->GetPointData()->GetScalars()->Modified(); // no levels yet
      auto first = addView(out, vtkIdType(1) << 30);
      first->Window->Render();
      vtkNew<vtkTest::ErrorObserver> messages;
      textureOf(*first)->AddObserver(vtkCommand::ErrorEvent, messages);
      textureOf(*first)->SetOutOfCoreHostMemoryLimit(1);
      RenderAsRequested({ first.get() });
      image->GetPointData()->GetScalars()->Modified();
      first->Updates = 1;
      RenderAsRequested({ first.get() });
      CHECK(first->Mapper->GetOutOfCoreBuildFailed());
      CHECK(messages->GetNumberOfErrors() == 1);
      auto second = addView(out, vtkIdType(1) << 30);
      RenderAsRequested({ second.get() });
      CHECK(memoryOf(*second) > 0);
      first->Updates = 1;
      RenderAsRequested({ first.get() });
      CHECK(!first->Mapper->GetOutOfCoreBuildFailed());
      CHECK(textureOf(*first)->GetBrickPyramid() == textureOf(*second)->GetBrickPyramid());
      CHECK(Compare(reference, first->Render()).Mean <= 0.15);
      CHECK(messages->GetNumberOfErrors() == 1);
    }
  }

  // Deleting the mapper while it builds a large tree cancels the build.
  {
    auto large = MakeCube(512, 512, 128); // 128 MiB
    auto other = std::make_unique<Scene>(large);
    other->Mapper->SetOutOfCoreMode(vtkOpenGLGPUVolumeRayCastMapper::OutOfCoreOn);
    other->Mapper->SetOutOfCoreBrickSize(32);
    other->Render();
    vtkVolumeTexture* texture = other->Mapper->GetVolumeTexture();
    CHECK(texture->GetOutOfCoreBuilding());
    const double progress = texture->GetOutOfCoreBuildProgress();
    const auto start = std::chrono::steady_clock::now();
    other.reset();
    const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cout << "deleted during the build at " << 100.0 * progress << "%: " << ms << " ms"
              << std::endl;
  }

  if (Failures)
  {
    std::cerr << Failures << " checks failed" << std::endl;
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
