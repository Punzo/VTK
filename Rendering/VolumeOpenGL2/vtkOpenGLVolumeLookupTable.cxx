// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause

#include "vtkOpenGLVolumeLookupTable.h"

#include "vtkColorTransferFunction.h"
#include "vtkImageData.h"
#include "vtkMath.h"
#include "vtkObjectFactory.h"
#include "vtkPiecewiseFunction.h"
#include "vtkTextureObject.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

// vtkStandardNewMacro(vtkOpenGLVolumeLookupTable);

//------------------------------------------------------------------------------
VTK_ABI_NAMESPACE_BEGIN
vtkOpenGLVolumeLookupTable::~vtkOpenGLVolumeLookupTable()
{
  if (this->TextureObject)
  {
    this->TextureObject->Delete();
    this->TextureObject = nullptr;
  }

  delete[] this->Table;
}

//------------------------------------------------------------------------------
void vtkOpenGLVolumeLookupTable::Activate()
{
  if (!this->TextureObject)
  {
    return;
  }
  this->TextureObject->Activate();
}

//------------------------------------------------------------------------------
void vtkOpenGLVolumeLookupTable::Deactivate()
{
  if (!this->TextureObject)
  {
    return;
  }
  this->TextureObject->Deactivate();
}

//------------------------------------------------------------------------------
int vtkOpenGLVolumeLookupTable::GetMaximumSupportedTextureWidth(
  vtkOpenGLRenderWindow* renWin, int idealWidth)
{
  if (!this->TextureObject)
  {
    vtkErrorMacro("vtkTextureObject not initialized!");
    return -1;
  }

  // Try to match the next power of two.
  idealWidth = vtkMath::NearestPowerOfTwo(idealWidth);
  int const maxWidth = vtkTextureObject::GetMaximumTextureSize(renWin);
  if (maxWidth < 0)
  {
    vtkErrorMacro("Failed to query max texture size! using default 1024.");
    return 1024;
  }

  if (maxWidth >= idealWidth)
  {
    idealWidth = vtkMath::Max(1024, idealWidth);
    return idealWidth;
  }

  vtkWarningMacro("This OpenGL implementation does not support the required "
                  "texture size of "
    << idealWidth << ", falling back to maximum allowed, " << maxWidth << "."
    << "This may cause an incorrect lookup table mapping.");

  return maxWidth;
}

//------------------------------------------------------------------------------
int vtkOpenGLVolumeLookupTable::GetTextureUnit()
{
  if (!this->TextureObject)
  {
    return -1;
  }
  return this->TextureObject->GetTextureUnit();
}

//------------------------------------------------------------------------------
void vtkOpenGLVolumeLookupTable::ReleaseGraphicsResources(vtkWindow* window)
{
  if (this->TextureObject)
  {
    this->TextureObject->ReleaseGraphicsResources(window);
    this->TextureObject->Delete();
    this->TextureObject = nullptr;
  }
}

//------------------------------------------------------------------------------
void vtkOpenGLVolumeLookupTable::ComputeIdealTextureSize(
  vtkObject* func, int& width, int& height, vtkOpenGLRenderWindow* renWin)
{
  vtkColorTransferFunction* scalarRGB = vtkColorTransferFunction::SafeDownCast(func);
  if (scalarRGB)
  {
    width = scalarRGB->EstimateMinNumberOfSamples(this->LastRange[0], this->LastRange[1]);
    height = 1;
  }
  vtkPiecewiseFunction* scalarOp = vtkPiecewiseFunction::SafeDownCast(func);
  if (scalarOp)
  {
    width = scalarOp->EstimateMinNumberOfSamples(this->LastRange[0], this->LastRange[1]);
    height = 1;
  }
  vtkImageData* transfer2D = vtkImageData::SafeDownCast(func);
  if (transfer2D)
  {
    int* dims = transfer2D->GetDimensions();
    width = dims[0];
    height = dims[1];
  }
  height = height > 1 ? this->GetMaximumSupportedTextureWidth(renWin, height) : 1;
}

//------------------------------------------------------------------------------
void vtkOpenGLVolumeLookupTable::Update(vtkObject* func, double scalarRange[2], int blendMode,
  double sampleDistance, double unitDistance, int filterValue, vtkOpenGLRenderWindow* renWin)
{
  if (!func || !renWin)
  {
    return;
  }

  if (!this->TextureObject)
  {
    this->TextureObject = vtkTextureObject::New();
  }

  this->TextureObject->SetContext(renWin);

  if (this->NeedsUpdate(func, scalarRange, blendMode, sampleDistance))
  {
    int idealW = 1024;
    int newHeight = 1;
    this->ComputeIdealTextureSize(func, idealW, newHeight, renWin);
    if (newHeight == 1 && this->DeviationRows > 1)
    {
      newHeight = this->DeviationRows;
      // The points of the function are at least a sample apart: enough to
      // look it up, not to smooth it (a sample can be wider than the noise
      // when the range is that of a source thousands of times brighter).
      idealW = std::max(idealW, 16 * std::min(idealW, 1024));
    }
    int const newWidth = this->GetMaximumSupportedTextureWidth(renWin, idealW);
    if (!this->Table || this->TextureWidth != newWidth || this->TextureHeight != newHeight)
    {
      this->TextureWidth = newWidth;
      this->TextureHeight = newHeight;
      this->AllocateTable();
    }

    this->InternalUpdate(func, blendMode, sampleDistance, unitDistance, filterValue);
    this->LastInterpolation = filterValue;
    this->BuildTime.Modified();
  }

  if (this->LastInterpolation != filterValue)
  {
    this->LastInterpolation = filterValue;
    this->TextureObject->SetMagnificationFilter(filterValue);
    this->TextureObject->SetMinificationFilter(filterValue);
  }
}

//------------------------------------------------------------------------------
void vtkOpenGLVolumeLookupTable::AllocateTable()
{
  delete[] this->Table;
  this->Table = new float[this->TextureWidth * this->TextureHeight * this->NumberOfColorComponents];
}

//------------------------------------------------------------------------------
bool vtkOpenGLVolumeLookupTable::NeedsUpdate(vtkObject* func, double scalarRange[2],
  int vtkNotUsed(blendMode), double vtkNotUsed(sampleDistance))
{
  if (!func)
  {
    return false;
  }
  if (scalarRange[0] != this->LastRange[0] || scalarRange[1] != this->LastRange[1] ||
    func->GetMTime() > this->BuildTime || this->TextureObject->GetMTime() > this->BuildTime ||
    !this->TextureObject->GetHandle() || this->DeviationRows != this->LastDeviationRows ||
    this->MaximumDeviation != this->LastMaximumDeviation)
  {
    this->LastRange[0] = scalarRange[0];
    this->LastRange[1] = scalarRange[1];
    this->LastDeviationRows = this->DeviationRows;
    this->LastMaximumDeviation = this->MaximumDeviation;
    return true;
  }
  return false;
}

//------------------------------------------------------------------------------
void vtkOpenGLVolumeLookupTable::SetDeviationRows(int rows, double maximumDeviation)
{
  this->DeviationRows = std::max(1, rows);
  this->MaximumDeviation = this->DeviationRows > 1 ? std::max(0.0, maximumDeviation) : 0.0;
}

//------------------------------------------------------------------------------
double vtkOpenGLVolumeLookupTable::GetRowDeviation(int row) const
{
  if (this->TextureHeight < 2)
  {
    return 0.0;
  }
  const double y = static_cast<double>(row) / (this->TextureHeight - 1);
  const double smallest = vtkOpenGLVolumeLookupTable::SmallestDeviation;
  const double deviation = smallest * std::expm1(y * std::log1p(this->MaximumDeviation / smallest));
  return deviation * (this->TextureWidth - 1);
}

//------------------------------------------------------------------------------
void vtkOpenGLVolumeLookupTable::GaussianSmooth(const double* in, double* out, int n, double sigma)
{
  if (n <= 0)
  {
    return;
  }
  if (sigma < 1e-3)
  {
    std::copy(in, in + n, out);
    return;
  }
  auto at = [&](long long i) { return in[std::min<long long>(std::max<long long>(i, 0), n - 1)]; };
  if (sigma <= 8.0)
  {
    // The values are interpolated linearly between the samples: the weight of
    // sample k is the mean of its hat function, 1 - |x - k|, over the normal
    // distribution. It is the second difference of
    // E[max(t - x, 0)] = t * cdf(t) + sigma^2 * pdf(t).
    auto ramp = [sigma](double t)
    {
      const double u = t / (sigma * std::sqrt(2.0));
      return 0.5 * t * std::erfc(-u) + sigma * std::exp(-u * u) / std::sqrt(2.0 * vtkMath::Pi());
    };
    const int radius = static_cast<int>(std::ceil(5.0 * sigma)) + 1;
    std::vector<double> weights(2 * radius + 1);
    double total = 0.0;
    for (int k = -radius; k <= radius; ++k)
    {
      // of -|k|: the terms are small there, without cancellation
      const double t = -std::abs(k);
      weights[k + radius] = std::max(ramp(t + 1.0) - 2.0 * ramp(t) + ramp(t - 1.0), 0.0);
      total += weights[k + radius];
    }
    for (int i = 0; i < n; ++i)
    {
      double sum = 0.0;
      for (int k = -radius; k <= radius; ++k)
      {
        sum += weights[k + radius] * at(static_cast<long long>(i) + k);
      }
      out[i] = sum / total;
    }
    return;
  }

  // The result varies slowly: the same kernel on a grid of blocks of samples,
  // a quarter of sigma wide at most, and cubic interpolation of it. (Box
  // filters are as fast, but have no tail: they lose the opacity of the noise
  // that is a few standard deviations below a threshold.)
  const int block = static_cast<int>(std::min(sigma / 4.0, 1e6));
  // The mean of a block adds the variance of its samples to the kernel, and
  // the linear interpolation between the samples adds 1/6.
  const double variance =
    sigma * sigma + 1.0 / 6.0 - (static_cast<double>(block) * block - 1) / 12.0;
  const int radius = static_cast<int>(std::ceil(5.0 * sigma / block));
  std::vector<double> weights(2 * radius + 1);
  double total = 0.0;
  for (int k = -radius; k <= radius; ++k)
  {
    const double x = static_cast<double>(k) * block;
    weights[k + radius] = std::exp(-0.5 * x * x / variance);
    total += weights[k + radius];
  }
  // Results at the centers of the blocks from -2 to blocks + 1, for the
  // interpolation, from the means of the blocks that the kernel reaches.
  const int blocks = (n + block - 1) / block;
  const int border = 2;
  std::vector<double> means(blocks + 2 * (border + radius));
  for (int j = 0; j < static_cast<int>(means.size()); ++j)
  {
    const long long first = static_cast<long long>(j - border - radius) * block;
    if (first >= n || first + block <= 0)
    {
      means[j] = at(first);
      continue;
    }
    double sum = 0.0;
    for (int k = 0; k < block; ++k)
    {
      sum += at(first + k);
    }
    means[j] = sum / block;
  }
  std::vector<double> smooth(blocks + 2 * border);
  for (int j = 0; j < static_cast<int>(smooth.size()); ++j)
  {
    smooth[j] = std::inner_product(weights.begin(), weights.end(), means.begin() + j, 0.0) / total;
  }
  for (int i = 0; i < n; ++i)
  {
    const double position = (i - 0.5 * (block - 1)) / block;
    const int below = static_cast<int>(std::floor(position));
    const double t = position - below;
    const double* v = smooth.data() + below + border; // v[-1] to v[2]
    const double value = v[0] +
      0.5 * t *
        (v[1] - v[-1] +
          t *
            (2.0 * v[-1] - 5.0 * v[0] + 4.0 * v[1] - v[2] +
              t * (3.0 * (v[0] - v[1]) + v[2] - v[-1])));
    // without overshoot: the tables hold opacities and colors
    out[i] = std::min(std::max(value, std::min(v[0], v[1])), std::max(v[0], v[1]));
  }
}

//------------------------------------------------------------------------------
void vtkOpenGLVolumeLookupTable::InternalUpdate(vtkObject* vtkNotUsed(func),
  int vtkNotUsed(blendMode), double vtkNotUsed(sampleDistance), double vtkNotUsed(unitDistance),
  int vtkNotUsed(filterValue))
{
}

//------------------------------------------------------------------------------
void vtkOpenGLVolumeLookupTable::PrintSelf(ostream& os, vtkIndent indent)
{
  this->Superclass::PrintSelf(os, indent);

  os << indent << "TextureObject:";
  if (this->TextureObject)
  {
    this->TextureObject->PrintSelf(os << endl, indent.GetNextIndent());
  }
  else
  {
    os << "(none)\n";
  }

  os << indent << "Last Interpolation: " << this->LastInterpolation << endl;
  os << indent << "Last Range: (" << this->LastRange[0] << ", " << this->LastRange[1] << ")"
     << endl;
}
VTK_ABI_NAMESPACE_END
