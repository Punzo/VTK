// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause
// Position of the cropping planes of vtkOpenGLGPUVolumeRayCastMapper.
//
// An opaque volume cropped to a slab x0 <= x <= x1 is seen along z in
// parallel projection, 10 pixels per unit: the visible columns must be those
// of the slab, within half a pixel, for point and cell data, with the volume
// drawn as one texture and as several partitions. Cropping bounds computed
// without the cell-to-point adjustment of the texture coordinates of point
// data are off by up to half a texel, more near the faces of the volume:
// 1 to 2 pixels for a slab at 10 <= x <= 20 in 0 <= x <= 32.

#include "vtkCamera.h"
#include "vtkCellData.h"
#include "vtkColorTransferFunction.h"
#include "vtkFloatArray.h"
#include "vtkImageData.h"
#include "vtkNew.h"
#include "vtkOpenGLGPUVolumeRayCastMapper.h"
#include "vtkPiecewiseFunction.h"
#include "vtkPointData.h"
#include "vtkRenderWindow.h"
#include "vtkRenderer.h"
#include "vtkUnsignedCharArray.h"
#include "vtkVolume.h"
#include "vtkVolumeProperty.h"
#include "vtkWindowToImageFilter.h"

#include <cmath>
#include <iostream>
#include <string>

namespace
{
// Columns where the middle row of the image goes from dark to bright and
// back: the edges of the slab, in pixels (half-intensity crossings).
bool FindEdges(vtkUnsignedCharArray* pixels, int width, int height, double& left, double& right)
{
  const int row = height / 2;
  auto value = [&](int column)
  { return static_cast<double>(pixels->GetValue(3 * (row * width + column))); };
  double peak = 0.0;
  for (int c = 0; c < width; ++c)
  {
    peak = std::max(peak, value(c));
  }
  if (peak < 128.0)
  {
    return false;
  }
  const double half = 0.5 * peak;
  left = right = -1.0;
  for (int c = 1; c < width; ++c)
  {
    const double a = value(c - 1), b = value(c);
    // the crossing between the centres of the two pixels
    if (left < 0.0 && a < half && b >= half)
    {
      left = (c - 1) + 0.5 + (half - a) / (b - a);
    }
    if (left >= 0.0 && a >= half && b < half)
    {
      right = (c - 1) + 0.5 + (a - half) / (a - b);
    }
  }
  return left >= 0.0 && right >= 0.0;
}

int CheckCropping(bool cellData, int partitions, double x0, double x1)
{
  // 33 points (32 cells) along each axis, spacing 1, origin 0.
  vtkNew<vtkImageData> image;
  image->SetDimensions(33, 33, 33);
  vtkNew<vtkFloatArray> values;
  values->SetNumberOfTuples(cellData ? 32 * 32 * 32 : 33 * 33 * 33);
  values->FillValue(1.0f);
  if (cellData)
  {
    image->GetCellData()->SetScalars(values);
  }
  else
  {
    image->GetPointData()->SetScalars(values);
  }

  vtkNew<vtkOpenGLGPUVolumeRayCastMapper> mapper;
  mapper->SetInputData(image);
  mapper->SetScalarMode(cellData ? VTK_SCALAR_MODE_USE_CELL_DATA : VTK_SCALAR_MODE_USE_POINT_DATA);
  mapper->AutoAdjustSampleDistancesOff();
  mapper->SetSampleDistance(0.05);
  mapper->SetUseJittering(0);
  if (partitions > 1)
  {
    mapper->SetPartitions(partitions, 1, 1);
  }
  mapper->SetCroppingRegionPlanes(x0, x1, -100.0, 100.0, -100.0, 100.0);
  mapper->SetCroppingRegionFlagsToSubVolume();
  mapper->CroppingOn();

  vtkNew<vtkPiecewiseFunction> opacity;
  opacity->AddPoint(0.0, 1.0);
  opacity->AddPoint(2.0, 1.0);
  vtkNew<vtkColorTransferFunction> color;
  color->AddRGBPoint(0.0, 1.0, 1.0, 1.0);
  color->AddRGBPoint(2.0, 1.0, 1.0, 1.0);
  vtkNew<vtkVolumeProperty> property;
  property->SetScalarOpacity(opacity);
  property->SetColor(color);
  property->SetInterpolationTypeToLinear();
  property->ShadeOff();
  vtkNew<vtkVolume> volume;
  volume->SetMapper(mapper);
  volume->SetProperty(property);

  const int width = 400, height = 400;
  vtkNew<vtkRenderWindow> window;
  window->SetSize(width, height);
  window->SetMultiSamples(0);
  vtkNew<vtkRenderer> renderer;
  renderer->SetBackground(0.0, 0.0, 0.0);
  window->AddRenderer(renderer);
  renderer->AddVolume(volume);
  vtkCamera* camera = renderer->GetActiveCamera();
  camera->ParallelProjectionOn();
  camera->SetFocalPoint(16.0, 16.0, 16.0);
  camera->SetPosition(16.0, 16.0, 100.0);
  camera->SetViewUp(0.0, 1.0, 0.0);
  camera->SetParallelScale(0.5 * height / 10.0); // 10 pixels per unit
  renderer->ResetCameraClippingRange();
  window->Render();

  vtkNew<vtkWindowToImageFilter> grab;
  grab->SetInput(window);
  grab->SetInputBufferTypeToRGB();
  grab->ReadFrontBufferOff();
  grab->Update();
  auto pixels = vtkUnsignedCharArray::SafeDownCast(grab->GetOutput()->GetPointData()->GetScalars());

  // World x of the left side of column c: 16 + (c - width / 2) / 10.
  const double expectedLeft = (x0 - 16.0) * 10.0 + 0.5 * width;
  const double expectedRight = (x1 - 16.0) * 10.0 + 0.5 * width;
  double left = 0.0, right = 0.0;
  const std::string name = std::string(cellData ? "cell" : "point") + " data, " +
    std::to_string(partitions) + " partition(s), slab " + std::to_string(x0) + " to " +
    std::to_string(x1);
  if (!FindEdges(pixels, width, height, left, right))
  {
    std::cerr << name << ": slab not found" << std::endl;
    return 1;
  }
  std::cout << name << ": edges at " << left << " and " << right << " pixels, expected "
            << expectedLeft << " and " << expectedRight << std::endl;
  if (std::abs(left - expectedLeft) > 0.5 || std::abs(right - expectedRight) > 0.5)
  {
    std::cerr << name << ": cropping edges off by " << left - expectedLeft << " and "
              << right - expectedRight << " pixels" << std::endl;
    return 1;
  }
  return 0;
}
}

//------------------------------------------------------------------------------
int TestGPURayCastCroppingPosition(int, char*[])
{
  int failures = 0;
  for (bool cellData : { false, true })
  {
    for (int partitions : { 1, 2 })
    {
      failures += CheckCropping(cellData, partitions, 10.0, 20.0);
      failures += CheckCropping(cellData, partitions, 2.0, 30.0);
    }
  }
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
