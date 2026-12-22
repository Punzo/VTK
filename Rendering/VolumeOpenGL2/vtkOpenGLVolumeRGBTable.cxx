// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause

#include "vtkOpenGLVolumeRGBTable.h"

#include "vtkColorTransferFunction.h"
#include "vtkObjectFactory.h"
#include "vtkOpenGLRenderWindow.h"
#include "vtkSMPTools.h"
#include "vtkTextureObject.h"

#include <cmath>
#include <vector>

VTK_ABI_NAMESPACE_BEGIN
vtkStandardNewMacro(vtkOpenGLVolumeRGBTable);

//------------------------------------------------------------------------------
vtkOpenGLVolumeRGBTable::vtkOpenGLVolumeRGBTable()
{
  this->NumberOfColorComponents = 3;
}

//------------------------------------------------------------------------------
void vtkOpenGLVolumeRGBTable::SetDeviationOpacity(
  vtkPiecewiseFunction* opacity, const double range[2])
{
  this->DeviationOpacity = opacity;
  if (range)
  {
    this->DeviationOpacityRange[0] = range[0];
    this->DeviationOpacityRange[1] = range[1];
  }
}

//------------------------------------------------------------------------------
bool vtkOpenGLVolumeRGBTable::NeedsUpdate(
  vtkObject* func, double scalarRange[2], int blendMode, double sampleDistance)
{
  bool update = this->Superclass::NeedsUpdate(func, scalarRange, blendMode, sampleDistance);
  if (this->DeviationRows > 1)
  {
    update = update || this->DeviationOpacity.GetPointer() != this->LastDeviationOpacity ||
      (this->DeviationOpacity && this->DeviationOpacity->GetMTime() > this->BuildTime) ||
      this->DeviationOpacityRange[0] != this->LastDeviationOpacityRange[0] ||
      this->DeviationOpacityRange[1] != this->LastDeviationOpacityRange[1];
  }
  if (update)
  {
    this->LastDeviationOpacity = this->DeviationOpacity;
    this->LastDeviationOpacityRange[0] = this->DeviationOpacityRange[0];
    this->LastDeviationOpacityRange[1] = this->DeviationOpacityRange[1];
  }
  return update;
}

//------------------------------------------------------------------------------
void vtkOpenGLVolumeRGBTable::ComputeIdealTextureSize(
  vtkObject* func, int& width, int& height, vtkOpenGLRenderWindow* renWin)
{
  this->Superclass::ComputeIdealTextureSize(func, width, height, renWin);
  if (this->DeviationRows > 1 && this->DeviationOpacity)
  {
    // The rows are weighted by the opacity: it needs its samples too.
    width = std::max(width,
      this->DeviationOpacity->EstimateMinNumberOfSamples(
        this->DeviationOpacityRange[0], this->DeviationOpacityRange[1]));
  }
}

//------------------------------------------------------------------------------
void vtkOpenGLVolumeRGBTable::InternalUpdate(vtkObject* func, int vtkNotUsed(blendMode),
  double vtkNotUsed(sampleDistance), double vtkNotUsed(unitDistance), int filterValue)
{
  vtkColorTransferFunction* scalarRGB = vtkColorTransferFunction::SafeDownCast(func);
  if (!scalarRGB)
  {
    return;
  }
  scalarRGB->GetTable(this->LastRange[0], this->LastRange[1], this->TextureWidth, this->Table);

  // Rows for values known by their mean and standard deviation (see
  // SetDeviationRows): the expected color, weighted by the extinction of the
  // opacity at each value (E[extinction * color] / E[extinction]), so that
  // the colors of transparent values do not tint the visible ones. Where the
  // expected extinction is nil, nothing is seen: the color of the mean.
  const int width = this->TextureWidth;
  if (this->TextureHeight > 1)
  {
    std::vector<double> weight(width, 1.0);
    if (this->DeviationOpacity)
    {
      // the opacity of table coordinate t, as the opacity table holds it
      std::vector<double> opacity(width);
      this->DeviationOpacity->GetTable(
        this->DeviationOpacityRange[0], this->DeviationOpacityRange[1], width, opacity.data());
      const double largest = -std::log(1e-6);
      for (int i = 0; i < width; ++i)
      {
        const double a = std::min(std::max(opacity[i], 0.0), 1.0);
        weight[i] = a >= 1.0 - 1e-6 ? largest : -std::log1p(-a);
      }
    }
    std::vector<double> channels[3];
    for (int c = 0; c < 3; ++c)
    {
      channels[c].resize(width);
      for (int i = 0; i < width; ++i)
      {
        channels[c][i] = weight[i] * this->Table[3 * i + c];
      }
    }
    vtkSMPTools::For(1, this->TextureHeight,
      [&](vtkIdType begin, vtkIdType end)
      {
        std::vector<double> total(width), weighted(width);
        for (vtkIdType row = begin; row < end; ++row)
        {
          const double sigma = this->GetRowDeviation(static_cast<int>(row));
          vtkOpenGLVolumeLookupTable::GaussianSmooth(weight.data(), total.data(), width, sigma);
          float* out = this->Table + 3 * row * width;
          for (int c = 0; c < 3; ++c)
          {
            vtkOpenGLVolumeLookupTable::GaussianSmooth(
              channels[c].data(), weighted.data(), width, sigma);
            for (int i = 0; i < width; ++i)
            {
              out[3 * i + c] = total[i] > 1e-12 ? static_cast<float>(weighted[i] / total[i])
                                                : this->Table[3 * i + c];
            }
          }
        }
      });
  }

  this->TextureObject->SetWrapS(vtkTextureObject::ClampToEdge);
  this->TextureObject->SetWrapT(vtkTextureObject::ClampToEdge);
  this->TextureObject->SetMagnificationFilter(filterValue);
  this->TextureObject->SetMinificationFilter(filterValue);
  this->TextureObject->Create2DFromRaw(
    this->TextureWidth, this->TextureHeight, this->NumberOfColorComponents, VTK_FLOAT, this->Table);
}

//------------------------------------------------------------------------------
void vtkOpenGLVolumeRGBTable::PrintSelf(ostream& os, vtkIndent indent)
{
  this->Superclass::PrintSelf(os, indent);
}
VTK_ABI_NAMESPACE_END
