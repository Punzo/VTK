// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause
#include "vtkOpenGLVolumeOpacityTable.h"

#include "vtkMath.h"
#include "vtkObjectFactory.h"
#include "vtkOpenGLRenderWindow.h"
#include "vtkPiecewiseFunction.h"
#include "vtkSMPTools.h"
#include "vtkTextureObject.h"

#include <cmath>
#include <vector>

VTK_ABI_NAMESPACE_BEGIN
vtkStandardNewMacro(vtkOpenGLVolumeOpacityTable);

// Update opacity transfer function texture.
//------------------------------------------------------------------------------
void vtkOpenGLVolumeOpacityTable::InternalUpdate(
  vtkObject* func, int blendMode, double sampleDistance, double unitDistance, int filterValue)
{
  vtkPiecewiseFunction* scalarOpacity = vtkPiecewiseFunction::SafeDownCast(func);
  if (!scalarOpacity)
  {
    return;
  }

  scalarOpacity->GetTable(this->LastRange[0], this->LastRange[1], this->TextureWidth, this->Table);

  // Rows for values known by their mean and standard deviation (see
  // SetDeviationRows). Opacities combine along a ray as extinctions add
  // (1 - opacity = exp(-extinction)): the expected opacity is that of the
  // expected extinction.
  const int width = this->TextureWidth;
  if (this->TextureHeight > 1)
  {
    // Opacity 1 has an infinite extinction: bounded to that of 1 - 1e-6.
    const double largest = -std::log(1e-6);
    std::vector<double> extinction(width), expected(width);
    for (int i = 0; i < width; ++i)
    {
      const double opacity = vtkMath::ClampValue(static_cast<double>(this->Table[i]), 0.0, 1.0);
      extinction[i] = opacity >= 1.0 - 1e-6 ? largest : -std::log1p(-opacity);
    }
    vtkSMPTools::For(1, this->TextureHeight,
      [&](vtkIdType begin, vtkIdType end)
      {
        std::vector<double> rowExpected(width);
        for (vtkIdType row = begin; row < end; ++row)
        {
          vtkOpenGLVolumeLookupTable::GaussianSmooth(extinction.data(), rowExpected.data(), width,
            this->GetRowDeviation(static_cast<int>(row)));
          float* out = this->Table + row * width;
          for (int i = 0; i < width; ++i)
          {
            out[i] = static_cast<float>(-std::expm1(-rowExpected[i]));
          }
        }
      });
  }

  // Correct the opacity array for the spacing between the planes if we
  // are using a composite blending operation
  // TODO Fix this code for sample distance in three dimensions
  const bool composite = this->LastBlendMode == vtkVolumeMapper::COMPOSITE_BLEND;
  if (composite || blendMode == vtkVolumeMapper::ADDITIVE_BLEND)
  {
    const double factor = sampleDistance / unitDistance;
    vtkSMPTools::For(0, static_cast<vtkIdType>(width) * this->TextureHeight, 4096,
      [&](vtkIdType begin, vtkIdType end)
      {
        for (float* ptr = this->Table + begin; ptr < this->Table + end; ++ptr)
        {
          if (*ptr > 0.0001f)
          {
            const double opacity = static_cast<double>(*ptr);
            *ptr = static_cast<float>(
              composite ? 1.0 - std::pow(1.0 - opacity, factor) : opacity * factor);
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
bool vtkOpenGLVolumeOpacityTable::NeedsUpdate(
  vtkObject* func, double scalarRange[2], int blendMode, double sampleDistance)
{
  if (this->Superclass::NeedsUpdate(func, scalarRange, blendMode, sampleDistance) ||
    this->LastBlendMode != blendMode || this->LastSampleDistance != sampleDistance)
  {
    this->LastBlendMode = blendMode;
    this->LastSampleDistance = sampleDistance;
    return true;
  }
  return false;
}

//------------------------------------------------------------------------------
void vtkOpenGLVolumeOpacityTable::PrintSelf(ostream& os, vtkIndent indent)
{
  this->Superclass::PrintSelf(os, indent);
  os << indent << "Last Blend Mode: " << this->LastBlendMode << endl;
  os << indent << "Last Sample Distance: " << this->LastSampleDistance << endl;
}
VTK_ABI_NAMESPACE_END
