// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause

#ifndef vtkOpenGLVolumeRGBTable_h
#define vtkOpenGLVolumeRGBTable_h

#include "vtkOpenGLVolumeLookupTable.h"
#include "vtkPiecewiseFunction.h"            // For vtkSmartPointer
#include "vtkRenderingVolumeOpenGL2Module.h" // For export macro
#include "vtkSmartPointer.h"                 // For vtkSmartPointer

// Forward declarations
VTK_ABI_NAMESPACE_BEGIN
class vtkOpenGLRenderWindow;
class vtkPiecewiseFunction;

//----------------------------------------------------------------------------
class VTKRENDERINGVOLUMEOPENGL2_EXPORT vtkOpenGLVolumeRGBTable : public vtkOpenGLVolumeLookupTable
{
public:
  vtkTypeMacro(vtkOpenGLVolumeRGBTable, vtkOpenGLVolumeLookupTable);
  void PrintSelf(ostream& os, vtkIndent indent) override;

  static vtkOpenGLVolumeRGBTable* New();

  /**
   * Opacity weighting of the deviation rows (see SetDeviationRows): the
   * color of a row entry is the mean color weighted by the extinction of the
   * opacity function, so that the color of the values that are seen
   * dominates. range is that of the opacity table; nullptr for unweighted
   * means. Takes effect at the next Update().
   */
  void SetDeviationOpacity(vtkPiecewiseFunction* opacity, const double range[2]);

protected:
  vtkOpenGLVolumeRGBTable();

  bool NeedsUpdate(
    vtkObject* func, double scalarRange[2], int blendMode, double sampleDistance) override;

  void ComputeIdealTextureSize(
    vtkObject* func, int& width, int& height, vtkOpenGLRenderWindow* renWin) override;

  vtkSmartPointer<vtkPiecewiseFunction> DeviationOpacity;
  double DeviationOpacityRange[2] = { 0.0, 1.0 };
  double LastDeviationOpacityRange[2] = { 0.0, 1.0 };
  vtkPiecewiseFunction* LastDeviationOpacity = nullptr;

  /**
   * Update the internal texture object using the color transfer function
   */
  void InternalUpdate(vtkObject* func, int blendMode, double sampleDistance, double unitDistance,
    int filterValue) override;

private:
  vtkOpenGLVolumeRGBTable(const vtkOpenGLVolumeRGBTable&) = delete;
  void operator=(const vtkOpenGLVolumeRGBTable&) = delete;
};

VTK_ABI_NAMESPACE_END
#endif // vtkOpenGLVolumeRGBTable_h
