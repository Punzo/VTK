// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause
/**
 * @class vtkOpenGLVolumeLookupTable
 * @brief Base class for OpenGL texture management of scalar color,
 * opacity and gradient opacity lookup tables.
 */

#ifndef vtkOpenGLVolumeLookupTable_h
#define vtkOpenGLVolumeLookupTable_h

#include "vtkObject.h"
#include "vtkRenderingVolumeOpenGL2Module.h" // For export macro

// Forward declarations
VTK_ABI_NAMESPACE_BEGIN
class vtkOpenGLRenderWindow;
class vtkTextureObject;
class vtkWindow;

class VTKRENDERINGVOLUMEOPENGL2_EXPORT vtkOpenGLVolumeLookupTable : public vtkObject
{
public:
  vtkTypeMacro(vtkOpenGLVolumeLookupTable, vtkObject);
  void PrintSelf(ostream& os, vtkIndent indent) override;

  // static vtkOpenGLVolumeLookupTable* New();

  /**
   * Get the texture unit associated with the managed texture object
   */
  int GetTextureUnit();

  /**
   * Activate / deactivate the internal texture object
   */
  ///@{
  void Activate();
  void Deactivate();
  ///@}

  /**
   * Get the maximum supported texture width for the target OpenGL environment.
   */
  int GetMaximumSupportedTextureWidth(vtkOpenGLRenderWindow* renWin, int idealWidth);

  /**
   * Release graphics resources
   */
  void ReleaseGraphicsResources(vtkWindow* window);

  /**
   * Update the internal texture object using the transfer function provided.
   */
  virtual void Update(vtkObject* func, double scalarRange[2], int blendMode, double sampleDistance,
    double unitDistance, int filterValue, vtkOpenGLRenderWindow* renWin);

  /**
   * Get access to the texture height used by this object
   */
  vtkGetMacro(TextureHeight, int);

  /**
   * Get access to the texture width used by this object
   */
  vtkGetMacro(TextureWidth, int);

  ///@{
  /**
   * Rows for values known by their distribution, not by a single value: the
   * coarse levels of out-of-core rendering hold the mean and the standard
   * deviation of the voxels a voxel stands for (vtkVolumeBrickPyramid). A
   * row holds the expected value of the transfer function over a normal
   * distribution of the standard deviation of the row, in table coordinates
   * (the table spans [0, 1]); row 0 is the transfer function itself, the
   * last one that of maximumDeviation. The rows are spaced evenly in
   * log(1 + deviation / SmallestDeviation): the step from a row to the next
   * is the same fraction of the deviation for the noise and for a source
   * thousands of times brighter.
   * rows = 1 (default) for the transfer function only. Takes effect at the
   * next Update(). Only the opacity and color tables use them.
   */
  void SetDeviationRows(int rows, double maximumDeviation);

  /**
   * Below it, less than a sample of the largest tables, deviations do not
   * matter.
   */
  static constexpr double SmallestDeviation = 1.0 / 16384.0;
  int GetDeviationRows() const { return this->DeviationRows; }
  double GetMaximumDeviation() const { return this->MaximumDeviation; }
  ///@}

  /**
   * Smooths n values with a normal kernel of standard deviation sigma, in
   * samples; values beyond the ends are the end values, as the table
   * textures clamp to their edges. In place is not supported. Exact, for
   * values interpolated linearly between the samples, for sigma up to 8
   * samples (a sigma below one sample counts too); beyond, computed on blocks
   * of samples, in a time independent of sigma: the error is a few
   * thousandths of the range of the values, and a few percent of the result
   * where it is small (4 sigma from the first value above 0).
   */
  static void GaussianSmooth(const double* in, double* out, int n, double sigma);

protected:
  vtkOpenGLVolumeLookupTable() = default;
  ~vtkOpenGLVolumeLookupTable() override;

  double LastRange[2] = { 0.0, 0.0 };
  float* Table = nullptr;
  int LastInterpolation = -1;
  int NumberOfColorComponents = 1;
  int TextureWidth = 1024;
  int TextureHeight = 1;
  int DeviationRows = 1;
  double MaximumDeviation = 0.0;
  int LastDeviationRows = 1;
  double LastMaximumDeviation = 0.0;
  vtkTextureObject* TextureObject = nullptr;

  /**
   * Standard deviation of a row (see SetDeviationRows), in table samples.
   */
  double GetRowDeviation(int row) const;
  vtkTimeStamp BuildTime;

  /**
   * Test whether the internal function needs to be updated.
   */
  virtual bool NeedsUpdate(
    vtkObject* func, double scalarRange[2], int blendMode, double sampleDistance);

  /**
   * Internal method to actually update the texture object
   */
  virtual void InternalUpdate(
    vtkObject* func, int blendMode, double sampleDistance, double unitDistance, int filterValue);

  /**
   * Compute ideal width and height for the texture based on function provided
   */
  virtual void ComputeIdealTextureSize(
    vtkObject* func, int& width, int& height, vtkOpenGLRenderWindow* renWin);

  /**
   * Allocate internal data table
   */
  virtual void AllocateTable();

private:
  vtkOpenGLVolumeLookupTable(const vtkOpenGLVolumeLookupTable&) = delete;
  void operator=(const vtkOpenGLVolumeLookupTable&) = delete;
};

VTK_ABI_NAMESPACE_END
#endif // vtkOpenGLVolumeLookupTable_h
