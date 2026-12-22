// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause
/**
 * @class   vtkVolumeBrickPyramid
 * @brief   Multi-resolution brick tree of an image, for rendering volumes
 *          larger than the GPU memory.
 *
 * vtkVolumeBrickPyramid keeps an image in CPU memory as a pyramid of levels
 * and splits every level into bricks of fixed size. It does not use OpenGL:
 * vtkVolumeTexture uses it to decide which bricks to upload to the GPU and in
 * which order to draw them.
 *
 * Levels:
 * - Level 0 is the input array itself (not copied).
 * - Level L+1 reduces pairs of voxels of level L along each axis that still
 *   has more than one brick, so very anisotropic images (for example spectral
 *   cubes with few channels) are only halved along the long axes. NaN values
 *   are ignored; a voxel is NaN only if all its source voxels are NaN.
 * - The reduction (SetReduction) depends on how the levels are drawn:
 *   - MeanAndDeviation (composite blending): the mean of the level-0 voxels
 *     a voxel stands for, and the standard deviation around it of the
 *     level-0 field, so that the transfer function can be applied to its
 *     distribution instead of to the mean only
 *     (vtkOpenGLVolumeLookupTable::SetDeviationRows). A transfer function
 *     applied to the mean alone makes features near its thresholds (faint
 *     sources in noise, thin surfaces) fade at coarse levels. The field is
 *     the linear interpolation of the voxels, which the rays sample: its
 *     noise is narrower than that of the voxels, and noise below a threshold
 *     would otherwise show as a haze. The deviation includes what the
 *     interpolation of the coarse means takes away when they are drawn, so
 *     the noise has the same width, and the same opacity, at every level.
 *     Coarse-level textures have two components (mean, deviation).
 *   - Maximum, Minimum (maximum and minimum intensity projections): the
 *     largest or smallest level-0 value, so that projections keep their
 *     extremes at every level: no source is lost. The noise floor of a
 *     projection from a coarse level is higher than in the input (the
 *     largest noise value of the 8, 64, ... voxels a coarse voxel stands
 *     for), never lower.
 * - The last level fits in one brick: it is the root of the tree.
 * - Storage of the levels built, for inputs of 2 bytes or more per voxel:
 *   16-bit floats (half precision) of the differences from the median of the
 *   input (GetHalfFloatMapping). Their spacing is at most 2^-10 of the
 *   difference: the background of the data keeps its precision whatever the
 *   smallest and the largest value are. For 1-byte inputs: the input type.
 * - Memory of the levels built, in voxels: about 1/7 of the input when the
 *   three axes are halved (1/8 + 1/64 + ...), 1/3 when two are; twice that
 *   with MeanAndDeviation (two values per voxel). In bytes, for a float input
 *   with the three axes halved: 1/14 of the input, 1/7 with
 *   MeanAndDeviation.
 *
 * Bricks:
 * - A brick of level L covers BrickSize voxels of level L per axis. Measured in
 *   level-0 voxels, it covers BrickSize * F voxels, where F is the number of
 *   level-0 voxels per level-L voxel along that axis. The bricks of one level
 *   share their boundary planes, so their boxes tile the image without gaps.
 * - The children of a brick are the bricks of the level below that cover the
 *   same box (2, 4 or 8 of them, fewer at the image border).
 * - The texture of a brick holds one more voxel on each side (where the image
 *   has one), so interpolation and gradients match across brick borders.
 * - Each brick stores the finite minimum and maximum of its own texture and of
 *   all its descendants, used to skip bricks that the transfer function makes
 *   fully transparent.
 *
 * View-dependent selection (SelectCut):
 * - Starting from the root, bricks are replaced by their children where their
 *   voxels project to more than MaximumScreenSpaceError pixels, until there is
 *   none left or the memory budget is reached.
 * - Children are selected one by one, among those of all the selected bricks:
 *   first the one in whose box the voxels of its parent are the largest on the
 *   screen (the nearest to the camera). A child that does not fit in the budget
 *   is drawn from the texture of its parent (its box only), so the whole budget
 *   is used, and spread over the view.
 * - Bricks outside the view frustum and bricks the visibility test rejects are
 *   dropped.
 *
 * Drawing order (ComputeRenderOrder):
 * - Bricks are visited as a BSP tree from the root, the far children first, so
 *   the list is back to front for any camera position.
 * - Each selected brick is drawn over its own box from its texture or, while
 *   that is not on the GPU, from the texture of its nearest ancestor that is.
 *   Boxes never overlap. A part of the tree drawn from a single texture is
 *   drawn as one box.
 *
 * Only single-component point data is supported.
 *
 * @sa vtkVolumeTexture
 */

#ifndef vtkVolumeBrickPyramid_h
#define vtkVolumeBrickPyramid_h

#include "vtkObject.h"
#include "vtkRenderingVolumeOpenGL2Module.h" // For export macro
#include "vtkSmartPointer.h"                 // For Scalars

#include <array>      // For std::array
#include <atomic>     // For std::atomic
#include <functional> // For std::function
#include <memory>     // For std::unique_ptr
#include <vector>     // For std::vector

VTK_ABI_NAMESPACE_BEGIN
class vtkDataArray;
class vtkImageData;

class VTKRENDERINGVOLUMEOPENGL2_EXPORT vtkVolumeBrickPyramid : public vtkObject
{
public:
  static vtkVolumeBrickPyramid* New();
  vtkTypeMacro(vtkVolumeBrickPyramid, vtkObject);
  void PrintSelf(ostream& os, vtkIndent indent) override;

  /**
   * Number of voxels of a brick per axis (without the border voxels).
   * Changing it takes effect at the next Build(). Default is 128.
   */
  vtkSetClampMacro(BrickSize, int, 4, 1024);
  vtkGetMacro(BrickSize, int);

  enum Reductions
  {
    MeanAndDeviation = 0,
    Maximum = 1,
    Minimum = 2
  };

  /**
   * How a voxel of a coarse level is computed from the voxels it stands for.
   * Changing it takes effect at the next Build(). Default is
   * MeanAndDeviation.
   */
  vtkSetClampMacro(Reduction, int, MeanAndDeviation, Minimum);
  vtkGetMacro(Reduction, int);

  /**
   * Components of the texture of a brick of a level: 2 (value, deviation)
   * for the coarse levels of MeanAndDeviation, else 1.
   */
  int GetTextureComponents(int level) const
  {
    return (level > 0 && this->BuiltReduction == MeanAndDeviation) ? 2 : 1;
  }

  /**
   * Whether the voxels of a level are stored as 16-bit floats (half
   * precision) of the values mapped by GetHalfFloatMapping(): the levels
   * above 0, for inputs of 2 bytes or more per voxel.
   */
  bool IsHalfFloatLevel(int level) const { return level > 0 && this->HalfFloatLevels; }

  /**
   * Mapping of the 16-bit floats of the levels above 0 (IsHalfFloatLevel):
   * value = stored * scale + shift, deviation = stored * scale. `shift` is the
   * median of the finite values of the input (of a sample), and `scale` maps
   * the value farthest from it to 2^14 or -2^14 (1 for a constant input).
   */
  void GetHalfFloatMapping(double& scale, double& shift) const
  {
    scale = this->HalfFloatScale;
    shift = this->HalfFloatShift;
  }

  /**
   * Bytes per voxel and component of the textures of a level.
   */
  int GetLevelScalarSize(int level) const
  {
    return this->IsHalfFloatLevel(level) ? 2 : this->TextureScalarSize;
  }

  ///@{
  /**
   * IEEE 754 half-precision conversions: round to nearest, ties to even;
   * NaN and infinities are kept.
   */
  static unsigned short FloatToHalf(float value);
  static float HalfToFloat(unsigned short half);
  ///@}

  /**
   * Reduction of the last Build().
   */
  int GetBuiltReduction() const { return this->BuiltReduction; }

  /**
   * Largest standard deviation of the coarse levels (MeanAndDeviation), in
   * scalar units; 0 for the other reductions.
   */
  double GetMaximumDeviation() const { return this->MaximumDeviation; }

  /**
   * Whether an array can be used: single component, of a type that
   * Build() supports.
   */
  static bool IsSupported(vtkImageData* image, vtkDataArray* scalars);

  /**
   * Build the levels and the brick tree. The array is used, not copied, until
   * Clear() or the next Build() (the pyramid keeps a reference to it): it must
   * not change in the meantime. Does not use OpenGL or the VTK pipeline, so it
   * can run in a worker thread. Returns false if the input is not supported,
   * the build was cancelled or the levels do not fit in the host memory
   * (GetOutOfMemory()); the pyramid is then empty.
   */
  bool Build(vtkImageData* image, vtkDataArray* scalars);

  ///@{
  /**
   * Host memory, in bytes, that the levels may take. Build() compares it with
   * GetRequiredMemorySize() before it allocates anything: an allocation larger
   * than the free memory often succeeds, and the system then ends the
   * application when the memory is written. 0 (default): the physical memory
   * available when the build starts (within the limit of the control group on
   * Linux), without a part that stays free: a tenth of the memory, or a
   * quarter of the available one if it is less. The builds that run at the
   * same time share it: one that does not fit next to the others waits until
   * they end.
   */
  void SetHostMemoryLimit(size_t bytes) { this->HostMemoryLimit = bytes; }
  size_t GetHostMemoryLimit() const { return this->HostMemoryLimit; }
  ///@}

  /**
   * Whether the last Build() failed because the levels did not fit in the host
   * memory.
   */
  bool GetOutOfMemory() const { return this->OutOfMemory; }

  /**
   * Bytes the levels of the last Build() need, also when it failed for lack of
   * memory (GetPyramidMemorySize() is then 0).
   */
  size_t GetRequiredMemorySize() const { return this->RequiredMemorySize; }

  /**
   * Thread safe: ask a Build() running in another thread to stop as soon as
   * possible. A request made before Build() starts cancels it too; Build()
   * clears the request when it returns.
   */
  void RequestCancel() { this->CancelRequested = true; }

  /**
   * Thread safe: fraction of the work of the running (or last) Build() done,
   * from 0 to 1, in proportion to the voxels read.
   */
  double GetBuildProgress() const { return this->BuildProgress; }

  /**
   * Release the levels and the tree.
   */
  void Clear();

  bool IsBuilt() const { return !this->Nodes.empty(); }

  /**
   * The array of the last Build().
   */
  vtkDataArray* GetScalars() const { return this->Scalars; }

  /**
   * VTK scalar type of the textures of the bricks of level 0, and of the other
   * levels unless IsHalfFloatLevel(): the input type for unsigned char, signed
   * char, short, unsigned short and float, float for the others.
   */
  int GetTextureScalarType() const { return this->TextureScalarType; }

  /**
   * Bytes per value of GetTextureScalarType().
   */
  int GetTextureScalarSize() const { return this->TextureScalarSize; }

  /**
   * Bytes of the levels built from the input (level 0 is not counted).
   */
  size_t GetPyramidMemorySize() const;

  struct Node
  {
    int Level;
    int Brick[3];
    /**
     * Box covered by the brick, in level-0 point indices relative to the
     * first point of the image extent: {x0, x1, y0, y1, z0, z1}, inclusive.
     */
    int Box[6];
    /**
     * Voxels of the brick's level stored in its texture, inclusive.
     */
    int TextureExtent[6];
    int TextureSize[3];
    size_t TextureBytes;
    int Parent;
    std::vector<int> Children;
    /**
     * Finite range of the texture of this brick and of all its descendants.
     * HasFiniteValues is false when all of them are NaN.
     */
    double Range[2];
    bool HasFiniteValues;
  };

  int GetNumberOfLevels() const { return static_cast<int>(this->Levels.size()); }
  int GetNumberOfNodes() const { return static_cast<int>(this->Nodes.size()); }
  const Node& GetNode(int id) const { return this->Nodes[id]; }
  int GetRootNode() const
  {
    return this->Nodes.empty() ? -1 : static_cast<int>(this->Nodes.size()) - 1;
  }

  /**
   * Level-0 voxels per voxel of a level, per axis.
   */
  const int* GetLevelFactor(int level) const { return this->Levels[level].Factor; }

  /**
   * Voxels of a level, per axis.
   */
  const int* GetLevelDimensions(int level) const { return this->Levels[level].Dimensions; }

  /**
   * Copy the texture voxels of a brick into a buffer of TextureBytes: for each
   * voxel, x fastest, GetTextureComponents(level) values (value, deviation)
   * of GetTextureScalarType(), or 16-bit floats if IsHalfFloatLevel(level).
   * Thread safe.
   */
  void ExtractBrick(int nodeId, void* buffer) const;

  /**
   * Texture coordinate mapping of a brick. A point at fraction u (0 to 1) of
   * the brick box along an axis is at texture coordinate
   * scale[axis] * u + shift[axis]. Texel centres are at (i + 0.5) / size.
   */
  void GetTextureCoordinateMapping(int nodeId, double scale[3], double shift[3]) const
  {
    this->GetTextureCoordinateMapping(nodeId, nodeId, scale, shift);
  }

  /**
   * Texture coordinate mapping of the box of brick `regionId` inside the
   * texture of brick `textureId`, which must be `regionId` or one of its
   * ancestors (its box contains the region).
   */
  void GetTextureCoordinateMapping(
    int regionId, int textureId, double scale[3], double shift[3]) const;

  /**
   * Matrix (row-major, 16 values) from level-0 point indices relative to the
   * first point of the extent to the coordinates of the image (origin,
   * spacing and direction matrix).
   */
  const double* GetIndexToDataMatrix() const { return this->IndexToData; }

  struct ViewParameters
  {
    /**
     * Level-0 point index (relative to the first point of the extent) to
     * world coordinates, row-major. Includes the volume's model matrix.
     */
    double IndexToWorld[16];
    /**
     * World to clip coordinates, row-major (clip = M * world), with clip
     * coordinates in [-w, w] inside the view frustum.
     */
    double WorldToClip[16];
    bool ParallelProjection = false;
    /**
     * Camera position in world coordinates (perspective projection).
     */
    double Eye[3] = { 0.0, 0.0, 0.0 };
    /**
     * Direction of projection in world coordinates (parallel projection).
     */
    double Direction[3] = { 0.0, 0.0, -1.0 };
    /**
     * Pixels per world unit at unit distance from the camera (perspective:
     * viewport height / (2 tan(view angle / 2))), or pixels per world unit
     * (parallel: viewport height / (2 parallel scale)).
     */
    double PixelScale = 1.0;
    /**
     * Largest projected size of a voxel, in pixels, before a brick is
     * replaced by its children.
     */
    double MaximumScreenSpaceError = 1.0;
    /**
     * Largest total size, in bytes, of the selected bricks and of their
     * ancestors.
     */
    size_t MemoryBudget = 0;
    /**
     * Whether to drop bricks outside the view frustum.
     */
    bool FrustumCulling = true;
    /**
     * Clipping planes in world coordinates, 6 values per plane (origin,
     * normal). A brick is dropped if it is entirely on the negative side of a
     * plane (dot(p - origin, normal) < 0), the side the mapper clips away.
     */
    std::vector<double> ClippingPlanes;
  };

  /**
   * Visibility test of a brick from the finite range of its values: return
   * false if voxels in this range are fully transparent. Not called for
   * bricks without finite values, which are always dropped.
   */
  using VisibilityFunction = std::function<bool(double minimum, double maximum)>;

  struct Cut
  {
    /**
     * Selected bricks, which tile the visible part of the image.
     */
    std::vector<int> Leaves;
    /**
     * For each selected brick, the brick whose texture draws it: itself, or
     * the ancestor it was split from when the budget had no room for its own
     * texture.
     */
    std::vector<int> LeafTextures;
    /**
     * Selected bricks and their ancestors, in the order they were reached:
     * coarse levels first. The total size is at most the memory budget.
     */
    std::vector<int> LoadOrder;
    size_t LoadBytes = 0;
    /**
     * Whether some brick stayed coarser than the screen-space error because of
     * the memory budget.
     */
    bool BudgetLimited = false;
  };

  /**
   * Select the bricks to draw for a view. `visible` may be empty: then only
   * bricks without finite values are dropped.
   */
  void SelectCut(const ViewParameters& view, const VisibilityFunction& visible, Cut& cut) const;

  /**
   * A box to draw: the box of brick Region, from the texture of brick Texture
   * (Region or one of its ancestors).
   */
  struct Draw
  {
    int Region;
    int Texture;
  };

  /**
   * Boxes to draw, back to front. A selected brick is drawn from the texture
   * the cut gives it or, if `isResident` is false for that one, from its
   * nearest resident ancestor; with none, it is not drawn. Returns true if
   * all selected bricks are drawn from the textures the cut gives them.
   */
  bool ComputeRenderOrder(const ViewParameters& view, const Cut& cut,
    const std::function<bool(int)>& isResident, std::vector<Draw>& order) const;

protected:
  vtkVolumeBrickPyramid();
  ~vtkVolumeBrickPyramid() override;

private:
  vtkVolumeBrickPyramid(const vtkVolumeBrickPyramid&) = delete;
  void operator=(const vtkVolumeBrickPyramid&) = delete;

  struct Level
  {
    int Dimensions[3];
    int Factor[3];
    int NumberOfBricks[3];
    int FirstNode;
    /**
     * Voxels of this level, 16-bit floats (HalfFloatLevels) or of
     * TextureScalarType. Empty for level 0, which is read from the input
     * array.
     */
    std::unique_ptr<unsigned char[]> Data;
    /**
     * Standard deviations (MeanAndDeviation), stored as Data.
     */
    std::unique_ptr<unsigned char[]> Deviation;
    size_t DataBytes = 0; // both arrays
  };

  const void* GetLevelData(int level) const;
  // Type of the values of a level in memory: the input type for level 0.
  int GetLevelDataType(int level) const;
  struct BuildStep;
  bool BuildLevels(vtkImageData* image, vtkDataArray* scalars);
  bool BuildLevel(int level, BuildStep& step);
  bool ComputeRanges(int level, BuildStep& step);
  // Largest size on the screen, in pixels, of a voxel of a level in the box of
  // a brick.
  double ProjectedError(
    const ViewParameters& view, const double eyeIndex[3], const Node& node, int level) const;
  // Depth of the nearest corner of a brick (parallel projection).
  double NearestDepth(const ViewParameters& view, const Node& node) const;
  bool IsInFrustum(const double indexToClip[16], const Node& node) const;
  bool IsClipped(const ViewParameters& view, const Node& node) const;
  bool ComputeEyeIndex(const ViewParameters& view, double eyeIndex[3], double dirIndex[3]) const;

  int BrickSize;
  int Reduction = MeanAndDeviation;
  int BuiltReduction = MeanAndDeviation;
  double MaximumDeviation = 0.0;
  bool HalfFloatLevels = false;
  double HalfFloatScale = 1.0;
  double HalfFloatShift = 0.0;
  size_t HostMemoryLimit = 0;
  size_t RequiredMemorySize = 0;
  bool OutOfMemory = false;
  int TextureScalarType;
  int TextureScalarSize;
  int InputScalarType;
  vtkSmartPointer<vtkDataArray> Scalars;
  std::atomic<bool> CancelRequested{ false };
  std::atomic<double> BuildProgress{ 0.0 };
  int Dimensions[3];
  double IndexToData[16];
  std::vector<Level> Levels;
  std::vector<Node> Nodes;
};

VTK_ABI_NAMESPACE_END
#endif // vtkVolumeBrickPyramid_h
