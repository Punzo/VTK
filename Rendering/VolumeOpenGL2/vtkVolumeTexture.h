// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @class  vtkVolumeTexture
 * @brief  Creates and manages the volume texture rendered by
 * vtkOpenGLGPUVolumeRayCastMapper.
 *
 * Wraps a vtkTextureObject for which it selects the appropriate format
 * (depending on the input vtkDataArray type, number of components, etc.) and
 * loads input data. The class maintains a set of members of interest to the
 * parent mapper, such as:
 *
 * * Active vtkDataArray scalar range.
 * * Volume's scale and bias (pixel transfer functions).
 * * HandleLargeDataType flag.
 * * Texture to data transformations.
 * * Block extents
 * * Block loaded bounds
 *
 * This class supports streaming the volume data in separate blocks to make it
 * fit in graphics memory (sometimes referred to as bricking). The data is split
 * into a user-defined number of blocks in such a way that a single sub-block
 * (brick) fits completely into GPU memory.  A stride is passed to OpenGL so
 * that it can access the underlying vtkDataArray adequately for each of the
 * blocks to be streamed into GPU memory (back-to-front for correct
 * composition).
 *
 * Streaming the volume as separate texture bricks certainly imposes a
 * performance trade-off but acts as a graphics memory expansion scheme for
 * devices that would not be able to render higher resoulution volumes
 * otherwise.
 *
 * @warning There are certain caveats when texture streaming is enabled, given
 * the locality constraint that rendering a single block imposes.
 *
 * - Quality might suffer near the block seams with ShadeOn() (gradient
 * computation at the boundaries needs adjustment).
 *
 * - Not all of the features supported by the mapper currently work correctly.
 *   This is a list of known issues:
 *   - Blending modes such as average and additive might compute a different
 *      value near the edges.
 *
 * - Future work will extend the API to be able to compute an ideal number of
 *   partitions and extents based on the platform capabilities.
 *
 * Out-of-core mode (SetOutOfCore()) renders volumes larger than the GPU
 * memory differently: the image stays in CPU memory as a multi-resolution
 * brick tree (vtkVolumeBrickPyramid), and each frame only the bricks needed
 * for the view are drawn, at the resolution the screen can show:
 *
 * - Bricks stay on the GPU between frames, within a memory budget; the least
 *   recently used are released first.
 * - At most UploadBytesPerFrame are uploaded per frame. Until a brick arrives,
 *   its nearest ancestor on the GPU is drawn instead, and
 *   GetOutOfCoreRefinementPending() is true: render again to refine.
 * - Bricks outside the view frustum, behind clipping planes, or fully
 *   transparent for the transfer function (see SetOutOfCoreVisibility()) are
 *   not uploaded nor drawn.
 * - Each brick texture holds one voxel more than its box on each side, so
 *   interpolation and gradients match across bricks.
 *
 * - The brick tree is built in a worker thread (1.5 to 4 seconds per GiB of
 *   data on four cores), so rendering stays responsive: nothing is drawn
 *   until it is done, and GetOutOfCoreRefinementPending() is true meanwhile.
 *   If it does not fit in the host memory, nothing is drawn and
 *   GetOutOfCoreBuildFailed() is true.
 * - The textures that draw the same data (the same volume in several views)
 *   share the brick tree.
 * - All the volume textures share the memory budget. Those of volumes loaded
 *   whole keep their memory; those in out-of-core mode share the rest: each
 *   may use what the others leave, and at least an equal part of it. A
 *   texture that has more gives it back at its next frame, which it asks for
 *   (see SetOutOfCoreRenderRequest()).
 * - When the GPU refuses a texture, the volumes keep within the memory that it
 *   gave, and try more again after some time (see GetOutOfCoreMemoryLimit()).
 * - The build keeps a reference to the scalar array; the array must not be
 *   modified in place while it runs (replacing it, or modifying it and calling
 *   Modified(), starts a new build).
 *
 * Out-of-core mode supports single-component point data of vtkImageData.
 *
 * @warning This is an internal class of vtkOpenGLGPUVolumeRayCastMapper. It
 * assumes there is an active OpenGL context in methods involving GL calls
 * (MakeCurrent() is expected to be called in the mapper beforehand).
 */

#ifndef vtkVolumeTexture_h
#define vtkVolumeTexture_h
#include <algorithm>     // For std::copy
#include <cstdint>       // For std::uint64_t
#include <functional>    // For std::function
#include <limits>        // For std::numeric_limits
#include <map>           // For ImageDataBlockMap
#include <memory>        // For std::unique_ptr
#include <unordered_map> // For OutOfCoreBricks
#include <utility>       // For std::move
#include <vector>        // For ImageDataBlocks

#include "vtkMatrix4x4.h" // For vtkMatrix4
#include "vtkNew.h"       // For vtkNew
#include "vtkObject.h"
#include "vtkRenderingVolumeOpenGL2Module.h" // For export macro
#include "vtkSmartPointer.h"                 // For SmartPointer
#include "vtkTimeStamp.h"                    // For UploadTime
#include "vtkTuple.h"                        // For Size6 and Size3
#include "vtkWrappingHints.h"                // For VTK_WRAPEXCLUDE

VTK_ABI_NAMESPACE_BEGIN
class vtkDataArray;
class vtkDataSet;
class vtkImageData;
class vtkOpenGLRenderWindow;
class vtkPlaneCollection;
class vtkRenderer;
class vtkTextureObject;
class vtkVolumeBrickPyramid;
class vtkVolumeProperty;
class vtkWindow;

class VTKRENDERINGVOLUMEOPENGL2_EXPORT vtkVolumeTexture : public vtkObject
{
  typedef vtkTuple<int, 6> Size6;
  typedef vtkTuple<int, 3> Size3;

public:
  static vtkVolumeTexture* New();

  struct VolumeBlock
  {
    VolumeBlock(vtkDataSet* dataset, vtkTextureObject* tex, Size3 const& texSize)
    {
      // Block extent is stored in vtkDataSet
      DataSet = dataset;
      TextureObject = tex;
      TextureSize = texSize;
      TupleIndex = 0;

      this->Extents[0] = VTK_INT_MAX;
      this->Extents[1] = VTK_INT_MIN;
      this->Extents[2] = VTK_INT_MAX;
      this->Extents[3] = VTK_INT_MIN;
      this->Extents[4] = VTK_INT_MAX;
      this->Extents[5] = VTK_INT_MIN;
    }

    vtkDataSet* DataSet;
    vtkTextureObject* TextureObject;
    Size3 TextureSize;
    vtkIdType TupleIndex;
    vtkNew<vtkMatrix4x4> TextureToDataset;
    vtkNew<vtkMatrix4x4> TextureToDatasetInv;

    float CellStep[3];
    double DatasetStepSize[3];

    /**
     * LoadedBounds are corrected for cell-data (if that is the case). So they
     * are not equivalent to vtkDataSet::GetBounds().
     */
    double LoadedBounds[6];
    double LoadedBoundsAA[6];
    double VolumeGeometry[24];
    int Extents[6];

    /**
     * Texture coordinate mapping of the block, from the size of its own
     * texture: cell-to-point matrix and texture coordinate limits. The volume
     * texture's CellToPointMatrix, AdjustedTexMin and AdjustedTexMax take
     * these values when the block is loaded in the texture (or, out of core,
     * when it becomes the current block).
     */
    vtkNew<vtkMatrix4x4> CellToPoint;
    float TexMin[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    float TexMax[4] = { 1.0f, 1.0f, 1.0f, 1.0f };

    /**
     * Out of core, for the textures of half-float levels
     * (vtkVolumeBrickPyramid::IsHalfFloatLevel): scale and bias from the
     * texture values to the [0, 1] range of the transfer functions, used in
     * place of the volume texture's Scale[0] and Bias[0].
     */
    bool HasValueMapping = false;
    float ValueScale = 1.0f;
    float ValueBias = 0.0f;
  };

  vtkTypeMacro(vtkVolumeTexture, vtkObject);
  void PrintSelf(ostream& os, vtkIndent indent) override;

  /**
   *  Set a number of blocks per axis.
   */
  void SetPartitions(int x, int y, int z);
  const Size3& GetPartitions();

  /**
   * Loads the data array into the texture in the case only a single block is
   * is defined. Does not load when the input data is divided in multiple blocks
   * (in which case they will be loaded into GPU memory by GetNextBlock()).
   * Requires an active OpenGL context.
   */
  bool LoadVolume(
    vtkRenderer* ren, vtkDataSet* data, vtkDataArray* scalars, int isCell, int interpolation);

  /**
   * It currently only calls SetInterpolation internally. Requires an active OpenGL
   * context.
   */
  void UpdateVolume(vtkVolumeProperty* property);

  /**
   * If streaming the data array as separate blocks, sort them back to front.
   * This method does nothing if there is a single block.
   */
  void SortBlocksBackToFront(vtkRenderer* ren, vtkMatrix4x4* volumeMat);

  /**
   * Return the next volume block to be rendered and load its data.  If the
   * current block is the last one, it will return nullptr.
   */
  VolumeBlock* GetNextBlock();
  /**
   * Return the currently loaded block.
   */
  VolumeBlock* GetCurrentBlock();

  /**
   * Clean-up acquired graphics resources.
   */
  void ReleaseGraphicsResources(vtkWindow* win);

  ///@{
  /**
   * Out-of-core mode, for volumes larger than the GPU memory (see the class
   * description). Takes effect at the next LoadVolume(). Default is off.
   */
  void SetOutOfCore(bool enable);
  bool GetOutOfCore() const { return this->OutOfCore; }
  ///@}

  /**
   * Whether the volume loaded last is rendered out of core.
   */
  bool GetOutOfCoreActive() const { return this->OutOfCoreActive; }

  /**
   * Whether an input can be rendered in out-of-core mode.
   */
  static bool IsOutOfCoreSupported(vtkDataSet* data, vtkDataArray* scalars, int isCell);

  /**
   * Bytes per value of the texture of a volume loaded in-core.
   */
  static size_t GetTextureBytesPerValue(int scalarType);

  ///@{
  /**
   * Out-of-core settings.
   * - BrickSize: voxels per brick and axis (default 128). Takes effect at the
   *   next LoadVolume().
   * - MemoryBudget: bytes of brick textures kept on the GPU by all the
   *   textures in out-of-core mode (default 1 GiB).
   * - UploadBytesPerFrame: bytes uploaded per frame, 0 for no limit (default
   *   128 MiB). At least one brick is uploaded per frame.
   * - MaximumScreenSpaceError: largest projected voxel size, in pixels
   *   (default 1).
   */
  void SetOutOfCoreBrickSize(int size);
  int GetOutOfCoreBrickSize() const { return this->OutOfCoreBrickSize; }
  void SetOutOfCoreMemoryBudget(size_t bytes);
  size_t GetOutOfCoreMemoryBudget() const { return this->OutOfCoreMemoryBudget; }
  void SetOutOfCoreUploadBytesPerFrame(size_t bytes) { this->OutOfCoreUploadBytesPerFrame = bytes; }
  size_t GetOutOfCoreUploadBytesPerFrame() const { return this->OutOfCoreUploadBytesPerFrame; }
  void SetOutOfCoreMaximumScreenSpaceError(double pixels)
  {
    this->OutOfCoreMaximumScreenSpaceError = pixels;
  }
  double GetOutOfCoreMaximumScreenSpaceError() const
  {
    return this->OutOfCoreMaximumScreenSpaceError;
  }
  ///@}

  /**
   * Bytes of volume textures the GPU was found to hold: when it refuses a
   * brick although the memory budget allows it, the budget is larger than the
   * memory actually free, and all the volume textures are kept within this
   * limit. Other applications may give their memory back: after a delay (10
   * seconds, doubled each time the GPU refuses again, up to 10 minutes) a frame
   * tries the whole budget again. Without a limit it is the largest size_t.
   */
  size_t GetOutOfCoreMemoryLimit() const;

  /**
   * Seconds before the memory budget is tried again after the GPU refused a
   * texture (default 10), for all the textures.
   */
  static void SetOutOfCoreRetryDelay(double seconds);

  /**
   * Bytes of brick textures this texture may keep on the GPU now: its part of
   * the memory budget (at most GetOutOfCoreMemoryLimit()), which all the volume
   * textures share. The volumes rendered in-core come first; the others divide
   * what is left, and one that needs little leaves the rest to the others.
   */
  size_t GetOutOfCoreMemoryShare() const;

  /**
   * Whether a volume of this size fits in the memory budget next to the other
   * volume textures, for rendering it in-core: those in out-of-core mode keep
   * their part. True for the volume that is loaded in-core already.
   */
  bool GetFitsInCore(size_t bytes, size_t budget) const;

  /**
   * Bytes of the textures of the volume loaded in-core (0 in out-of-core mode).
   */
  size_t GetInCoreBytes() const { return this->InCoreBytes; }

  /**
   * Called to have this texture rendered again, when its share of the memory
   * changes because of other textures (other views or volumes): bricks are
   * released and loaded during a render only. The function must schedule the
   * render, not do it, since another texture may be rendering.
   */
  VTK_WRAPEXCLUDE void SetOutOfCoreRenderRequest(std::function<void()> request)
  {
    this->OutOfCoreRenderRequest = std::move(request);
  }

  /**
   * Modification time of the input of the mapper, of which LoadVolume() gets a
   * copy: textures that load copies of the same input share the brick tree.
   * 0 (default): the modification time of the data given to LoadVolume().
   */
  void SetOutOfCoreInputMTime(vtkMTimeType time) { this->OutOfCoreInputMTime = time; }

  ///@{
  /**
   * Host memory, in bytes, that the levels of the brick tree may take (see
   * vtkVolumeBrickPyramid::SetHostMemoryLimit()). 0 (default): the physical
   * memory available when the build starts.
   */
  void SetOutOfCoreHostMemoryLimit(size_t bytes) { this->OutOfCoreHostMemoryLimit = bytes; }
  size_t GetOutOfCoreHostMemoryLimit() const { return this->OutOfCoreHostMemoryLimit; }
  ///@}

  ///@{
  /**
   * How coarse levels reduce the voxels they stand for
   * (vtkVolumeBrickPyramid::Reductions); the mapper sets it from its blend
   * mode. A change rebuilds the levels in the worker thread, and the previous
   * levels, of the same data, are drawn meanwhile.
   */
  void SetOutOfCoreReduction(int reduction);
  int GetOutOfCoreReduction() const { return this->OutOfCoreReduction; }
  ///@}

  /**
   * Whether the coarse bricks drawn hold deviations (MeanAndDeviation): their
   * textures have a second component, the standard deviation of the voxels
   * a voxel stands for. 0 when no coarse level has a deviation.
   */
  double GetOutOfCoreMaximumDeviation() const;

  /**
   * Visibility test of a brick from the finite range of its values (see
   * vtkVolumeBrickPyramid::VisibilityFunction). An empty function draws all
   * bricks that have finite values.
   */
  VTK_WRAPEXCLUDE void SetOutOfCoreVisibility(std::function<bool(double, double)> visible)
  {
    this->OutOfCoreVisibility = std::move(visible);
  }

  /**
   * Clipping planes, in world coordinates: bricks fully on the clipped side of
   * a plane are not drawn. nullptr for none.
   */
  void SetOutOfCoreClippingPlanes(vtkPlaneCollection* planes);

  /**
   * True if the last frame drew coarser bricks than selected because some
   * were not uploaded yet: render again to refine.
   */
  bool GetOutOfCoreRefinementPending() const { return this->OutOfCoreRefinementPending; }

  ///@{
  /**
   * The brick tree is built in a worker thread (1.5 to 4 seconds per GiB on
   * four cores); nothing is drawn until it is done, and
   * GetOutOfCoreRefinementPending() is true meanwhile. Progress is the fraction
   * done, 1 when not building.
   */
  bool GetOutOfCoreBuilding() const;
  double GetOutOfCoreBuildProgress() const;
  ///@}

  /**
   * Whether the last build of the brick tree failed: its levels did not fit in
   * the host memory. Nothing is drawn, except the levels of the same data built
   * before for another reduction. It is not tried again until the volume is
   * loaded again (its data or the brick size changed) or the reduction changes;
   * the levels another texture builds meanwhile are used.
   */
  bool GetOutOfCoreBuildFailed() const { return this->OutOfCoreBuildFailed; }

  /**
   * Takes the brick tree built in the worker thread when it is done, and
   * starts building the levels of another reduction when it changed. The
   * mapper calls it at the start of a frame, before it updates the transfer
   * functions and the shader, so that they match the tree drawn in the frame
   * (its scalar range and the deviations of its coarse levels). Only here is
   * a new tree taken: one finished later in the frame waits for the next.
   */
  void UpdateOutOfCoreBuild(vtkRenderer* ren);

  ///@{
  /**
   * Out-of-core statistics of the last frame.
   */
  size_t GetOutOfCoreResidentBytes() const { return this->OutOfCoreResidentBytes; }
  int GetOutOfCoreNumberOfResidentBricks() const
  {
    return static_cast<int>(this->OutOfCoreBricks.size());
  }
  int GetOutOfCoreNumberOfDrawnBricks() const
  {
    return static_cast<int>(this->SortedVolumeBlocks.size());
  }
  size_t GetOutOfCoreUploadedBytes() const { return this->OutOfCoreUploadedBytes; }
  bool GetOutOfCoreBudgetLimited() const { return this->OutOfCoreBudgetLimited; }
  /**
   * Levels of the bricks drawn (0: full resolution, L: 2^L level-0 voxels per
   * voxel along the reduced axes), -1 when none was drawn: the finest and the
   * coarsest, and the number of bricks of each level.
   */
  int GetOutOfCoreFinestDrawnLevel() const { return this->OutOfCoreFinestDrawnLevel; }
  int GetOutOfCoreCoarsestDrawnLevel() const { return this->OutOfCoreCoarsestDrawnLevel; }
  const std::vector<int>& GetOutOfCoreDrawnBricksPerLevel() const
  {
    return this->OutOfCoreDrawnBricksPerLevel;
  }
  vtkVolumeBrickPyramid* GetBrickPyramid();
  ///@}

  /**
   * Get the scale and bias values given a VTK scalar type and a finite range.
   * The scale and bias values computed using this method can be useful for
   * custom shader code. For example, when looking up color values through the
   * transfer function texture, the scalar value must be scaled and offset.
   */
  static void GetScaleAndBias(int scalarType, float* scalarRange, float& scale, float& bias);
  vtkDataArray* GetLoadedScalars();

  bool HandleLargeDataTypes;
  float Scale[4];
  float Bias[4];
  float ScalarRange[4][2];
  float CellSpacing[3];
  int InterpolationType;
  vtkTimeStamp UploadTime;

  int IsCellData = 0;
  vtkNew<vtkMatrix4x4> CellToPointMatrix;
  float AdjustedTexMin[4];
  float AdjustedTexMax[4];

  vtkSmartPointer<vtkTextureObject> CoordsTex;

  int CoordsTexSizes[3];
  float CoordsScale[3];
  float CoordsBias[3];

  vtkSmartPointer<vtkTextureObject> BlankingTex;

  /**
   * Whether the volume is drawn as several blocks (partitions, streaming or
   * out-of-core bricks), whose rays share one sample grid (see
   * vtkvolume::BaseInit).
   */
  bool GetDrawnInBlocks() const { return this->OutOfCoreActive || this->StreamBlocks; }

  ///@{
  /**
   * Box of the whole loaded dataset, where the sample grid of each ray starts
   * when the volume is drawn in blocks: GetRayGridDataToBox() maps dataset
   * coordinates to box coordinates (row-major 4x4), in which the box is
   * GetRayGridBox() (min, max per axis). For images, box coordinates are
   * structured indices, so that the box is exact for oriented images too.
   */
  const double* GetRayGridDataToBox() const { return this->RayGridDataToBox; }
  void GetRayGridBox(double box[6]) const
  {
    std::copy(this->RayGridBox, this->RayGridBox + 6, box);
  }
  ///@}

protected:
  vtkVolumeTexture();
  ~vtkVolumeTexture() override;

private:
  vtkVolumeTexture(const vtkVolumeTexture&) = delete;
  void operator=(const vtkVolumeTexture&) = delete;

  /**
   * Load an image block as defined in volBlock into GPU memory.
   * Requires an active OpenGL context.
   */
  bool LoadTexture(int interpolation, VolumeBlock* volBlock);

  /**
   * Divide the image data in NxMxO user-defined blocks.
   */
  void SplitVolume(vtkImageData* imageData, Size3 const& part);

  void CreateBlocks(unsigned int format, unsigned int internalFormat, int type);

  void AdjustExtentForCell(Size6& extent);
  Size3 ComputeBlockSize(int* extent);

  /**
   * Defines OpenGL's texture type, format and internal format based on the
   * vtkDataArray type (scalarType) and the number of array components.
   */
  void SelectTextureFormat(unsigned int& format, unsigned int& internalFormat, int& type,
    int scalarType, int noOfComponents);

  /**
   * Clean-up any acquired host side resources (image blocks, etc.).
   */
  void ClearBlocks();

  /**
   * Computes loaded bounds in data-coordinates.
   */
  // can be combined into one call
  void ComputeBounds(VolumeBlock* block);
  void UpdateTextureToDataMatrix(VolumeBlock* block);

  /**
   *  Compute transformation from cell texture-coordinates to point texture-coords
   *  (CTP). Cell data maps correctly to OpenGL cells, point data does not (VTK
   *  defines points at the cell corners). To set the point data in the center of the
   *  OpenGL texels, a translation of 0.5 texels is applied, and the range is rescaled
   *  to the point range.
   *
   *  delta = TextureExtentsMax - TextureExtentsMin;
   *  min   = vec3(0.5) / delta;
   *  max   = (delta - vec3(0.5)) / delta;
   *  range = max - min
   *
   *  CTP = translation * Scale
   *  CTP = range.x,        0,        0,  min.x
   *              0,  range.y,        0,  min.y
   *              0,        0,  range.z,  min.z
   *              0,        0,        0,    1.0
   */
  void ComputeCellToPointMatrix(VolumeBlock* block, const int extents[6]);

  /**
   * Make the texture coordinate mapping of a block the current one.
   */
  void ApplyBlockTextureMapping(VolumeBlock* block);

  ///@{
  /**
   * @brief Helper functions to catch potential issues when doing GPU
   * texture allocations.
   *
   * They make use of the available OpenGL mechanisms to try to detect whether
   * a volume would not fit in the GPU (due to MAX_TEXTURE_SIZE limitations,
   * memory availability, etc.).
   */
  bool AreDimensionsValid(vtkTextureObject* texture, int width, int height, int depth);

  bool SafeLoadTexture(vtkTextureObject* texture, int width, int height, int depth, int numComps,
    int dataType, void* dataPtr);
  ///@}

  void UpdateInterpolationType(int interpolation);
  void SetInterpolation(int interpolation);

  bool LoadVolumeOutOfCore(
    vtkRenderer* ren, vtkDataSet* data, vtkDataArray* scalars, int interpolation);
  void UpdateOutOfCore(vtkRenderer* ren, vtkMatrix4x4* volumeMat);
  void FinishOutOfCoreLoad(vtkOpenGLRenderWindow* context);
  struct OutOfCoreBuildJob;
  struct OutOfCoreRegistry;
  static OutOfCoreRegistry& GetOutOfCoreRegistry();
  // Build the levels for the current settings, or join the build of another
  // texture for the same data.
  void StartOutOfCoreBuild(vtkImageData* image, vtkDataArray* scalars);
  // The build of another texture for the same data (the registry is locked).
  std::shared_ptr<OutOfCoreBuildJob> FindOutOfCoreBuild(
    OutOfCoreRegistry& registry, vtkImageData* image, vtkDataArray* scalars) const;
  void CancelOutOfCoreBuild();
  // Use the levels of a finished build.
  void SetOutOfCoreTree(std::shared_ptr<OutOfCoreBuildJob> job, vtkOpenGLRenderWindow* context);
  // Tell the other textures how much memory this one uses, the share it was
  // rendered with, and whether it waits for memory of theirs. Asks the ones
  // that have to adapt to it for a render.
  void UpdateOutOfCoreMemoryUse(size_t share = 0, bool waiting = false);
  // The GPU refused a brick: keep the volumes within what it holds. True if
  // other textures will give memory back to this one.
  bool LearnOutOfCoreMemoryLimit();
  // Take a finished tree, or start a build for a new reduction. Called at the
  // start of a frame only (UpdateOutOfCoreBuild).
  void PollOutOfCoreBuild(vtkOpenGLRenderWindow* context);
  /**
   * Whether the levels of a build are those of the data and the settings. With
   * anyReduction, a different reduction is accepted (same data).
   */
  bool IsOutOfCoreBuildCurrent(const OutOfCoreBuildJob& job, vtkImageData* image,
    vtkDataArray* scalars, bool anyReduction = false) const;
  /**
   * Block drawing the box of brick regionId from the texture of brick
   * textureId (regionId or one of its ancestors).
   */
  VolumeBlock* CreateOutOfCoreBlock(int regionId, int textureId, vtkTextureObject* texture);
  void ReleaseOutOfCoreBricks(vtkWindow* win);

  struct OutOfCoreBrick
  {
    vtkSmartPointer<vtkTextureObject> Texture;
    std::unique_ptr<VolumeBlock> Block;
    // Boxes of descendants drawn from this texture, by brick id.
    std::unordered_map<int, std::unique_ptr<VolumeBlock>> SubBlocks;
    size_t Bytes = 0;
    std::uint64_t LastUsedFrame = 0;
  };

  bool OutOfCore = false;
  bool OutOfCoreActive = false;
  vtkSmartPointer<vtkVolumeBrickPyramid> Pyramid;
  std::shared_ptr<OutOfCoreBuildJob> OutOfCoreTree;  // the build that made Pyramid
  std::shared_ptr<OutOfCoreBuildJob> OutOfCoreBuild; // the build running
  vtkMTimeType OutOfCoreInputMTime = 0;
  vtkMTimeType OutOfCoreLoadedMTime = 0; // of the data loaded
  std::unordered_map<int, OutOfCoreBrick> OutOfCoreBricks;
  int OutOfCoreFinestDrawnLevel = -1;
  int OutOfCoreCoarsestDrawnLevel = -1;
  std::vector<int> OutOfCoreDrawnBricksPerLevel;
  std::function<bool(double, double)> OutOfCoreVisibility;
  std::vector<double> OutOfCoreClippingPlanes; // origin and normal, world coordinates
  size_t OutOfCoreMemoryBudget = size_t(1) << 30;
  // what remained of this texture alone when the GPU refused a brick, while
  // GetOutOfCoreMemoryLimit() holds
  size_t OutOfCoreRefusedBytes = std::numeric_limits<size_t>::max();
  size_t InCoreBytes = 0;
  std::function<void()> OutOfCoreRenderRequest;
  size_t OutOfCoreHostMemoryLimit = 0;
  bool OutOfCoreBuildFailed = false;
  bool OutOfCoreCopyFailed = false;
  size_t OutOfCoreUploadBytesPerFrame = size_t(128) << 20;
  double OutOfCoreMaximumScreenSpaceError = 1.0;
  size_t OutOfCoreResidentBytes = 0;
  size_t OutOfCoreUploadedBytes = 0;
  std::uint64_t OutOfCoreFrame = 0;
  bool OutOfCoreRefinementPending = false;
  bool OutOfCoreBudgetLimited = false;
  // formats of one- and two-component brick textures of level 0 and of
  // levels that are not stored as half floats
  unsigned int OutOfCoreFormat = 0;
  unsigned int OutOfCoreInternalFormat = 0;
  unsigned int OutOfCoreFormat2 = 0;
  unsigned int OutOfCoreInternalFormat2 = 0;
  int OutOfCoreDataType = 0;
  int OutOfCoreReduction = 0;
  // structure (extent, origin, spacing, direction) of the volume loaded
  vtkNew<vtkImageData> OutOfCoreStructure;
  vtkWindow* OutOfCoreWindow = nullptr;
  int OutOfCoreBrickSize = 128;

  //----------------------------------------------------------------------------
  vtkTimeStamp UpdateTime;

  vtkSmartPointer<vtkTextureObject> Texture;
  std::vector<vtkDataSet*> ImageDataBlocks;
  std::map<vtkDataSet*, VolumeBlock*> ImageDataBlockMap;
  std::vector<VolumeBlock*> SortedVolumeBlocks;
  size_t CurrentBlockIdx;
  bool StreamBlocks;

  std::vector<Size3> TextureSizes;
  Size6 FullExtent;
  double RayGridDataToBox[16] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
  double RayGridBox[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
  void ComputeRayGridBox(vtkDataSet* data, int isCell);
  Size3 FullSize;
  Size3 Partitions;

  vtkDataArray* Scalars;
};

VTK_ABI_NAMESPACE_END
#endif // vtkVolumeTexture_h
