// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause
/**
 * @class vtkOpenGLGPUVolumeRayCastMapper
 * @brief OpenGL implementation of volume rendering through ray-casting.
 *
 * @section multi Multiple Inputs

 * When multiple inputs are rendered simultaneously, it is possible to
 * composite overlapping areas correctly. Inputs are connected directly to
 * the mapper and their parameters (transfer functions, transformations, etc.)
 * are specified through standard vtkVolume instances. These vtkVolume
 * instances are to be registered in a special vtkProp3D, vtkMultiVolume.
 *
 * Structures related to a particular active input are stored in a helper
 * class (vtkVolumeInputHelper) and helper structures are kept in a
 * port-referenced map (VolumeInputMap). The order of the inputs in the
 * map is important as it defines the order in which parameters are
 * bound to uniform variables (transformation matrices, bias, scale and every
 * other required rendering parameter).
 *
 * A separate code path is used when rendering multiple-inputs in order to
 * facilitate the co-existance of these two modes (single/multiple), due to
 * current feature incompatibilities with multiple inputs (e.g. texture-streaming,
 * cropping, etc.).
 *
 * @note A limited set of the mapper features are currently supported for
 * multiple inputs:
 *
 * - Blending
 *   - Composite (front-to-back)
 *
 * - Transfer functions (defined separately for per input)
 *   - 1D color
 *   - 1D scalar opacity
 *   - 1D gradient magnitude opacity
 *   - 2D scalar-gradient magnitude
 *
 * - Point and cell data
 *   - With the limitation that all of the inputs are assumed to share the same
 *     name/id.
 *
 * - Inputs
 *   - 1-component inputs with vtkVolumeProperty::IndependentComponentsOn()
 *   - 4-component inputs with vtkVolumeProperty::IndependentComponentsOff()
 *
 * @sa vtkGPUVolumeRayCastMapper vtkVolumeInputHelper vtkVolumeTexture
 * vtkMultiVolume
 *
 */

#ifndef vtkOpenGLGPUVolumeRayCastMapper_h
#define vtkOpenGLGPUVolumeRayCastMapper_h
#include <map> // For methods

#include "vtkGPUVolumeRayCastMapper.h"
#include "vtkNew.h"                          // For vtkNew
#include "vtkRenderingVolumeOpenGL2Module.h" // For export macro
#include "vtkShader.h"                       // For methods
#include "vtkSmartPointer.h"                 // For smartptr
#include "vtkWrappingHints.h"                // For VTK_MARSHALAUTO

VTK_ABI_NAMESPACE_BEGIN
class vtkGenericOpenGLResourceFreeCallback;
class vtkImplicitFunction;
class vtkOpenGLCamera;
class vtkOpenGLTransferFunctions2D;
class vtkOpenGLVolumeGradientOpacityTables;
class vtkOpenGLVolumeOpacityTables;
class vtkOpenGLVolumeRGBTables;
class vtkShaderProgram;
class vtkTextureObject;
class vtkVolume;
class vtkVolumeInputHelper;
class vtkVolumeTexture;
class vtkOpenGLShaderProperty;

class VTKRENDERINGVOLUMEOPENGL2_EXPORT VTK_MARSHALAUTO vtkOpenGLGPUVolumeRayCastMapper
  : public vtkGPUVolumeRayCastMapper
{
public:
  static vtkOpenGLGPUVolumeRayCastMapper* New();

  enum Passes
  {
    RenderPass = 0,
    DepthPass = 1
  };

  vtkTypeMacro(vtkOpenGLGPUVolumeRayCastMapper, vtkGPUVolumeRayCastMapper);
  void PrintSelf(ostream& os, vtkIndent indent) override;

  // Description:
  // Low level API to enable access to depth texture in
  // RenderToTexture mode. It will return either nullptr if
  // RenderToImage was never turned on or texture captured
  // the last time RenderToImage was on.
  vtkTextureObject* GetDepthTexture();

  // Description:
  // Low level API to enable access to color texture in
  // RenderToTexture mode. It will return either nullptr if
  // RenderToImage was never turned on or texture captured
  // the last time RenderToImage was on.
  vtkTextureObject* GetColorTexture();

  // Description:
  // Low level API to export the depth texture as vtkImageData in
  // RenderToImage mode.
  void GetDepthImage(vtkImageData* im) override;

  // Description:
  // Low level API to export the color texture as vtkImageData in
  // RenderToImage mode.
  void GetColorImage(vtkImageData* im) override;

  // Description:
  // Mapper can have multiple passes and internally it will set
  // the state. The state can not be set externally explicitly
  // but can be set indirectly depending on the options set by
  // the user.
  vtkGetMacro(CurrentPass, int);

  // Sets a depth texture for this mapper to use
  // This allows many mappers to use the same
  // texture reducing GPU usage. If this is set
  // the standard depth texture code is skipped
  // The depth texture should be activated
  // and deactivated outside of this class
  void SetSharedDepthTexture(vtkTextureObject* nt);

  /**
   * Set a fixed number of partitions in which to split the volume
   * during rendering. This will force by-block rendering without
   * trying to compute an optimum number of partitions.
   */
  void SetPartitions(unsigned short x, unsigned short y, unsigned short z);

  enum OutOfCoreModes
  {
    OutOfCoreOff = 0,
    OutOfCoreOn = 1,
    OutOfCoreAuto = 2
  };

  ///@{
  /**
   * Out-of-core rendering, for volumes larger than the GPU memory. The image
   * stays in CPU memory as a multi-resolution brick tree; each frame only the
   * bricks needed for the view are drawn, at the resolution the screen can
   * show, and bricks stay on the GPU within a memory budget of
   * GetGPUMemoryInBytes() * MaxMemoryFraction (1 GiB * MaxMemoryFraction
   * when the GPU memory is unknown). See vtkVolumeTexture.
   *
   * - OutOfCoreOff: never (default).
   * - OutOfCoreOn: whenever the input is supported.
   * - OutOfCoreAuto: when the input is supported and its texture would not fit
   *   in the largest 3D texture of the GPU, or in the memory budget together
   *   with the other volumes on the GPU (of all the views of the
   *   application), or when the GPU refuses it. With unknown GPU memory, the
   *   memory budget is not checked.
   *
   * Supported input: single-component point data of a vtkImageData, without
   * mask, 2D transfer function Y-axis array or vtkMultiVolume. Composite
   * blending skips bricks that the scalar opacity function makes fully
   * transparent. Other blend modes draw all bricks; their results across
   * brick borders are approximate, as in partitioned rendering.
   *
   * The brick tree is built in a worker thread when the data changes (1.5 to 4
   * seconds per GiB on four cores): nothing is drawn until it is done.
   *
   * When a frame is drawn with coarser bricks than selected because some
   * were not uploaded yet, or while the tree is built, the mapper invokes
   * vtkCommand::UpdateDataEvent after rendering: schedule another render
   * (do not render from the observer). It invokes it also during the render
   * of another mapper, when the part of the GPU memory for this one changes.
   */
  vtkSetClampMacro(OutOfCoreMode, int, OutOfCoreOff, OutOfCoreAuto);
  vtkGetMacro(OutOfCoreMode, int);
  ///@}

  ///@{
  /**
   * Voxels per brick and axis in out-of-core rendering. Default is 128.
   */
  vtkSetClampMacro(OutOfCoreBrickSize, int, 16, 1024);
  vtkGetMacro(OutOfCoreBrickSize, int);
  ///@}

  ///@{
  /**
   * Bytes uploaded to the GPU per frame in out-of-core rendering; 0 for no
   * limit. Default is 128 MiB.
   */
  vtkSetClampMacro(OutOfCoreUploadBytesPerFrame, vtkIdType, 0, VTK_ID_MAX);
  vtkGetMacro(OutOfCoreUploadBytesPerFrame, vtkIdType);
  ///@}

  ///@{
  /**
   * Largest projected size of a voxel, in pixels, in out-of-core rendering.
   * Larger values draw coarser bricks. It is multiplied by the image sample
   * distance. Default is 1.
   */
  vtkSetClampMacro(OutOfCoreMaximumScreenSpaceError, double, 0.1, 1000.0);
  vtkGetMacro(OutOfCoreMaximumScreenSpaceError, double);
  ///@}

  /**
   * GPU memory in bytes used by out-of-core rendering and GetReductionRatio():
   * MaxMemoryInBytes, or when MaxMemoryInBytes is 0, the memory the driver
   * reports (vtkOpenGLRenderWindow::GetGPUMemoryInBytes(), and DXGI on
   * Windows), read at the first render in a window. 0 when unknown or before
   * the first render.
   */
  vtkIdType GetGPUMemoryInBytes();

  /**
   * Whether the last render used out-of-core rendering.
   */
  bool GetOutOfCoreActive();

  /**
   * Whether the last render drew coarser bricks than selected, because some
   * were not uploaded yet, or nothing because the brick tree is being built.
   */
  bool GetOutOfCoreRefinementPending();

  ///@{
  /**
   * Whether the brick tree is being built, and the fraction done (1 when not
   * building), for progress feedback in applications.
   */
  bool GetOutOfCoreBuilding();
  double GetOutOfCoreBuildProgress();
  ///@}

  /**
   * Whether the brick tree could not be built, because it did not fit in the
   * host memory: the volume is not drawn (or is drawn with the levels built
   * before for another blend mode). It is built again when the data, the brick
   * size or the blend mode changes.
   */
  bool GetOutOfCoreBuildFailed();

  ///@{
  /**
   * Levels of the bricks drawn by the last render out of core, for feedback
   * in applications (the resolution shown): 0 is the full resolution, level L
   * has 2^L voxels of the input per voxel along the axes it reduces. The
   * finest and the coarsest level drawn; -1 when the last render was not out
   * of core or drew no brick. Zooming in draws finer levels
   * (OutOfCoreMaximumScreenSpaceError).
   */
  int GetOutOfCoreFinestDrawnLevel();
  int GetOutOfCoreCoarsestDrawnLevel();
  ///@}

  /**
   * Whether the shader looks up the transfer functions of the coarse bricks
   * of out-of-core rendering with their deviation (composite blending with
   * 1D transfer functions; see vtkVolumeBrickPyramid).
   */
  bool GetOutOfCoreDeviationLookup();

  /**
   * Whether the maximum (or minimum) intensity projection of a volume drawn
   * in blocks keeps, per pixel, the extremum over all the blocks a ray
   * crosses, as rendering the volume in one block does.
   *
   * Each block ray casts its own segment of the ray. Blending the colors of
   * the segments, as composite rendering does, is not a maximum: where two
   * segments are bright, the over operator makes the pixel brighter than the
   * color of the brightest sample. Instead the blocks are drawn into an
   * offscreen buffer whose depth test keeps the fragment of the block with
   * the largest (smallest) sample: the shader writes the sample to the
   * fragment depth. The buffer is then blended over the scene once.
   *
   * Used for volumes drawn in blocks (out-of-core rendering and volumes
   * larger than the largest texture), with one component or dependent
   * components, outside of picking, render to image, depth peeling and the
   * depth mask override, which keep blending the blocks.
   */
  bool GetExactBlockExtremum();

  /**
   * The volume texture of the first input, for out-of-core statistics.
   * nullptr before the first render.
   */
  vtkVolumeTexture* GetVolumeTexture();

  /**
   *  Load the volume texture into GPU memory.  Actual loading occurs
   *  in vtkVolumeTexture::LoadVolume.  The mapper by default loads data
   *  lazily (at render time), so it is most commonly not necessary to call
   *  this function.  This method is only exposed in order to support on-site
   *  loading which is useful in cases where the user needs to know a-priori
   *  whether loading will succeed or not.
   */
  bool PreLoadData(vtkRenderer* ren, vtkVolume* vol);

  // Description:
  // Delete OpenGL objects.
  // \post done: this->OpenGLObjectsCreated==0
  void ReleaseGraphicsResources(vtkWindow* window) override;

protected:
  vtkOpenGLGPUVolumeRayCastMapper();
  ~vtkOpenGLGPUVolumeRayCastMapper() override;

  int OutOfCoreMode = OutOfCoreOff;
  int OutOfCoreBrickSize = 128;
  vtkIdType OutOfCoreUploadBytesPerFrame = vtkIdType(128) << 20;
  double OutOfCoreMaximumScreenSpaceError = 1.0;

  vtkGenericOpenGLResourceFreeCallback* ResourceCallback;

  // Description:
  // Build vertex and fragment shader for the volume rendering
  void BuildDepthPassShader(
    vtkRenderer* ren, vtkVolume* vol, int noOfComponents, int independentComponents);

  // Description:
  // Build vertex and fragment shader for the volume rendering
  void BuildShader(vtkRenderer* ren);

  // TODO Take these out as these are no longer needed
  // Methods called by the AMR Volume Mapper.
  void PreRender(vtkRenderer* vtkNotUsed(ren), vtkVolume* vtkNotUsed(vol),
    double vtkNotUsed(datasetBounds)[6], double vtkNotUsed(scalarRange)[2],
    int vtkNotUsed(noOfComponents), unsigned int vtkNotUsed(numberOfLevels)) override
  {
  }

  // \pre input is up-to-date
  void RenderBlock(vtkRenderer* vtkNotUsed(ren), vtkVolume* vtkNotUsed(vol),
    unsigned int vtkNotUsed(level)) override
  {
  }

  void PostRender(vtkRenderer* vtkNotUsed(ren), int vtkNotUsed(noOfComponents)) override {}

  // Description:
  // Rendering volume on GPU
  void GPURender(vtkRenderer* ren, vtkVolume* vol) override;

  // Description:
  // Method that performs the actual rendering given a volume and a shader
  void DoGPURender(vtkRenderer* ren, vtkOpenGLCamera* cam, vtkShaderProgram* shaderProgram,
    vtkOpenGLShaderProperty* shaderProperty);

  // Description:
  // Update the reduction factor of the render viewport (this->ReductionFactor)
  // according to the time spent in seconds to render the previous frame
  // (this->TimeToDraw) and a time in seconds allocated to render the next
  // frame (allocatedTime).
  // \pre valid_current_reduction_range: this->ReductionFactor>0.0 && this->ReductionFactor<=1.0
  // \pre positive_TimeToDraw: this->TimeToDraw>=0.0
  // \pre positive_time: allocatedTime>0
  // \post valid_new_reduction_range: this->ReductionFactor>0.0 && this->ReductionFactor<=1.0
  void ComputeReductionFactor(double allocatedTime);

  // Description:
  // Returns a reduction ratio for each dimension
  // This ratio is computed from MaxMemoryInBytes and MaxMemoryFraction so that the total
  // memory usage of the resampled image, by the returned ratio, does not exceed
  // `MaxMemoryInBytes * MaxMemoryFraction`
  // \pre input is up-to-date
  // \post Aspect ratio of image is always kept
  // - for a 1D image `ratio[1] == ratio[2] == 1`
  // - for a 2D image `ratio[0] == ratio[1]` and `ratio[2] == 1`
  // - for a 3D image `ratio[0] == ratio[1] == ratio[2]`
  void GetReductionRatio(double* ratio) override;

  // Description:
  // Empty implementation.
  int IsRenderSupported(
    vtkRenderWindow* vtkNotUsed(window), vtkVolumeProperty* vtkNotUsed(property)) override
  {
    return 1;
  }

  ///@{
  /**
   *  \brief vtkOpenGLRenderPass API
   */
  vtkMTimeType GetRenderPassStageMTime(vtkVolume* vol);

  /**
   * Create the basic shader template strings before substitutions
   */
  void GetShaderTemplate(
    std::map<vtkShader::Type, vtkShader*>& shaders, vtkOpenGLShaderProperty* p);

  /**
   * Perform string replacements on the shader templates
   */
  void ReplaceShaderValues(
    std::map<vtkShader::Type, vtkShader*>& shaders, vtkRenderer* ren, vtkVolume* vol, int numComps);

  /**
   *  RenderPass string replacements on shader templates called from
   *  ReplaceShaderValues.
   */
  void ReplaceShaderCustomUniforms(
    std::map<vtkShader::Type, vtkShader*>& shaders, vtkOpenGLShaderProperty* p);
  void ReplaceShaderBase(
    std::map<vtkShader::Type, vtkShader*>& shaders, vtkRenderer* ren, vtkVolume* vol, int numComps);
  void ReplaceShaderTermination(
    std::map<vtkShader::Type, vtkShader*>& shaders, vtkRenderer* ren, vtkVolume* vol, int numComps);
  void ReplaceShaderShading(
    std::map<vtkShader::Type, vtkShader*>& shaders, vtkRenderer* ren, vtkVolume* vol, int numComps);
  void ReplaceShaderCompute(
    std::map<vtkShader::Type, vtkShader*>& shaders, vtkRenderer* ren, vtkVolume* vol, int numComps);
  void ReplaceShaderCropping(
    std::map<vtkShader::Type, vtkShader*>& shaders, vtkRenderer* ren, vtkVolume* vol, int numComps);
  void ReplaceShaderClipping(
    std::map<vtkShader::Type, vtkShader*>& shaders, vtkRenderer* ren, vtkVolume* vol, int numComps);
  void ReplaceShaderMasking(
    std::map<vtkShader::Type, vtkShader*>& shaders, vtkRenderer* ren, vtkVolume* vol, int numComps);
  void ReplaceShaderPicking(
    std::map<vtkShader::Type, vtkShader*>& shaders, vtkRenderer* ren, vtkVolume* vol, int numComps);
  void ReplaceShaderRTT(
    std::map<vtkShader::Type, vtkShader*>& shaders, vtkRenderer* ren, vtkVolume* vol, int numComps);
  void ReplaceShaderRenderPass(
    std::map<vtkShader::Type, vtkShader*>& shaders, vtkVolume* vol, bool prePass);

  /**
   *  Update parameters from RenderPass
   */
  void SetShaderParametersRenderPass();

  /**
   *  Caches the vtkOpenGLRenderPass::RenderPasses() information.
   *  Note: Do not dereference the pointers held by this object. There is no
   *  guarantee that they are still valid!
   */
  vtkNew<vtkInformation> LastRenderPassInfo;
  ///@}

  double ReductionFactor;
  int CurrentPass;

public:
  using VolumeInput = vtkVolumeInputHelper;
  using VolumeInputMap = std::map<int, vtkVolumeInputHelper>;
  VolumeInputMap AssembledInputs;

private:
  class vtkInternal;
  vtkInternal* Impl;

  friend class vtkVolumeTexture;

  vtkOpenGLGPUVolumeRayCastMapper(const vtkOpenGLGPUVolumeRayCastMapper&) = delete;
  void operator=(const vtkOpenGLGPUVolumeRayCastMapper&) = delete;
};

VTK_ABI_NAMESPACE_END
#endif // vtkOpenGLGPUVolumeRayCastMapper_h
