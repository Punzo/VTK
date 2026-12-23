// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>
#include <vector>

#include "vtkBlockSortHelper.h"
#include "vtkCamera.h"
#include "vtkDataArray.h"
#include "vtkDataArrayRange.h"
#include "vtkFloatArray.h"
#include "vtkImageData.h"
#include "vtkMath.h"
#include "vtkMatrix3x3.h"
#include "vtkMatrix4x4.h"
#include "vtkNew.h"
#include "vtkOpenGLRenderWindow.h"
#include "vtkOpenGLState.h"
#include "vtkPlane.h"
#include "vtkPlaneCollection.h"
#include "vtkPointData.h"
#include "vtkRectilinearGrid.h"
#include "vtkRenderer.h"
#include "vtkSMPTools.h"
#include "vtkTextureObject.h"
#include "vtkUniformGrid.h"
#include "vtkUnsignedCharArray.h"
#include "vtkVolumeBrickPyramid.h"
#include "vtkVolumeProperty.h"
#include "vtkVolumeTexture.h"
#include "vtk_glad.h"

VTK_ABI_NAMESPACE_BEGIN
vtkVolumeTexture::vtkVolumeTexture()
  : HandleLargeDataTypes(false)
  , InterpolationType(vtkTextureObject::Linear)
  , Texture(nullptr)
  , CurrentBlockIdx(0)
  , StreamBlocks(false)
  , Scalars(nullptr)
{
  this->Partitions[0] = this->Partitions[1] = this->Partitions[2] = 1;

  this->ScalarRange[0][0] = this->ScalarRange[0][1] = 0.f;
  this->ScalarRange[1][0] = this->ScalarRange[1][1] = 0.f;
  this->ScalarRange[2][0] = this->ScalarRange[2][1] = 0.f;
  this->ScalarRange[3][0] = this->ScalarRange[3][1] = 0.f;

  this->Scale[0] = 1.0f;
  this->Bias[0] = 0.0f;
  this->Scale[1] = 1.0f;
  this->Bias[1] = 0.0f;
  this->Scale[2] = 1.0f;
  this->Bias[2] = 0.0f;
  this->Scale[3] = 1.0f;
  this->Bias[3] = 0.0f;

  this->CellToPointMatrix->Identity();
  this->AdjustedTexMin[0] = this->AdjustedTexMin[1] = this->AdjustedTexMin[2] = 0.0f;
  this->AdjustedTexMin[3] = 1.0f;
  this->AdjustedTexMax[0] = this->AdjustedTexMax[1] = this->AdjustedTexMax[2] = 1.0f;
  this->AdjustedTexMax[3] = 1.0f;
}

//------------------------------------------------------------------------------
// Build of the brick tree in a worker thread. The job keeps the array and a
// copy of the image structure alive until the build ends, even if the textures
// or the input are deleted meanwhile. Several textures can wait for a job and
// draw its levels.
struct vtkVolumeTexture::OutOfCoreBuildJob
{
  vtkNew<vtkImageData> Structure;
  vtkSmartPointer<vtkDataArray> Scalars;
  vtkNew<vtkVolumeBrickPyramid> Pyramid;
  vtkTimeStamp StartTime;
  vtkMTimeType InputMTime = 0;
  std::atomic<bool> Finished{ false };
  bool Succeeded = false;
  std::thread Thread;
  int Waiting = 0; // textures waiting for the end (with the registry locked)
};

//------------------------------------------------------------------------------
// What the volume textures share: the builds, for as long as a texture uses
// them, and the memory of the GPU.
struct vtkVolumeTexture::OutOfCoreRegistry
{
  using Clock = std::chrono::steady_clock;
  static constexpr size_t NoLimit = std::numeric_limits<size_t>::max();

  // The memory a texture uses. That of a volume rendered in-core cannot be
  // reduced; the bricks of the others adapt to their share.
  struct MemoryUse
  {
    size_t InCore = 0;
    size_t Bricks = 0;
    size_t Budget = 0;    // of all the textures, as set on this one
    size_t Share = 0;     // of its last frame, or the one it was asked to adapt to
    bool Limited = false; // it would use more
    bool Waiting = false; // for memory the others must give back
    std::function<void()> RequestRender;
  };

  std::mutex Mutex;
  std::vector<std::weak_ptr<OutOfCoreBuildJob>> Jobs;
  std::map<const vtkVolumeTexture*, MemoryUse> Uses;

  // What the refusal of a texture by the GPU taught: the volumes keep within
  // this limit, of the budget it was learned with, until Expires. Then more
  // is tried again, since the memory may have been that of another
  // application; the delay doubles as long as the GPU refuses again.
  size_t Limit = NoLimit;
  size_t LimitBudget = 0;
  Clock::time_point LimitExpires;
  Clock::time_point LimitLifted;
  double RetryDelay = 10.0; // seconds
  double NextDelay = 0.0;

  size_t GetLimit(size_t budget)
  {
    if (this->Limit != NoLimit && Clock::now() >= this->LimitExpires)
    {
      this->Limit = NoLimit;
      this->LimitLifted = Clock::now();
    }
    return budget == this->LimitBudget ? this->Limit : NoLimit;
  }

  size_t GetUsedMemory() const
  {
    size_t bytes = 0;
    for (const auto& use : this->Uses)
    {
      bytes += use.second.InCore + use.second.Bricks;
    }
    return bytes;
  }

  void LearnLimit(size_t budget)
  {
    const size_t used = this->GetUsedMemory();
    const size_t previous = this->GetLimit(budget);
    if (previous == NoLimit)
    {
      const std::chrono::duration<double> sinceLifted = Clock::now() - this->LimitLifted;
      const bool again = this->NextDelay > 0.0 && sinceLifted.count() < this->NextDelay;
      this->NextDelay = again ? std::min(2.0 * this->NextDelay, 600.0) : this->RetryDelay;
      this->LimitExpires = Clock::now() +
        std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(this->NextDelay));
    }
    this->Limit = std::min(previous, used - used / 10);
    this->LimitBudget = budget;
  }

  // The bytes of bricks a texture may keep: what the others leave, and at
  // least the same part as each of the others rendered from bricks. Volumes
  // rendered in-core may leave nothing: a sixteenth is for a coarse picture.
  size_t GetShare(const vtkVolumeTexture* texture, size_t budget)
  {
    const size_t total = std::min(budget, this->GetLimit(budget));
    size_t inCore = 0;
    size_t bricks = 0;
    size_t textures = 1;
    for (const auto& use : this->Uses)
    {
      if (use.first != texture)
      {
        inCore += use.second.InCore;
        bricks += use.second.Bricks;
        textures += use.second.Bricks > 0 || use.second.Waiting;
      }
    }
    const size_t forBricks = total > inCore ? total - inCore : 0;
    const size_t left = forBricks > bricks ? forBricks - bricks : 0;
    return std::max({ left, forBricks / textures, total / 16 });
  }

  // Whether another texture keeps more bricks than its share
  bool IsAnotherAboveItsShare(const vtkVolumeTexture* texture)
  {
    for (const auto& use : this->Uses)
    {
      if (use.first != texture && use.second.Bricks > this->GetShare(use.first, use.second.Budget))
      {
        return true;
      }
    }
    return false;
  }
};

//------------------------------------------------------------------------------
vtkVolumeTexture::OutOfCoreRegistry& vtkVolumeTexture::GetOutOfCoreRegistry()
{
  // Never deleted: a texture can be deleted after the static objects.
  static OutOfCoreRegistry* registry = new OutOfCoreRegistry;
  return *registry;
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::SetOutOfCoreRetryDelay(double seconds)
{
  OutOfCoreRegistry& registry = vtkVolumeTexture::GetOutOfCoreRegistry();
  std::lock_guard<std::mutex> lock(registry.Mutex);
  registry.RetryDelay = std::max(seconds, 0.1);
  registry.NextDelay = 0.0;
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::UpdateOutOfCoreMemoryUse(size_t share, bool waiting)
{
  OutOfCoreRegistry& registry = vtkVolumeTexture::GetOutOfCoreRegistry();
  std::vector<std::function<void()>> requests;
  {
    std::lock_guard<std::mutex> lock(registry.Mutex);
    size_t before = 0;
    auto it = registry.Uses.find(this);
    if (it != registry.Uses.end())
    {
      before = it->second.InCore + it->second.Bricks;
    }
    const size_t now = this->InCoreBytes + this->OutOfCoreResidentBytes;
    if (now > 0 || waiting)
    {
      OutOfCoreRegistry::MemoryUse& use = registry.Uses[this];
      use.InCore = this->InCoreBytes;
      use.Bricks = this->OutOfCoreResidentBytes;
      use.Budget = this->OutOfCoreMemoryBudget;
      use.Share = share;
      use.Limited = this->OutOfCoreBudgetLimited;
      use.Waiting = waiting;
      use.RequestRender = this->OutOfCoreRenderRequest;
    }
    else if (it != registry.Uses.end())
    {
      registry.Uses.erase(it);
    }

    // The textures adapt to their share when they are rendered: ask it of
    // those that keep more, once, and, when this one gave memory back, of
    // those that wait for it or are limited. While this one still loads
    // bricks a little excess is tolerated, to ask a few times only.
    const bool loading = now > before && this->OutOfCoreRefinementPending && !waiting;
    for (auto& other : registry.Uses)
    {
      OutOfCoreRegistry::MemoryUse& use = other.second;
      if (other.first == this || !use.RequestRender || (use.Bricks == 0 && !use.Waiting))
      {
        continue;
      }
      const size_t otherShare = registry.GetShare(other.first, use.Budget);
      const size_t tolerance = loading ? use.Budget / 20 : 0;
      const bool above = use.Bricks > otherShare + tolerance && otherShare < use.Share;
      const bool more =
        now < before && (use.Waiting || (now == 0 && use.Limited && otherShare > use.Share));
      if (above || more)
      {
        use.Share = otherShare;
        use.Waiting = false;
        requests.push_back(use.RequestRender);
      }
    }
  }
  for (const auto& request : requests)
  {
    request();
  }
}

//------------------------------------------------------------------------------
bool vtkVolumeTexture::LearnOutOfCoreMemoryLimit()
{
  OutOfCoreRegistry& registry = vtkVolumeTexture::GetOutOfCoreRegistry();
  std::lock_guard<std::mutex> lock(registry.Mutex);
  OutOfCoreRegistry::MemoryUse& use = registry.Uses[this];
  use.Bricks = this->OutOfCoreResidentBytes;
  use.Waiting = true;
  const size_t budget = this->OutOfCoreMemoryBudget;
  const bool first = registry.GetLimit(budget) == OutOfCoreRegistry::NoLimit;
  if (registry.GetUsedMemory() == 0)
  {
    return false; // the memory is that of other applications
  }
  registry.LearnLimit(budget);
  if (first && registry.NextDelay == registry.RetryDelay) // not at every retry
  {
    vtkWarningMacro(<< "Out-of-core rendering: the GPU refused a brick texture with "
                    << registry.GetUsedMemory() << " bytes of volumes in use. They are kept within "
                    << registry.GetLimit(budget) << " bytes for " << registry.NextDelay
                    << " seconds.");
  }
  if (registry.IsAnotherAboveItsShare(this))
  {
    return true;
  }
  this->OutOfCoreRefusedBytes = this->OutOfCoreResidentBytes - this->OutOfCoreResidentBytes / 10;
  return false;
}

//------------------------------------------------------------------------------
size_t vtkVolumeTexture::GetOutOfCoreMemoryLimit() const
{
  OutOfCoreRegistry& registry = vtkVolumeTexture::GetOutOfCoreRegistry();
  std::lock_guard<std::mutex> lock(registry.Mutex);
  return registry.GetLimit(this->OutOfCoreMemoryBudget);
}

//------------------------------------------------------------------------------
size_t vtkVolumeTexture::GetOutOfCoreMemoryShare() const
{
  OutOfCoreRegistry& registry = vtkVolumeTexture::GetOutOfCoreRegistry();
  std::lock_guard<std::mutex> lock(registry.Mutex);
  const size_t share = registry.GetShare(this, this->OutOfCoreMemoryBudget);
  const bool limited = registry.GetLimit(this->OutOfCoreMemoryBudget) != OutOfCoreRegistry::NoLimit;
  return limited ? std::min(share, this->OutOfCoreRefusedBytes) : share;
}

//------------------------------------------------------------------------------
bool vtkVolumeTexture::GetFitsInCore(size_t bytes, size_t budget) const
{
  if (bytes > budget)
  {
    return false;
  }
  // The texture is there already: the bricks of the others adapt to it.
  if (this->InCoreBytes == bytes)
  {
    return true;
  }
  OutOfCoreRegistry& registry = vtkVolumeTexture::GetOutOfCoreRegistry();
  std::lock_guard<std::mutex> lock(registry.Mutex);
  size_t inCore = 0;
  size_t textures = 1;
  size_t withBricks = 0;
  for (const auto& use : registry.Uses)
  {
    if (use.first != this)
    {
      inCore += use.second.InCore;
      ++textures;
      withBricks += use.second.InCore == 0;
    }
  }
  // Each of the others rendered from bricks keeps its part.
  const size_t total = std::min(budget, registry.GetLimit(budget));
  return bytes + inCore + withBricks * (total / textures) <= total;
}

//------------------------------------------------------------------------------
vtkVolumeTexture::~vtkVolumeTexture()
{
  this->CancelOutOfCoreBuild();
  this->ClearBlocks();
  this->OutOfCoreResidentBytes = 0;
  this->InCoreBytes = 0;
  this->UpdateOutOfCoreMemoryUse();
}

//------------------------------------------------------------------------------
vtkStandardNewMacro(vtkVolumeTexture);

//------------------------------------------------------------------------------
void vtkVolumeTexture::ComputeRayGridBox(vtkDataSet* data, int isCell)
{
  vtkMatrix4x4::Identity(this->RayGridDataToBox);
  if (vtkImageData* image = vtkImageData::SafeDownCast(data))
  {
    // the drawn box covers the points, and the cells for cell data (see
    // ComputeBounds)
    const int* extent = image->GetExtent();
    for (int a = 0; a < 3; ++a)
    {
      this->RayGridBox[2 * a] = extent[2 * a];
      this->RayGridBox[2 * a + 1] = extent[2 * a + 1] + (isCell ? 1 : 0);
    }
    vtkMatrix4x4::DeepCopy(this->RayGridDataToBox, image->GetPhysicalToIndexMatrix());
  }
  else
  {
    // rectilinear grids are axis aligned
    data->GetBounds(this->RayGridBox);
  }
}

//------------------------------------------------------------------------------
bool vtkVolumeTexture::LoadVolume(
  vtkRenderer* ren, vtkDataSet* data, vtkDataArray* scalars, int isCell, int interpolation)
{
  this->ComputeRayGridBox(data, isCell);
  if (this->OutOfCore)
  {
    if (!vtkVolumeTexture::IsOutOfCoreSupported(data, scalars, isCell))
    {
      vtkErrorMacro(<< "Out-of-core rendering needs single-component point data of a "
                       "vtkImageData, at least 2 points along each axis.");
      return false;
    }
    return this->LoadVolumeOutOfCore(ren, data, scalars, interpolation);
  }
  if (this->OutOfCoreActive)
  {
    this->SortedVolumeBlocks.clear();
    this->ReleaseOutOfCoreBricks(ren->GetRenderWindow());
    this->CancelOutOfCoreBuild();
    this->Pyramid = nullptr;
    this->OutOfCoreTree = nullptr;
    this->OutOfCoreActive = false;
    this->Modified();
  }
  this->ClearBlocks();
  this->Scalars = scalars;
  this->IsCellData = isCell;
  this->InterpolationType = interpolation;
  vtkImageData* imData = vtkImageData::SafeDownCast(data);
  vtkRectilinearGrid* rGrid = vtkRectilinearGrid::SafeDownCast(data);
  if (imData)
  {
    imData->GetExtent(this->FullExtent.GetData());
  }
  else if (rGrid)
  {
    rGrid->GetExtent(this->FullExtent.GetData());
  }

  // Setup partition blocks
  if (this->Partitions[0] > 1 || this->Partitions[1] > 1 || this->Partitions[2] > 1)
  {
    // TODO: Partitions are only supported for image data input for now.
    if (!imData)
    {

      vtkErrorMacro(<< "Partitioning only supported for vtkImageData input right now!");
      return false;
    }
    this->SplitVolume(imData, this->Partitions);
    if (this->IsCellData == 1)
    {
      // As for a single block: the rows and the slices of the array have the
      // size of the cells, not of the points (see CreateBlocks). The blocks are
      // split from the extent of the points.
      this->AdjustExtentForCell(this->FullExtent);
    }
  }
  else // Single block
  {
    if (this->IsCellData == 1)
    {
      this->AdjustExtentForCell(this->FullExtent);
    }
    if (imData)
    {
      vtkImageData* singleBlock = nullptr;
      if (vtkUniformGrid* ugData = vtkUniformGrid::SafeDownCast(data))
      {
        singleBlock = vtkUniformGrid::New();
        singleBlock->ShallowCopy(ugData);
      }
      else
      {
        singleBlock = vtkImageData::New();
        singleBlock->ShallowCopy(imData);
      }
      singleBlock->SetExtent(this->FullExtent.GetData());
      this->ImageDataBlocks.push_back(singleBlock);
    }
    else if (rGrid)
    {
      vtkRectilinearGrid* singleBlock = vtkRectilinearGrid::New();
      singleBlock->ShallowCopy(rGrid);
      // Do not update the block extent at this time.
      // We need the full block extent in ComputeBounds later on.
      // Leaving the following commented line in as a reminder.
      // singleBlock->SetExtent(this->FullExtent.GetData());
      this->ImageDataBlocks.push_back(singleBlock);
    }
  }

  // Get default formats from vtkTextureObject
  if (!this->Texture)
  {
    this->Texture = vtkSmartPointer<vtkTextureObject>::New();
    this->Texture->SetContext(vtkOpenGLRenderWindow::SafeDownCast(ren->GetRenderWindow()));
  }
  if (rGrid)
  {
    if (!this->CoordsTex)
    {
      this->CoordsTex = vtkSmartPointer<vtkTextureObject>::New();
      this->CoordsTex->SetContext(vtkOpenGLRenderWindow::SafeDownCast(ren->GetRenderWindow()));
    }
  }
  if (data->GetPointGhostArray() || data->GetCellGhostArray())
  {
    this->BlankingTex = vtkSmartPointer<vtkTextureObject>::New();
    this->BlankingTex->SetContext(vtkOpenGLRenderWindow::SafeDownCast(ren->GetRenderWindow()));
  }

  int scalarType = this->Scalars->GetDataType();
  int noOfComponents = this->Scalars->GetNumberOfComponents();

  unsigned int format = this->Texture->GetDefaultFormat(scalarType, noOfComponents, false);
  unsigned int internalFormat =
    this->Texture->GetDefaultInternalFormat(scalarType, noOfComponents, false);
  int type = this->Texture->GetDefaultDataType(scalarType);

  // Resolve the appropriate texture format from the array properties
  this->SelectTextureFormat(format, internalFormat, type, scalarType, noOfComponents);
  this->CreateBlocks(format, internalFormat, type);

  // If there is a single block, load it right away since GetNextBlock() does not
  // load if streaming is disabled.
  bool success = true;
  if (this->ImageDataBlocks.size() == 1)
  {
    VolumeBlock* onlyBlock = this->SortedVolumeBlocks.at(0);
    success = this->LoadTexture(this->InterpolationType, onlyBlock);
  }

  // The memory it takes, for the volumes rendered out of core: that of the
  // largest block, since the blocks are streamed one after the other.
  size_t voxels = 0;
  for (const auto& block : this->ImageDataBlockMap)
  {
    const Size3& size = block.second->TextureSize;
    voxels = std::max(voxels, static_cast<size_t>(size[0]) * size[1] * size[2]);
  }
  this->InCoreBytes =
    success ? voxels * noOfComponents * vtkVolumeTexture::GetTextureBytesPerValue(scalarType) : 0;
  this->UpdateOutOfCoreMemoryUse();
  return success;
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::SetInterpolation(int interpolation)
{
  this->InterpolationType = interpolation;

  if (this->OutOfCoreActive)
  {
    for (auto& entry : this->OutOfCoreBricks)
    {
      entry.second.Texture->Activate();
      entry.second.Texture->SetMagnificationFilter(interpolation);
      entry.second.Texture->SetMinificationFilter(interpolation);
      entry.second.Texture->Deactivate();
    }
    return;
  }

  if (!this->StreamBlocks && this->Texture)
  {
    this->Texture->Activate();
    this->Texture->SetMagnificationFilter(interpolation);
    this->Texture->SetMinificationFilter(interpolation);
  }
}

//------------------------------------------------------------------------------
vtkVolumeTexture::VolumeBlock* vtkVolumeTexture::GetNextBlock()
{
  this->CurrentBlockIdx++;
  // All blocks were already rendered
  if (this->SortedVolumeBlocks.size() <= this->CurrentBlockIdx)
  {
    this->CurrentBlockIdx = 0;
    if (this->OutOfCoreActive && !this->SortedVolumeBlocks.empty())
    {
      this->ApplyBlockTextureMapping(this->SortedVolumeBlocks[0]);
    }
    return nullptr;
  }
  VolumeBlock* block = this->SortedVolumeBlocks[this->CurrentBlockIdx];

  if (this->OutOfCoreActive)
  {
    // Bricks are already on the GPU. Each block has its own box, so the
    // mapper must rebuild the bounding geometry: it does so when UploadTime is
    // newer than the geometry.
    this->ApplyBlockTextureMapping(block);
    this->UploadTime.Modified();
    return block;
  }

  // Load current block
  if (this->StreamBlocks)
  {
    this->LoadTexture(this->InterpolationType, block);
  }

  return block;
}

//------------------------------------------------------------------------------
vtkVolumeTexture::VolumeBlock* vtkVolumeTexture::GetCurrentBlock()
{
  // Out-of-core mode draws nothing when no brick is visible.
  if (this->CurrentBlockIdx >= this->SortedVolumeBlocks.size())
  {
    return nullptr;
  }
  return this->SortedVolumeBlocks[this->CurrentBlockIdx];
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::CreateBlocks(unsigned int format, unsigned int internalFormat, int type)
{
  // Pre compute array size
  this->FullSize[0] = this->FullExtent[1] - this->FullExtent[0] + 1;
  this->FullSize[1] = this->FullExtent[3] - this->FullExtent[2] + 1;
  this->FullSize[2] = this->FullExtent[5] - this->FullExtent[4] + 1;

  size_t const numBlocks = this->ImageDataBlocks.size();
  for (size_t i = 0; i < numBlocks; i++)
  {
    vtkDataSet* dataset = this->ImageDataBlocks.at(i);
    vtkImageData* imData = vtkImageData::SafeDownCast(dataset);
    vtkRectilinearGrid* rGrid = vtkRectilinearGrid::SafeDownCast(dataset);
    Size6 ext;
    if (imData)
    {
      imData->GetExtent(ext.GetData());
    }
    else if (rGrid)
    {
      rGrid->GetExtent(ext.GetData());
      if (this->IsCellData)
      {
        // The block extents for rectilinear grids were not overridden before. Hence, this
        // additional step of adjusting them here.
        this->AdjustExtentForCell(ext);
      }
    }
    Size3 const texSize = this->ComputeBlockSize(ext.GetData());
    VolumeBlock* block = new VolumeBlock(dataset, this->Texture, texSize);

    // Compute tuple index (array aligned in x -> Y -> Z)
    // index = z0 * Dx * Dy + y0 * Dx + x0
    block->TupleIndex =
      ext[4] * this->FullSize[0] * this->FullSize[1] + ext[2] * this->FullSize[0] + ext[0];

    this->ImageDataBlockMap[dataset] = block;
    this->ComputeBounds(block);
    this->UpdateTextureToDataMatrix(block);
    // Each block has its own texture, of its own size: its texels are mapped
    // with its own extent, not the full extent.
    this->ComputeCellToPointMatrix(block, ext.GetData());
  }

  // Format texture
  this->Texture->SetFormat(format);
  this->Texture->SetInternalFormat(internalFormat);
  this->Texture->SetDataType(type);

  // Sorting is skipped when handling a single block, so here the block vector
  // is initialized
  if (this->ImageDataBlocks.size() == 1)
  {
    this->SortedVolumeBlocks.push_back(this->ImageDataBlockMap[this->ImageDataBlocks.at(0)]);
  }
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::AdjustExtentForCell(Size6& extent)
{
  int i = 1;
  while (i < 6)
  {
    extent[i]--;
    i += 2;
  }
}

//------------------------------------------------------------------------------
vtkVolumeTexture::Size3 vtkVolumeTexture::ComputeBlockSize(int* extent)
{
  int i = 0;
  Size3 texSize;
  while (i < 3)
  {
    texSize[i] = extent[2 * i + 1] - extent[2 * i] + 1;
    ++i;
  }
  return texSize;
}

//------------------------------------------------------------------------------
bool vtkVolumeTexture::LoadTexture(int interpolation, VolumeBlock* volBlock)
{
  int const noOfComponents = this->Scalars->GetNumberOfComponents();
  int scalarType = this->Scalars->GetDataType();

  auto dataSet = volBlock->DataSet;
  auto imBlock = vtkImageData::SafeDownCast(dataSet);
  auto rgBlock = vtkRectilinearGrid::SafeDownCast(dataSet);
  int blockExt[6];
  if (imBlock)
  {
    imBlock->GetExtent(blockExt);
  }
  else if (rgBlock)
  {
    rgBlock->GetExtent(blockExt);
  }
  Size3 const& blockSize = volBlock->TextureSize;
  vtkTextureObject* texture = volBlock->TextureObject;
  vtkIdType const& tupleIdx = volBlock->TupleIndex;

  auto ostate = texture->GetContext()->GetState();

  bool success = true;
  if (!this->HandleLargeDataTypes)
  {
    // Adjust strides used by OpenGL to load the data (X and Y strides in case the
    // texture had to be split on those axis).
    bool const useXStride = blockSize[0] != this->FullSize[0];
    if (useXStride)
    {
      ostate->vtkglPixelStorei(GL_UNPACK_ROW_LENGTH, this->FullSize[0]);
    }

    bool const useYStride = blockSize[1] != this->FullSize[1];
    if (useYStride)
    {
      ostate->vtkglPixelStorei(GL_UNPACK_IMAGE_HEIGHT, this->FullSize[1]);
    }

    // Account for component offset
    // index = ( z0 * Dx * Dy + y0 * Dx + x0 ) * numComp
    vtkIdType const dataIdx = tupleIdx * noOfComponents;
    void* dataPtr = this->Scalars->GetVoidPointer(dataIdx);

    if (this->StreamBlocks)
    {
      success = texture->Create3DFromRaw(
        blockSize[0], blockSize[1], blockSize[2], noOfComponents, scalarType, dataPtr);
    }
    else
    {
      success = SafeLoadTexture(
        texture, blockSize[0], blockSize[1], blockSize[2], noOfComponents, scalarType, dataPtr);
    }
    texture->Activate();
    texture->SetWrapS(vtkTextureObject::ClampToEdge);
    texture->SetWrapT(vtkTextureObject::ClampToEdge);
    texture->SetWrapR(vtkTextureObject::ClampToEdge);
    texture->SetMagnificationFilter(interpolation);
    texture->SetMinificationFilter(interpolation);
    texture->SetBorderColor(0.0f, 0.0f, 0.0f, 0.0f);

    if (useXStride)
    {
      ostate->vtkglPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    }

    if (useYStride)
    {
      ostate->vtkglPixelStorei(GL_UNPACK_IMAGE_HEIGHT, 0);
    }
  }
  else // Handle 64-bit types
  {
    // 64-bit types are cast to float and then streamed slice by slice into
    // GPU memory. Assumes GL_ARB_texture_non_power_of_two is available.

    scalarType = VTK_FLOAT;
    if (this->StreamBlocks)
    {
      success = texture->Create3DFromRaw(
        blockSize[0], blockSize[1], blockSize[2], noOfComponents, scalarType, nullptr);
    }
    else
    {
      success = SafeLoadTexture(
        texture, blockSize[0], blockSize[1], blockSize[2], noOfComponents, scalarType, nullptr);
    }
    texture->Activate();
    texture->SetWrapS(vtkTextureObject::ClampToEdge);
    texture->SetWrapT(vtkTextureObject::ClampToEdge);
    texture->SetWrapR(vtkTextureObject::ClampToEdge);
    texture->SetMagnificationFilter(interpolation);
    texture->SetMinificationFilter(interpolation);
    texture->SetBorderColor(0.0f, 0.0f, 0.0f, 0.0f);

    vtkFloatArray* sliceArray = vtkFloatArray::New();
    sliceArray->SetNumberOfComponents(noOfComponents);
    sliceArray->SetNumberOfTuples(blockSize[0] * blockSize[1]);

    int k = 0;
    vtkIdType const kInc = this->FullSize[0] * this->FullSize[1];
    vtkIdType kOffset = tupleIdx;

    float* tupPtr = new float[noOfComponents];
    while (k < blockSize[2])
    {
      int j = 0;
      vtkIdType jOffset = 0;
      vtkIdType jDestOffset = 0;
      while (j < blockSize[1])
      {
        int i = 0;
        while (i < blockSize[0])
        {
          // Set components
          double* scalarPtr = this->Scalars->GetTuple(kOffset + jOffset + i);
          for (int n = 0; n < noOfComponents; ++n)
          {
            tupPtr[n] = scalarPtr[n] * this->Scale[n] + this->Bias[n];
          }

          sliceArray->SetTuple(jDestOffset + i, tupPtr);
          ++i;
        }

        ++j;
        jOffset += this->FullSize[0];
        jDestOffset += blockSize[0];
      }

      void* slicePtr = static_cast<void*>(sliceArray->GetPointer(0));
      GLint format = texture->GetFormat(scalarType, noOfComponents, false);
      GLenum type = texture->GetDataType(scalarType);
      glTexSubImage3D(
        GL_TEXTURE_3D, 0, 0, 0, k, blockSize[0], blockSize[1], 1, format, type, slicePtr);

      ++k;
      kOffset += kInc;
    }

    delete[] tupPtr;
    sliceArray->Delete();
  }

  if (rgBlock)
  {
    vtkDataArray* xCoords = rgBlock->GetXCoordinates();
    this->CoordsTexSizes[0] = xCoords->GetNumberOfTuples();
    float fRange[2];
    double* r = xCoords->GetFiniteRange(0);
    for (int i = 0; i < 2; ++i)
    {
      fRange[i] = static_cast<float>(r[i]);
    }
    vtkVolumeTexture::GetScaleAndBias(VTK_FLOAT, fRange, this->CoordsScale[0], this->CoordsBias[0]);
    vtkDataArray* yCoords = rgBlock->GetYCoordinates();
    this->CoordsTexSizes[1] = yCoords->GetNumberOfTuples();
    r = yCoords->GetFiniteRange(0);
    for (int i = 0; i < 2; ++i)
    {
      fRange[i] = static_cast<float>(r[i]);
    }
    vtkVolumeTexture::GetScaleAndBias(VTK_FLOAT, fRange, this->CoordsScale[1], this->CoordsBias[1]);
    vtkDataArray* zCoords = rgBlock->GetZCoordinates();
    this->CoordsTexSizes[2] = zCoords->GetNumberOfTuples();
    r = zCoords->GetFiniteRange(0);
    for (int i = 0; i < 2; ++i)
    {
      fRange[i] = static_cast<float>(r[i]);
    }
    vtkVolumeTexture::GetScaleAndBias(VTK_FLOAT, fRange, this->CoordsScale[2], this->CoordsBias[2]);

    vtkNew<vtkFloatArray> coordsArray;
    coordsArray->SetNumberOfComponents(3);
    int numTuples = std::max(this->CoordsTexSizes[0], this->CoordsTexSizes[1]);
    numTuples = std::max(numTuples, this->CoordsTexSizes[2]);
    coordsArray->SetNumberOfTuples(numTuples);
    for (int i = 0; i < this->CoordsTexSizes[0]; ++i)
    {
      coordsArray->SetTypedComponent(i, 0,
        static_cast<float>(xCoords->GetTuple1(i) * this->CoordsScale[0] + this->CoordsBias[0]));
    }
    for (int i = 0; i < this->CoordsTexSizes[1]; ++i)
    {
      coordsArray->SetTypedComponent(i, 1,
        static_cast<float>(yCoords->GetTuple1(i) * this->CoordsScale[1] + this->CoordsBias[1]));
    }
    for (int i = 0; i < this->CoordsTexSizes[2]; ++i)
    {
      coordsArray->SetTypedComponent(i, 2,
        static_cast<float>(zCoords->GetTuple1(i) * this->CoordsScale[2] + this->CoordsBias[2]));
    }

    void* coordsPtr = static_cast<void*>(coordsArray->GetPointer(0));
    this->CoordsTex->Create1DFromRaw(numTuples, 3, VTK_FLOAT, coordsPtr);
    this->CoordsTex->SetWrapR(vtkTextureObject::ClampToEdge);
    this->CoordsTex->SetWrapS(vtkTextureObject::ClampToEdge);
    this->CoordsTex->SetWrapT(vtkTextureObject::ClampToEdge);
    this->CoordsTex->SetMagnificationFilter(vtkTextureObject::Nearest);
    this->CoordsTex->SetMinificationFilter(vtkTextureObject::Nearest);
    this->CoordsTex->SetBorderColor(0.0f, 0.0f, 0.0f, 0.0f);
  }

  vtkSmartPointer<vtkUnsignedCharArray> ugCellBlankArray = dataSet->GetCellGhostArray();
  vtkSmartPointer<vtkUnsignedCharArray> ugPointBlankArray = dataSet->GetPointGhostArray();
  // Not relying on HasAnyBlankCells because it also does the additional step of checking point
  // ghost array to determine if any cells are blanked.
  bool blankCells = (ugCellBlankArray != nullptr);
  bool blankPoints = (ugPointBlankArray != nullptr);
  if (blankCells || blankPoints)
  {
    vtkNew<vtkUnsignedCharArray> blankingArray;
    auto numComps = (blankCells && blankPoints) ? 2 : 1;
    blankingArray->SetNumberOfComponents(numComps);
    auto numPts = dataSet->GetNumberOfPoints();
    blankingArray->SetNumberOfTuples(numPts);
    blankingArray->FillValue(0);

    auto blankingArrayRange = vtk::DataArrayTupleRange(blankingArray);
    if (blankPoints)
    {
      const auto blankPointsRange = vtk::DataArrayValueRange<1>(ugPointBlankArray);
      int d0 = (blockSize[0] - this->IsCellData) * (blockSize[1] - this->IsCellData);
      int ptId, cellId;
      for (int k = 0; k < blockSize[2]; ++k)
      {
        for (int j = 0; j < blockSize[1]; ++j)
        {
          for (int i = 0; i < blockSize[0]; ++i)
          {
            cellId = k * d0 + j * (blockSize[0] - this->IsCellData) + i;
            ptId = k * (blockSize[0]) * (blockSize[1]) + j * (blockSize[0]) + i;
            blankingArrayRange[cellId][0] = blankPointsRange[ptId];
          }
        }
      }
    }

    if (blankCells)
    {
      int isPointData = this->IsCellData ? 0 : 1;
      int comp = blankPoints ? 1 : 0;
      int d0 = (blockSize[0] - isPointData) * (blockSize[1] - isPointData);
      int d01 = (blockSize[0]) * (blockSize[1]);
      const auto blankCellsRange = vtk::DataArrayValueRange<1>(ugCellBlankArray);
      int ptId, cellId;
      for (int k = 0; k < blockSize[2] - isPointData; ++k)
      {
        for (int j = 0; j < blockSize[1] - isPointData; ++j)
        {
          for (int i = 0; i < blockSize[0] - isPointData; ++i)
          {
            ptId = k * d01 + j * (blockSize[0]) + i;
            cellId = k * d0 + j * (blockSize[0] - isPointData) + i;
            if (isPointData)
            {
              auto kc = (k >= (blockSize[2] - 1) ? blockSize[2] - 2 : k);
              auto jc = (j >= (blockSize[1] - 1) ? blockSize[1] - 2 : j);
              auto ic = (i >= (blockSize[0] - 1) ? blockSize[0] - 2 : i);
              cellId = kc * d0 + jc * (blockSize[0] - 1) + ic;
            }
            blankingArrayRange[ptId][comp] = blankCellsRange[cellId];
          }
        }
      }
    }

    // Since this is a pseudo-bit array i.e. values either 0 or 255, skip scale and bias
    // computation
    this->BlankingTex->Create3DFromRaw(blockSize[0], blockSize[1], blockSize[2], numComps,
      VTK_UNSIGNED_CHAR, &blankingArrayRange[0][0]);
    this->BlankingTex->SetWrapR(vtkTextureObject::ClampToEdge);
    this->BlankingTex->SetWrapS(vtkTextureObject::ClampToEdge);
    this->BlankingTex->SetWrapT(vtkTextureObject::ClampToEdge);
    this->BlankingTex->SetMagnificationFilter(vtkTextureObject::Nearest);
    this->BlankingTex->SetMinificationFilter(vtkTextureObject::Nearest);
    this->BlankingTex->SetBorderColor(0.0f, 0.0f, 0.0f, 0.0f);
  }

  texture->Deactivate();
  this->UploadTime.Modified();

  // The texture holds this block now: use its texel mapping.
  this->ApplyBlockTextureMapping(volBlock);

  return success;
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::ReleaseGraphicsResources(vtkWindow* win)
{
  if (this->Texture)
  {
    this->Texture->ReleaseGraphicsResources(win);
    this->Texture = nullptr;
  }
  if (this->OutOfCoreActive)
  {
    this->SortedVolumeBlocks.clear();
    this->CurrentBlockIdx = 0;
  }
  this->InCoreBytes = 0;
  this->ReleaseOutOfCoreBricks(win);
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::ClearBlocks()
{
  if (this->OutOfCoreActive)
  {
    // The blocks belong to OutOfCoreBricks.
    this->SortedVolumeBlocks.clear();
    this->CurrentBlockIdx = 0;
  }
  if (this->ImageDataBlocks.empty())
  {
    return;
  }

  size_t const numBlocks = this->ImageDataBlocks.size();
  for (size_t i = 0; i < numBlocks; i++)
  {
    this->ImageDataBlocks.at(i)->Delete();
    delete this->SortedVolumeBlocks.at(i);
  }

  this->CurrentBlockIdx = 0;
  this->ImageDataBlocks.clear();
  this->SortedVolumeBlocks.clear();
  this->ImageDataBlockMap.clear();
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::SplitVolume(vtkImageData* imageData, Size3 const& part)
{
  Size6& fullExt = this->FullExtent;
  double const numBlocks_x = part[0];
  double const numBlocks_y = part[1];
  double const numBlocks_z = part[2];
  double const deltaX = (fullExt[1] - fullExt[0]) / numBlocks_x;
  double const deltaY = (fullExt[3] - fullExt[2]) / numBlocks_y;
  double const deltaZ = (fullExt[5] - fullExt[4]) / numBlocks_z;
  unsigned int const numBlocks = static_cast<unsigned int>(numBlocks_x * numBlocks_y * numBlocks_z);

  this->ImageDataBlocks = std::vector<vtkDataSet*>();
  this->ImageDataBlocks.reserve(numBlocks);
  this->SortedVolumeBlocks.reserve(numBlocks);

  for (int k = 0; k < static_cast<int>(numBlocks_z); k++)
  {
    for (int j = 0; j < static_cast<int>(numBlocks_y); j++)
    {
      for (int i = 0; i < static_cast<int>(numBlocks_x); i++)
      {
        Size6 ext;
        ext[0] = fullExt[0] + i * deltaX;
        ext[1] = fullExt[0] + (i + 1) * deltaX;
        ext[2] = fullExt[2] + j * deltaY;
        ext[3] = fullExt[2] + (j + 1) * deltaY;
        ext[4] = fullExt[4] + k * deltaZ;
        ext[5] = fullExt[4] + (k + 1) * deltaZ;

        // Adjust extents depending on the data representation (cell or point) and
        // compute texture size.
        if (this->IsCellData == 1)
        {
          this->AdjustExtentForCell(ext);
        }

        // Create a proxy vtkImageData object for each block
        vtkImageData* block = vtkImageData::New();
        block->ShallowCopy(imageData);
        block->SetExtent(ext[0], ext[1], ext[2], ext[3], ext[4], ext[5]);
        this->ImageDataBlocks.push_back(block);
      }
    }
  }
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::GetScaleAndBias(
  int scalarType, float* scalarRange, float& scale, float& bias)
{
  scale = 1.0f;
  bias = 0.0f;
  double glScale = 1.0;
  double glBias = 0.0;

  switch (scalarType)
  {
    case VTK_UNSIGNED_CHAR:
      glScale = 1.0 / (VTK_UNSIGNED_CHAR_MAX + 1);
      glBias = 0.0;
      break;
    case VTK_SIGNED_CHAR:
      glScale = 2.0 / (VTK_UNSIGNED_CHAR_MAX + 1);
      glBias = -1.0 - VTK_SIGNED_CHAR_MIN * glScale;
      break;
    case VTK_SHORT:
      glScale = 2.0 / (VTK_UNSIGNED_SHORT_MAX + 1);
      glBias = -1.0 - VTK_SHORT_MIN * glScale;
      break;
    case VTK_UNSIGNED_SHORT:
      glScale = 1.0 / (VTK_UNSIGNED_SHORT_MAX + 1);
      glBias = 0.0;
      break;
    case VTK_CHAR:
    case VTK_BIT:
    case VTK_ID_TYPE:
    case VTK_STRING:
      // not supported
      assert("check: impossible case" && 0);
      break;
  }

  double glRange[2];
  for (int i = 0; i < 2; ++i)
  {
    glRange[i] = scalarRange[i] * glScale + glBias;
  }
  glRange[1] = (glRange[1] == glRange[0] ? glRange[0] + 1e-6 : glRange[1]);
  scale = static_cast<float>(1.0 / (glRange[1] - glRange[0]));
  bias = static_cast<float>(0.0 - glRange[0] * scale);
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::SelectTextureFormat(
  unsigned int& format, unsigned int& internalFormat, int& type, int scalarType, int noOfComponents)
{
  bool supportsFloat = true;
  this->HandleLargeDataTypes = false;

  switch (scalarType)
  {
    case VTK_FLOAT:
      if (supportsFloat)
      {
        switch (noOfComponents)
        {
          case 1:
            internalFormat = GL_R32F;
            format = GL_RED;
            break;
          case 2:
            internalFormat = GL_RG32F;
            format = GL_RG;
            break;
          case 3:
            internalFormat = GL_RGB32F;
            format = GL_RGB;
            break;
          case 4:
            internalFormat = GL_RGBA32F;
            format = GL_RGBA;
            break;
        }
      }
      else
      {
        switch (noOfComponents)
        {
          case 1:
            internalFormat = GL_RED;
            format = GL_RED;
            break;
          case 2:
            internalFormat = GL_RG;
            format = GL_RG;
            break;
          case 3:
            internalFormat = GL_RGB;
            format = GL_RGB;
            break;
          case 4:
            internalFormat = GL_RGBA;
            format = GL_RGBA;
            break;
        }
      }
      break;
    case VTK_UNSIGNED_CHAR:
    case VTK_SIGNED_CHAR:
    case VTK_SHORT:
    case VTK_UNSIGNED_SHORT:
      // Nothing to be done
      break;
    case VTK_INT:
    case VTK_DOUBLE:
    case VTK_LONG:
    case VTK_LONG_LONG:
    case VTK_UNSIGNED_INT:
    case VTK_UNSIGNED_LONG:
    case VTK_UNSIGNED_LONG_LONG:
      this->HandleLargeDataTypes = true;
      type = GL_FLOAT;
      switch (noOfComponents)
      {
        case 1:
          if (supportsFloat)
          {
            internalFormat = GL_R32F;
          }
          else
          {
            internalFormat = GL_RED;
          }
          format = GL_RED;
          break;
        case 2:
          internalFormat = GL_RG;
          format = GL_RG;
          break;
        case 3:
          internalFormat = GL_RGB;
          format = GL_RGB;
          break;
        case 4:
          internalFormat = GL_RGBA;
          format = GL_RGBA;
          break;
      }
      break;
    case VTK_CHAR:
    case VTK_BIT:
    case VTK_ID_TYPE:
    case VTK_STRING:
    default:
      assert("check: impossible case" && 0);
      break;
  }

  // Cache the array's scalar range
  for (int n = 0; n < noOfComponents; ++n)
  {
    double* range = this->Scalars->GetFiniteRange(n);
    for (int i = 0; i < 2; ++i)
    {
      this->ScalarRange[n][i] = static_cast<float>(range[i]);
    }
  }

  // Pixel Transfer NI to LUT Tex.Coord. [0, 1]
  //
  // NP = P * scale + bias
  // Given two point matches a,b to c,d the formulas are:
  // scale = (d - c) / (b - a)
  // bias = c - a * scale
  // For unsigned/float types c is zero.
  int const components = vtkMath::Min(noOfComponents, 4);
  for (int n = 0; n < components; n++)
  {
    this->GetScaleAndBias(scalarType, this->ScalarRange[n], this->Scale[n], this->Bias[n]);
  }
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::UpdateVolume(vtkVolumeProperty* property)
{
  if (property->GetMTime() > this->UpdateTime.GetMTime())
  {
    int const newInterp = property->GetInterpolationType();
    this->UpdateInterpolationType(newInterp);
  }

  this->UpdateTime.Modified();
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::UpdateInterpolationType(int interpolation)
{
  if (interpolation == VTK_LINEAR_INTERPOLATION &&
    this->InterpolationType != vtkTextureObject::Linear)
  {
    this->SetInterpolation(vtkTextureObject::Linear);
  }
  else if (interpolation == VTK_NEAREST_INTERPOLATION &&
    this->InterpolationType != vtkTextureObject::Nearest)
  {
    this->SetInterpolation(vtkTextureObject::Nearest);
  }
  else if (interpolation != VTK_LINEAR_INTERPOLATION && interpolation != VTK_NEAREST_INTERPOLATION)
  {
    std::cerr << "Interpolation type not supported in this mapper." << std::endl;
  }
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::SortBlocksBackToFront(vtkRenderer* ren, vtkMatrix4x4* volumeMat)
{
  if (this->OutOfCoreActive)
  {
    this->UpdateOutOfCore(ren, volumeMat);
    return;
  }
  if (this->ImageDataBlocks.size() > 1)
  {
    vtkBlockSortHelper::BackToFront<vtkImageData> sortBlocks(ren, volumeMat);
    vtkBlockSortHelper::Sort(
      this->ImageDataBlocks.begin(), this->ImageDataBlocks.end(), sortBlocks);

    size_t const numBlocks = this->ImageDataBlocks.size();
    this->SortedVolumeBlocks.clear();
    this->SortedVolumeBlocks.reserve(numBlocks);
    for (size_t i = 0; i < numBlocks; i++)
    {
      this->SortedVolumeBlocks.push_back(this->ImageDataBlockMap[this->ImageDataBlocks[i]]);
    }

    // Load the first block
    auto firstBlock = this->SortedVolumeBlocks.at(0);
    this->LoadTexture(this->InterpolationType, firstBlock);
  }
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::SetPartitions(int x, int y, int z)
{
  if (x > 0 && y > 0 && z > 0)
  {
    if (x > 1 || y > 1 || z > 1)
      this->StreamBlocks = true;

    this->Partitions[0] = x;
    this->Partitions[1] = y;
    this->Partitions[2] = z;
  }
  else
  {
    this->StreamBlocks = false;
    this->Partitions[0] = this->Partitions[1] = this->Partitions[2] = 1;
  }

  this->Modified();
}

//------------------------------------------------------------------------------
const vtkVolumeTexture::Size3& vtkVolumeTexture::GetPartitions()
{
  return this->Partitions;
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::PrintSelf(ostream& os, vtkIndent indent)
{
  this->Superclass::PrintSelf(os, indent);

  os << indent << "HandleLargeDataTypes: " << this->HandleLargeDataTypes << '\n';
  os << indent << "GL Scale: " << this->Scale[0] << ", " << this->Scale[1] << ", " << this->Scale[2]
     << ", " << this->Scale[3] << '\n';
  os << indent << "GL Bias: " << this->Bias[0] << ", " << this->Bias[1] << ", " << this->Bias[2]
     << ", " << this->Bias[3] << '\n';
  os << indent << "InterpolationType: " << this->InterpolationType << '\n';
  os << indent << "UploadTime: " << this->UploadTime << '\n';
  os << indent << "CurrentBlockIdx: " << this->CurrentBlockIdx << '\n';
  os << indent << "StreamBlocks: " << this->StreamBlocks << '\n';
  os << indent << "OutOfCore: " << this->OutOfCore << '\n';
  os << indent << "OutOfCoreMemoryBudget: " << this->OutOfCoreMemoryBudget << '\n';
  os << indent << "OutOfCoreMemoryLimit: " << this->GetOutOfCoreMemoryLimit() << '\n';
  os << indent << "OutOfCoreHostMemoryLimit: " << this->OutOfCoreHostMemoryLimit << '\n';
  os << indent << "OutOfCoreBuildFailed: " << this->OutOfCoreBuildFailed << '\n';
  os << indent << "OutOfCoreUploadBytesPerFrame: " << this->OutOfCoreUploadBytesPerFrame << '\n';
  os << indent << "OutOfCoreMaximumScreenSpaceError: " << this->OutOfCoreMaximumScreenSpaceError
     << '\n';
}

//------------------------------------------------------------------------------
bool vtkVolumeTexture::AreDimensionsValid(
  vtkTextureObject* texture, int width, int height, int depth)
{
  int const maxSize = texture->GetMaximumTextureSize3D();
  if (width > maxSize || height > maxSize || depth > maxSize)
  {
    std::cout << "ERROR: OpenGL MAX_3D_TEXTURE_SIZE is " << maxSize << "\n";
    return false;
  }

  return true;
}

//------------------------------------------------------------------------------
bool vtkVolumeTexture::SafeLoadTexture(vtkTextureObject* texture, int width, int height, int depth,
  int numComps, int dataType, void* dataPtr)
{
  if (!AreDimensionsValid(texture, width, height, depth))
  {
    vtkErrorMacro(<< "Invalid texture dimensions [" << width << ", " << height << ", " << depth
                  << "]");
    return false;
  }

  if (!texture->AllocateProxyTexture3D(width, height, depth, numComps, dataType))
  {
    vtkErrorMacro(<< "Capabilities check via proxy texture 3D allocation "
                     "failed!");
    return false;
  }

  // Clear earlier errors so that a refused allocation is detected here.
  for (int e = 0; e < 16 && glGetError() != GL_NO_ERROR; ++e)
  {
  }
  if (!texture->Create3DFromRaw(width, height, depth, numComps, dataType, dataPtr))
  {
    vtkErrorMacro(<< "Texture 3D allocation failed! \n");
    return false;
  }
  if (glGetError() == GL_OUT_OF_MEMORY)
  {
    vtkWarningMacro(<< "The GPU has no memory for a texture of " << width << " x " << height
                    << " x " << depth << " voxels.");
    return false;
  }

  return true;
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::ComputeBounds(VolumeBlock* block)
{
  vtkImageData* imData = vtkImageData::SafeDownCast(block->DataSet);
  vtkRectilinearGrid* rGrid = vtkRectilinearGrid::SafeDownCast(block->DataSet);
  double spacing[3];
  double origin[3];
  double* direction = nullptr;
  if (imData)
  {
    imData->GetSpacing(spacing); /// TODO could be causing inf issue on streaming
    imData->GetExtent(block->Extents);
    imData->GetOrigin(origin);
    direction = imData->GetDirectionMatrix()->GetData();
  }
  else if (rGrid)
  {
    double bounds[6];
    int dims[3];
    rGrid->GetBounds(bounds);
    rGrid->GetDimensions(dims);
    for (int cc = 0; cc < 3; ++cc)
    {
      spacing[cc] = (bounds[2 * cc + 1] - bounds[2 * cc]) / dims[cc];
      origin[cc] = bounds[2 * cc];
    }
    rGrid->GetExtent(block->Extents);
    if (this->IsCellData)
    {
      for (int i = 0; i < 3; ++i)
      {
        // The block extents for rectilinear grids were not overridden before.        // Hence, this
        // additional step of adjusting them here.
        block->Extents[2 * i + 1] -= 1;
        // Re-computing spacing with the updated extents/dimensions.
        spacing[i] = (bounds[2 * i + 1] - bounds[2 * i]) / (dims[i] - 1);
      }
    }
  }

  int swapBounds[3];
  swapBounds[0] = (spacing[0] < 0);
  swapBounds[1] = (spacing[1] < 0);
  swapBounds[2] = (spacing[2] < 0);

  // push corners through matrix to get bounding box
  int iMin, iMax, jMin, jMax, kMin, kMax;
  int* extent = block->Extents;
  iMin = extent[0];
  iMax = extent[1] + this->IsCellData;
  jMin = extent[2];
  jMax = extent[3] + this->IsCellData;
  kMin = extent[4];
  kMax = extent[5] + this->IsCellData;
  int ijkCorners[8][3] = { { iMin, jMin, kMin }, { iMax, jMin, kMin }, { iMin, jMax, kMin },
    { iMax, jMax, kMin }, { iMin, jMin, kMax }, { iMax, jMin, kMax }, { iMin, jMax, kMax },
    { iMax, jMax, kMax } };
  double xMin, xMax, yMin, yMax, zMin, zMax;
  xMin = yMin = zMin = VTK_DOUBLE_MAX;
  xMax = yMax = zMax = VTK_DOUBLE_MIN;
  for (int i = 0; i < 8; ++i)
  {
    int* ijkCorner = ijkCorners[i];
    double* xyz = block->VolumeGeometry + i * 3;
    if (imData)
    {
      vtkImageData::TransformContinuousIndexToPhysicalPoint(
        ijkCorner[0], ijkCorner[1], ijkCorner[2], origin, spacing, direction, xyz);
    }
    else if (rGrid)
    {
      rGrid->GetPoint(ijkCorner[0], ijkCorner[1], ijkCorner[2], xyz);
    }
    xMin = std::min(xyz[0], xMin);
    xMax = std::max(xyz[0], xMax);
    yMin = std::min(xyz[1], yMin);
    yMax = std::max(xyz[1], yMax);
    zMin = std::min(xyz[2], zMin);
    zMax = std::max(xyz[2], zMax);
  }
  block->LoadedBoundsAA[0] = xMin;
  block->LoadedBoundsAA[1] = xMax;
  block->LoadedBoundsAA[2] = yMin;
  block->LoadedBoundsAA[3] = yMax;
  block->LoadedBoundsAA[4] = zMin;
  block->LoadedBoundsAA[5] = zMax;

  // Loaded data represents points
  if (!this->IsCellData)
  {
    if (imData)
    {
      // If spacing is negative, we may have to rethink the equation
      // between real point and texture coordinate...
      block->LoadedBounds[0] =
        origin[0] + static_cast<double>(block->Extents[0 + swapBounds[0]]) * spacing[0];
      block->LoadedBounds[2] =
        origin[1] + static_cast<double>(block->Extents[2 + swapBounds[1]]) * spacing[1];
      block->LoadedBounds[4] =
        origin[2] + static_cast<double>(block->Extents[4 + swapBounds[2]]) * spacing[2];
      block->LoadedBounds[1] =
        origin[0] + static_cast<double>(block->Extents[1 - swapBounds[0]]) * spacing[0];
      block->LoadedBounds[3] =
        origin[1] + static_cast<double>(block->Extents[3 - swapBounds[1]]) * spacing[1];
      block->LoadedBounds[5] =
        origin[2] + static_cast<double>(block->Extents[5 - swapBounds[2]]) * spacing[2];
    }
    else if (rGrid)
    {
      double xyzMin[3], xyzMax[3];
      rGrid->GetPoint(block->Extents[0], block->Extents[2], block->Extents[4], xyzMin);
      rGrid->GetPoint(block->Extents[1], block->Extents[3], block->Extents[5], xyzMax);
      for (int i = 0; i < 3; ++i)
      {
        block->LoadedBounds[2 * i] = xyzMin[i];
        block->LoadedBounds[2 * i + 1] = xyzMax[i];
      }
    }
  }
  // Loaded extents represent cells
  else
  {
    if (imData)
    {
      for (int i = 0; i < 3; ++i)
      {
        block->LoadedBounds[2 * i + swapBounds[i]] =
          origin[i] + (static_cast<double>(block->Extents[2 * i])) * spacing[i];

        block->LoadedBounds[2 * i + 1 - swapBounds[i]] =
          origin[i] + (static_cast<double>(block->Extents[2 * i + 1]) + 1.0) * spacing[i];
      }
    }
    else if (rGrid)
    {
      double xyzMin[3], xyzMax[3];
      rGrid->GetPoint(block->Extents[0], block->Extents[2], block->Extents[4], xyzMin);
      rGrid->GetPoint(block->Extents[1] + 1, block->Extents[3] + 1, block->Extents[5] + 1, xyzMax);
      for (int i = 0; i < 3; ++i)
      {
        block->LoadedBounds[2 * i] = xyzMin[i];
        block->LoadedBounds[2 * i + 1] = xyzMax[i];
      }
    }
  }

  // Update sampling distance
  block->DatasetStepSize[0] = 1.0 / (block->LoadedBounds[1] - block->LoadedBounds[0]);
  block->DatasetStepSize[1] = 1.0 / (block->LoadedBounds[3] - block->LoadedBounds[2]);
  block->DatasetStepSize[2] = 1.0 / (block->LoadedBounds[5] - block->LoadedBounds[4]);

  // Cell step/scale are adjusted per block.
  // Step should be dependent on the bounds and not on the texture size
  // since we can have a non-uniform voxel size / spacing / aspect ratio.
  block->CellStep[0] = (1.f / static_cast<float>(block->Extents[1] - block->Extents[0]));
  block->CellStep[1] = (1.f / static_cast<float>(block->Extents[3] - block->Extents[2]));
  block->CellStep[2] = (1.f / static_cast<float>(block->Extents[5] - block->Extents[4]));

  this->CellSpacing[0] = static_cast<float>(spacing[0]);
  this->CellSpacing[1] = static_cast<float>(spacing[1]);
  this->CellSpacing[2] = static_cast<float>(spacing[2]);
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::UpdateTextureToDataMatrix(VolumeBlock* block)
{
  // take the 0.0 to 1.0 texture coordinates and map them into
  // physical/dataset coordinates.
  vtkImageData* imData = vtkImageData::SafeDownCast(block->DataSet);
  vtkRectilinearGrid* rGrid = vtkRectilinearGrid::SafeDownCast(block->DataSet);

  double origin[3];
  double spacing[3];
  vtkMatrix3x3* directionMat = vtkMatrix3x3::New();
  directionMat->Identity();
  if (imData)
  {
    directionMat->DeepCopy(imData->GetDirectionMatrix()->GetData());
    imData->GetOrigin(origin);
    imData->GetSpacing(spacing);
  }

  auto stepsize = block->DatasetStepSize;
  vtkMatrix4x4* matrix = block->TextureToDataset;
  matrix->Identity();
  double* result = matrix->GetData();

  // Scale diag (1.0 -> world coord width)
  double* direction = directionMat->GetData();
  for (int i = 0; i < 3; ++i)
  {
    result[i * 4] = direction[i * 3] / stepsize[0];
    result[i * 4 + 1] = direction[i * 3 + 1] / stepsize[1];
    result[i * 4 + 2] = direction[i * 3 + 2] / stepsize[2];
  }

  double blockOrigin[3];
  if (imData)
  {
    vtkImageData::TransformContinuousIndexToPhysicalPoint(block->Extents[0], block->Extents[2],
      block->Extents[4], origin, spacing, direction, blockOrigin);
  }
  else if (rGrid)
  {
    rGrid->GetPoint(block->Extents[0], block->Extents[2], block->Extents[4], blockOrigin);
  }

  // Translation vec
  result[3] = blockOrigin[0];
  result[7] = blockOrigin[1];
  result[11] = blockOrigin[2];

  auto matrixInv = block->TextureToDatasetInv.GetPointer();
  matrixInv->DeepCopy(matrix);
  matrixInv->Invert();

  directionMat->Delete();
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::ComputeCellToPointMatrix(VolumeBlock* block, const int extents[6])
{
  block->CellToPoint->Identity();
  block->TexMin[0] = block->TexMin[1] = block->TexMin[2] = 0.0f;
  block->TexMin[3] = 1.0f;
  block->TexMax[0] = block->TexMax[1] = block->TexMax[2] = 1.0f;
  block->TexMax[3] = 1.0f;

  if (!this->IsCellData) // point data
  {
    // Extents are one minus the number of elements
    // so we have to add 1 to it to account for
    // number of elements in any cell or point image
    // data.
    float delta[3];
    delta[0] = extents[1] - extents[0] + 1;
    delta[1] = extents[3] - extents[2] + 1;
    delta[2] = extents[5] - extents[4] + 1;

    float min[3];
    min[0] = delta[0] > 0.0 ? 0.5f / delta[0] : 0.5f;
    min[1] = delta[1] > 0.0 ? 0.5f / delta[1] : 0.5f;
    min[2] = delta[2] > 0.0 ? 0.5f / delta[2] : 0.5f;

    float range[3]; // max - min
    range[0] = (delta[0] - 0.5f) / delta[0] - min[0];
    range[1] = (delta[1] - 0.5f) / delta[1] - min[1];
    range[2] = (delta[2] - 0.5f) / delta[2] - min[2];

    block->CellToPoint->SetElement(0, 0, range[0]); // Scale diag
    block->CellToPoint->SetElement(1, 1, range[1]);
    block->CellToPoint->SetElement(2, 2, range[2]);
    block->CellToPoint->SetElement(0, 3, min[0]); // t vector
    block->CellToPoint->SetElement(1, 3, min[1]);
    block->CellToPoint->SetElement(2, 3, min[2]);

    // Adjust limit coordinates for texture access.
    constexpr float zeros[4] = { 0.0f, 0.0f, 0.0f, 1.0f }; // GL tex min
    constexpr float ones[4] = { 1.0f, 1.0f, 1.0f, 1.0f };  // GL tex max
    block->CellToPoint->MultiplyPoint(zeros, block->TexMin);
    block->CellToPoint->MultiplyPoint(ones, block->TexMax);
  }
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::ApplyBlockTextureMapping(VolumeBlock* block)
{
  this->CellToPointMatrix->DeepCopy(block->CellToPoint);
  for (int i = 0; i < 4; ++i)
  {
    this->AdjustedTexMin[i] = block->TexMin[i];
    this->AdjustedTexMax[i] = block->TexMax[i];
  }
}

//------------------------------------------------------------------------------
vtkDataArray* vtkVolumeTexture::GetLoadedScalars()
{
  return this->Scalars;
}

//------------------------------------------------------------------------------
// Out-of-core mode
//------------------------------------------------------------------------------
void vtkVolumeTexture::SetOutOfCore(bool enable)
{
  if (this->OutOfCore != enable)
  {
    this->OutOfCore = enable;
    this->Modified();
  }
}

//------------------------------------------------------------------------------
size_t vtkVolumeTexture::GetTextureBytesPerValue(int scalarType)
{
  switch (scalarType)
  {
    case VTK_UNSIGNED_CHAR:
    case VTK_SIGNED_CHAR:
      return 1;
    case VTK_SHORT:
    case VTK_UNSIGNED_SHORT:
      return 2;
    default:
      return 4; // the other types are uploaded as float
  }
}

//------------------------------------------------------------------------------
bool vtkVolumeTexture::IsOutOfCoreSupported(vtkDataSet* data, vtkDataArray* scalars, int isCell)
{
  vtkImageData* image = vtkImageData::SafeDownCast(data);
  if (!image || isCell || vtkUniformGrid::SafeDownCast(data) || data->GetPointGhostArray() ||
    data->GetCellGhostArray())
  {
    return false;
  }
  return vtkVolumeBrickPyramid::IsSupported(image, scalars);
}

//------------------------------------------------------------------------------
vtkVolumeBrickPyramid* vtkVolumeTexture::GetBrickPyramid()
{
  return this->Pyramid;
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::SetOutOfCoreBrickSize(int size)
{
  size = std::min(std::max(size, 4), 1024); // as vtkVolumeBrickPyramid
  if (size != this->OutOfCoreBrickSize)
  {
    this->OutOfCoreBrickSize = size;
    this->Modified();
  }
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::SetOutOfCoreMemoryBudget(size_t bytes)
{
  this->OutOfCoreMemoryBudget = bytes;
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::SetOutOfCoreReduction(int reduction)
{
  if (reduction != this->OutOfCoreReduction)
  {
    this->OutOfCoreReduction = reduction;
    this->OutOfCoreBuildFailed = false;
  }
}

//------------------------------------------------------------------------------
bool vtkVolumeTexture::GetOutOfCoreBuilding() const
{
  return this->OutOfCoreBuild != nullptr;
}

//------------------------------------------------------------------------------
double vtkVolumeTexture::GetOutOfCoreBuildProgress() const
{
  return this->OutOfCoreBuild ? this->OutOfCoreBuild->Pyramid->GetBuildProgress() : 1.0;
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::CancelOutOfCoreBuild()
{
  if (!this->OutOfCoreBuild)
  {
    return;
  }
  std::shared_ptr<OutOfCoreBuildJob> job = std::move(this->OutOfCoreBuild);
  OutOfCoreRegistry& registry = vtkVolumeTexture::GetOutOfCoreRegistry();
  std::lock_guard<std::mutex> lock(registry.Mutex);
  if (--job->Waiting > 0)
  {
    return; // other textures wait for it
  }
  // The build checks the request at every slice, so the join is short.
  job->Pyramid->RequestCancel();
  if (job->Thread.joinable())
  {
    job->Thread.join();
  }
}

//------------------------------------------------------------------------------
std::shared_ptr<vtkVolumeTexture::OutOfCoreBuildJob> vtkVolumeTexture::FindOutOfCoreBuild(
  OutOfCoreRegistry& registry, vtkImageData* image, vtkDataArray* scalars) const
{
  for (auto it = registry.Jobs.begin(); it != registry.Jobs.end();)
  {
    std::shared_ptr<OutOfCoreBuildJob> job = it->lock();
    if (!job)
    {
      it = registry.Jobs.erase(it);
      continue;
    }
    // Not the ones that failed, nor those nobody waits for (cancelled).
    const bool usable = job->Finished ? job->Succeeded : job->Waiting > 0;
    if (usable && this->IsOutOfCoreBuildCurrent(*job, image, scalars))
    {
      return job;
    }
    ++it;
  }
  return nullptr;
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::StartOutOfCoreBuild(vtkImageData* image, vtkDataArray* scalars)
{
  this->CancelOutOfCoreBuild();
  this->OutOfCoreBuildFailed = false;

  OutOfCoreRegistry& registry = vtkVolumeTexture::GetOutOfCoreRegistry();
  std::lock_guard<std::mutex> lock(registry.Mutex);
  std::shared_ptr<OutOfCoreBuildJob> job = this->FindOutOfCoreBuild(registry, image, scalars);
  if (!job)
  {
    job = std::make_shared<OutOfCoreBuildJob>();
    job->Structure->CopyStructure(image);
    job->Scalars = scalars;
    job->Pyramid->SetBrickSize(this->OutOfCoreBrickSize);
    job->Pyramid->SetReduction(this->OutOfCoreReduction);
    job->Pyramid->SetHostMemoryLimit(this->OutOfCoreHostMemoryLimit);
    job->InputMTime = this->OutOfCoreLoadedMTime;
    job->StartTime.Modified();
    // The thread owns a reference to the job: it outlives the textures if
    // needed.
    try
    {
      job->Thread = std::thread(
        [job]()
        {
          job->Succeeded = job->Pyramid->Build(job->Structure, job->Scalars);
          job->Finished = true;
        });
    }
    catch (const std::system_error&)
    {
      job->Finished = true; // no thread: a build that failed
    }
    registry.Jobs.emplace_back(job);
  }
  ++job->Waiting;
  this->OutOfCoreBuild = std::move(job);
}

//------------------------------------------------------------------------------
bool vtkVolumeTexture::IsOutOfCoreBuildCurrent(
  const OutOfCoreBuildJob& job, vtkImageData* image, vtkDataArray* scalars, bool anyReduction) const
{
  if (scalars != job.Scalars || scalars->GetMTime() > job.StartTime.GetMTime() ||
    job.InputMTime != this->OutOfCoreLoadedMTime ||
    job.Pyramid->GetBrickSize() != this->OutOfCoreBrickSize ||
    (!anyReduction && job.Pyramid->GetReduction() != this->OutOfCoreReduction))
  {
    return false;
  }
  // The tree has the matrix from the indices to the data coordinates.
  vtkImageData* built = job.Structure;
  const double* direction = image->GetDirectionMatrix()->GetData();
  return std::equal(image->GetExtent(), image->GetExtent() + 6, built->GetExtent()) &&
    std::equal(image->GetOrigin(), image->GetOrigin() + 3, built->GetOrigin()) &&
    std::equal(image->GetSpacing(), image->GetSpacing() + 3, built->GetSpacing()) &&
    std::equal(direction, direction + 9, built->GetDirectionMatrix()->GetData());
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::SetOutOfCoreTree(
  std::shared_ptr<OutOfCoreBuildJob> job, vtkOpenGLRenderWindow* context)
{
  this->Pyramid = job->Pyramid.GetPointer();
  this->OutOfCoreTree = std::move(job);
  this->FinishOutOfCoreLoad(context);
}

//------------------------------------------------------------------------------
double vtkVolumeTexture::GetOutOfCoreMaximumDeviation() const
{
  return (this->OutOfCoreActive && this->Pyramid && this->Pyramid->IsBuilt())
    ? this->Pyramid->GetMaximumDeviation()
    : 0.0;
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::PollOutOfCoreBuild(vtkOpenGLRenderWindow* context)
{
  // Levels of the same data with another reduction (the blend mode changed):
  // build the new ones, and draw these meanwhile.
  if (!this->OutOfCoreBuild && !this->OutOfCoreBuildFailed && this->Pyramid &&
    this->Pyramid->IsBuilt() && this->Pyramid->GetBuiltReduction() != this->OutOfCoreReduction)
  {
    this->StartOutOfCoreBuild(this->OutOfCoreStructure, this->Pyramid->GetScalars());
  }
  // The build failed, and another texture has the levels now.
  if (!this->OutOfCoreBuild && this->OutOfCoreBuildFailed && this->Scalars)
  {
    OutOfCoreRegistry& registry = vtkVolumeTexture::GetOutOfCoreRegistry();
    std::lock_guard<std::mutex> lock(registry.Mutex);
    std::shared_ptr<OutOfCoreBuildJob> job =
      this->FindOutOfCoreBuild(registry, this->OutOfCoreStructure, this->Scalars);
    if (job)
    {
      ++job->Waiting;
      this->OutOfCoreBuild = std::move(job);
      this->OutOfCoreBuildFailed = false;
    }
  }
  if (!this->OutOfCoreBuild || !this->OutOfCoreBuild->Finished)
  {
    return;
  }
  std::shared_ptr<OutOfCoreBuildJob> job = std::move(this->OutOfCoreBuild);
  {
    std::lock_guard<std::mutex> lock(vtkVolumeTexture::GetOutOfCoreRegistry().Mutex);
    --job->Waiting;
    if (job->Thread.joinable())
    {
      job->Thread.join();
    }
  }
  if (!job->Succeeded)
  {
    this->OutOfCoreBuildFailed = true;
    if (job->Pyramid->GetOutOfMemory())
    {
      vtkErrorMacro(<< "Out-of-core rendering: not enough memory for the "
                    << (job->Pyramid->GetRequiredMemorySize() >> 20)
                    << " MiB of the coarse levels of the volume.");
    }
    else
    {
      vtkErrorMacro(<< "Failed to build the brick tree.");
    }
    return;
  }
  // The bricks on the GPU are those of the previous levels.
  this->ReleaseOutOfCoreBricks(context);
  this->SetOutOfCoreTree(std::move(job), context);
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::UpdateOutOfCoreBuild(vtkRenderer* ren)
{
  if (this->OutOfCoreActive)
  {
    this->PollOutOfCoreBuild(vtkOpenGLRenderWindow::SafeDownCast(ren->GetRenderWindow()));
  }
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::SetOutOfCoreClippingPlanes(vtkPlaneCollection* planes)
{
  this->OutOfCoreClippingPlanes.clear();
  if (!planes)
  {
    return;
  }
  planes->InitTraversal();
  while (vtkPlane* plane = planes->GetNextItem())
  {
    double origin[3], normal[3];
    plane->GetOrigin(origin);
    plane->GetNormal(normal);
    this->OutOfCoreClippingPlanes.insert(
      this->OutOfCoreClippingPlanes.end(), { origin[0], origin[1], origin[2] });
    this->OutOfCoreClippingPlanes.insert(
      this->OutOfCoreClippingPlanes.end(), { normal[0], normal[1], normal[2] });
  }
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::ReleaseOutOfCoreBricks(vtkWindow* win)
{
  if (!this->OutOfCoreBricks.empty())
  {
    // The blocks to draw belong to the bricks.
    this->SortedVolumeBlocks.clear();
    this->CurrentBlockIdx = 0;
  }
  for (auto& entry : this->OutOfCoreBricks)
  {
    if (entry.second.Texture)
    {
      entry.second.Texture->ReleaseGraphicsResources(win ? win : this->OutOfCoreWindow);
    }
  }
  this->OutOfCoreBricks.clear();
  this->OutOfCoreResidentBytes = 0;
  this->UpdateOutOfCoreMemoryUse();
}

//------------------------------------------------------------------------------
bool vtkVolumeTexture::LoadVolumeOutOfCore(
  vtkRenderer* ren, vtkDataSet* data, vtkDataArray* scalars, int interpolation)
{
  vtkImageData* image = vtkImageData::SafeDownCast(data);
  vtkOpenGLRenderWindow* context = vtkOpenGLRenderWindow::SafeDownCast(ren->GetRenderWindow());

  this->ClearBlocks();
  if (this->Texture)
  {
    // the volume rendered in-core before
    this->Texture->ReleaseGraphicsResources(context);
    this->Texture = nullptr;
  }
  this->InCoreBytes = 0;
  this->ReleaseOutOfCoreBricks(context);
  this->OutOfCoreWindow = context;
  this->Scalars = scalars;
  this->IsCellData = 0;
  this->InterpolationType = interpolation;
  this->StreamBlocks = false;
  this->HandleLargeDataTypes = false;
  image->GetExtent(this->FullExtent.GetData());
  this->OutOfCoreStructure->CopyStructure(image);
  for (int a = 0; a < 3; ++a)
  {
    this->FullSize[a] = this->FullExtent[2 * a + 1] - this->FullExtent[2 * a] + 1;
  }
  const double* spacing = image->GetSpacing();
  for (int a = 0; a < 3; ++a)
  {
    this->CellSpacing[a] = static_cast<float>(std::abs(spacing[a]));
  }
  this->OutOfCoreActive = true;
  this->OutOfCoreRefinementPending = true;
  this->UploadTime.Modified();

  this->OutOfCoreLoadedMTime =
    this->OutOfCoreInputMTime > 0 ? this->OutOfCoreInputMTime : data->GetMTime();

  // The tree is kept when only the GPU resources were released (for example
  // after the window was recreated).
  if (this->OutOfCoreTree && this->IsOutOfCoreBuildCurrent(*this->OutOfCoreTree, image, scalars))
  {
    this->CancelOutOfCoreBuild();
    this->FinishOutOfCoreLoad(context);
    return true;
  }

  // Otherwise the tree is built in a worker thread, which takes seconds per
  // GiB, and the render loop stays responsive. Meanwhile nothing is drawn,
  // except the levels of the same data with another reduction. A build of the
  // same data already running is kept, and one of another texture is shared.
  if (this->OutOfCoreTree &&
    this->IsOutOfCoreBuildCurrent(*this->OutOfCoreTree, image, scalars, true))
  {
    this->FinishOutOfCoreLoad(context);
  }
  else
  {
    this->Pyramid = nullptr;
    this->OutOfCoreTree = nullptr;
  }
  if (!this->OutOfCoreBuild ||
    !this->IsOutOfCoreBuildCurrent(*this->OutOfCoreBuild, image, scalars))
  {
    this->StartOutOfCoreBuild(image, scalars);
  }
  return true;
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::FinishOutOfCoreLoad(vtkOpenGLRenderWindow* context)
{
  vtkVolumeBrickPyramid* pyramid = this->Pyramid;

  // Texture formats, as the in-core path selects them for this type.
  const int textureType = pyramid->GetTextureScalarType();
  vtkNew<vtkTextureObject> probe;
  probe->SetContext(context);
  this->OutOfCoreFormat = probe->GetDefaultFormat(textureType, 1, false);
  this->OutOfCoreInternalFormat = probe->GetDefaultInternalFormat(textureType, 1, false);
  this->OutOfCoreFormat2 = probe->GetDefaultFormat(textureType, 2, false);
  this->OutOfCoreInternalFormat2 = probe->GetDefaultInternalFormat(textureType, 2, false);
  this->OutOfCoreDataType = probe->GetDefaultDataType(textureType);
  if (textureType == VTK_FLOAT)
  {
    this->OutOfCoreInternalFormat = GL_R32F;
    this->OutOfCoreFormat = GL_RED;
    this->OutOfCoreInternalFormat2 = GL_RG32F;
    this->OutOfCoreFormat2 = GL_RG;
  }

  // Finite range of the whole image: the root aggregates all bricks.
  const vtkVolumeBrickPyramid::Node& root = pyramid->GetNode(pyramid->GetRootNode());
  float range[2] = { 0.0f, 1.0f };
  if (root.HasFiniteValues)
  {
    range[0] = static_cast<float>(root.Range[0]);
    range[1] = static_cast<float>(root.Range[1]);
  }
  for (int c = 0; c < 4; ++c)
  {
    this->ScalarRange[c][0] = range[0];
    this->ScalarRange[c][1] = range[1];
  }
  vtkVolumeTexture::GetScaleAndBias(textureType, range, this->Scale[0], this->Bias[0]);

  this->OutOfCoreRefinementPending = true;
  this->UploadTime.Modified();
}

//------------------------------------------------------------------------------
vtkVolumeTexture::VolumeBlock* vtkVolumeTexture::CreateOutOfCoreBlock(
  int regionId, int textureId, vtkTextureObject* texture)
{
  const vtkVolumeBrickPyramid* pyramid = this->Pyramid;
  // the box of the region, the texture (size, level) of the texture brick
  const vtkVolumeBrickPyramid::Node& region = pyramid->GetNode(regionId);
  const vtkVolumeBrickPyramid::Node& node = pyramid->GetNode(textureId);
  const double* indexToData = pyramid->GetIndexToDataMatrix();
  const int* factor = pyramid->GetLevelFactor(node.Level);

  Size3 textureSize;
  for (int a = 0; a < 3; ++a)
  {
    textureSize[a] = node.TextureSize[a];
  }
  auto* block = new VolumeBlock(nullptr, texture, textureSize);

  // Box in absolute point indices.
  for (int a = 0; a < 3; ++a)
  {
    block->Extents[2 * a] = this->FullExtent[2 * a] + region.Box[2 * a];
    block->Extents[2 * a + 1] = this->FullExtent[2 * a] + region.Box[2 * a + 1];
  }

  // Unit cube to data coordinates: the brick box.
  double* m = block->TextureToDataset->GetData();
  vtkMatrix4x4::Identity(m);
  double boxOrigin[3];
  for (int r = 0; r < 3; ++r)
  {
    boxOrigin[r] = indexToData[4 * r + 3];
    for (int c = 0; c < 3; ++c)
    {
      boxOrigin[r] += indexToData[4 * r + c] * region.Box[2 * c];
      m[4 * r + c] = indexToData[4 * r + c] * (region.Box[2 * c + 1] - region.Box[2 * c]);
    }
    m[4 * r + 3] = boxOrigin[r];
  }
  block->TextureToDataset->Modified();
  block->TextureToDatasetInv->DeepCopy(block->TextureToDataset);
  block->TextureToDatasetInv->Invert();

  // Corners, in the order ComputeBounds() uses.
  double lo[3] = { VTK_DOUBLE_MAX, VTK_DOUBLE_MAX, VTK_DOUBLE_MAX };
  double hi[3] = { VTK_DOUBLE_MIN, VTK_DOUBLE_MIN, VTK_DOUBLE_MIN };
  for (int c = 0; c < 8; ++c)
  {
    const double u[4] = { (c & 1) ? 1.0 : 0.0, (c & 2) ? 1.0 : 0.0, (c & 4) ? 1.0 : 0.0, 1.0 };
    double p[4];
    block->TextureToDataset->MultiplyPoint(u, p);
    for (int a = 0; a < 3; ++a)
    {
      block->VolumeGeometry[3 * c + a] = p[a];
      lo[a] = std::min(lo[a], p[a]);
      hi[a] = std::max(hi[a], p[a]);
    }
  }
  for (int a = 0; a < 3; ++a)
  {
    block->LoadedBoundsAA[2 * a] = lo[a];
    block->LoadedBoundsAA[2 * a + 1] = hi[a];
    block->LoadedBounds[2 * a] = lo[a];
    block->LoadedBounds[2 * a + 1] = hi[a];
    block->DatasetStepSize[a] = hi[a] > lo[a] ? 1.0 / (hi[a] - lo[a]) : 1.0;
  }

  // Texture coordinates of the box, inside the brick texture.
  double scale[3], shift[3];
  pyramid->GetTextureCoordinateMapping(regionId, textureId, scale, shift);
  block->CellToPoint->Identity();
  for (int a = 0; a < 3; ++a)
  {
    block->CellToPoint->SetElement(a, a, scale[a]);
    block->CellToPoint->SetElement(a, 3, shift[a]);
    block->TexMin[a] = static_cast<float>(shift[a]);
    block->TexMax[a] = static_cast<float>(scale[a] + shift[a]);
    // Gradients use differences over one level-0 voxel, so that gradient
    // magnitudes do not depend on the level.
    block->CellStep[a] = static_cast<float>(1.0 / (node.TextureSize[a] * factor[a]));
  }
  block->TexMin[3] = block->TexMax[3] = 1.0f;

  // Half-float texture values to the [0, 1] range of the transfer functions:
  // value = stored * scale + shift, then value * s + b as for the input type
  // float (vtkVolumeTexture::GetScaleAndBias).
  if (pyramid->IsHalfFloatLevel(node.Level))
  {
    double valueScale, valueShift;
    pyramid->GetHalfFloatMapping(valueScale, valueShift);
    float s, b;
    vtkVolumeTexture::GetScaleAndBias(VTK_FLOAT, this->ScalarRange[0], s, b);
    block->HasValueMapping = true;
    block->ValueScale = static_cast<float>(valueScale * s);
    block->ValueBias = static_cast<float>(valueShift * s + b);
  }
  return block;
}

//------------------------------------------------------------------------------
void vtkVolumeTexture::UpdateOutOfCore(vtkRenderer* ren, vtkMatrix4x4* volumeMat)
{
  vtkOpenGLRenderWindow* context = vtkOpenGLRenderWindow::SafeDownCast(ren->GetRenderWindow());
  ++this->OutOfCoreFrame;
  this->OutOfCoreUploadedBytes = 0;
  this->OutOfCoreFinestDrawnLevel = -1;
  this->OutOfCoreCoarsestDrawnLevel = -1;
  this->OutOfCoreDrawnBricksPerLevel.clear();
  this->SortedVolumeBlocks.clear();
  this->CurrentBlockIdx = 0;

  // Nothing to draw while the tree is being built, unless levels of the same
  // data are. A tree finished since the start of the frame is taken at the
  // start of the next one (UpdateOutOfCoreBuild): the transfer functions and
  // the shader of this frame match the tree drawn now.
  if (!this->Pyramid || !this->Pyramid->IsBuilt())
  {
    this->OutOfCoreRefinementPending = this->OutOfCoreBuild != nullptr;
    return;
  }
  const bool building = this->OutOfCoreBuild != nullptr;
  vtkVolumeBrickPyramid* pyramid = this->Pyramid;
  if (this->GetOutOfCoreMemoryLimit() == OutOfCoreRegistry::NoLimit)
  {
    this->OutOfCoreRefusedBytes = OutOfCoreRegistry::NoLimit;
  }

  // View
  vtkVolumeBrickPyramid::ViewParameters view;
  vtkMatrix4x4::Multiply4x4(
    volumeMat->GetData(), pyramid->GetIndexToDataMatrix(), view.IndexToWorld);
  vtkCamera* camera = ren->GetActiveCamera();
  const double aspect = ren->GetTiledAspectRatio();
  std::copy_n(
    camera->GetCompositeProjectionTransformMatrix(aspect, -1, 1)->GetData(), 16, view.WorldToClip);
  view.ParallelProjection = camera->GetParallelProjection() != 0;
  camera->GetPosition(view.Eye);
  camera->GetDirectionOfProjection(view.Direction);
  int width = 1, height = 1, lowerLeft[2];
  ren->GetTiledSizeAndOrigin(&width, &height, lowerLeft, lowerLeft + 1);
  if (view.ParallelProjection)
  {
    view.PixelScale = height / (2.0 * std::max(camera->GetParallelScale(), 1e-300));
  }
  else
  {
    const double angle = vtkMath::RadiansFromDegrees(camera->GetViewAngle());
    const double pixels = camera->GetUseHorizontalViewAngle() ? width : height;
    view.PixelScale = pixels / (2.0 * std::tan(0.5 * angle));
  }
  view.MaximumScreenSpaceError = this->OutOfCoreMaximumScreenSpaceError;
  const size_t memoryBudget = this->GetOutOfCoreMemoryShare();
  view.MemoryBudget = memoryBudget;
  view.FrustumCulling = true;
  view.ClippingPlanes = this->OutOfCoreClippingPlanes;

  vtkVolumeBrickPyramid::Cut cut;
  pyramid->SelectCut(view, this->OutOfCoreVisibility, cut);
  this->OutOfCoreBudgetLimited = cut.BudgetLimited;

  // Mark the bricks of this frame as used, and pick the missing ones to
  // upload, coarse first.
  std::vector<char> needed(pyramid->GetNumberOfNodes(), 0);
  std::vector<int> toUpload;
  size_t plannedBytes = 0;
  bool deferred = false;
  for (int id : cut.LoadOrder)
  {
    needed[id] = 1;
    auto it = this->OutOfCoreBricks.find(id);
    if (it != this->OutOfCoreBricks.end())
    {
      it->second.LastUsedFrame = this->OutOfCoreFrame;
      continue;
    }
    if (deferred)
    {
      continue;
    }
    const size_t bytes = pyramid->GetNode(id).TextureBytes;
    if (!toUpload.empty() && this->OutOfCoreUploadBytesPerFrame > 0 &&
      plannedBytes + bytes > this->OutOfCoreUploadBytesPerFrame)
    {
      deferred = true;
      continue;
    }
    toUpload.push_back(id);
    plannedBytes += bytes;
  }

  // Make room: release the least recently used bricks this frame does not
  // need. The selected bricks fit in the budget, except the root brick, the
  // least that can be drawn, which may be larger than a very small one.
  const size_t budget = std::max(memoryBudget, cut.LoadBytes);
  if (this->OutOfCoreResidentBytes + plannedBytes > budget)
  {
    std::vector<std::pair<std::uint64_t, int>> candidates;
    for (const auto& entry : this->OutOfCoreBricks)
    {
      if (!needed[entry.first])
      {
        candidates.emplace_back(entry.second.LastUsedFrame, entry.first);
      }
    }
    std::sort(candidates.begin(), candidates.end());
    for (const auto& candidate : candidates)
    {
      if (this->OutOfCoreResidentBytes + plannedBytes <= budget)
      {
        break;
      }
      auto it = this->OutOfCoreBricks.find(candidate.second);
      it->second.Texture->ReleaseGraphicsResources(context);
      this->OutOfCoreResidentBytes -= it->second.Bytes;
      this->OutOfCoreBricks.erase(it);
    }
    while (!toUpload.empty() && this->OutOfCoreResidentBytes + plannedBytes > budget)
    {
      plannedBytes -= pyramid->GetNode(toUpload.back()).TextureBytes;
      toUpload.pop_back();
    }
  }

  // Upload, in batches: the bricks of a batch are copied out of the tree in
  // parallel, then uploaded one by one.
  const size_t batchBytes = size_t(256) << 20;
  const int textureType = pyramid->GetTextureScalarType();
  size_t next = 0;
  bool uploadFailed = false; // refused by the GPU
  bool waiting = false;      // for memory of other textures
  bool copyFailed = false;   // no host memory for the copies of the bricks
  while (next < toUpload.size() && !uploadFailed)
  {
    size_t end = next;
    size_t bytes = 0;
    while (end < toUpload.size() &&
      (end == next || bytes + pyramid->GetNode(toUpload[end]).TextureBytes <= batchBytes))
    {
      bytes += pyramid->GetNode(toUpload[end]).TextureBytes;
      ++end;
    }
    std::vector<std::vector<unsigned char>> buffers(end - next);
    try
    {
      for (size_t i = next; i < end; ++i)
      {
        buffers[i - next].resize(pyramid->GetNode(toUpload[i]).TextureBytes);
      }
    }
    catch (const std::bad_alloc&)
    {
      copyFailed = true;
      break;
    }
    vtkSMPTools::For(0, static_cast<vtkIdType>(end - next),
      [&](vtkIdType first, vtkIdType last)
      {
        for (vtkIdType i = first; i < last; ++i)
        {
          pyramid->ExtractBrick(toUpload[next + i], buffers[i].data());
        }
      });

    for (size_t i = next; i < end; ++i)
    {
      const int id = toUpload[i];
      const vtkVolumeBrickPyramid::Node& node = pyramid->GetNode(id);
      vtkNew<vtkTextureObject> texture;
      texture->SetContext(context);
      // two components (value, deviation) for the coarse levels of
      // MeanAndDeviation
      const int components = pyramid->GetTextureComponents(node.Level);
      if (pyramid->IsHalfFloatLevel(node.Level))
      {
        texture->SetFormat(components == 2 ? GL_RG : GL_RED);
        texture->SetInternalFormat(components == 2 ? GL_RG16F : GL_R16F);
        texture->SetDataType(GL_HALF_FLOAT);
      }
      else
      {
        texture->SetFormat(components == 2 ? this->OutOfCoreFormat2 : this->OutOfCoreFormat);
        texture->SetInternalFormat(
          components == 2 ? this->OutOfCoreInternalFormat2 : this->OutOfCoreInternalFormat);
        texture->SetDataType(this->OutOfCoreDataType);
      }
      // Clear earlier errors so that a refused allocation is detected here.
      for (int e = 0; e < 16 && glGetError() != GL_NO_ERROR; ++e)
      {
      }
      bool success = texture->Create3DFromRaw(node.TextureSize[0], node.TextureSize[1],
        node.TextureSize[2], components, textureType, buffers[i - next].data());
      success = success && glGetError() == GL_NO_ERROR;
      if (!success)
      {
        texture->ReleaseGraphicsResources(context);
        uploadFailed = true;
        // The driver refused the texture although the budget allowed it: the
        // budget is larger than the memory actually free. The volumes are kept
        // within what fits; this one may have to wait until another gives its
        // part back.
        waiting = this->LearnOutOfCoreMemoryLimit();
        if (!waiting && this->OutOfCoreResidentBytes == 0)
        {
          vtkErrorMacro(<< "Out-of-core rendering: the GPU refused a brick texture of "
                        << node.TextureSize[0] << " x " << node.TextureSize[1] << " x "
                        << node.TextureSize[2] << " voxels.");
        }
        break;
      }
      texture->Activate();
      texture->SetWrapS(vtkTextureObject::ClampToEdge);
      texture->SetWrapT(vtkTextureObject::ClampToEdge);
      texture->SetWrapR(vtkTextureObject::ClampToEdge);
      texture->SetMagnificationFilter(this->InterpolationType);
      texture->SetMinificationFilter(this->InterpolationType);
      texture->Deactivate();

      OutOfCoreBrick brick;
      brick.Texture = texture;
      brick.Bytes = node.TextureBytes;
      brick.LastUsedFrame = this->OutOfCoreFrame;
      brick.Block.reset(this->CreateOutOfCoreBlock(id, id, texture));
      this->OutOfCoreResidentBytes += brick.Bytes;
      this->OutOfCoreUploadedBytes += brick.Bytes;
      this->OutOfCoreBricks[id] = std::move(brick);
    }
    next = end;
  }
  if (copyFailed && !this->OutOfCoreCopyFailed)
  {
    vtkWarningMacro(<< "Out-of-core rendering: not enough memory to copy the bricks to the GPU.");
  }
  this->OutOfCoreCopyFailed = copyFailed;

  // Drawing order, with missing bricks drawn from resident ancestors.
  std::vector<vtkVolumeBrickPyramid::Draw> order;
  const bool complete = pyramid->ComputeRenderOrder(
    view, cut, [this](int id) { return this->OutOfCoreBricks.count(id) > 0; }, order);
  bool allLoaded = true;
  for (int id : cut.LoadOrder)
  {
    allLoaded = allLoaded && this->OutOfCoreBricks.count(id) > 0;
  }
  // While new levels are built, render again until they are drawn. When the
  // GPU refuses even the first brick, or without memory for the copies, more
  // frames would not help; the texture that gives memory back asks for one.
  const bool stopped = waiting || copyFailed || (uploadFailed && this->OutOfCoreResidentBytes == 0);
  this->OutOfCoreRefinementPending = ((!complete || !allLoaded) && !stopped) || building;
  this->UpdateOutOfCoreMemoryUse(memoryBudget, waiting);

  this->SortedVolumeBlocks.reserve(order.size());
  this->OutOfCoreDrawnBricksPerLevel.assign(pyramid->GetNumberOfLevels(), 0);
  for (const vtkVolumeBrickPyramid::Draw& draw : order)
  {
    OutOfCoreBrick& brick = this->OutOfCoreBricks[draw.Texture];
    brick.LastUsedFrame = this->OutOfCoreFrame;
    VolumeBlock* block = brick.Block.get();
    if (draw.Region != draw.Texture)
    {
      std::unique_ptr<VolumeBlock>& sub = brick.SubBlocks[draw.Region];
      if (!sub)
      {
        sub.reset(this->CreateOutOfCoreBlock(draw.Region, draw.Texture, brick.Texture));
      }
      block = sub.get();
    }
    this->SortedVolumeBlocks.push_back(block);
    // the resolution drawn: the level of the texture
    const int level = pyramid->GetNode(draw.Texture).Level;
    ++this->OutOfCoreDrawnBricksPerLevel[level];
    if (this->OutOfCoreFinestDrawnLevel < 0 || level < this->OutOfCoreFinestDrawnLevel)
    {
      this->OutOfCoreFinestDrawnLevel = level;
    }
    this->OutOfCoreCoarsestDrawnLevel = std::max(this->OutOfCoreCoarsestDrawnLevel, level);
  }
  if (!this->SortedVolumeBlocks.empty())
  {
    this->ApplyBlockTextureMapping(this->SortedVolumeBlocks[0]);
  }
  this->UploadTime.Modified();
}
VTK_ABI_NAMESPACE_END
