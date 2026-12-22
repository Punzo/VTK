// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause
#include "vtkVolumeBrickPyramid.h"

#include "vtkDataArray.h"
#include "vtkImageData.h"
#include "vtkMatrix3x3.h"
#include "vtkMatrix4x4.h"
#include "vtkObjectFactory.h"
#include "vtkSMPTools.h"
#include "vtkTemplateAliasMacro.h"
#include "vtksys/SystemInformation.hxx"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <new>
#include <queue>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

VTK_ABI_NAMESPACE_BEGIN
vtkStandardNewMacro(vtkVolumeBrickPyramid);

namespace
{
//------------------------------------------------------------------------------
// Value types of the brick textures (the types vtkVolumeTexture uploads
// without conversion).
bool IsTextureType(int type)
{
  switch (type)
  {
    case VTK_UNSIGNED_CHAR:
    case VTK_SIGNED_CHAR:
    case VTK_SHORT:
    case VTK_UNSIGNED_SHORT:
    case VTK_FLOAT:
      return true;
    default:
      return false;
  }
}

bool IsInputType(int type)
{
  switch (type)
  {
    case VTK_UNSIGNED_CHAR:
    case VTK_SIGNED_CHAR:
    case VTK_SHORT:
    case VTK_UNSIGNED_SHORT:
    case VTK_INT:
    case VTK_UNSIGNED_INT:
    case VTK_LONG:
    case VTK_UNSIGNED_LONG:
    case VTK_LONG_LONG:
    case VTK_UNSIGNED_LONG_LONG:
    case VTK_FLOAT:
    case VTK_DOUBLE:
      return true;
    default:
      return false;
  }
}

template <typename T>
inline bool IsFiniteValue(T value)
{
  if constexpr (std::is_floating_point<T>::value)
  {
    return std::isfinite(value);
  }
  else
  {
    (void)value;
    return true;
  }
}

//------------------------------------------------------------------------------
// 16-bit float of the levels above 0 (vtkVolumeBrickPyramid::IsHalfFloatLevel).
struct Half
{
  std::uint16_t Bits;
};
static_assert(sizeof(Half) == 2, "Half must be 2 bytes");

// Type of the values of a half-float level, for GetLevelDataType().
constexpr int HalfFloatType = -1;

inline bool IsFiniteValue(Half value)
{
  return (value.Bits & 0x7C00u) != 0x7C00u;
}

// Median of a sample of the finite values, spread evenly over the data (the
// fractional parts of the multiples of the golden ratio: a constant step could
// fall on the same column of every row). Returns whether there is any.
template <typename T>
bool SampleMedian(const T* data, vtkIdType size, double& median)
{
  const vtkIdType samples = std::min<vtkIdType>(size, 65536);
  std::vector<double> values;
  values.reserve(static_cast<size_t>(samples));
  std::uint64_t position = 0;
  for (vtkIdType i = 0; i < samples; ++i, position += 0x9E3779B97F4A7C15ull)
  {
    const double fraction = std::ldexp(static_cast<double>(position >> 11), -53);
    const T value = data[std::min(static_cast<vtkIdType>(fraction * size), size - 1)];
    if (IsFiniteValue(value))
    {
      values.push_back(static_cast<double>(value));
    }
  }
  if (values.empty())
  {
    return false;
  }
  const auto middle = values.begin() + values.size() / 2;
  std::nth_element(values.begin(), middle, values.end());
  median = *middle;
  return true;
}

// Largest magnitude stored in the half-float levels. Halves are uniformly
// spaced below 2^-14, relative above: this uses their range up to 2^16, with
// room for the rounding.
constexpr double LargestStoredHalf = 16384.0;

// Mapping of the stored values of half-float levels: value = stored * Scale +
// Shift, deviation = stored * Scale. Other types store the values themselves.
struct ValueMapping
{
  double Scale = 1.0;
  double Shift = 0.0;
};

template <typename T>
inline double DecodeValue(T value, const ValueMapping&)
{
  return static_cast<double>(value);
}

inline double DecodeValue(Half value, const ValueMapping& map)
{
  return vtkVolumeBrickPyramid::HalfToFloat(value.Bits) * map.Scale + map.Shift;
}

template <typename T>
inline double DecodeDeviation(T value, const ValueMapping&)
{
  return static_cast<double>(value);
}

inline double DecodeDeviation(Half value, const ValueMapping& map)
{
  return vtkVolumeBrickPyramid::HalfToFloat(value.Bits) * map.Scale;
}

template <typename T>
inline T FromAverage(double sum, int count)
{
  if constexpr (std::is_floating_point<T>::value)
  {
    return count > 0 ? static_cast<T>(sum / count) : std::numeric_limits<T>::quiet_NaN();
  }
  else
  {
    if (count == 0)
    {
      return T(0);
    }
    const double v = std::round(sum / count);
    const double lo = static_cast<double>(std::numeric_limits<T>::lowest());
    const double hi = static_cast<double>(std::numeric_limits<T>::max());
    return static_cast<T>(std::min(std::max(v, lo), hi));
  }
}

// A value (`valid` false: no finite source value) and a deviation in the
// storage of type T.
template <typename T>
inline T EncodeValue(double value, bool valid, const ValueMapping& map)
{
  if constexpr (std::is_same<T, Half>::value)
  {
    return Half{ valid
        ? vtkVolumeBrickPyramid::FloatToHalf(static_cast<float>((value - map.Shift) / map.Scale))
        : std::uint16_t(0x7E00u) };
  }
  else
  {
    (void)map;
    return FromAverage<T>(value, valid ? 1 : 0);
  }
}

template <typename T>
inline T EncodeDeviation(double deviation, const ValueMapping& map)
{
  if constexpr (std::is_same<T, Half>::value)
  {
    return Half{ vtkVolumeBrickPyramid::FloatToHalf(static_cast<float>(deviation / map.Scale)) };
  }
  else
  {
    (void)map;
    return FromAverage<T>(deviation, 1);
  }
}

//------------------------------------------------------------------------------
// Sums and differences of the `n` values (1, 2, 4 or 8, the first axis
// fastest) at the corners of a cell, halved, of the pairs along each axis
// (Haar transform). The first is the mean, and the variance of the values is
// the sum of the squares of the others.
inline void HaarTransform(double* v, int n)
{
  for (int step = 1; step < n; step *= 2)
  {
    for (int i = 0; i < n; i += 2 * step)
    {
      for (int l = i; l < i + step; ++l)
      {
        const double sum = 0.5 * (v[l] + v[l + step]);
        const double difference = 0.5 * (v[l] - v[l + step]);
        v[l] = sum;
        v[l + step] = difference;
      }
    }
  }
}

//------------------------------------------------------------------------------
// Reduce pairs of voxels along the halved axes to their mean, and to the
// standard deviation of the level-0 field around the means (see the class
// documentation).
//
// The field is what the rays sample: the linear interpolation of the voxels,
// whose noise is narrower than that of the voxels (variance 8/27 for
// independent voxels). With the variance of the voxels, noise just below a
// threshold of the transfer function would show as a haze at coarse levels.
//
// The variance of a voxel has three parts:
// - The mean of those of its source voxels (inDeviation).
// - The variance of the interpolation of the level below in the cell between
//   the source voxels, computed here. The interpolation across the cell scales
//   a difference along an axis (HaarTransform) by 1 - 2t, t in [0, 1]: its
//   square by 1/3 on average.
// - The variance that the interpolation of this level takes from the means
//   when it is drawn: AddInterpolationLoss.
//
// - Along the axes not halved, the coarse levels are interpolated as the input
//   is, and the variance is averaged over the extent of the voxel: from it to
//   half the way to its two neighbours. There the cell is (1 - w) times that
//   of the voxel and w times that of the neighbour, w in [0, 1/2]. The means of
//   (1 - w)^2, w (1 - w) and w^2 are 7/12, 1/6 and 1/12.
// - Beyond the border, the last voxel is repeated, as the textures are
//   clamped. NaN values among the source voxels are ignored; a neighbour that
//   is NaN is replaced by the voxel.
template <typename TOut, typename TIn, typename TStep>
void DownsampleMeanAndDeviation(const TIn* in, const TOut* inDeviation, const int inDims[3],
  TOut* out, TOut* outDeviation, const int outDims[3], const int halved[3], const ValueMapping& map,
  TStep& step, std::atomic<double>& maximumDeviation)
{
  const vtkIdType inIncrements[3] = { 1, inDims[0], static_cast<vtkIdType>(inDims[0]) * inDims[1] };

  // Corners of the cell of source voxels, and the mean square of the
  // interpolation of each of their differences.
  int n = 1;
  double differenceWeights[8] = { 1.0 };
  for (int a = 0; a < 3; ++a)
  {
    if (halved[a])
    {
      for (int c = 0; c < n; ++c)
      {
        differenceWeights[n + c] = differenceWeights[c] / 3.0;
      }
      n *= 2;
    }
  }

  // The cell (the first) and its neighbours along the axes not halved, and the
  // weights of the products of their differences.
  struct Cell
  {
    int Side[3];
  };
  struct Product
  {
    int First;
    int Second;
    double Weight;
  };
  std::vector<Cell> cells(1, Cell{ { 0, 0, 0 } });
  std::vector<Product> products(1, Product{ 0, 0, 1.0 });
  for (int a = 0; a < 3; ++a)
  {
    if (halved[a] || inDims[a] == 1)
    {
      continue;
    }
    const int numberOfCells = static_cast<int>(cells.size());
    const std::vector<Product> previous = products;
    products.clear();
    for (int side = -1; side <= 1; side += 2)
    {
      for (int c = 0; c < numberOfCells; ++c)
      {
        cells.push_back(cells[c]);
        cells.back().Side[a] = side;
      }
    }
    for (const Product& p : previous)
    {
      products.push_back({ p.First, p.Second, p.Weight * 7.0 / 12.0 });
      for (int shift = numberOfCells; shift <= 2 * numberOfCells; shift += numberOfCells)
      {
        products.push_back({ p.First, p.Second + shift, p.Weight / 12.0 });
        products.push_back({ p.First + shift, p.Second, p.Weight / 12.0 });
        products.push_back({ p.First + shift, p.Second + shift, p.Weight / 24.0 });
      }
    }
  }
  const int numberOfCells = static_cast<int>(cells.size());
  // The products are symmetric: (a, b) stands for (b, a) too.
  products.erase(std::remove_if(products.begin(), products.end(),
                   [](const Product& p) { return p.First > p.Second; }),
    products.end());
  for (Product& p : products)
  {
    p.Weight *= p.First < p.Second ? 2.0 : 1.0;
  }

  // Chunks of one output slice: cancellation and progress between chunks.
  vtkSMPTools::For(0, outDims[2], 1,
    [&](vtkIdType kBegin, vtkIdType kEnd)
    {
      if (step.Cancelled())
      {
        return;
      }
      double largestDeviation = 0.0;
      double values[9][8];
      vtkIdType outId = kBegin * outDims[0] * outDims[1];
      for (vtkIdType k = kBegin; k < kEnd; ++k)
      {
        for (vtkIdType j = 0; j < outDims[1]; ++j)
        {
          for (vtkIdType i = 0; i < outDims[0]; ++i, ++outId)
          {
            const vtkIdType voxel[3] = { halved[0] ? 2 * i : i, halved[1] ? 2 * j : j,
              halved[2] ? 2 * k : k };
            vtkIdType ids[8];
            ids[0] = voxel[0] + voxel[1] * inIncrements[1] + voxel[2] * inIncrements[2];
            int corners = 1;
            int count = 0;
            double sum = 0.0;
            double sumVariances = 0.0;
            bool valid[8];
            for (int a = 0; a < 3; ++a)
            {
              if (halved[a])
              {
                const vtkIdType next = voxel[a] + 1 < inDims[a] ? inIncrements[a] : 0;
                for (int c = 0; c < corners; ++c)
                {
                  ids[corners + c] = ids[c] + next;
                }
                corners *= 2;
              }
            }
            for (int c = 0; c < n; ++c)
            {
              const TIn value = in[ids[c]];
              valid[c] = IsFiniteValue(value);
              if (valid[c])
              {
                values[0][c] = DecodeValue(value, map);
                sum += values[0][c];
                if (inDeviation)
                {
                  const double d = DecodeDeviation(inDeviation[ids[c]], map);
                  sumVariances += d * d;
                }
                ++count;
              }
            }
            if (count == 0)
            {
              out[outId] = EncodeValue<TOut>(0.0, false, map);
              outDeviation[outId] = EncodeDeviation<TOut>(0.0, map);
              continue;
            }
            const double mean = sum / count;
            for (int c = 0; count < n && c < n; ++c)
            {
              values[0][c] = valid[c] ? values[0][c] : mean;
            }
            for (int cell = 1; cell < numberOfCells; ++cell)
            {
              vtkIdType offset = 0;
              for (int a = 0; a < 3; ++a)
              {
                const vtkIdType neighbour = voxel[a] + cells[cell].Side[a];
                offset += neighbour >= 0 && neighbour < inDims[a]
                  ? cells[cell].Side[a] * inIncrements[a]
                  : 0;
              }
              for (int c = 0; c < n; ++c)
              {
                const TIn value = in[ids[c] + offset];
                values[cell][c] =
                  valid[c] && IsFiniteValue(value) ? DecodeValue(value, map) : values[0][c];
              }
              HaarTransform(values[cell], n);
            }
            HaarTransform(values[0], n);
            double variance = 0.0;
            for (const Product& p : products)
            {
              const double* first = values[p.First];
              const double* second = values[p.Second];
              double product = 0.0;
              for (int c = 1; c < n; ++c)
              {
                product += differenceWeights[c] * first[c] * second[c];
              }
              variance += p.Weight * product;
            }
            // (the missing values add no variance)
            variance = variance * n / count + sumVariances / count;
            const double deviation = std::sqrt(std::max(0.0, variance));
            out[outId] = EncodeValue<TOut>(mean, true, map);
            outDeviation[outId] = EncodeDeviation<TOut>(deviation, map);
            largestDeviation = std::max(largestDeviation, deviation);
          }
        }
      }
      double current = maximumDeviation.load(std::memory_order_relaxed);
      while (largestDeviation > current &&
        !maximumDeviation.compare_exchange_weak(current, largestDeviation))
      {
      }
      step.Advance(kEnd - kBegin);
    });
}

//------------------------------------------------------------------------------
// Sum of the squares of the differences (HaarTransform) of each cell along a
// row, with their weights. `lines` are the four rows at the edges of the cells;
// all the values are valid. HaarTransform is written out here: the compilers
// vectorize this loop.
inline void InterpolationLossOfRow(
  const double* const lines[4], const double weights[8], vtkIdType numberOfCells, double* losses)
{
  const double* l0 = lines[0];
  const double* l1 = lines[1];
  const double* l2 = lines[2];
  const double* l3 = lines[3];
  const double w1 = weights[1], w2 = weights[2], w3 = weights[3], w4 = weights[4], w5 = weights[5],
               w6 = weights[6], w7 = weights[7];
  for (vtkIdType i = 0; i < numberOfCells; ++i)
  {
    // along the row
    const double s0 = 0.5 * (l0[i] + l0[i + 1]), d0 = 0.5 * (l0[i] - l0[i + 1]);
    const double s1 = 0.5 * (l1[i] + l1[i + 1]), d1 = 0.5 * (l1[i] - l1[i + 1]);
    const double s2 = 0.5 * (l2[i] + l2[i + 1]), d2 = 0.5 * (l2[i] - l2[i + 1]);
    const double s3 = 0.5 * (l3[i] + l3[i + 1]), d3 = 0.5 * (l3[i] - l3[i + 1]);
    // between the rows
    const double ss0 = 0.5 * (s0 + s1), sd0 = 0.5 * (s0 - s1);
    const double ds0 = 0.5 * (d0 + d1), dd0 = 0.5 * (d0 - d1);
    const double ss1 = 0.5 * (s2 + s3), sd1 = 0.5 * (s2 - s3);
    const double ds1 = 0.5 * (d2 + d3), dd1 = 0.5 * (d2 - d3);
    // between the slices
    const double c1 = 0.5 * (ds0 + ds1), c5 = 0.5 * (ds0 - ds1);
    const double c2 = 0.5 * (sd0 + sd1), c6 = 0.5 * (sd0 - sd1);
    const double c3 = 0.5 * (dd0 + dd1), c7 = 0.5 * (dd0 - dd1);
    const double c4 = 0.5 * (ss0 - ss1);
    losses[i] = w1 * c1 * c1 + w2 * c2 * c2 + w3 * c3 * c3 + w4 * c4 * c4 + w5 * c5 * c5 +
      w6 * c6 * c6 + w7 * c7 * c7;
  }
}

#ifdef __linux__
//------------------------------------------------------------------------------
// Memory that the control groups of the process (a container, a job of a
// cluster) let it use: the smallest limit of its group and of the ones above
// it, minus their use. The files in the cache do not count, the system drops
// them. The largest value when there is no limit.
void GetControlGroupMemory(double& total, double& available)
{
  total = available = std::numeric_limits<double>::max();
  std::ifstream groups("/proc/self/cgroup"); // lines "id:controllers:path"
  std::string line;
  while (std::getline(groups, line))
  {
    const size_t first = line.find(':');
    const size_t second = first == std::string::npos ? first : line.find(':', first + 1);
    if (second == std::string::npos)
    {
      continue;
    }
    const std::string controllers = "," + line.substr(first + 1, second - first - 1) + ",";
    const bool unified = controllers == ",,";
    if (!unified && controllers.find(",memory,") == std::string::npos)
    {
      continue;
    }
    const std::string root = unified ? "/sys/fs/cgroup" : "/sys/fs/cgroup/memory";
    std::string path = line.substr(second + 1);
    while (true)
    {
      // In a container the path can be that of the host: only the root is there.
      const std::string directory = root + path + "/";
      std::ifstream limitFile(directory + (unified ? "memory.max" : "memory.limit_in_bytes"));
      std::ifstream useFile(directory + (unified ? "memory.current" : "memory.usage_in_bytes"));
      double limit = 0.0, use = 0.0;
      // "max", no limit, is not read as a number; version 1 has 2^63 for it
      if (limitFile >> limit && useFile >> use && limit < 9e18)
      {
        std::ifstream statistics(directory + "memory.stat");
        const std::string cached = unified ? "inactive_file" : "total_inactive_file";
        std::string name;
        double value = 0.0;
        while (statistics >> name >> value)
        {
          if (name == cached)
          {
            use -= value;
          }
        }
        total = std::min(total, limit);
        available = std::min(available, std::max(limit - use, 0.0));
      }
      if (path.empty())
      {
        break;
      }
      path.erase(path.rfind('/') == std::string::npos ? 0 : path.rfind('/'));
    }
  }
}
#endif

//------------------------------------------------------------------------------
// Physical memory that the levels may take, in bytes: what is available to the
// application, without a part for the rest of it and for the others: a tenth
// of the memory, or a quarter of the available one if it is less. The largest
// size_t when the system does not tell.
size_t GetAvailableHostMemory()
{
  vtksys::SystemInformation information;
  double total = 1024.0 * information.GetHostMemoryTotal(); // from KiB
  const double used = 1024.0 * information.GetHostMemoryUsed();
  double available = std::max(total - used, 0.0);
  if (total <= 0.0 || used < 0.0)
  {
    return std::numeric_limits<size_t>::max();
  }
#ifdef __linux__
  double groupTotal, groupAvailable;
  GetControlGroupMemory(groupTotal, groupAvailable);
  total = std::min(total, groupTotal);
  available = std::min(available, groupAvailable);
#endif
  return static_cast<size_t>(available - std::min(0.1 * total, 0.25 * available));
}

//------------------------------------------------------------------------------
// The memory of the builds that run now: it counts as used, although a part of
// it is not written yet and the system still reports it as available.
class MemoryReservation
{
public:
  MemoryReservation() = default;
  MemoryReservation(const MemoryReservation&) = delete;
  void operator=(const MemoryReservation&) = delete;
  ~MemoryReservation()
  {
    std::lock_guard<std::mutex> lock(MemoryReservation::Mutex);
    MemoryReservation::Reserved -= this->Bytes;
  }

  // Reserves the bytes if they fit, next to the other reservations, in the
  // limit (0: the memory available). If they would fit without those, waits
  // for the other builds to end. Returns false if they do not fit, or when
  // cancelled.
  bool Reserve(size_t bytes, size_t limit, const std::atomic<bool>& cancel)
  {
    while (!cancel)
    {
      {
        std::lock_guard<std::mutex> lock(MemoryReservation::Mutex);
        const size_t available = limit > 0 ? limit : GetAvailableHostMemory();
        if (bytes <= available && MemoryReservation::Reserved <= available - bytes)
        {
          MemoryReservation::Reserved += bytes;
          this->Bytes = bytes;
          return true;
        }
        if (MemoryReservation::Reserved == 0 || bytes > available)
        {
          return false;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return false;
  }

private:
  size_t Bytes = 0;
  static std::mutex Mutex;
  static size_t Reserved;
};
std::mutex MemoryReservation::Mutex;
size_t MemoryReservation::Reserved = 0;

//------------------------------------------------------------------------------
// Add to the variances of a level what the interpolation of its means takes
// away when the level is drawn.
//
// The rays interpolate between the means, which averages them: along a halved
// axis, the variance of the means over a cell between two voxels is reduced to
// 1/3. Without this part, noise would fade at coarse levels: a peak at 3
// sigma would keep about a third of its opacity next to the full resolution.
// With it, the variance of the interpolated means plus the variance stored is
// that of the level below, so that of the input at every level.
//
// Along the axes not halved, the level below is interpolated the same way:
// nothing is lost, and the differences only count with their mean square over
// the cell (1/3).
//
// The loss of a cell is shared by the voxels at its corners: a voxel gets the
// mean over the cells around it. Beyond the border, the last voxel is
// repeated. NaN corners take the mean of the others.
//
// The slices are processed in chunks of at least LossChunkSlices, each with
// four slices of doubles of its own (as much memory as eight slices of the
// means and the deviations): with fewer slices per chunk and many cores, they
// would take more memory than the level.
constexpr int LossChunkSlices = 32;

template <typename TOut, typename TStep>
void AddInterpolationLoss(const TOut* values, TOut* deviations, const int dims[3],
  const int halved[3], const ValueMapping& map, TStep& step, std::atomic<double>& maximumDeviation)
{
  double weights[8] = { 0.0 };
  for (int c = 1; c < 8; ++c)
  {
    double interpolated = 1.0; // mean square of the difference in this level
    double below = 1.0;        // and in the level below
    for (int a = 0; a < 3; ++a)
    {
      if ((c >> a) & 1)
      {
        interpolated /= 3.0;
        below /= halved[a] ? 1.0 : 3.0;
      }
    }
    weights[c] = below - interpolated;
  }

  const vtkIdType row = dims[0];
  const vtkIdType slice = row * dims[1];
  // Cells -1 to dims - 1: cell i is between the voxels i and i + 1.
  const vtkIdType cellRow = row + 1;
  const vtkIdType cellSlice = cellRow * (dims[1] + 1);

  // A slice of means, decoded once: the first and the last voxel of the rows
  // are repeated, the voxels without a value are NaN.
  const vtkIdType paddedRow = row + 2;
  struct Plane
  {
    std::vector<double> Values;
    std::vector<char> RowHasNaN;
  };
  auto decodePlane = [&](vtkIdType k, Plane& plane)
  {
    std::fill(plane.RowHasNaN.begin(), plane.RowHasNaN.end(), 0);
    const TOut* in = values + std::min<vtkIdType>(std::max<vtkIdType>(k, 0), dims[2] - 1) * slice;
    for (vtkIdType j = 0; j < dims[1]; ++j, in += row)
    {
      double* line = plane.Values.data() + j * paddedRow;
      for (vtkIdType i = 0; i < row; ++i)
      {
        const bool valid = IsFiniteValue(in[i]);
        line[i + 1] = valid ? DecodeValue(in[i], map) : std::numeric_limits<double>::quiet_NaN();
        plane.RowHasNaN[j] |= valid ? 0 : 1;
      }
      line[0] = line[1];
      line[row + 1] = line[row];
    }
  };

  // The losses of the cells between two slices.
  auto computeCells = [&](const Plane& first, const Plane& second, std::vector<double>& losses)
  {
    for (vtkIdType j = -1; j < dims[1]; ++j)
    {
      const vtkIdType rows[2] = { std::max<vtkIdType>(j, 0),
        std::min<vtkIdType>(j + 1, dims[1] - 1) };
      const double* lines[4] = { first.Values.data() + rows[0] * paddedRow,
        first.Values.data() + rows[1] * paddedRow, second.Values.data() + rows[0] * paddedRow,
        second.Values.data() + rows[1] * paddedRow };
      double* loss = losses.data() + (j + 1) * cellRow;
      if (!first.RowHasNaN[rows[0]] && !first.RowHasNaN[rows[1]] && !second.RowHasNaN[rows[0]] &&
        !second.RowHasNaN[rows[1]])
      {
        InterpolationLossOfRow(lines, weights, cellRow, loss);
        continue;
      }
      for (vtkIdType i = 0; i < cellRow; ++i)
      {
        double corners[8];
        double sum = 0.0;
        int count = 0;
        for (int c = 0; c < 8; ++c)
        {
          corners[c] = lines[c / 2][i + c % 2];
          if (!std::isnan(corners[c]))
          {
            sum += corners[c];
            ++count;
          }
        }
        loss[i] = 0.0;
        if (count > 1)
        {
          for (double& corner : corners)
          {
            corner = std::isnan(corner) ? sum / count : corner;
          }
          HaarTransform(corners, 8);
          for (int c = 1; c < 8; ++c)
          {
            loss[i] += weights[c] * corners[c] * corners[c];
          }
        }
      }
    }
  };

  // An exception must not leave the function run by the threads: some backends
  // of vtkSMPTools ignore it, and the level would be wrong.
  std::atomic<bool> outOfMemory{ false };
  vtkSMPTools::For(0, dims[2], LossChunkSlices,
    [&](vtkIdType kBegin, vtkIdType kEnd)
    {
      double largestDeviation = 0.0;
      std::vector<double> before, after;
      Plane plane, nextPlane;
      try
      {
        before.resize(cellSlice);
        after.resize(cellSlice);
        for (Plane* p : { &plane, &nextPlane })
        {
          p->Values.resize(paddedRow * dims[1]);
          p->RowHasNaN.resize(dims[1]);
        }
      }
      catch (const std::bad_alloc&)
      {
        outOfMemory = true;
        return;
      }
      decodePlane(kBegin - 1, plane);
      decodePlane(kBegin, nextPlane);
      computeCells(plane, nextPlane, before);
      for (vtkIdType k = kBegin; k < kEnd && !step.Cancelled(); ++k)
      {
        std::swap(plane, nextPlane);
        decodePlane(k + 1, nextPlane);
        computeCells(plane, nextPlane, after);
        vtkIdType id = k * slice;
        for (vtkIdType j = 0; j < dims[1]; ++j)
        {
          const double* cells[4] = { before.data() + j * cellRow, before.data() + (j + 1) * cellRow,
            after.data() + j * cellRow, after.data() + (j + 1) * cellRow };
          for (vtkIdType i = 0; i < dims[0]; ++i, ++id)
          {
            if (!IsFiniteValue(values[id]))
            {
              continue;
            }
            double loss = 0.0;
            for (const double* c : cells)
            {
              loss += c[i] + c[i + 1];
            }
            const double inside = DecodeDeviation(deviations[id], map);
            const double deviation = std::sqrt(inside * inside + loss / 8.0);
            deviations[id] = EncodeDeviation<TOut>(deviation, map);
            largestDeviation = std::max(largestDeviation, deviation);
          }
        }
        std::swap(before, after);
      }
      double current = maximumDeviation.load(std::memory_order_relaxed);
      while (largestDeviation > current &&
        !maximumDeviation.compare_exchange_weak(current, largestDeviation))
      {
      }
    });
  if (outOfMemory)
  {
    throw std::bad_alloc();
  }
}

//------------------------------------------------------------------------------
// Reduce pairs of voxels along the halved axes: DownsampleMeanAndDeviation, or
// the largest or smallest source value (Maximum, Minimum). NaN values are
// ignored. Values are reduced in scalar units: `map` decodes half-float
// sources and encodes half-float results.
template <typename TOut, typename TIn, typename TStep>
void Downsample(const TIn* in, const TOut* inDeviation, const int inDims[3], TOut* out,
  TOut* outDeviation, const int outDims[3], const int halved[3], int reduction,
  const ValueMapping& map, TStep& step, std::atomic<double>& maximumDeviation)
{
  if (reduction == vtkVolumeBrickPyramid::MeanAndDeviation)
  {
    DownsampleMeanAndDeviation(
      in, inDeviation, inDims, out, outDeviation, outDims, halved, map, step, maximumDeviation);
    AddInterpolationLoss(out, outDeviation, outDims, halved, map, step, maximumDeviation);
    return;
  }
  const vtkIdType inRow = inDims[0];
  const vtkIdType inSlice = static_cast<vtkIdType>(inDims[0]) * inDims[1];
  const vtkIdType outRow = outDims[0];
  const vtkIdType outSlice = static_cast<vtkIdType>(outDims[0]) * outDims[1];
  const int hx = halved[0] ? 2 : 1;
  const int hy = halved[1] ? 2 : 1;
  const int hz = halved[2] ? 2 : 1;
  const bool maximum = reduction == vtkVolumeBrickPyramid::Maximum;

  // Chunks of one output slice: cancellation and progress between chunks.
  vtkSMPTools::For(0, outDims[2], 1,
    [&](vtkIdType kBegin, vtkIdType kEnd)
    {
      if (step.Cancelled())
      {
        return;
      }
      for (vtkIdType k = kBegin; k < kEnd; ++k)
      {
        for (vtkIdType j = 0; j < outDims[1]; ++j)
        {
          TOut* outRowPtr = out + k * outSlice + j * outRow;
          for (vtkIdType i = 0; i < outDims[0]; ++i)
          {
            double extreme = 0.0;
            bool found = false;
            const vtkIdType zEnd = std::min<vtkIdType>((k + 1) * hz, inDims[2]);
            const vtkIdType yEnd = std::min<vtkIdType>((j + 1) * hy, inDims[1]);
            const vtkIdType xEnd = std::min<vtkIdType>((i + 1) * hx, inDims[0]);
            for (vtkIdType z = k * hz; z < zEnd; ++z)
            {
              for (vtkIdType y = j * hy; y < yEnd; ++y)
              {
                const TIn* inRowPtr = in + z * inSlice + y * inRow;
                for (vtkIdType x = i * hx; x < xEnd; ++x)
                {
                  const TIn value = inRowPtr[x];
                  if (!IsFiniteValue(value))
                  {
                    continue;
                  }
                  const double v = DecodeValue(value, map);
                  if (!found || (maximum ? v > extreme : v < extreme))
                  {
                    extreme = v;
                    found = true;
                  }
                }
              }
            }
            outRowPtr[i] = EncodeValue<TOut>(extreme, found, map);
          }
        }
      }
      step.Advance(kEnd - kBegin);
    });
}

//------------------------------------------------------------------------------
template <typename TOut, typename TIn>
void CopyExtent(const TIn* in, const int inDims[3], const int extent[6], TOut* out)
{
  const vtkIdType inRow = inDims[0];
  const vtkIdType inSlice = static_cast<vtkIdType>(inDims[0]) * inDims[1];
  const vtkIdType nx = extent[1] - extent[0] + 1;
  TOut* dst = out;
  for (vtkIdType k = extent[4]; k <= extent[5]; ++k)
  {
    for (vtkIdType j = extent[2]; j <= extent[3]; ++j)
    {
      const TIn* src = in + k * inSlice + j * inRow + extent[0];
      if constexpr (std::is_same<TIn, TOut>::value)
      {
        std::memcpy(dst, src, nx * sizeof(TOut));
      }
      else
      {
        for (vtkIdType i = 0; i < nx; ++i)
        {
          dst[i] = static_cast<TOut>(src[i]);
        }
      }
      dst += nx;
    }
  }
}

//------------------------------------------------------------------------------
// Values and deviations of an extent, interleaved (two-component texture).
template <typename T>
void CopyExtentWithDeviation(
  const T* in, const T* deviation, const int inDims[3], const int extent[6], T* out)
{
  const vtkIdType inRow = inDims[0];
  const vtkIdType inSlice = static_cast<vtkIdType>(inDims[0]) * inDims[1];
  const vtkIdType nx = extent[1] - extent[0] + 1;
  T* dst = out;
  for (vtkIdType k = extent[4]; k <= extent[5]; ++k)
  {
    for (vtkIdType j = extent[2]; j <= extent[3]; ++j)
    {
      const vtkIdType start = k * inSlice + j * inRow + extent[0];
      for (vtkIdType i = 0; i < nx; ++i)
      {
        dst[2 * i] = in[start + i];
        dst[2 * i + 1] = deviation[start + i];
      }
      dst += 2 * nx;
    }
  }
}

//------------------------------------------------------------------------------
template <typename T>
void ExtentRange(
  const T* in, const int inDims[3], const int extent[6], double range[2], bool& hasFinite)
{
  const vtkIdType inRow = inDims[0];
  const vtkIdType inSlice = static_cast<vtkIdType>(inDims[0]) * inDims[1];
  T lo = std::numeric_limits<T>::max();
  T hi = std::numeric_limits<T>::lowest();
  bool any = false;
  for (vtkIdType k = extent[4]; k <= extent[5]; ++k)
  {
    for (vtkIdType j = extent[2]; j <= extent[3]; ++j)
    {
      const T* src = in + k * inSlice + j * inRow;
      for (vtkIdType i = extent[0]; i <= extent[1]; ++i)
      {
        const T value = src[i];
        if (IsFiniteValue(value))
        {
          lo = std::min(lo, value);
          hi = std::max(hi, value);
          any = true;
        }
      }
    }
  }
  hasFinite = any;
  range[0] = any ? static_cast<double>(lo) : 0.0;
  range[1] = any ? static_cast<double>(hi) : 0.0;
}

void ExtentRange(const Half* in, const int inDims[3], const int extent[6], double range[2],
  bool& hasFinite, const ValueMapping& map)
{
  const vtkIdType inRow = inDims[0];
  const vtkIdType inSlice = static_cast<vtkIdType>(inDims[0]) * inDims[1];
  float lo = std::numeric_limits<float>::max();
  float hi = std::numeric_limits<float>::lowest();
  bool any = false;
  for (vtkIdType k = extent[4]; k <= extent[5]; ++k)
  {
    for (vtkIdType j = extent[2]; j <= extent[3]; ++j)
    {
      const Half* src = in + k * inSlice + j * inRow;
      for (vtkIdType i = extent[0]; i <= extent[1]; ++i)
      {
        if (IsFiniteValue(src[i]))
        {
          const float value = vtkVolumeBrickPyramid::HalfToFloat(src[i].Bits);
          lo = std::min(lo, value);
          hi = std::max(hi, value);
          any = true;
        }
      }
    }
  }
  hasFinite = any;
  range[0] = any ? lo * map.Scale + map.Shift : 0.0;
  range[1] = any ? hi * map.Scale + map.Shift : 0.0;
}

//------------------------------------------------------------------------------
// Call `f(T*)` with the pointer cast to the given texture type.
template <typename F>
void DispatchTextureType(int type, void* ptr, F&& f)
{
  switch (type)
  {
    case VTK_UNSIGNED_CHAR:
      f(static_cast<unsigned char*>(ptr));
      break;
    case VTK_SIGNED_CHAR:
      f(static_cast<signed char*>(ptr));
      break;
    case VTK_SHORT:
      f(static_cast<short*>(ptr));
      break;
    case VTK_UNSIGNED_SHORT:
      f(static_cast<unsigned short*>(ptr));
      break;
    case VTK_FLOAT:
      f(static_cast<float*>(ptr));
      break;
    default:
      break;
  }
}

// Call `f(T*)` with the pointer cast to the given input type.
template <typename F>
void DispatchInputType(int type, void* ptr, F&& f)
{
  switch (type)
  {
    vtkTemplateAliasMacro(f(static_cast<VTK_TT*>(ptr)));
    default:
      break;
  }
}

//------------------------------------------------------------------------------
void Transform(const double m[16], const double in[3], double out[3])
{
  double w = m[12] * in[0] + m[13] * in[1] + m[14] * in[2] + m[15];
  w = (w != 0.0) ? w : 1.0;
  for (int r = 0; r < 3; ++r)
  {
    out[r] = (m[4 * r] * in[0] + m[4 * r + 1] * in[1] + m[4 * r + 2] * in[2] + m[4 * r + 3]) / w;
  }
}
}

//------------------------------------------------------------------------------
// One step of Build(): cancellation and progress, shared by the threads of
// the step.
struct vtkVolumeBrickPyramid::BuildStep
{
  const std::atomic<bool>* Cancel = nullptr;
  std::atomic<double>* Progress = nullptr;
  double Base = 0.0;   // progress of the build before this step
  double Weight = 0.0; // fraction of the build done by this step
  vtkIdType Total = 1; // units of work of this step
  std::atomic<vtkIdType> Done{ 0 };

  bool Cancelled() const { return this->Cancel->load(std::memory_order_relaxed); }

  void Advance(vtkIdType units)
  {
    const vtkIdType done = (this->Done += units);
    const double fraction = std::min(1.0, static_cast<double>(done) / this->Total);
    this->Progress->store(this->Base + this->Weight * fraction, std::memory_order_relaxed);
  }
};

//------------------------------------------------------------------------------
unsigned short vtkVolumeBrickPyramid::FloatToHalf(float value)
{
  std::uint32_t f;
  std::memcpy(&f, &value, sizeof(f));
  const std::uint32_t sign = (f >> 16) & 0x8000u;
  const std::uint32_t magnitude = f & 0x7FFFFFFFu;
  if (magnitude >= 0x7F800000u) // infinity or NaN
  {
    return static_cast<unsigned short>(sign | (magnitude > 0x7F800000u ? 0x7E00u : 0x7C00u));
  }
  if (magnitude >= 0x477FF000u) // rounds to 65520 or more: infinity
  {
    return static_cast<unsigned short>(sign | 0x7C00u);
  }
  if (magnitude < 0x38800000u) // below 2^-14, the smallest normal half
  {
    if (magnitude < 0x33000000u) // below 2^-25: rounds to zero
    {
      return static_cast<unsigned short>(sign);
    }
    // Subnormal: the value is mantissa * 2^(exponent - 150), in units of
    // 2^-24 mantissa >> (126 - exponent).
    const std::uint32_t exponent = magnitude >> 23;
    const std::uint32_t mantissa = (magnitude & 0x7FFFFFu) | 0x800000u;
    const std::uint32_t shift = 126 - exponent;
    std::uint32_t half = mantissa >> shift;
    const std::uint32_t remainder = mantissa & ((1u << shift) - 1u);
    const std::uint32_t halfway = 1u << (shift - 1);
    if (remainder > halfway || (remainder == halfway && (half & 1u)))
    {
      ++half;
    }
    return static_cast<unsigned short>(sign | half);
  }
  // Normal: rebias the exponent (127 to 15) and keep 10 bits of mantissa. A
  // carry of the rounding goes into the exponent, as it should.
  // Rounded to the nearest, to even if halfway, without a branch: it would be
  // unpredictable in noise.
  const std::uint32_t half = (magnitude - 0x38000000u) >> 13;
  const std::uint32_t remainder = magnitude & 0x1FFFu;
  const std::uint32_t roundUp = remainder + (half & 1u) > 0x1000u ? 1u : 0u;
  return static_cast<unsigned short>(sign | (half + roundUp));
}

//------------------------------------------------------------------------------
float vtkVolumeBrickPyramid::HalfToFloat(unsigned short half)
{
  const std::uint32_t sign = (static_cast<std::uint32_t>(half) & 0x8000u) << 16;
  const std::uint32_t exponent = (half >> 10) & 0x1Fu;
  const std::uint32_t mantissa = half & 0x3FFu;
  std::uint32_t f;
  if (exponent == 0x1Fu)
  {
    f = sign | 0x7F800000u | (mantissa << 13);
  }
  else if (exponent != 0)
  {
    f = sign | ((exponent + 112) << 23) | (mantissa << 13);
  }
  else
  {
    // zero or subnormal: mantissa * 2^-24, exact in float
    const float value = std::ldexp(static_cast<float>(mantissa), -24);
    return sign ? -value : value;
  }
  float value;
  std::memcpy(&value, &f, sizeof(value));
  return value;
}

//------------------------------------------------------------------------------
vtkVolumeBrickPyramid::vtkVolumeBrickPyramid()
  : BrickSize(128)
  , TextureScalarType(VTK_FLOAT)
  , TextureScalarSize(4)
  , InputScalarType(VTK_FLOAT)
{
  this->Dimensions[0] = this->Dimensions[1] = this->Dimensions[2] = 0;
  vtkMatrix4x4::Identity(this->IndexToData);
}

//------------------------------------------------------------------------------
vtkVolumeBrickPyramid::~vtkVolumeBrickPyramid() = default;

//------------------------------------------------------------------------------
bool vtkVolumeBrickPyramid::IsSupported(vtkImageData* image, vtkDataArray* scalars)
{
  if (!image || !scalars || scalars->GetNumberOfComponents() != 1 ||
    !scalars->HasStandardMemoryLayout() || !IsInputType(scalars->GetDataType()))
  {
    return false;
  }
  int dims[3];
  image->GetDimensions(dims);
  if (dims[0] < 2 || dims[1] < 2 || dims[2] < 2)
  {
    return false;
  }
  return scalars->GetNumberOfTuples() ==
    static_cast<vtkIdType>(dims[0]) * static_cast<vtkIdType>(dims[1]) * dims[2];
}

//------------------------------------------------------------------------------
void vtkVolumeBrickPyramid::Clear()
{
  this->MaximumDeviation = 0.0;
  this->HalfFloatLevels = false;
  this->HalfFloatScale = 1.0;
  this->HalfFloatShift = 0.0;
  this->Levels.clear();
  this->Nodes.clear();
  this->Scalars = nullptr;
  this->Dimensions[0] = this->Dimensions[1] = this->Dimensions[2] = 0;
}

//------------------------------------------------------------------------------
size_t vtkVolumeBrickPyramid::GetPyramidMemorySize() const
{
  size_t total = 0;
  for (const auto& level : this->Levels)
  {
    total += level.DataBytes;
  }
  return total;
}

//------------------------------------------------------------------------------
const void* vtkVolumeBrickPyramid::GetLevelData(int level) const
{
  if (level == 0)
  {
    return this->Scalars->GetVoidPointer(0);
  }
  return this->Levels[level].Data.get();
}

//------------------------------------------------------------------------------
int vtkVolumeBrickPyramid::GetLevelDataType(int level) const
{
  if (level == 0)
  {
    return this->InputScalarType;
  }
  return this->HalfFloatLevels ? HalfFloatType : this->TextureScalarType;
}

//------------------------------------------------------------------------------
bool vtkVolumeBrickPyramid::Build(vtkImageData* image, vtkDataArray* scalars)
{
  this->Clear();
  this->BuildProgress = 0.0;
  this->OutOfMemory = false;
  this->RequiredMemorySize = 0;
  bool completed = false;
  if (vtkVolumeBrickPyramid::IsSupported(image, scalars) && !this->CancelRequested)
  {
    try
    {
      completed = this->BuildLevels(image, scalars);
    }
    catch (const std::bad_alloc&)
    {
      this->OutOfMemory = true;
    }
  }
  this->CancelRequested = false;
  if (!completed)
  {
    this->Clear();
    this->BuildProgress = 0.0;
    return false;
  }
  this->BuildProgress = 1.0;
  return true;
}

//------------------------------------------------------------------------------
bool vtkVolumeBrickPyramid::BuildLevels(vtkImageData* image, vtkDataArray* scalars)
{
  this->Scalars = scalars;
  this->BuiltReduction = this->Reduction;
  this->InputScalarType = scalars->GetDataType();
  this->TextureScalarType =
    IsTextureType(this->InputScalarType) ? this->InputScalarType : VTK_FLOAT;
  this->TextureScalarSize = vtkDataArray::GetDataTypeSize(this->TextureScalarType);
  this->HalfFloatLevels = this->TextureScalarSize >= 2;
  image->GetDimensions(this->Dimensions);

  // Index (relative to the first point of the extent) to data coordinates.
  const int* extent = image->GetExtent();
  const double* origin = image->GetOrigin();
  const double* spacing = image->GetSpacing();
  const double* direction = image->GetDirectionMatrix()->GetData();
  vtkMatrix4x4::Identity(this->IndexToData);
  for (int r = 0; r < 3; ++r)
  {
    double translation = origin[r];
    for (int c = 0; c < 3; ++c)
    {
      this->IndexToData[4 * r + c] = direction[3 * r + c] * spacing[c];
      translation += direction[3 * r + c] * spacing[c] * extent[2 * c];
    }
    this->IndexToData[4 * r + 3] = translation;
  }

  // Levels
  const int B = this->BrickSize;
  auto numberOfBricks = [&](int axis, int factor)
  {
    const long long cells = this->Dimensions[axis] - 1;
    const long long span = static_cast<long long>(B) * factor;
    return std::max(1, static_cast<int>((cells + span - 1) / span));
  };
  {
    Level level0;
    for (int a = 0; a < 3; ++a)
    {
      level0.Dimensions[a] = this->Dimensions[a];
      level0.Factor[a] = 1;
      level0.NumberOfBricks[a] = numberOfBricks(a, 1);
    }
    this->Levels.push_back(std::move(level0));
  }
  while (true)
  {
    const Level& previous = this->Levels.back();
    if (previous.NumberOfBricks[0] == 1 && previous.NumberOfBricks[1] == 1 &&
      previous.NumberOfBricks[2] == 1)
    {
      break;
    }
    Level next;
    for (int a = 0; a < 3; ++a)
    {
      const bool halve = previous.NumberOfBricks[a] > 1;
      next.Factor[a] = previous.Factor[a] * (halve ? 2 : 1);
      next.Dimensions[a] = halve ? (previous.Dimensions[a] + 1) / 2 : previous.Dimensions[a];
      next.NumberOfBricks[a] = numberOfBricks(a, next.Factor[a]);
    }
    this->Levels.push_back(std::move(next));
  }

  for (int l = 1; l < static_cast<int>(this->Levels.size()); ++l)
  {
    const int* d = this->Levels[l].Dimensions;
    this->RequiredMemorySize += static_cast<size_t>(d[0]) * d[1] * d[2] *
      this->GetLevelScalarSize(l) * this->GetTextureComponents(l);
  }
  size_t workingMemory = 0;
  if (this->Levels.size() > 1 && this->BuiltReduction == MeanAndDeviation)
  {
    const int* d = this->Levels[1].Dimensions; // the largest level built
    const size_t chunks =
      std::min(vtkSMPTools::GetEstimatedNumberOfThreads(), std::max(1, 2 * d[2] / LossChunkSlices));
    workingMemory = chunks * 4 * sizeof(double) * (d[0] + 2) * (d[1] + 2);
  }
  MemoryReservation reservation; // until the end of the build
  if (!reservation.Reserve(
        this->RequiredMemorySize + workingMemory, this->HostMemoryLimit, this->CancelRequested))
  {
    this->OutOfMemory = !this->CancelRequested;
    return false;
  }

  // Nodes
  for (int l = 0; l < static_cast<int>(this->Levels.size()); ++l)
  {
    Level& level = this->Levels[l];
    level.FirstNode = static_cast<int>(this->Nodes.size());
    for (int bz = 0; bz < level.NumberOfBricks[2]; ++bz)
    {
      for (int by = 0; by < level.NumberOfBricks[1]; ++by)
      {
        for (int bx = 0; bx < level.NumberOfBricks[0]; ++bx)
        {
          Node node;
          node.Level = l;
          node.Brick[0] = bx;
          node.Brick[1] = by;
          node.Brick[2] = bz;
          node.TextureBytes =
            static_cast<size_t>(this->GetLevelScalarSize(l)) * this->GetTextureComponents(l);
          for (int a = 0; a < 3; ++a)
          {
            const long long F = level.Factor[a];
            const long long span = static_cast<long long>(B) * F;
            const long long lo = node.Brick[a] * span;
            const long long hi = std::min<long long>(lo + span, this->Dimensions[a] - 1);
            node.Box[2 * a] = static_cast<int>(lo);
            node.Box[2 * a + 1] = static_cast<int>(hi);
            // Level voxel j is at level-0 index j * F + (F - 1) / 2. Keep the
            // voxels around the box plus one on each side.
            const double centre = 0.5 * static_cast<double>(F - 1);
            int j0 = static_cast<int>(std::floor((lo - centre) / F)) - 1;
            int j1 = static_cast<int>(std::ceil((hi - centre) / F)) + 1;
            j0 = std::max(j0, 0);
            j1 = std::min(j1, level.Dimensions[a] - 1);
            node.TextureExtent[2 * a] = j0;
            node.TextureExtent[2 * a + 1] = j1;
            node.TextureSize[a] = j1 - j0 + 1;
            node.TextureBytes *= static_cast<size_t>(node.TextureSize[a]);
          }
          node.Parent = -1;
          node.Range[0] = node.Range[1] = 0.0;
          node.HasFiniteValues = false;
          this->Nodes.push_back(std::move(node));
        }
      }
    }
  }

  // Parent/children links
  for (int l = 1; l < static_cast<int>(this->Levels.size()); ++l)
  {
    const Level& level = this->Levels[l];
    const Level& below = this->Levels[l - 1];
    for (int id = level.FirstNode; id < level.FirstNode +
           level.NumberOfBricks[0] * level.NumberOfBricks[1] * level.NumberOfBricks[2];
         ++id)
    {
      Node& node = this->Nodes[id];
      int range[3][2];
      for (int a = 0; a < 3; ++a)
      {
        const bool halved = level.Factor[a] != below.Factor[a];
        range[a][0] = halved ? 2 * node.Brick[a] : node.Brick[a];
        range[a][1] =
          std::min(halved ? 2 * node.Brick[a] + 1 : node.Brick[a], below.NumberOfBricks[a] - 1);
      }
      for (int cz = range[2][0]; cz <= range[2][1]; ++cz)
      {
        for (int cy = range[1][0]; cy <= range[1][1]; ++cy)
        {
          for (int cx = range[0][0]; cx <= range[0][1]; ++cx)
          {
            const int child =
              below.FirstNode + (cz * below.NumberOfBricks[1] + cy) * below.NumberOfBricks[0] + cx;
            node.Children.push_back(child);
            this->Nodes[child].Parent = id;
          }
        }
      }
    }
  }

  // Work of each step, in voxels read: the downsampling to level l reads
  // level l-1, the ranges of the bricks of level l read level l.
  const int numberOfLevels = static_cast<int>(this->Levels.size());
  auto voxels = [&](int l)
  {
    const int* d = this->Levels[l].Dimensions;
    return static_cast<double>(d[0]) * d[1] * d[2];
  };
  double total = 0.0;
  for (int l = 0; l < numberOfLevels; ++l)
  {
    total += voxels(l) + (l > 0 ? voxels(l - 1) : 0.0);
  }
  double base = 0.0;
  auto makeStep = [&](BuildStep& step, double work, vtkIdType units)
  {
    step.Cancel = &this->CancelRequested;
    step.Progress = &this->BuildProgress;
    step.Base = base;
    step.Weight = work / total;
    step.Total = std::max<vtkIdType>(1, units);
    base += step.Weight;
  };

  // Ranges of level 0 first: their union, the finite range of the input,
  // maps the values of the half-float levels.
  bool completed = true;
  {
    const Level& level0 = this->Levels[0];
    BuildStep step;
    makeStep(step, voxels(0),
      level0.NumberOfBricks[0] * level0.NumberOfBricks[1] * level0.NumberOfBricks[2]);
    completed = this->ComputeRanges(0, step);
  }
  if (completed)
  {
    bool any = false;
    double range[2] = { 0.0, 0.0 };
    const Level& level0 = this->Levels[0];
    const int count =
      level0.NumberOfBricks[0] * level0.NumberOfBricks[1] * level0.NumberOfBricks[2];
    for (int id = level0.FirstNode; id < level0.FirstNode + count; ++id)
    {
      const Node& node = this->Nodes[id];
      if (node.HasFiniteValues)
      {
        range[0] = any ? std::min(range[0], node.Range[0]) : node.Range[0];
        range[1] = any ? std::max(range[1], node.Range[1]) : node.Range[1];
        any = true;
      }
    }
    // Half floats are finest around 0: most of the values (the background of
    // the data) are there, however far its smallest and largest value are.
    double middle = range[0];
    DispatchInputType(this->InputScalarType, const_cast<void*>(this->GetLevelData(0)),
      [&](auto* in)
      {
        const int* dim = level0.Dimensions;
        SampleMedian(in, static_cast<vtkIdType>(dim[0]) * dim[1] * dim[2], middle);
      });
    this->HalfFloatShift = std::min(std::max(middle, range[0]), range[1]);
    const double largest =
      std::max(range[1] - this->HalfFloatShift, this->HalfFloatShift - range[0]);
    this->HalfFloatScale = largest > 0.0 ? largest / LargestStoredHalf : 1.0;
  }
  for (int l = 1; l < numberOfLevels && completed; ++l)
  {
    BuildStep step;
    makeStep(step, voxels(l - 1), this->Levels[l].Dimensions[2]);
    completed = this->BuildLevel(l, step);
  }
  // Bottom-up: a brick aggregates the ranges of its children.
  for (int l = 1; l < numberOfLevels && completed; ++l)
  {
    const Level& level = this->Levels[l];
    BuildStep step;
    makeStep(
      step, voxels(l), level.NumberOfBricks[0] * level.NumberOfBricks[1] * level.NumberOfBricks[2]);
    completed = this->ComputeRanges(l, step);
  }
  return completed;
}

//------------------------------------------------------------------------------
bool vtkVolumeBrickPyramid::BuildLevel(int l, BuildStep& step)
{
  Level& level = this->Levels[l];
  const Level& below = this->Levels[l - 1];
  int halved[3];
  for (int a = 0; a < 3; ++a)
  {
    halved[a] = level.Factor[a] != below.Factor[a];
  }
  const size_t arrayBytes = static_cast<size_t>(level.Dimensions[0]) * level.Dimensions[1] *
    level.Dimensions[2] * this->GetLevelScalarSize(l);
  const bool deviation = this->BuiltReduction == MeanAndDeviation;
  level.Data.reset(new unsigned char[arrayBytes]);
  level.Deviation.reset(deviation ? new unsigned char[arrayBytes] : nullptr);
  level.DataBytes = deviation ? 2 * arrayBytes : arrayBytes;

  void* inPtr = const_cast<void*>(this->GetLevelData(l - 1));
  const int inType = this->GetLevelDataType(l - 1);
  std::atomic<double> maximumDeviation{ this->MaximumDeviation };
  const ValueMapping map{ this->HalfFloatScale, this->HalfFloatShift };
  if (this->HalfFloatLevels)
  {
    auto* out = reinterpret_cast<Half*>(level.Data.get());
    auto* outDeviation = reinterpret_cast<Half*>(level.Deviation.get());
    const auto* inDeviation = reinterpret_cast<const Half*>(below.Deviation.get());
    if (inType == HalfFloatType)
    {
      Downsample(static_cast<const Half*>(inPtr), inDeviation, below.Dimensions, out, outDeviation,
        level.Dimensions, halved, this->BuiltReduction, map, step, maximumDeviation);
    }
    else
    {
      DispatchInputType(inType, inPtr,
        [&](auto* in)
        {
          Downsample(in, inDeviation, below.Dimensions, out, outDeviation, level.Dimensions, halved,
            this->BuiltReduction, map, step, maximumDeviation);
        });
    }
  }
  else
  {
    DispatchTextureType(this->TextureScalarType, level.Data.get(),
      [&](auto* out)
      {
        using TOut = typename std::remove_pointer<decltype(out)>::type;
        auto* outDeviation = reinterpret_cast<TOut*>(level.Deviation.get());
        const auto* inDeviation = reinterpret_cast<const TOut*>(below.Deviation.get());
        DispatchInputType(inType, inPtr,
          [&](auto* in)
          {
            Downsample(in, inDeviation, below.Dimensions, out, outDeviation, level.Dimensions,
              halved, this->BuiltReduction, map, step, maximumDeviation);
          });
      });
  }
  this->MaximumDeviation = maximumDeviation.load();
  return !step.Cancelled();
}

//------------------------------------------------------------------------------
bool vtkVolumeBrickPyramid::ComputeRanges(int l, BuildStep& step)
{
  const Level& level = this->Levels[l];
  const int first = level.FirstNode;
  const int count = level.NumberOfBricks[0] * level.NumberOfBricks[1] * level.NumberOfBricks[2];
  void* data = const_cast<void*>(this->GetLevelData(l));
  const int type = this->GetLevelDataType(l);
  const ValueMapping map{ this->HalfFloatScale, this->HalfFloatShift };
  vtkSMPTools::For(first, first + count,
    [&](vtkIdType begin, vtkIdType end)
    {
      for (vtkIdType id = begin; id < end && !step.Cancelled(); ++id, step.Advance(1))
      {
        Node& node = this->Nodes[id];
        if (type == HalfFloatType)
        {
          ExtentRange(static_cast<const Half*>(data), level.Dimensions, node.TextureExtent,
            node.Range, node.HasFiniteValues, map);
        }
        else
        {
          DispatchInputType(type, data,
            [&](auto* in) {
              ExtentRange(
                in, level.Dimensions, node.TextureExtent, node.Range, node.HasFiniteValues);
            });
        }
        // Children were done at the level below.
        for (int child : node.Children)
        {
          const Node& c = this->Nodes[child];
          if (!c.HasFiniteValues)
          {
            continue;
          }
          if (!node.HasFiniteValues)
          {
            node.Range[0] = c.Range[0];
            node.Range[1] = c.Range[1];
            node.HasFiniteValues = true;
          }
          else
          {
            node.Range[0] = std::min(node.Range[0], c.Range[0]);
            node.Range[1] = std::max(node.Range[1], c.Range[1]);
          }
        }
      }
    });
  return !step.Cancelled();
}

//------------------------------------------------------------------------------
void vtkVolumeBrickPyramid::ExtractBrick(int nodeId, void* buffer) const
{
  const Node& node = this->Nodes[nodeId];
  const Level& level = this->Levels[node.Level];
  void* data = const_cast<void*>(this->GetLevelData(node.Level));
  if (this->IsHalfFloatLevel(node.Level))
  {
    if (this->GetTextureComponents(node.Level) == 2)
    {
      CopyExtentWithDeviation(static_cast<const Half*>(data),
        reinterpret_cast<const Half*>(level.Deviation.get()), level.Dimensions, node.TextureExtent,
        static_cast<Half*>(buffer));
    }
    else
    {
      CopyExtent(static_cast<const Half*>(data), level.Dimensions, node.TextureExtent,
        static_cast<Half*>(buffer));
    }
    return;
  }
  if (this->GetTextureComponents(node.Level) == 2)
  {
    DispatchTextureType(this->TextureScalarType, buffer,
      [&](auto* out)
      {
        using T = typename std::remove_pointer<decltype(out)>::type;
        CopyExtentWithDeviation(static_cast<const T*>(data),
          reinterpret_cast<const T*>(level.Deviation.get()), level.Dimensions, node.TextureExtent,
          out);
      });
    return;
  }
  const int inType = this->GetLevelDataType(node.Level);
  DispatchTextureType(this->TextureScalarType, buffer,
    [&](auto* out)
    {
      DispatchInputType(
        inType, data, [&](auto* in) { CopyExtent(in, level.Dimensions, node.TextureExtent, out); });
    });
}

//------------------------------------------------------------------------------
void vtkVolumeBrickPyramid::GetTextureCoordinateMapping(
  int regionId, int textureId, double scale[3], double shift[3]) const
{
  const Node& region = this->Nodes[regionId];
  const Node& node = this->Nodes[textureId];
  const Level& level = this->Levels[node.Level];
  for (int a = 0; a < 3; ++a)
  {
    const double F = level.Factor[a];
    const double N = node.TextureSize[a];
    const double lo = region.Box[2 * a];
    const double hi = region.Box[2 * a + 1];
    const double firstVoxel = node.TextureExtent[2 * a] * F + 0.5 * (F - 1.0);
    scale[a] = (hi - lo) / (F * N);
    shift[a] = ((lo - firstVoxel) / F + 0.5) / N;
  }
}

//------------------------------------------------------------------------------
bool vtkVolumeBrickPyramid::ComputeEyeIndex(
  const ViewParameters& view, double eyeIndex[3], double dirIndex[3]) const
{
  double worldToIndex[16];
  vtkMatrix4x4::Invert(view.IndexToWorld, worldToIndex);
  Transform(worldToIndex, view.Eye, eyeIndex);
  for (int r = 0; r < 3; ++r)
  {
    dirIndex[r] = worldToIndex[4 * r] * view.Direction[0] +
      worldToIndex[4 * r + 1] * view.Direction[1] + worldToIndex[4 * r + 2] * view.Direction[2];
  }
  return true;
}

//------------------------------------------------------------------------------
double vtkVolumeBrickPyramid::ProjectedError(
  const ViewParameters& view, const double eyeIndex[3], const Node& node, int level) const
{
  const int* factor = this->Levels[level].Factor;
  double voxel = 0.0;
  for (int a = 0; a < 3; ++a)
  {
    const double column = std::sqrt(view.IndexToWorld[a] * view.IndexToWorld[a] +
      view.IndexToWorld[4 + a] * view.IndexToWorld[4 + a] +
      view.IndexToWorld[8 + a] * view.IndexToWorld[8 + a]);
    voxel = std::max(voxel, column * factor[a]);
  }
  if (view.ParallelProjection)
  {
    return voxel * view.PixelScale;
  }
  // Closest point of the box to the camera (computed in index space).
  double closest[3];
  for (int a = 0; a < 3; ++a)
  {
    closest[a] = std::min(std::max(eyeIndex[a], static_cast<double>(node.Box[2 * a])),
      static_cast<double>(node.Box[2 * a + 1]));
  }
  double closestWorld[3];
  Transform(view.IndexToWorld, closest, closestWorld);
  const double dx = closestWorld[0] - view.Eye[0];
  const double dy = closestWorld[1] - view.Eye[1];
  const double dz = closestWorld[2] - view.Eye[2];
  const double distance = std::sqrt(dx * dx + dy * dy + dz * dz);
  if (distance <= 1e-12 * voxel)
  {
    return std::numeric_limits<double>::infinity();
  }
  return voxel * view.PixelScale / distance;
}

//------------------------------------------------------------------------------
double vtkVolumeBrickPyramid::NearestDepth(const ViewParameters& view, const Node& node) const
{
  // World direction of projection times the index to world matrix: the depth
  // is linear in index space, its minimum is at a corner of the box.
  double depth = 0.0;
  for (int r = 0; r < 3; ++r)
  {
    depth += view.Direction[r] * view.IndexToWorld[4 * r + 3];
  }
  for (int a = 0; a < 3; ++a)
  {
    double slope = 0.0;
    for (int r = 0; r < 3; ++r)
    {
      slope += view.Direction[r] * view.IndexToWorld[4 * r + a];
    }
    depth += std::min(slope * node.Box[2 * a], slope * node.Box[2 * a + 1]);
  }
  return depth;
}

//------------------------------------------------------------------------------
bool vtkVolumeBrickPyramid::IsInFrustum(const double indexToClip[16], const Node& node) const
{
  int outside[6] = { 0, 0, 0, 0, 0, 0 };
  for (int c = 0; c < 8; ++c)
  {
    const double p[3] = { static_cast<double>(node.Box[(c & 1) ? 1 : 0]),
      static_cast<double>(node.Box[(c & 2) ? 3 : 2]),
      static_cast<double>(node.Box[(c & 4) ? 5 : 4]) };
    double clip[4];
    for (int r = 0; r < 4; ++r)
    {
      clip[r] = indexToClip[4 * r] * p[0] + indexToClip[4 * r + 1] * p[1] +
        indexToClip[4 * r + 2] * p[2] + indexToClip[4 * r + 3];
    }
    const double w = clip[3];
    outside[0] += clip[0] < -w;
    outside[1] += clip[0] > w;
    outside[2] += clip[1] < -w;
    outside[3] += clip[1] > w;
    outside[4] += clip[2] < -w;
    outside[5] += clip[2] > w;
  }
  for (int plane = 0; plane < 6; ++plane)
  {
    if (outside[plane] == 8)
    {
      return false;
    }
  }
  return true;
}

//------------------------------------------------------------------------------
bool vtkVolumeBrickPyramid::IsClipped(const ViewParameters& view, const Node& node) const
{
  const size_t numberOfPlanes = view.ClippingPlanes.size() / 6;
  if (numberOfPlanes == 0)
  {
    return false;
  }
  double corners[8][3];
  for (int c = 0; c < 8; ++c)
  {
    const double p[3] = { static_cast<double>(node.Box[(c & 1) ? 1 : 0]),
      static_cast<double>(node.Box[(c & 2) ? 3 : 2]),
      static_cast<double>(node.Box[(c & 4) ? 5 : 4]) };
    Transform(view.IndexToWorld, p, corners[c]);
  }
  for (size_t plane = 0; plane < numberOfPlanes; ++plane)
  {
    const double* origin = &view.ClippingPlanes[6 * plane];
    const double* normal = origin + 3;
    bool allClipped = true;
    for (int c = 0; c < 8 && allClipped; ++c)
    {
      const double d = (corners[c][0] - origin[0]) * normal[0] +
        (corners[c][1] - origin[1]) * normal[1] + (corners[c][2] - origin[2]) * normal[2];
      allClipped = d < 0.0;
    }
    if (allClipped)
    {
      return true;
    }
  }
  return false;
}

//------------------------------------------------------------------------------
void vtkVolumeBrickPyramid::SelectCut(
  const ViewParameters& view, const VisibilityFunction& visible, Cut& cut) const
{
  cut.Leaves.clear();
  cut.LeafTextures.clear();
  cut.LoadOrder.clear();
  cut.LoadBytes = 0;
  cut.BudgetLimited = false;
  const int root = this->GetRootNode();
  if (root < 0)
  {
    return;
  }

  double eyeIndex[3], dirIndex[3];
  this->ComputeEyeIndex(view, eyeIndex, dirIndex);
  double indexToClip[16];
  vtkMatrix4x4::Multiply4x4(view.WorldToClip, view.IndexToWorld, indexToClip);

  auto accept = [&](const Node& node)
  {
    if (!node.HasFiniteValues)
    {
      return false;
    }
    if (visible && !visible(node.Range[0], node.Range[1]))
    {
      return false;
    }
    if (this->IsClipped(view, node))
    {
      return false;
    }
    return !view.FrustumCulling || this->IsInFrustum(indexToClip, node);
  };

  if (!accept(this->Nodes[root]))
  {
    return;
  }

  // Bricks that could replace a part of a selected brick by a finer texture.
  // Error is the projected voxel size, in the box of the brick, of the texture
  // it is drawn from without its own (its parent's).
  struct Candidate
  {
    double Error;
    double Depth;
    int Node;
  };
  // Largest error first, wherever the brick is: the budget goes to the bricks
  // that gain most. In perspective these are the nearest ones; in parallel
  // projection, where all have the same error, ties go to the nearest too. So
  // a budget too small for the finest level is spent across the whole view,
  // front to back, not on one side of it. Last, ties by node id, for a
  // deterministic order.
  auto compare = [](const Candidate& a, const Candidate& b)
  {
    if (a.Error != b.Error)
    {
      return a.Error < b.Error;
    }
    return a.Depth != b.Depth ? a.Depth > b.Depth : a.Node > b.Node;
  };
  std::priority_queue<Candidate, std::vector<Candidate>, decltype(compare)> queue(compare);

  // Selects a brick with its own texture: drawn as it is, or, where its voxels
  // are too large on the screen, by its children.
  auto select = [&](int id)
  {
    const Node& node = this->Nodes[id];
    cut.LoadOrder.push_back(id);
    cut.LoadBytes += node.TextureBytes;
    if (node.Level == 0 ||
      !(this->ProjectedError(view, eyeIndex, node, node.Level) > view.MaximumScreenSpaceError))
    {
      cut.Leaves.push_back(id);
      cut.LeafTextures.push_back(id);
      return;
    }
    // Children rejected by accept() are not drawn; with none left, nothing
    // is drawn in this box.
    for (int child : node.Children)
    {
      const Node& childNode = this->Nodes[child];
      if (!accept(childNode))
      {
        continue;
      }
      const double error = this->ProjectedError(view, eyeIndex, childNode, node.Level);
      if (error > view.MaximumScreenSpaceError)
      {
        const double depth = view.ParallelProjection ? this->NearestDepth(view, childNode) : 0.0;
        queue.push({ error, depth, child });
      }
      else
      {
        // Far enough for the texture of this brick
        cut.Leaves.push_back(child);
        cut.LeafTextures.push_back(id);
      }
    }
  };

  select(root);
  while (!queue.empty())
  {
    const int id = queue.top().Node;
    queue.pop();
    if (cut.LoadBytes + this->Nodes[id].TextureBytes <= view.MemoryBudget)
    {
      select(id);
    }
    else
    {
      // No room for its texture: drawn from its parent's
      cut.Leaves.push_back(id);
      cut.LeafTextures.push_back(this->Nodes[id].Parent);
      cut.BudgetLimited = true;
    }
  }
}

//------------------------------------------------------------------------------
bool vtkVolumeBrickPyramid::ComputeRenderOrder(const ViewParameters& view, const Cut& cut,
  const std::function<bool(int)>& isResident, std::vector<Draw>& order) const
{
  order.clear();
  const int root = this->GetRootNode();
  if (root < 0 || cut.Leaves.empty())
  {
    return true;
  }

  // Texture the cut gives each selected brick (-1: not selected), and the
  // ancestors of selected bricks.
  std::vector<int> leafTexture(this->Nodes.size(), -1);
  std::vector<unsigned char> onPath(this->Nodes.size(), 0);
  for (size_t i = 0; i < cut.Leaves.size(); ++i)
  {
    leafTexture[cut.Leaves[i]] = i < cut.LeafTextures.size() ? cut.LeafTextures[i] : cut.Leaves[i];
  }
  for (int leaf : cut.Leaves)
  {
    for (int p = this->Nodes[leaf].Parent; p >= 0 && !onPath[p]; p = this->Nodes[p].Parent)
    {
      onPath[p] = 1;
    }
  }

  double eyeIndex[3], dirIndex[3];
  this->ComputeEyeIndex(view, eyeIndex, dirIndex);

  // Key 0 for the child on the far side of the split plane along an axis.
  auto farFirstKey = [&](const Node& parent, const Node& child, int axis)
  {
    const Node& first = this->Nodes[parent.Children.front()];
    const Node& last = this->Nodes[parent.Children.back()];
    if (first.Brick[axis] == last.Brick[axis])
    {
      return 0; // not split along this axis
    }
    const bool isUpper = child.Brick[axis] != first.Brick[axis];
    const double plane = first.Box[2 * axis + 1];
    bool upperIsFar;
    if (view.ParallelProjection)
    {
      upperIsFar = dirIndex[axis] > 0.0;
    }
    else
    {
      upperIsFar = eyeIndex[axis] < plane;
    }
    return (isUpper == upperIsFar) ? 0 : 1;
  };

  // Nearest resident brick among a node of the current path and its
  // ancestors (-1: none).
  std::vector<int> resident(this->Nodes.size(), -1);
  bool complete = true;
  // Appends the boxes of a subtree to `out`, back to front. Returns the
  // texture all of them are drawn from, -1 if none is drawn, -2 if several
  // textures are used.
  std::function<int(int, int, std::vector<Draw>&)> visit = [&](int id, int parentResident,
                                                             std::vector<Draw>& out) -> int
  {
    resident[id] = isResident(id) ? id : parentResident;
    if (leafTexture[id] >= 0)
    {
      // The texture of the cut is this brick or an ancestor: on this path.
      const int wanted = leafTexture[id];
      const int texture = resident[wanted];
      complete = complete && texture == wanted;
      if (texture < 0)
      {
        return -1;
      }
      out.push_back({ id, texture });
      return texture;
    }
    if (!onPath[id])
    {
      return -1;
    }
    const Node& node = this->Nodes[id];
    std::vector<std::pair<int, int>> sorted; // (key, child)
    sorted.reserve(node.Children.size());
    for (int child : node.Children)
    {
      if (leafTexture[child] < 0 && !onPath[child])
      {
        continue;
      }
      const Node& c = this->Nodes[child];
      const int key =
        farFirstKey(node, c, 2) * 4 + farFirstKey(node, c, 1) * 2 + farFirstKey(node, c, 0);
      sorted.emplace_back(key, child);
    }
    std::sort(sorted.begin(), sorted.end());
    std::vector<Draw> local;
    int common = -1;
    for (const auto& entry : sorted)
    {
      const int texture = visit(entry.second, resident[id], local);
      if (texture != -1)
      {
        common = common == -1 ? texture : (common == texture ? common : -2);
      }
    }
    // Drawn from a single texture that covers this box (this brick or an
    // ancestor: levels grow towards the root): one box. Its parts the cut
    // dropped are outside the view, clipped, fully transparent or blank.
    if (common >= 0 && this->Nodes[common].Level >= node.Level)
    {
      out.push_back({ id, common });
      return common;
    }
    out.insert(out.end(), local.begin(), local.end());
    return local.empty() ? -1 : -2;
  };
  visit(root, -1, order);
  return complete;
}

//------------------------------------------------------------------------------
void vtkVolumeBrickPyramid::PrintSelf(ostream& os, vtkIndent indent)
{
  this->Superclass::PrintSelf(os, indent);
  os << indent << "BrickSize: " << this->BrickSize << "\n";
  os << indent << "Dimensions: " << this->Dimensions[0] << " " << this->Dimensions[1] << " "
     << this->Dimensions[2] << "\n";
  os << indent << "NumberOfLevels: " << this->Levels.size() << "\n";
  os << indent << "NumberOfNodes: " << this->Nodes.size() << "\n";
  os << indent << "TextureScalarType: " << this->TextureScalarType << "\n";
  os << indent << "HalfFloatLevels: " << this->HalfFloatLevels << "\n";
}
VTK_ABI_NAMESPACE_END
