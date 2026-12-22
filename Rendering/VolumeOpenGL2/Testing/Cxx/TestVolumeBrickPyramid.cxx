// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause
// Checks vtkVolumeBrickPyramid without OpenGL: levels, brick boxes, texture
// coordinates, value ranges, frustum culling, budget, and the back-to-front
// order (by casting rays).

#include "vtkFloatArray.h"
#include "vtkImageData.h"
#include "vtkMatrix4x4.h"
#include "vtkNew.h"
#include "vtkPointData.h"
#include "vtkShortArray.h"
#include "vtkUnsignedCharArray.h"
#include "vtkVolumeBrickPyramid.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <thread>
#include <vector>

namespace
{
int Failures = 0;

#define CHECK(cond)                                                                                \
  do                                                                                               \
  {                                                                                                \
    if (!(cond))                                                                                   \
    {                                                                                              \
      std::cerr << __FILE__ << ":" << __LINE__ << ": check failed: " #cond << std::endl;           \
      ++Failures;                                                                                  \
    }                                                                                              \
  } while (false)

//------------------------------------------------------------------------------
// Statistics of the level-0 data that a level voxel represents, computed from
// level 0 (independent of the build), NaN-aware, as the reduction defines
// them:
// - Maximum and Minimum: the extreme.
// - MeanAndDeviation: the mean, and the variance around it of the linear
//   interpolation of level 0: the mean of the variances of the source voxels,
//   plus the variance of the interpolation of their means over the cell between
//   them, plus what the interpolation of the means of this level loses
//   (ComputeInterpolationLoss). The interpolations are sampled with Simpson's
//   rule (exact for the square of a linear interpolation). Along the axes not
//   halved, the cell is interpolated with its neighbours and the variance
//   averaged over the voxel.
//   Beyond the border the last voxel is repeated. NaN source voxels do not
//   count: they take the mean of the others, and the variance is per valid
//   voxel. A NaN neighbour takes the value of the voxel.
using Stats = std::pair<double, double>;
using StatsCache = std::map<std::array<int, 4>, Stats>;
Stats ExpectedLevelStats(const std::vector<std::vector<float>>& levels,
  const std::vector<std::array<int, 3>>& dims, const std::vector<std::array<int, 3>>& halved,
  int level, int i, int j, int k, int reduction, StatsCache& cache);

//------------------------------------------------------------------------------
// Mean of the level-0 voxels of a voxel, level by level (NaN-aware).
double ExpectedMean(const std::vector<std::vector<float>>& levels,
  const std::vector<std::array<int, 3>>& dims, const std::vector<std::array<int, 3>>& halved,
  int level, int i, int j, int k)
{
  if (level == 0)
  {
    return levels[0][(static_cast<size_t>(k) * dims[0][1] + j) * dims[0][0] + i];
  }
  const std::array<int, 3>& h = halved[level];
  double sum = 0.0;
  int count = 0;
  for (int c = 0; c < (h[0] + 1) * (h[1] + 1) * (h[2] + 1); ++c)
  {
    const int d[3] = { c % (h[0] + 1), c / (h[0] + 1) % (h[1] + 1), c / (h[0] + 1) / (h[1] + 1) };
    int id[3] = { i, j, k };
    for (int a = 0; a < 3; ++a)
    {
      id[a] = std::min(h[a] ? 2 * id[a] + d[a] : id[a], dims[level - 1][a] - 1);
    }
    const double v = ExpectedMean(levels, dims, halved, level - 1, id[0], id[1], id[2]);
    if (std::isfinite(v))
    {
      sum += v;
      ++count;
    }
  }
  return count ? sum / count : std::numeric_limits<double>::quiet_NaN();
}

//------------------------------------------------------------------------------
// Variance of the means of a level that their interpolation loses, around a
// voxel: the mean over the 8 cells around it of the mean square of the means,
// without the interpolation along the halved axes (the two ends of the cell)
// and with it (Simpson's rule).
double ComputeInterpolationLoss(const std::vector<std::vector<float>>& levels,
  const std::vector<std::array<int, 3>>& dims, const std::vector<std::array<int, 3>>& halved,
  int level, int i, int j, int k)
{
  const int voxel[3] = { i, j, k };
  double neighbours[27];
  for (int n = 0; n < 27; ++n)
  {
    const int d[3] = { n % 3 - 1, n / 3 % 3 - 1, n / 9 - 1 };
    int id[3];
    for (int a = 0; a < 3; ++a)
    {
      id[a] = std::min(std::max(voxel[a] + d[a], 0), dims[level][a] - 1);
    }
    neighbours[n] = ExpectedMean(levels, dims, halved, level, id[0], id[1], id[2]);
  }
  const double interpolated[3] = { 1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0 };
  const double ends[3] = { 0.5, 0.0, 0.5 };
  double loss = 0.0;
  for (int cell = 0; cell < 8; ++cell)
  {
    double corners[8];
    double sum = 0.0;
    int count = 0;
    for (int c = 0; c < 8; ++c)
    {
      int n = 0;
      for (int a = 0, step = 1; a < 3; ++a, step *= 3)
      {
        n += step * (((cell >> a) & 1) + ((c >> a) & 1));
      }
      corners[c] = neighbours[n];
      if (std::isfinite(corners[c]))
      {
        sum += corners[c];
        ++count;
      }
    }
    if (count == 0)
    {
      continue;
    }
    for (int p = 0; p < 27; ++p)
    {
      const int s[3] = { p % 3, p / 3 % 3, p / 9 };
      double weightWith = 1.0, weightWithout = 1.0;
      for (int a = 0; a < 3; ++a)
      {
        weightWith *= interpolated[s[a]];
        weightWithout *= halved[level][a] ? ends[s[a]] : interpolated[s[a]];
      }
      double value = 0.0;
      for (int c = 0; c < 8; ++c)
      {
        double w = 1.0;
        for (int a = 0; a < 3; ++a)
        {
          w *= ((c >> a) & 1) ? 0.5 * s[a] : 1.0 - 0.5 * s[a];
        }
        value += w * ((std::isfinite(corners[c]) ? corners[c] : sum / count) - sum / count);
      }
      loss += (weightWithout - weightWith) * value * value / 8.0;
    }
  }
  return loss;
}

//------------------------------------------------------------------------------
Stats ComputeLevelStats(const std::vector<std::vector<float>>& levels,
  const std::vector<std::array<int, 3>>& dims, const std::vector<std::array<int, 3>>& halved,
  int level, int i, int j, int k, int reduction, StatsCache& cache)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  if (level == 0)
  {
    return { levels[0][(static_cast<size_t>(k) * dims[0][1] + j) * dims[0][0] + i], 0.0 };
  }
  const std::array<int, 3>& below = dims[level - 1];
  const std::array<int, 3>& h = halved[level];
  const int first[3] = { h[0] ? 2 * i : i, h[1] ? 2 * j : j, h[2] ? 2 * k : k };
  auto source = [&](int x, int y, int z)
  {
    return ExpectedLevelStats(levels, dims, halved, level - 1,
      std::min(std::max(x, 0), below[0] - 1), std::min(std::max(y, 0), below[1] - 1),
      std::min(std::max(z, 0), below[2] - 1), reduction, cache);
  };

  // the source voxels
  double cell[2][2][2];
  double sum = 0.0, sumVariances = 0.0, extreme = 0.0;
  int count = 0;
  for (int dz = 0; dz <= h[2]; ++dz)
    for (int dy = 0; dy <= h[1]; ++dy)
      for (int dx = 0; dx <= h[0]; ++dx)
      {
        const Stats v = source(first[0] + dx, first[1] + dy, first[2] + dz);
        cell[dz][dy][dx] = v.first;
        if (!std::isfinite(v.first))
        {
          continue;
        }
        if (count == 0 ||
          (reduction == vtkVolumeBrickPyramid::Maximum ? v.first > extreme : v.first < extreme))
        {
          extreme = v.first;
        }
        sum += v.first;
        sumVariances += v.second;
        ++count;
      }
  if (count == 0)
  {
    return { nan, nan };
  }
  if (reduction != vtkVolumeBrickPyramid::MeanAndDeviation)
  {
    return { extreme, extreme };
  }

  // positions over the voxel along the axes not halved: Simpson's rule in each
  // half (the field has a kink at the voxel)
  const double halves[6] = { -0.5, -0.25, 0.0, 0.0, 0.25, 0.5 };
  const double simpson[6] = { 1.0, 4.0, 1.0, 1.0, 4.0, 1.0 };
  int positions[3];
  for (int a = 0; a < 3; ++a)
  {
    positions[a] = (h[a] || below[a] == 1) ? 1 : 6;
  }
  double variance = 0.0;
  double planes = 0.0;
  for (int pz = 0; pz < positions[2]; ++pz)
    for (int py = 0; py < positions[1]; ++py)
      for (int px = 0; px < positions[0]; ++px)
      {
        const int p[3] = { px, py, pz };
        int neighbour[3] = { 0, 0, 0 };
        double weight[3] = { 0.0, 0.0, 0.0 };
        double planeWeight = 1.0;
        for (int a = 0; a < 3; ++a)
        {
          if (positions[a] > 1)
          {
            neighbour[a] = p[a] < 3 ? -1 : 1;
            weight[a] = std::abs(halves[p[a]]);
            planeWeight *= simpson[p[a]];
          }
        }
        // the corners of the cell, interpolated along the axes not halved
        double corner[2][2][2];
        double cornerSum = 0.0;
        int corners = 0;
        for (int dz = 0; dz <= h[2]; ++dz)
          for (int dy = 0; dy <= h[1]; ++dy)
            for (int dx = 0; dx <= h[0]; ++dx)
            {
              const bool valid = std::isfinite(cell[dz][dy][dx]);
              const double own = valid ? cell[dz][dy][dx] : sum / count;
              double value = 0.0;
              for (int q = 0; q < 8; ++q)
              {
                const int o[3] = { q & 1, (q >> 1) & 1, (q >> 2) & 1 };
                double w = 1.0;
                for (int a = 0; a < 3; ++a)
                {
                  w *= o[a] ? weight[a] : 1.0 - weight[a];
                }
                if (w > 0.0)
                {
                  const double v = source(first[0] + dx + o[0] * neighbour[0],
                    first[1] + dy + o[1] * neighbour[1], first[2] + dz + o[2] * neighbour[2])
                                     .first;
                  value += w * (valid && std::isfinite(v) ? v : own);
                }
              }
              corner[dz][dy][dx] = value;
              cornerSum += value;
              ++corners;
            }
        const double mean = cornerSum / corners;
        double squares = 0.0;
        double samples = 0.0;
        const int m = 3; // samples of the interpolation along an axis
        for (int sz = 0; sz < (h[2] ? m : 1); ++sz)
          for (int sy = 0; sy < (h[1] ? m : 1); ++sy)
            for (int sx = 0; sx < (h[0] ? m : 1); ++sx)
            {
              const int s[3] = { sx, sy, sz };
              double t[3];
              double w = 1.0;
              for (int a = 0; a < 3; ++a)
              {
                t[a] = !h[a] ? 0.0 : static_cast<double>(s[a]) / (m - 1);
                w *= h[a] ? simpson[s[a]] : 1.0;
              }
              double value = 0.0;
              for (int dz = 0; dz <= h[2]; ++dz)
                for (int dy = 0; dy <= h[1]; ++dy)
                  for (int dx = 0; dx <= h[0]; ++dx)
                  {
                    value += (dx ? t[0] : 1.0 - t[0]) * (dy ? t[1] : 1.0 - t[1]) *
                      (dz ? t[2] : 1.0 - t[2]) * corner[dz][dy][dx];
                  }
              squares += w * (value - mean) * (value - mean);
              samples += w;
            }
        variance += planeWeight * squares / samples * corners / count;
        planes += planeWeight;
      }
  return { sum / count,
    variance / planes + sumVariances / count +
      ComputeInterpolationLoss(levels, dims, halved, level, i, j, k) };
}

Stats ExpectedLevelStats(const std::vector<std::vector<float>>& levels,
  const std::vector<std::array<int, 3>>& dims, const std::vector<std::array<int, 3>>& halved,
  int level, int i, int j, int k, int reduction, StatsCache& cache)
{
  const std::array<int, 4> key = { level, i, j, k };
  const auto it = cache.find(key);
  if (it != cache.end())
  {
    return it->second;
  }
  const Stats stats = ComputeLevelStats(levels, dims, halved, level, i, j, k, reduction, cache);
  cache[key] = stats;
  return stats;
}

//------------------------------------------------------------------------------
// Half-precision conversions: every half survives a round trip, floats round
// to the nearest half (ties to even), with subnormals, overflow, NaN.
void CheckHalfFloat()
{
  int roundTripErrors = 0;
  for (unsigned int h = 0; h < 0x10000u; ++h)
  {
    const auto half = static_cast<unsigned short>(h);
    const float f = vtkVolumeBrickPyramid::HalfToFloat(half);
    const bool isNaN = (h & 0x7C00u) == 0x7C00u && (h & 0x3FFu) != 0;
    if (isNaN ? !std::isnan(f) : vtkVolumeBrickPyramid::FloatToHalf(f) != half)
    {
      ++roundTripErrors;
    }
  }
  CHECK(roundTripErrors == 0);

  auto H = vtkVolumeBrickPyramid::FloatToHalf;
  auto F = vtkVolumeBrickPyramid::HalfToFloat;
  CHECK(H(1.0f) == 0x3C00u && H(-2.0f) == 0xC000u && H(0.5f) == 0x3800u);
  CHECK(H(65504.0f) == 0x7BFFu && H(65519.0f) == 0x7BFFu && H(65520.0f) == 0x7C00u);
  CHECK(H(std::numeric_limits<float>::infinity()) == 0x7C00u);
  CHECK(std::isnan(F(H(std::numeric_limits<float>::quiet_NaN()))));
  CHECK(F(H(std::ldexp(1.0f, -24))) == std::ldexp(1.0f, -24)); // smallest subnormal
  CHECK(H(std::ldexp(1.0f, -25)) == 0u);                       // tie: to even (zero)
  CHECK(H(std::ldexp(1.5f, -25)) == 1u);
  CHECK(H(std::ldexp(3.0f, -25)) == 2u);             // tie between 1 and 2: to even
  CHECK(H(1.0f + std::ldexp(1.0f, -11)) == 0x3C00u); // tie: to even
  CHECK(H(1.0f + std::ldexp(3.0f, -11)) == 0x3C02u); // tie: to even
  CHECK(H(1.0f + std::ldexp(1.0f, -10)) == 0x3C01u);
  CHECK(H(std::ldexp(2047.0f, -25)) == 0x0400u); // subnormal rounding up to the smallest normal

  // random floats in [0, 1]: the nearest half
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  int roundingErrors = 0;
  for (int i = 0; i < 100000; ++i)
  {
    const float f = std::ldexp(unit(rng), -static_cast<int>(unit(rng) * 30.0f));
    const unsigned short h = H(f);
    const double error = std::abs(static_cast<double>(F(h)) - f);
    const double below = h > 0 ? std::abs(static_cast<double>(F(h - 1)) - f) : 1e30;
    const double above = std::abs(static_cast<double>(F(h + 1)) - f);
    if (error > below || error > above)
    {
      ++roundingErrors;
    }
  }
  CHECK(roundingErrors == 0);
}

//------------------------------------------------------------------------------
// Voxels of the bricks against the direct computation: values, and the
// deviations of the coarse levels of MeanAndDeviation. Coarse levels of a
// float input are half floats: each level rounds to 2^-12 of the largest
// difference from the median at most, and reduces values that are already rounded.
void CheckBrickContents(vtkVolumeBrickPyramid* pyramid,
  const std::vector<std::vector<float>>& levels, const std::vector<std::array<int, 3>>& levelDims,
  const std::vector<std::array<int, 3>>& halved, std::mt19937& rng)
{
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const int reduction = pyramid->GetBuiltReduction();
  StatsCache cache;
  double largestDeviation = 0.0;
  double halfScale, halfShift;
  pyramid->GetHalfFloatMapping(halfScale, halfShift);
  const auto& rootNode = pyramid->GetNode(pyramid->GetRootNode());
  CHECK(halfShift > rootNode.Range[0] && halfShift < rootNode.Range[1]);
  // the largest difference from the shift
  const double halfRange = std::max(rootNode.Range[1] - halfShift, halfShift - rootNode.Range[0]);
  CHECK(std::abs(halfScale * 16384.0 - halfRange) <= 1e-12 * halfRange);
  for (int id = 0; id < pyramid->GetNumberOfNodes(); ++id)
  {
    const auto& node = pyramid->GetNode(id);
    const int* n = node.TextureSize;
    const int components = pyramid->GetTextureComponents(node.Level);
    CHECK(components ==
      ((node.Level > 0 && reduction == vtkVolumeBrickPyramid::MeanAndDeviation) ? 2 : 1));
    const bool half = pyramid->IsHalfFloatLevel(node.Level);
    CHECK(half == (node.Level > 0));
    const size_t values = static_cast<size_t>(n[0]) * n[1] * n[2] * components;
    CHECK(node.TextureBytes == values * (half ? 2 : 4));
    CHECK(pyramid->GetLevelScalarSize(node.Level) == (half ? 2 : 4));
    std::vector<float> brick(values);
    if (half)
    {
      std::vector<unsigned short> raw(values);
      pyramid->ExtractBrick(id, raw.data());
      for (size_t v = 0; v < values; ++v)
      {
        const double stored = vtkVolumeBrickPyramid::HalfToFloat(raw[v]);
        const bool deviation = components == 2 && (v % 2) == 1;
        brick[v] = static_cast<float>(stored * halfScale + (deviation ? 0.0 : halfShift));
      }
    }
    else
    {
      pyramid->ExtractBrick(id, brick.data());
    }
    const double tolerance = half ? node.Level * std::ldexp(halfRange, -11) : 0.0;
    for (int s = 0; s < 20; ++s)
    {
      const int i = static_cast<int>(uniform(rng) * n[0]);
      const int j = static_cast<int>(uniform(rng) * n[1]);
      const int k = static_cast<int>(uniform(rng) * n[2]);
      const auto expected =
        ExpectedLevelStats(levels, levelDims, halved, node.Level, node.TextureExtent[0] + i,
          node.TextureExtent[2] + j, node.TextureExtent[4] + k, reduction, cache);
      const size_t index = (static_cast<size_t>(k) * n[1] + j) * n[0] + i;
      const float got = brick[index * components];
      if (std::isnan(expected.first))
      {
        CHECK(std::isnan(got));
        continue;
      }
      CHECK(std::abs(got - expected.first) <= tolerance + 1e-5 * (1.0 + std::abs(expected.first)));
      if (components == 2)
      {
        const double deviation = std::sqrt(expected.second);
        const float gotDeviation = brick[index * components + 1];
        CHECK(std::abs(gotDeviation - deviation) <= tolerance + 1e-4 * (1.0 + deviation));
        largestDeviation = std::max(largestDeviation, deviation);
      }
    }
  }
  if (reduction == vtkVolumeBrickPyramid::MeanAndDeviation)
  {
    CHECK(largestDeviation > 0.1);
    CHECK(pyramid->GetMaximumDeviation() >= largestDeviation - 4 * std::ldexp(halfRange, -11));
  }
  else
  {
    CHECK(pyramid->GetMaximumDeviation() == 0.0);
  }
}

//------------------------------------------------------------------------------
void FullCut(vtkVolumeBrickPyramid* pyramid, vtkVolumeBrickPyramid::Cut& cut)
{
  vtkVolumeBrickPyramid::ViewParameters view;
  vtkMatrix4x4::Identity(view.IndexToWorld);
  vtkMatrix4x4::Identity(view.WorldToClip);
  view.ParallelProjection = true;
  view.PixelScale = 1e9;
  view.MemoryBudget = std::numeric_limits<size_t>::max();
  view.FrustumCulling = false;
  pyramid->SelectCut(view, nullptr, cut);
}

//------------------------------------------------------------------------------
// Boxes of a list tile the image if their cell volumes add up to the image and
// no two of them overlap.
bool Tiles(vtkVolumeBrickPyramid* pyramid, const std::vector<int>& ids, const int dims[3])
{
  double volume = 0.0;
  for (size_t a = 0; a < ids.size(); ++a)
  {
    const int* b = pyramid->GetNode(ids[a]).Box;
    volume += double(b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4]);
    for (size_t c = a + 1; c < ids.size(); ++c)
    {
      const int* d = pyramid->GetNode(ids[c]).Box;
      if (b[0] < d[1] && d[0] < b[1] && b[2] < d[3] && d[2] < b[3] && b[4] < d[5] && d[4] < b[5])
      {
        return false;
      }
    }
  }
  return volume == double(dims[0] - 1) * (dims[1] - 1) * (dims[2] - 1);
}

//------------------------------------------------------------------------------
// Ray-box entry/exit in index space (slab method).
bool Intersect(const int box[6], const double o[3], const double d[3], double& tIn, double& tOut)
{
  tIn = -std::numeric_limits<double>::infinity();
  tOut = std::numeric_limits<double>::infinity();
  for (int a = 0; a < 3; ++a)
  {
    if (d[a] == 0.0)
    {
      if (o[a] < box[2 * a] || o[a] > box[2 * a + 1])
        return false;
      continue;
    }
    double t0 = (box[2 * a] - o[a]) / d[a];
    double t1 = (box[2 * a + 1] - o[a]) / d[a];
    if (t0 > t1)
      std::swap(t0, t1);
    tIn = std::max(tIn, t0);
    tOut = std::min(tOut, t1);
  }
  return tOut > std::max(tIn, 0.0) + 1e-9;
}

//------------------------------------------------------------------------------
// The order is back to front if, along every ray, a box drawn later is never
// behind a box drawn earlier.
bool Inside(const int* inner, const int* outer)
{
  return outer[0] <= inner[0] && inner[1] <= outer[1] && outer[2] <= inner[2] &&
    inner[3] <= outer[3] && outer[4] <= inner[4] && inner[5] <= outer[5];
}

// Draws of a render order: each texture is the region's brick or an
// ancestor, regions do not overlap, each selected brick is inside exactly one
// region; with `exact`, drawn from the texture the cut gives it.
void CheckDraws(vtkVolumeBrickPyramid* pyramid, const vtkVolumeBrickPyramid::Cut& cut,
  const std::vector<vtkVolumeBrickPyramid::Draw>& draws, bool exact)
{
  for (const auto& draw : draws)
  {
    const auto& region = pyramid->GetNode(draw.Region);
    const auto& texture = pyramid->GetNode(draw.Texture);
    CHECK(texture.Level >= region.Level && Inside(region.Box, texture.Box));
    int ancestor = draw.Region;
    while (ancestor >= 0 && ancestor != draw.Texture)
    {
      ancestor = pyramid->GetNode(ancestor).Parent;
    }
    CHECK(ancestor == draw.Texture);
  }
  for (size_t a = 0; a < draws.size(); ++a)
  {
    for (size_t c = a + 1; c < draws.size(); ++c)
    {
      const int* b = pyramid->GetNode(draws[a].Region).Box;
      const int* d = pyramid->GetNode(draws[c].Region).Box;
      CHECK(
        !(b[0] < d[1] && d[0] < b[1] && b[2] < d[3] && d[2] < b[3] && b[4] < d[5] && d[4] < b[5]));
    }
  }
  for (size_t i = 0; i < cut.Leaves.size(); ++i)
  {
    int containing = 0;
    for (const auto& draw : draws)
    {
      if (Inside(pyramid->GetNode(cut.Leaves[i]).Box, pyramid->GetNode(draw.Region).Box))
      {
        ++containing;
        if (exact)
        {
          CHECK(draw.Texture == cut.LeafTextures[i]);
        }
      }
    }
    CHECK(containing == 1);
  }
}

int CountOrderViolations(vtkVolumeBrickPyramid* pyramid, const std::vector<int>& order,
  const double eye[3], bool parallel, const double dir[3], std::mt19937& rng, const int dims[3])
{
  std::uniform_real_distribution<double> u(0.0, 1.0);
  int violations = 0;
  for (int r = 0; r < 3000; ++r)
  {
    const double target[3] = { u(rng) * (dims[0] - 1), u(rng) * (dims[1] - 1),
      u(rng) * (dims[2] - 1) };
    double o[3], d[3];
    for (int a = 0; a < 3; ++a)
    {
      if (parallel)
      {
        d[a] = dir[a];
        o[a] = target[a] - 1e4 * dir[a];
      }
      else
      {
        o[a] = eye[a];
        d[a] = target[a] - eye[a];
      }
    }
    std::vector<std::pair<double, size_t>> hits; // (entry distance, position in order)
    for (size_t p = 0; p < order.size(); ++p)
    {
      double tIn, tOut;
      if (Intersect(pyramid->GetNode(order[p]).Box, o, d, tIn, tOut))
      {
        hits.emplace_back(std::max(tIn, 0.0), p);
      }
    }
    std::sort(hits.begin(), hits.end());
    for (size_t h = 1; h < hits.size(); ++h)
    {
      // nearer boxes must be drawn after farther ones
      if (hits[h].second > hits[h - 1].second)
      {
        ++violations;
        break;
      }
    }
  }
  return violations;
}
}

//------------------------------------------------------------------------------
int TestVolumeBrickPyramid(int, char*[])
{
  CheckHalfFloat();

  std::mt19937 rng(12345);
  std::normal_distribution<float> noise(0.f, 1.f);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);

  // An anisotropic cube, like a spectral cube with few channels.
  const int dims[3] = { 157, 131, 23 };
  vtkNew<vtkImageData> image;
  image->SetExtent(3, 3 + dims[0] - 1, -2, -2 + dims[1] - 1, 5, 5 + dims[2] - 1);
  image->SetSpacing(1.0, 1.0, 4.0);
  image->SetOrigin(10.0, -5.0, 2.0);
  vtkNew<vtkFloatArray> scalars;
  scalars->SetNumberOfTuples(static_cast<vtkIdType>(dims[0]) * dims[1] * dims[2]);
  std::vector<std::vector<float>> levels(1);
  levels[0].resize(scalars->GetNumberOfTuples());
  for (vtkIdType i = 0; i < scalars->GetNumberOfTuples(); ++i)
  {
    float v = noise(rng);
    // NaN blanking, as in many radio cubes: a block of NaN and isolated NaN.
    const int x = static_cast<int>(i % dims[0]);
    const int y = static_cast<int>((i / dims[0]) % dims[1]);
    if ((x < 40 && y < 30) || uniform(rng) < 0.01)
    {
      v = std::numeric_limits<float>::quiet_NaN();
    }
    levels[0][i] = v;
    scalars->SetValue(i, v);
  }
  image->GetPointData()->SetScalars(scalars);

  vtkNew<vtkVolumeBrickPyramid> pyramid;
  pyramid->SetBrickSize(16);
  CHECK(pyramid->Build(image, scalars));
  CHECK(pyramid->GetTextureScalarType() == VTK_FLOAT);

  // Levels: halving stops on an axis once it fits in one brick.
  const int numLevels = pyramid->GetNumberOfLevels();
  std::vector<std::array<int, 3>> levelDims(numLevels), halved(numLevels);
  for (int l = 0; l < numLevels; ++l)
  {
    for (int a = 0; a < 3; ++a)
    {
      levelDims[l][a] = pyramid->GetLevelDimensions(l)[a];
      halved[l][a] = l > 0 && pyramid->GetLevelFactor(l)[a] != pyramid->GetLevelFactor(l - 1)[a];
      if (l > 0)
      {
        CHECK(
          levelDims[l][a] == (halved[l][a] ? (levelDims[l - 1][a] + 1) / 2 : levelDims[l - 1][a]));
      }
    }
  }
  // z has 23 points = 22 cells: 2 bricks of 16 at level 0, then one.
  CHECK(pyramid->GetLevelFactor(numLevels - 1)[2] == 2);
  // x has 156 cells: 10 bricks, 5, 3, 2, 1: factor 16.
  CHECK(pyramid->GetLevelFactor(numLevels - 1)[0] == 16);
  CHECK(numLevels == 5);
  const vtkVolumeBrickPyramid::Node& rootNode = pyramid->GetNode(pyramid->GetRootNode());
  CHECK(rootNode.Parent == -1);
  CHECK(rootNode.Box[0] == 0 && rootNode.Box[1] == dims[0] - 1);
  CHECK(rootNode.Box[2] == 0 && rootNode.Box[3] == dims[1] - 1);
  CHECK(rootNode.Box[4] == 0 && rootNode.Box[5] == dims[2] - 1);

  // Every level tiles the image, children tile their parent.
  for (int l = 0; l < numLevels; ++l)
  {
    std::vector<int> ids;
    for (int id = 0; id < pyramid->GetNumberOfNodes(); ++id)
    {
      if (pyramid->GetNode(id).Level == l)
      {
        ids.push_back(id);
      }
    }
    CHECK(Tiles(pyramid, ids, dims));
  }
  for (int id = 0; id < pyramid->GetNumberOfNodes(); ++id)
  {
    const auto& node = pyramid->GetNode(id);
    if (node.Children.empty())
    {
      continue;
    }
    double volume = 0.0;
    for (int c : node.Children)
    {
      const int* b = pyramid->GetNode(c).Box;
      CHECK(pyramid->GetNode(c).Parent == id);
      CHECK(b[0] >= node.Box[0] && b[1] <= node.Box[1] && b[2] >= node.Box[2] &&
        b[3] <= node.Box[3] && b[4] >= node.Box[4] && b[5] <= node.Box[5]);
      volume += double(b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4]);
    }
    CHECK(volume ==
      double(node.Box[1] - node.Box[0]) * (node.Box[3] - node.Box[2]) *
        (node.Box[5] - node.Box[4]));
  }

  // Brick contents for the three reductions (NaN-aware means and
  // deviations, maxima, minima).
  CHECK(pyramid->GetBuiltReduction() == vtkVolumeBrickPyramid::MeanAndDeviation);
  CheckBrickContents(pyramid, levels, levelDims, halved, rng);
  for (int reduction : { vtkVolumeBrickPyramid::Maximum, vtkVolumeBrickPyramid::Minimum })
  {
    vtkNew<vtkVolumeBrickPyramid> reduced;
    reduced->SetBrickSize(16);
    reduced->SetReduction(reduction);
    CHECK(reduced->Build(image, scalars));
    CheckBrickContents(reduced, levels, levelDims, halved, rng);
    // one array per coarse level instead of two
    CHECK(2 * reduced->GetPyramidMemorySize() == pyramid->GetPyramidMemorySize());
  }

  // Texture coordinates map the box to the right voxels; ranges contain all
  // values of the box.
  for (int id = 0; id < pyramid->GetNumberOfNodes(); ++id)
  {
    const auto& node = pyramid->GetNode(id);
    const int* n = node.TextureSize;

    // texture coordinates: a point of the box lands on its level voxel position
    double scale[3], shift[3];
    pyramid->GetTextureCoordinateMapping(id, scale, shift);
    const int* F = pyramid->GetLevelFactor(node.Level);
    for (int a = 0; a < 3; ++a)
    {
      // one more voxel than the box needs on each side, where the level has one
      const double first = node.TextureExtent[2 * a] * F[a] + 0.5 * (F[a] - 1);
      const double last = node.TextureExtent[2 * a + 1] * F[a] + 0.5 * (F[a] - 1);
      CHECK(node.TextureExtent[2 * a] == 0 || first <= node.Box[2 * a] - F[a]);
      CHECK(node.TextureExtent[2 * a + 1] == levelDims[node.Level][a] - 1 ||
        last >= node.Box[2 * a + 1] + F[a]);
      CHECK(node.TextureExtent[2 * a] >= 0 &&
        node.TextureExtent[2 * a + 1] <= levelDims[node.Level][a] - 1);
      for (double frac : { 0.0, 0.37, 1.0 })
      {
        const double x = node.Box[2 * a] + frac * (node.Box[2 * a + 1] - node.Box[2 * a]);
        const double t = scale[a] * frac + shift[a];
        // continuous level voxel index of t, then its level-0 position
        const double j = t * n[a] - 0.5 + node.TextureExtent[2 * a];
        const double back = j * F[a] + 0.5 * (F[a] - 1);
        CHECK(std::abs(back - x) < 1e-9 * (1 + std::abs(x)));
        if (node.Level == 0)
        {
          // with the border voxels, level 0 never needs clamping
          CHECK(t >= 0.5 / n[a] - 1e-12 && t <= 1.0 - 0.5 / n[a] + 1e-12);
        }
      }
    }

    // the box of a brick drawn from its parent's texture: a point of the
    // box lands on its level-0 position in the parent's level, inside the
    // parent's texture
    if (node.Parent >= 0)
    {
      const auto& parent = pyramid->GetNode(node.Parent);
      const int* PF = pyramid->GetLevelFactor(parent.Level);
      double pscale[3], pshift[3];
      pyramid->GetTextureCoordinateMapping(id, node.Parent, pscale, pshift);
      for (int a = 0; a < 3; ++a)
      {
        for (double frac : { 0.0, 0.37, 1.0 })
        {
          const double x = node.Box[2 * a] + frac * (node.Box[2 * a + 1] - node.Box[2 * a]);
          const double t = pscale[a] * frac + pshift[a];
          const double j = t * parent.TextureSize[a] - 0.5 + parent.TextureExtent[2 * a];
          CHECK(std::abs(j * PF[a] + 0.5 * (PF[a] - 1) - x) < 1e-9 * (1 + std::abs(x)));
          CHECK(t >= -1e-12 && t <= 1.0 + 1e-12);
        }
      }
    }

    // ranges contain every finite level-0 value of the box
    double lo = std::numeric_limits<double>::infinity();
    double hi = -lo;
    bool any = false;
    for (int z = node.Box[4]; z <= node.Box[5]; ++z)
      for (int y = node.Box[2]; y <= node.Box[3]; ++y)
        for (int x = node.Box[0]; x <= node.Box[1]; ++x)
        {
          const float v = levels[0][(static_cast<size_t>(z) * dims[1] + y) * dims[0] + x];
          if (std::isfinite(v))
          {
            lo = std::min(lo, double(v));
            hi = std::max(hi, double(v));
            any = true;
          }
        }
    if (any)
    {
      CHECK(node.HasFiniteValues);
      CHECK(node.Range[0] <= lo && node.Range[1] >= hi);
    }
  }

  // Full refinement: all level-0 bricks with finite values.
  vtkVolumeBrickPyramid::Cut cut;
  FullCut(pyramid, cut);
  {
    int expected = 0;
    for (int id = 0; id < pyramid->GetNumberOfNodes(); ++id)
    {
      expected += pyramid->GetNode(id).Level == 0 && pyramid->GetNode(id).HasFiniteValues;
    }
    CHECK(static_cast<int>(cut.Leaves.size()) == expected);
    for (int leaf : cut.Leaves)
    {
      CHECK(pyramid->GetNode(leaf).Level == 0);
    }
    CHECK(!cut.BudgetLimited);
  }

  // Visibility: only bricks whose range reaches 3.5 sigma.
  {
    vtkVolumeBrickPyramid::ViewParameters view;
    vtkMatrix4x4::Identity(view.IndexToWorld);
    vtkMatrix4x4::Identity(view.WorldToClip);
    view.ParallelProjection = true;
    view.PixelScale = 1e9;
    view.MemoryBudget = std::numeric_limits<size_t>::max();
    view.FrustumCulling = false;
    vtkVolumeBrickPyramid::Cut visibleCut;
    pyramid->SelectCut(view, [](double, double hi) { return hi > 3.5; }, visibleCut);
    CHECK(!visibleCut.Leaves.empty());
    CHECK(visibleCut.Leaves.size() < cut.Leaves.size());
    for (int leaf : visibleCut.Leaves)
    {
      CHECK(pyramid->GetNode(leaf).Range[1] > 3.5);
    }
  }

  // Budget: the bricks and their ancestors fit, and the cut tiles what it covers.
  {
    vtkVolumeBrickPyramid::ViewParameters view;
    vtkMatrix4x4::Identity(view.IndexToWorld);
    vtkMatrix4x4::Identity(view.WorldToClip);
    view.ParallelProjection = true;
    view.PixelScale = 1e9;
    view.FrustumCulling = false;
    view.MemoryBudget = 600000;
    vtkVolumeBrickPyramid::Cut small;
    pyramid->SelectCut(view, nullptr, small);
    CHECK(small.BudgetLimited);
    CHECK(small.LoadBytes <= view.MemoryBudget);
    size_t total = 0;
    for (int id : small.LoadOrder)
    {
      total += pyramid->GetNode(id).TextureBytes;
    }
    CHECK(total == small.LoadBytes);
    // each selected brick is drawn from its own texture or, when the budget
    // had no room for it, from its parent's: then it would not have fit
    CHECK(small.LeafTextures.size() == small.Leaves.size());
    std::set<int> loaded(small.LoadOrder.begin(), small.LoadOrder.end());
    int fromParent = 0;
    for (size_t i = 0; i < small.Leaves.size(); ++i)
    {
      const int leaf = small.Leaves[i];
      const int texture = small.LeafTextures[i];
      CHECK(loaded.count(texture) == 1);
      if (texture != leaf)
      {
        ++fromParent;
        CHECK(texture == pyramid->GetNode(leaf).Parent);
        CHECK(loaded.count(leaf) == 0);
        CHECK(small.LoadBytes + pyramid->GetNode(leaf).TextureBytes > view.MemoryBudget);
      }
    }
    CHECK(fromParent > 0);
    // no two selected bricks overlap
    for (size_t a = 0; a < small.Leaves.size(); ++a)
      for (size_t c = a + 1; c < small.Leaves.size(); ++c)
      {
        const int* b = pyramid->GetNode(small.Leaves[a]).Box;
        const int* d = pyramid->GetNode(small.Leaves[c]).Box;
        CHECK(!(
          b[0] < d[1] && d[0] < b[1] && b[2] < d[3] && d[2] < b[3] && b[4] < d[5] && d[4] < b[5]));
      }
    // parents come before their children in the load order
    std::map<int, size_t> position;
    for (size_t p = 0; p < small.LoadOrder.size(); ++p)
    {
      position[small.LoadOrder[p]] = p;
    }
    for (int id : small.LoadOrder)
    {
      const int parent = pyramid->GetNode(id).Parent;
      if (parent >= 0)
      {
        CHECK(position.count(parent) && position[parent] < position[id]);
      }
    }
  }

  // Budget: spent where the voxels are the largest on the screen, all over the
  // view: no brick left without its own texture is nearer to the camera (or its
  // parent coarser) than one that got it, if it is not larger.
  for (int trial = 0; trial < 20; ++trial)
  {
    vtkVolumeBrickPyramid::ViewParameters view;
    vtkMatrix4x4::Identity(view.IndexToWorld);
    vtkMatrix4x4::Identity(view.WorldToClip);
    view.ParallelProjection = (trial % 2) == 1;
    for (int a = 0; a < 3; ++a)
    {
      view.Eye[a] = (3.0 * uniform(rng) - 1.0) * (dims[a] - 1);
      view.Direction[a] = uniform(rng) - 0.5;
    }
    view.PixelScale = 1e9;
    view.FrustumCulling = false;
    view.MemoryBudget = 600000;
    vtkVolumeBrickPyramid::Cut small;
    pyramid->SelectCut(view, nullptr, small);
    CHECK(small.BudgetLimited);
    // (voxel size of the parent on the screen, minus the depth of the brick)
    auto gain = [&](int id)
    {
      const vtkVolumeBrickPyramid::Node& node = pyramid->GetNode(id);
      const int* factor = pyramid->GetLevelFactor(pyramid->GetNode(node.Parent).Level);
      const double voxel = std::max({ factor[0], factor[1], factor[2] });
      if (view.ParallelProjection)
      {
        double depth = std::numeric_limits<double>::infinity();
        for (int c = 0; c < 8; ++c)
        {
          depth = std::min(depth,
            view.Direction[0] * node.Box[c & 1] + view.Direction[1] * node.Box[2 + ((c >> 1) & 1)] +
              view.Direction[2] * node.Box[4 + ((c >> 2) & 1)]);
        }
        return std::make_pair(voxel, -depth);
      }
      double distance2 = 0.0;
      for (int a = 0; a < 3; ++a)
      {
        const double d =
          std::max({ node.Box[2 * a] - view.Eye[a], view.Eye[a] - node.Box[2 * a + 1], 0.0 });
        distance2 += d * d;
      }
      return std::make_pair(voxel / std::sqrt(distance2), 0.0);
    };
    for (size_t i = 0; i < small.Leaves.size(); ++i)
    {
      const int leaf = small.Leaves[i];
      if (small.LeafTextures[i] == leaf)
      {
        continue;
      }
      const auto left = gain(leaf);
      for (int id : small.LoadOrder)
      {
        if (id != pyramid->GetRootNode() &&
          pyramid->GetNode(leaf).TextureBytes <= pyramid->GetNode(id).TextureBytes)
        {
          const auto got = gain(id);
          CHECK(left.first <= got.first * (1.0 + 1e-9));
          CHECK(left.first < got.first * (1.0 - 1e-9) || left.second <= got.second + 1e-9);
        }
      }
    }
  }

  // Screen-space error: a far camera selects coarse bricks.
  {
    vtkVolumeBrickPyramid::ViewParameters view;
    vtkMatrix4x4::Identity(view.IndexToWorld);
    vtkMatrix4x4::Identity(view.WorldToClip);
    view.ParallelProjection = false;
    view.Eye[0] = 78;
    view.Eye[1] = 65;
    view.Eye[2] = -5000;    // 5000 voxels away
    view.PixelScale = 1000; // pixels per unit at unit distance
    view.MaximumScreenSpaceError = 1.0;
    view.MemoryBudget = std::numeric_limits<size_t>::max();
    view.FrustumCulling = false;
    vtkVolumeBrickPyramid::Cut far;
    pyramid->SelectCut(view, nullptr, far);
    // a voxel of level L projects to F * 1000 / 5000 pixels: level 2 (F=4)
    // is the first with error <= 1 ... F=4 gives 0.8 px, F=2 gives 0.4 px:
    // refinement stops as soon as the error is <= 1, so at F <= 4.
    for (int leaf : far.Leaves)
    {
      const int* F = pyramid->GetLevelFactor(pyramid->GetNode(leaf).Level);
      CHECK(std::max(F[0], F[1]) <= 4);
      CHECK(std::max(F[0], F[1]) >= 4);
    }
  }

  // Frustum culling with a real camera-like matrix: an orthographic view of
  // the left half of the image.
  {
    vtkVolumeBrickPyramid::ViewParameters view;
    vtkMatrix4x4::Identity(view.IndexToWorld);
    vtkMatrix4x4::Identity(view.WorldToClip);
    // clip x = (x - 20) / 20: visible x in [0, 40]
    view.WorldToClip[0] = 1.0 / 20.0;
    view.WorldToClip[3] = -1.0;
    view.WorldToClip[5] = 1.0 / 1000.0;
    view.WorldToClip[10] = 1.0 / 1000.0;
    view.ParallelProjection = true;
    view.PixelScale = 1e9;
    view.MemoryBudget = std::numeric_limits<size_t>::max();
    view.FrustumCulling = true;
    vtkVolumeBrickPyramid::Cut culled;
    pyramid->SelectCut(view, nullptr, culled);
    CHECK(!culled.Leaves.empty());
    for (int leaf : culled.Leaves)
    {
      CHECK(pyramid->GetNode(leaf).Box[0] <= 40);
    }
  }

  // Clipping planes: keep x >= 60 (world = index here); a plane through the
  // image does not drop the bricks it cuts.
  {
    vtkVolumeBrickPyramid::ViewParameters view;
    vtkMatrix4x4::Identity(view.IndexToWorld);
    vtkMatrix4x4::Identity(view.WorldToClip);
    view.ParallelProjection = true;
    view.PixelScale = 1e9;
    view.MemoryBudget = std::numeric_limits<size_t>::max();
    view.FrustumCulling = false;
    view.ClippingPlanes = { 60.0, 0.0, 0.0, 1.0, 0.0, 0.0 };
    vtkVolumeBrickPyramid::Cut clipped;
    pyramid->SelectCut(view, nullptr, clipped);
    CHECK(!clipped.Leaves.empty());
    bool cutByPlane = false;
    for (int leaf : clipped.Leaves)
    {
      const int* b = pyramid->GetNode(leaf).Box;
      CHECK(b[1] >= 60);
      cutByPlane |= b[0] < 60;
    }
    CHECK(cutByPlane);
    size_t kept = 0;
    for (int leaf : cut.Leaves)
    {
      kept += pyramid->GetNode(leaf).Box[1] >= 60;
    }
    CHECK(kept == clipped.Leaves.size());
  }

  // Back-to-front order for many cameras, with all bricks resident and with
  // missing bricks replaced by ancestors.
  for (int trial = 0; trial < 40; ++trial)
  {
    vtkVolumeBrickPyramid::ViewParameters view;
    vtkMatrix4x4::Identity(view.IndexToWorld);
    vtkMatrix4x4::Identity(view.WorldToClip);
    view.ParallelProjection = (trial % 4) == 3;
    // cameras outside and inside the image
    const double extent = (trial % 2) ? 1.0 : 3.0;
    for (int a = 0; a < 3; ++a)
    {
      view.Eye[a] = (uniform(rng) * extent - 0.5 * (extent - 1.0)) * (dims[a] - 1);
      view.Direction[a] = uniform(rng) - 0.5;
    }
    view.PixelScale = 50 + 2000 * uniform(rng);
    view.MaximumScreenSpaceError = 1.0;
    view.MemoryBudget = (trial % 3 == 0) ? 2000000 : std::numeric_limits<size_t>::max();
    view.FrustumCulling = false;
    vtkVolumeBrickPyramid::Cut viewCut;
    pyramid->SelectCut(view, nullptr, viewCut);
    CHECK(!viewCut.Leaves.empty());

    std::vector<vtkVolumeBrickPyramid::Draw> draws;
    const bool complete =
      pyramid->ComputeRenderOrder(view, viewCut, [](int) { return true; }, draws);
    CHECK(complete);
    // every selected brick is drawn from the texture the cut gives it, alone
    // or in a box drawn from that texture
    CheckDraws(pyramid, viewCut, draws, true);
    CHECK(draws.size() <= viewCut.Leaves.size());
    std::vector<int> order;
    for (const auto& draw : draws)
    {
      order.push_back(draw.Region);
    }
    const int violations = CountOrderViolations(
      pyramid, order, view.Eye, view.ParallelProjection, view.Direction, rng, dims);
    CHECK(violations == 0);

    // 30% of the bricks missing: ancestors stand in, no overlap, same coverage
    std::set<int> resident;
    for (int id : viewCut.LoadOrder)
    {
      if (id == pyramid->GetRootNode() || uniform(rng) > 0.3)
      {
        resident.insert(id);
      }
    }
    std::vector<vtkVolumeBrickPyramid::Draw> fallbackDraws;
    const bool fallbackComplete = pyramid->ComputeRenderOrder(
      view, viewCut, [&](int id) { return resident.count(id) > 0; }, fallbackDraws);
    bool anyMissing = false;
    for (int texture : viewCut.LeafTextures)
    {
      anyMissing |= resident.count(texture) == 0;
    }
    CHECK(fallbackComplete == !anyMissing);
    for (const auto& draw : fallbackDraws)
    {
      CHECK(resident.count(draw.Texture) == 1);
    }
    CheckDraws(pyramid, viewCut, fallbackDraws, false);
    std::vector<int> fallback;
    for (const auto& draw : fallbackDraws)
    {
      fallback.push_back(draw.Region);
    }
    CHECK(CountOrderViolations(
            pyramid, fallback, view.Eye, view.ParallelProjection, view.Direction, rng, dims) == 0);
  }

  // Values far from the others do not take the precision of the coarse levels
  // from them, on either side, also when most voxels have an offset.
  for (double offset : { 0.0, 1000.0 })
  {
    for (double extreme : { 1e5, -1e5 })
    {
      const int n = 32;
      vtkNew<vtkImageData> cube;
      cube->SetDimensions(n, n, n);
      vtkNew<vtkFloatArray> values;
      values->SetNumberOfTuples(static_cast<vtkIdType>(n) * n * n);
      for (vtkIdType i = 0; i < values->GetNumberOfTuples(); ++i)
      {
        values->SetValue(i, static_cast<float>(offset + noise(rng)));
      }
      values->SetValue(0, static_cast<float>(offset + extreme));
      cube->GetPointData()->SetScalars(values);
      vtkNew<vtkVolumeBrickPyramid> tree;
      tree->SetBrickSize(16);
      CHECK(tree->Build(cube, values));
      double scale, shift;
      tree->GetHalfFloatMapping(scale, shift);
      double largest = 0.0;
      for (int id = 0; id < tree->GetNumberOfNodes(); ++id)
      {
        const auto& node = tree->GetNode(id);
        if (node.Level != 1)
        {
          continue;
        }
        const int* size = node.TextureSize;
        std::vector<unsigned short> brick(static_cast<size_t>(size[0]) * size[1] * size[2] * 2);
        CHECK(node.TextureBytes == 2 * brick.size());
        tree->ExtractBrick(id, brick.data());
        size_t index = 0;
        for (int k = node.TextureExtent[4]; k <= node.TextureExtent[5]; ++k)
        {
          for (int j = node.TextureExtent[2]; j <= node.TextureExtent[3]; ++j)
          {
            for (int i = node.TextureExtent[0]; i <= node.TextureExtent[1]; ++i, index += 2)
            {
              double mean = 0.0;
              for (int c = 0; c < 8; ++c)
              {
                const int x = 2 * i + (c & 1), y = 2 * j + ((c >> 1) & 1), z = 2 * k + (c >> 2);
                mean += values->GetValue(x + n * (y + static_cast<vtkIdType>(n) * z)) / 8.0;
              }
              const double got = vtkVolumeBrickPyramid::HalfToFloat(brick[index]) * scale + shift;
              if (i + j + k > 0) // without the extreme value
              {
                largest = std::max(largest, std::abs(got - mean));
              }
            }
          }
        }
      }
      std::cout << "offset " << offset << ", a value of " << extreme
                << ": largest error of the others at level 1: " << largest << std::endl;
      CHECK(largest < 0.005); // standard deviations of the noise
    }
  }

  // Integer data keep their type; double data become float.
  {
    vtkNew<vtkShortArray> shorts;
    shorts->SetNumberOfTuples(scalars->GetNumberOfTuples());
    for (vtkIdType i = 0; i < shorts->GetNumberOfTuples(); ++i)
    {
      shorts->SetValue(i, static_cast<short>(i % 1000 - 500));
    }
    vtkNew<vtkVolumeBrickPyramid> shortPyramid;
    shortPyramid->SetBrickSize(32);
    CHECK(shortPyramid->Build(image, shorts));
    CHECK(shortPyramid->GetTextureScalarType() == VTK_SHORT);
    const auto& r = shortPyramid->GetNode(shortPyramid->GetRootNode());
    CHECK(r.HasFiniteValues && r.Range[0] == -500 && r.Range[1] == 499);
    // coarse levels: half floats of the differences from the median
    CHECK(shortPyramid->IsHalfFloatLevel(1) && !shortPyramid->IsHalfFloatLevel(0));
    double scale, shift;
    shortPyramid->GetHalfFloatMapping(scale, shift);
    CHECK(std::abs(shift) <= 5.0);
    CHECK(scale == std::max(499.0 - shift, shift + 500.0) / 16384.0);

    // 1-byte input: coarse levels keep the type
    vtkNew<vtkUnsignedCharArray> bytes;
    bytes->SetNumberOfTuples(scalars->GetNumberOfTuples());
    for (vtkIdType i = 0; i < bytes->GetNumberOfTuples(); ++i)
    {
      bytes->SetValue(i, static_cast<unsigned char>(i % 200));
    }
    vtkNew<vtkVolumeBrickPyramid> bytePyramid;
    bytePyramid->SetBrickSize(32);
    CHECK(bytePyramid->Build(image, bytes));
    CHECK(bytePyramid->GetTextureScalarType() == VTK_UNSIGNED_CHAR);
    CHECK(!bytePyramid->IsHalfFloatLevel(1) && bytePyramid->GetLevelScalarSize(1) == 1);
  }

  // Unsupported input.
  {
    vtkNew<vtkFloatArray> vectors;
    vectors->SetNumberOfComponents(3);
    vectors->SetNumberOfTuples(scalars->GetNumberOfTuples());
    CHECK(!vtkVolumeBrickPyramid::IsSupported(image, vectors));
    vtkNew<vtkImageData> flat;
    flat->SetDimensions(10, 10, 1);
    vtkNew<vtkFloatArray> flatScalars;
    flatScalars->SetNumberOfTuples(100);
    CHECK(!vtkVolumeBrickPyramid::IsSupported(flat, flatScalars));
  }

  // Progress, and cancellation before and during a build.
  {
    vtkNew<vtkVolumeBrickPyramid> p;
    p->SetBrickSize(16);
    CHECK(p->Build(image, scalars));
    CHECK(p->GetBuildProgress() == 1.0);
    p->RequestCancel();
    CHECK(!p->Build(image, scalars));
    CHECK(!p->IsBuilt() && p->GetBuildProgress() == 0.0);
    CHECK(p->Build(image, scalars)); // the request was cleared

    CHECK(!p->GetOutOfMemory());

    // Not enough memory for the levels: the build fails before it allocates
    // them, tells how much they need, and works again with enough memory.
    const size_t needed = p->GetPyramidMemorySize();
    CHECK(needed > 0 && p->GetRequiredMemorySize() == needed);
    p->SetHostMemoryLimit(needed - 1);
    CHECK(!p->Build(image, scalars));
    CHECK(!p->IsBuilt() && p->GetBuildProgress() == 0.0);
    CHECK(p->GetOutOfMemory());
    CHECK(p->GetRequiredMemorySize() == needed && p->GetPyramidMemorySize() == 0);
    p->SetHostMemoryLimit(needed + (size_t(1) << 30));
    CHECK(p->Build(image, scalars));
    CHECK(!p->GetOutOfMemory() && p->GetPyramidMemorySize() == needed);

    // Two builds with memory for one at a time: the second one waits.
    {
      vtkNew<vtkImageData> cube;
      cube->SetDimensions(160, 160, 160);
      vtkNew<vtkFloatArray> values;
      values->SetNumberOfTuples(cube->GetNumberOfPoints());
      for (vtkIdType i = 0; i < values->GetNumberOfTuples(); ++i)
      {
        values->SetValue(i, static_cast<float>(i % 997));
      }
      vtkNew<vtkVolumeBrickPyramid> alone;
      alone->SetBrickSize(16);
      CHECK(alone->Build(cube, values));
      const size_t memory = alone->GetPyramidMemorySize();
      vtkNew<vtkVolumeBrickPyramid> pair[2];
      bool built[2] = { false, false };
      std::vector<std::thread> threads;
      for (int b = 0; b < 2; ++b)
      {
        pair[b]->SetBrickSize(16);
        // the levels and the working memory of one, not of two
        pair[b]->SetHostMemoryLimit(2 * memory);
        threads.emplace_back([&, b]() { built[b] = pair[b]->Build(cube, values); });
      }
      const auto start = std::chrono::steady_clock::now();
      bool together = false;
      auto runs = [](double progress) { return progress > 0.0 && progress < 1.0; };
      while (pair[0]->GetBuildProgress() < 1.0 || pair[1]->GetBuildProgress() < 1.0)
      {
        const bool first = runs(pair[0]->GetBuildProgress());
        const bool second = runs(pair[1]->GetBuildProgress());
        together = together || (first && second && runs(pair[0]->GetBuildProgress()));
        if (std::chrono::steady_clock::now() - start > std::chrono::seconds(60))
        {
          break;
        }
      }
      for (std::thread& thread : threads)
      {
        thread.join();
      }
      CHECK(built[0] && built[1] && !together);
    }
    p->SetHostMemoryLimit(0); // the memory available
    CHECK(p->Build(image, scalars));

    // A larger image, built in a worker thread and cancelled midway.
    vtkNew<vtkImageData> large;
    large->SetDimensions(512, 512, 256);
    vtkNew<vtkFloatArray> largeScalars;
    largeScalars->SetNumberOfTuples(vtkIdType(512) * 512 * 256);
    largeScalars->FillValue(1.0f);
    vtkNew<vtkVolumeBrickPyramid> worker;
    worker->SetBrickSize(32);
    std::atomic<int> result{ -1 };
    std::thread thread([&]() { result = worker->Build(large, largeScalars) ? 1 : 0; });
    while (worker->GetBuildProgress() < 0.05 && result < 0)
    {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const double progress = worker->GetBuildProgress();
    const auto start = std::chrono::steady_clock::now();
    worker->RequestCancel();
    thread.join();
    const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cout << "cancelled at " << 100.0 * progress << "% in " << ms << " ms" << std::endl;
    if (result == 0)
    {
      CHECK(!worker->IsBuilt() && worker->GetBuildProgress() == 0.0);
    }
    CHECK(progress >= 0.0 && progress <= 1.0);
    CHECK(worker->Build(large, largeScalars)); // usable again
    CHECK(worker->GetBuildProgress() == 1.0);
    const auto& root = worker->GetNode(worker->GetRootNode());
    CHECK(root.HasFiniteValues && root.Range[0] == 1.0 && root.Range[1] == 1.0);
  }

  if (Failures)
  {
    std::cerr << Failures << " checks failed" << std::endl;
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
