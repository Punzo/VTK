// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause

// Scalar range of vtkImageData against a direct computation: types,
// components, NaN and infinite values, blanked points and cells, images
// without valid values, and values changed in place.

#include "vtkCellData.h"
#include "vtkDoubleArray.h"
#include "vtkFloatArray.h"
#include "vtkImageData.h"
#include "vtkNew.h"
#include "vtkPointData.h"
#include "vtkSOADataArrayTemplate.h"
#include "vtkShortArray.h"
#include "vtkUnsignedCharArray.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

namespace
{
int Failures = 0;

// Values of a linear congruential generator, in [-1000, 1000).
void Fill(vtkDataArray* array, int components, vtkIdType tuples)
{
  array->SetNumberOfComponents(components);
  array->SetNumberOfTuples(tuples);
  unsigned int state = 12345;
  for (vtkIdType i = 0; i < tuples; ++i)
  {
    for (int c = 0; c < components; ++c)
    {
      state = state * 1664525u + 1013904223u;
      // the other components have larger values: only the first one counts
      array->SetComponent(i, c, static_cast<double>((state >> 8) % 2000) - 1000.0 + 5000.0 * c);
    }
  }
}

void Check(const std::string& name, vtkImageData* image)
{
  double low = VTK_DOUBLE_MAX, high = VTK_DOUBLE_MIN;
  if (vtkDataArray* scalars = image->GetPointData()->GetScalars())
  {
    for (vtkIdType i = 0; i < image->GetNumberOfPoints(); ++i)
    {
      const double v = scalars->GetComponent(i, 0);
      if (image->IsPointVisible(i) && !std::isnan(v))
      {
        low = std::min(low, v);
        high = std::max(high, v);
      }
    }
  }
  if (vtkDataArray* scalars = image->GetCellData()->GetScalars())
  {
    for (vtkIdType i = 0; i < image->GetNumberOfCells(); ++i)
    {
      const double v = scalars->GetComponent(i, 0);
      if (image->IsCellVisible(i) && !std::isnan(v))
      {
        low = std::min(low, v);
        high = std::max(high, v);
      }
    }
  }
  low = low >= VTK_DOUBLE_MAX ? 0.0 : low;
  high = high <= VTK_DOUBLE_MIN ? 1.0 : high;
  const double* range = image->GetScalarRange();
  if (range[0] != low || range[1] != high)
  {
    std::cerr << name << ": range " << range[0] << ", " << range[1] << " instead of " << low << ", "
              << high << std::endl;
    ++Failures;
  }
}

template <typename ArrayT>
void CheckType(const std::string& name)
{
  for (int components : { 1, 3 })
  {
    vtkNew<vtkImageData> image;
    image->SetDimensions(40, 30, 20);
    vtkNew<ArrayT> points;
    Fill(points, components, image->GetNumberOfPoints());
    image->GetPointData()->SetScalars(points);
    Check(name + " points", image);

    vtkNew<ArrayT> cells;
    Fill(cells, components, image->GetNumberOfCells());
    cells->SetComponent(17, 0, 101);
    image->GetCellData()->SetScalars(cells);
    Check(name + " points and cells", image);
    image->GetPointData()->SetScalars(nullptr);
    Check(name + " cells", image);
  }
}
}

int TestImageDataScalarRange(int, char*[])
{
  CheckType<vtkFloatArray>("float");
  CheckType<vtkDoubleArray>("double");
  CheckType<vtkShortArray>("short");
  CheckType<vtkUnsignedCharArray>("unsigned char");
  CheckType<vtkSOADataArrayTemplate<float>>("float, structure of arrays");

  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float infinity = std::numeric_limits<float>::infinity();
  vtkNew<vtkImageData> image;
  image->SetDimensions(40, 30, 20);
  Check("no scalars", image);

  vtkNew<vtkFloatArray> values;
  Fill(values, 1, image->GetNumberOfPoints());
  image->GetPointData()->SetScalars(values);
  for (vtkIdType i = 0; i < values->GetNumberOfValues(); i += 3)
  {
    values->SetValue(i, nan);
  }
  values->Modified();
  Check("NaN values", image);

  // changed in place, with the image modified but not the array
  values->SetValue(7, 4000.0f);
  image->Modified();
  Check("changed in place", image);
  if (image->GetScalarRange()[1] != 4000.0)
  {
    std::cerr << "a value changed in place is not in the range" << std::endl;
    ++Failures;
  }

  values->SetValue(8, infinity);
  values->SetValue(10, -infinity);
  image->Modified();
  Check("infinite values", image);

  // blanked: the extremes are not in the range
  values->SetValue(8, 1e6f);
  values->SetValue(10, -1e6f);
  image->BlankPoint(8);
  image->BlankPoint(10);
  Check("blanked points", image);
  if (image->GetScalarRange()[1] != 4000.0)
  {
    std::cerr << "a blanked point is in the range" << std::endl;
    ++Failures;
  }
  vtkNew<vtkFloatArray> cells;
  Fill(cells, 1, image->GetNumberOfCells());
  cells->SetValue(500, 1e7f);
  image->GetCellData()->SetScalars(cells);
  image->BlankCell(500);
  Check("blanked cells", image);
  if (image->GetScalarRange()[1] >= 1e7)
  {
    std::cerr << "a blanked cell is in the range" << std::endl;
    ++Failures;
  }

  vtkNew<vtkImageData> empty;
  empty->SetDimensions(4, 4, 4);
  vtkNew<vtkFloatArray> nans;
  nans->SetNumberOfTuples(empty->GetNumberOfPoints());
  nans->FillValue(nan);
  empty->GetPointData()->SetScalars(nans);
  Check("only NaN values", empty);
  nans->FillValue(infinity);
  empty->Modified();
  Check("only infinite values", empty);

  return Failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
