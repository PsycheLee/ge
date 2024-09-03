/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "core/executor/host_cache/cache_module/runtime_cache_desc.h"
#include "graph/cache_policy/compile_cache_desc.h"

namespace ge {
class RuntimeCacheDescUT : public testing::Test {};

TEST_F(RuntimeCacheDescUT, SetShapesAndGetShapes_TestSetAndGetOk) {
  RuntimeCacheDesc rt_cache_desc;
  gert::Shape s1({1, 3, 256, 256});
  gert::Shape s2({1, 3, 128, 128});
  std::vector<gert::Shape> input_shapes({s1, s2});
  rt_cache_desc.SetShapes(input_shapes);
  auto output_shapes = rt_cache_desc.GetShapes();
  EXPECT_EQ(input_shapes, std::vector<gert::Shape>({s1, s2}));
  EXPECT_EQ(input_shapes, output_shapes);
}

TEST_F(RuntimeCacheDescUT, SetShapesAndGetShapes_GetOK_SetWithEmptyShapes) {
  RuntimeCacheDesc rt_cache_desc;
  std::vector<gert::Shape> input_shapes;
  rt_cache_desc.SetShapes(input_shapes);
  auto output_shapes = rt_cache_desc.GetShapes();
  EXPECT_EQ(input_shapes.size(), 0);
  EXPECT_EQ(input_shapes, output_shapes);
}

TEST_F(RuntimeCacheDescUT, GetCacheDescHash_GetSameHash_SameSingleShape) {
  gert::Shape s1({1, 3, 256, 256});
  std::vector<gert::Shape> input_shapes{s1};

  RuntimeCacheDesc rt_cache_desc1;
  rt_cache_desc1.SetShapes(input_shapes);
  auto hash1 = rt_cache_desc1.GetCacheDescHash();

  RuntimeCacheDesc rt_cache_desc2;
  rt_cache_desc2.SetShapes(input_shapes);
  auto hash2 = rt_cache_desc2.GetCacheDescHash();
  EXPECT_EQ(hash2, hash1);
}

TEST_F(RuntimeCacheDescUT, GetCacheDescHash_GetSameHash_SameShapes) {
  gert::Shape s1({1, 3, 256, 256});
  gert::Shape s2({1, 3, 128, 128});
  std::vector<gert::Shape> input_shapes{s1, s2};

  RuntimeCacheDesc rt_cache_desc1;
  RuntimeCacheDesc rt_cache_desc2;
  rt_cache_desc1.SetShapes(input_shapes);
  auto hash1 = rt_cache_desc1.GetCacheDescHash();

  rt_cache_desc2.SetShapes(input_shapes);
  auto hash2 = rt_cache_desc2.GetCacheDescHash();
  EXPECT_EQ(hash2, hash1);
}

TEST_F(RuntimeCacheDescUT, GetCacheDescHash_GetDiffHash_DiffSingleShape) {
  gert::Shape s1({1, 3, 256, 256});
  gert::Shape s2({1, 3, 128, 128});
  gert::Shape s3({13, 128, 128});
  gert::Shape s4({256, 256, 3, 1});
  std::vector<gert::Shape> input_shapes1{s1};
  std::vector<gert::Shape> input_shapes2{s2};
  std::vector<gert::Shape> input_shapes3{s3};
  std::vector<gert::Shape> input_shapes4{s4};

  RuntimeCacheDesc rt_cache_desc1;
  rt_cache_desc1.SetShapes(input_shapes1);
  auto hash1 = rt_cache_desc1.GetCacheDescHash();

  RuntimeCacheDesc rt_cache_desc2;
  rt_cache_desc2.SetShapes(input_shapes2);
  auto hash2 = rt_cache_desc2.GetCacheDescHash();
  EXPECT_NE(hash2, hash1);

  RuntimeCacheDesc rt_cache_desc3;
  rt_cache_desc3.SetShapes(input_shapes3);
  auto hash3 = rt_cache_desc3.GetCacheDescHash();
  EXPECT_NE(hash3, hash1);

  RuntimeCacheDesc rt_cache_desc4;
  rt_cache_desc2.SetShapes(input_shapes4);
  auto hash4 = rt_cache_desc4.GetCacheDescHash();
  EXPECT_NE(hash4, hash1);
}

TEST_F(RuntimeCacheDescUT, GetCacheDescHash_GetDiffHash_DisorderdShapes) {
  gert::Shape s1({1, 3, 256, 256});
  gert::Shape s2({1, 3, 128, 128});
  std::vector<gert::Shape> input_shapes1{s1, s2};
  std::vector<gert::Shape> input_shapes2{s2, s1};

  RuntimeCacheDesc rt_cache_desc1;
  rt_cache_desc1.SetShapes(input_shapes1);
  auto hash1 = rt_cache_desc1.GetCacheDescHash();

  RuntimeCacheDesc rt_cache_desc2;
  rt_cache_desc2.SetShapes(input_shapes2);
  auto hash2 = rt_cache_desc2.GetCacheDescHash();
  EXPECT_NE(hash2, hash1);
}

TEST_F(RuntimeCacheDescUT, GetCacheDescHash_GetDiffHash_ShapesWithDiffDims) {
  gert::Shape s1({1, 3, 256, 256});
  gert::Shape s2({1, 3, 128, 128});
  gert::Shape s3({1, 3, 256, 256, 1, 3, 128, 128});
  std::vector<gert::Shape> input_shapes1{s1, s2};
  std::vector<gert::Shape> input_shapes2{s3};

  RuntimeCacheDesc rt_cache_desc1;
  rt_cache_desc1.SetShapes(input_shapes1);
  auto hash1 = rt_cache_desc1.GetCacheDescHash();

  RuntimeCacheDesc rt_cache_desc2;
  rt_cache_desc2.SetShapes(input_shapes2);
  auto hash2 = rt_cache_desc2.GetCacheDescHash();
  EXPECT_NE(hash2, hash1);
}

TEST_F(RuntimeCacheDescUT, GetCacheDescHash_GetDiffHash_TheLastShapeIsTheSame) {
  gert::Shape s1({1, 0});
  gert::Shape s2({1, 1});
  gert::Shape s3({1, 1, 1, 0});
  std::vector<gert::Shape> input_shapes1{s2, s1};
  std::vector<gert::Shape> input_shapes2{s3, s1};

  RuntimeCacheDesc rt_cache_desc1;
  rt_cache_desc1.SetShapes(input_shapes1);

  RuntimeCacheDesc rt_cache_desc2;
  rt_cache_desc2.SetShapes(input_shapes2);

  EXPECT_NE(rt_cache_desc1.GetCacheDescHash(), rt_cache_desc2.GetCacheDescHash());
}

TEST_F(RuntimeCacheDescUT, GetCacheDescHash_GetDiffHash_DiffShapes) {
  gert::Shape s1({0, 0, 0, 0});
  gert::Shape s3({0, 0, 0});
  gert::Shape s4({0, 0, 0, 0, 0});
  std::vector<gert::Shape> input_shapes1{s1, s1};
  std::vector<gert::Shape> input_shapes2{s3, s4};

  RuntimeCacheDesc rt_cache_desc1;
  rt_cache_desc1.SetShapes(input_shapes1);
  auto hash1 = rt_cache_desc1.GetCacheDescHash();

  RuntimeCacheDesc rt_cache_desc2;
  rt_cache_desc2.SetShapes(input_shapes2);
  auto hash2 = rt_cache_desc2.GetCacheDescHash();
  EXPECT_NE(hash2, hash1);
}

TEST_F(RuntimeCacheDescUT, IsSameCacheDesc_ReturnTrue_SameSingleShape) {
  gert::Shape s1({1, 3, 256, 256});
  std::vector<gert::Shape> input_shapes1{s1};
  std::vector<gert::Shape> input_shapes2{s1};

  RuntimeCacheDesc rt_cache_desc1;
  rt_cache_desc1.SetShapes(input_shapes1);

  auto rt_cache_desc2 = std::make_shared<RuntimeCacheDesc>();
  rt_cache_desc2->SetShapes(input_shapes2);

  EXPECT_EQ(rt_cache_desc1.IsEqual(rt_cache_desc2), true);
  EXPECT_EQ(rt_cache_desc1.IsMatch(rt_cache_desc2), true);
}

TEST_F(RuntimeCacheDescUT, IsSameCacheDesc_ReturnTrue_SameShapes) {
  gert::Shape s1({1, 3, 256, 256});
  gert::Shape s2({1, 3, 128, 128});
  std::vector<gert::Shape> input_shapes1{s1, s2};
  std::vector<gert::Shape> input_shapes2{s1, s2};

  RuntimeCacheDesc rt_cache_desc1;
  rt_cache_desc1.SetShapes(input_shapes1);

  auto rt_cache_desc2 = std::make_shared<RuntimeCacheDesc>();
  rt_cache_desc2->SetShapes(input_shapes2);

  EXPECT_EQ(rt_cache_desc1.IsEqual(rt_cache_desc2), true);
  EXPECT_EQ(rt_cache_desc1.IsMatch(rt_cache_desc2), true);
}

TEST_F(RuntimeCacheDescUT, IsSameCacheDesc_ReturnFalse_DiffSingleShape) {
  gert::Shape s1({1, 3, 256, 256});
  gert::Shape s2({1, 3, 128, 128});
  std::vector<gert::Shape> input_shapes1{s1};
  std::vector<gert::Shape> input_shapes2{s2};

  RuntimeCacheDesc rt_cache_desc1;
  rt_cache_desc1.SetShapes(input_shapes1);

  auto rt_cache_desc2 = std::make_shared<RuntimeCacheDesc>();
  rt_cache_desc2->SetShapes(input_shapes2);

  EXPECT_EQ(rt_cache_desc1.IsEqual(rt_cache_desc2), false);
  EXPECT_EQ(rt_cache_desc1.IsMatch(rt_cache_desc2), false);
}

TEST_F(RuntimeCacheDescUT, IsSameCacheDesc_ReturnFalse_DiffShapes) {
  gert::Shape s1({1, 0});
  gert::Shape s2({1, 1});
  gert::Shape s3({1, 1, 1, 0});
  gert::Shape s4({1});
  gert::Shape s5({0, 1, 1});
  std::vector<gert::Shape> input_shapes1{s1, s2};
  std::vector<gert::Shape> input_shapes2{s2, s1};
  std::vector<gert::Shape> input_shapes3{s3};
  std::vector<gert::Shape> input_shapes4{s4, s5};

  RuntimeCacheDesc rt_cache_desc1;
  rt_cache_desc1.SetShapes(input_shapes1);

  auto rt_cache_desc2 = std::make_shared<RuntimeCacheDesc>();
  rt_cache_desc2->SetShapes(input_shapes2);

  auto rt_cache_desc3 = std::make_shared<RuntimeCacheDesc>();
  rt_cache_desc3->SetShapes(input_shapes3);

  auto rt_cache_desc4 = std::make_shared<RuntimeCacheDesc>();
  rt_cache_desc4->SetShapes(input_shapes4);

  EXPECT_EQ(rt_cache_desc1.IsEqual(rt_cache_desc2), false);
  EXPECT_EQ(rt_cache_desc1.IsMatch(rt_cache_desc2), false);
  EXPECT_EQ(rt_cache_desc1.IsEqual(rt_cache_desc3), false);
  EXPECT_EQ(rt_cache_desc1.IsMatch(rt_cache_desc3), false);
  EXPECT_EQ(rt_cache_desc1.IsEqual(rt_cache_desc4), false);
  EXPECT_EQ(rt_cache_desc1.IsMatch(rt_cache_desc4), false);
}

TEST_F(RuntimeCacheDescUT, IsSameCacheDesc_ReturnFalse_ParameterIsCompileCacheDesc) {
  RuntimeCacheDesc rt_cache_desc1;
  auto compile_cache_desc2 = std::make_shared<CompileCacheDesc>();

  EXPECT_EQ(rt_cache_desc1.IsEqual(compile_cache_desc2), false);
  EXPECT_EQ(rt_cache_desc1.IsMatch(compile_cache_desc2), false);
}

}  // namespace ge