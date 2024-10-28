/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <iostream>
#include "stub_node.h"
#include "stub_info.h"
#include "struct_info.h"
using namespace optiling;
int case_index = 0;
bool RunCase(std::vector<std::vector<int64_t>> shape, uint64_t expect_tiling_key) {
  case_index++;
  Input x1 = Input(ge::GeShape(shape[0]), ge::FORMAT_ND, ge::DT_FLOAT16);
  Input x2 = Input(ge::GeShape(shape[1]), ge::FORMAT_ND, ge::DT_FLOAT16);
  Input bias = Input(ge::GeShape(shape[2]), ge::FORMAT_ND, ge::DT_FLOAT16);
  Input gamma = Input(ge::GeShape(shape[3]), ge::FORMAT_ND, ge::DT_FLOAT16);
  Input beta = Input(ge::GeShape(shape[4]), ge::FORMAT_ND, ge::DT_FLOAT16);

  Output y = Output(ge::GeShape(shape[0]), ge::FORMAT_ND, ge::DT_FLOAT16);
  std::vector<int64_t> outputShape = shape[0];
  outputShape[shape[0].size() - 1] = 1;
  Output mean = Output(ge::GeShape(outputShape), ge::FORMAT_ND, ge::DT_FLOAT);
  Output rtsd = Output(ge::GeShape(outputShape), ge::FORMAT_ND, ge::DT_FLOAT);
  Output x = Output(ge::GeShape(shape[0]), ge::FORMAT_ND, ge::DT_FLOAT16);

  auto tiling_data = gert::TilingData::CreateCap(10240);
  auto workspace_size = gert::ContinuousVector::Create<size_t>(1600);
  char compile_info[2];
  fe::PlatFormInfos plat_info;

  gert::KernelContextHolder tiling_context_holder;
  GetContext(tiling_context_holder, {x1, x2, gamma, beta, bias}, {y, mean, rtsd, x}, tiling_data.get(),
             workspace_size.get(), compile_info, reinterpret_cast<void *>(&plat_info));
  gert::TilingContext *tiling_context = reinterpret_cast<gert::TilingContext *>(tiling_context_holder.context_);
  const auto status = GetCtxTiling(tiling_context);
  if ((status) == ge::GRAPH_SUCCESS) {
    GET_TILING_DATA(tmpTiling, tiling_context->GetRawTilingData()->GetData());
    PrintTilingData(tmpTiling);
    if (tiling_context->GetTilingKey() == expect_tiling_key) {
      std::cout << "Case " << case_index << " tiling func execute success." << std::endl;
      return true;
    }
  }
  std::cout << "Case " << case_index << " tiling func execute failed." << std::endl;
  return false;
}

int main() {
  bool ret = true;
  ret &= RunCase({{1536, 128}, {1536, 128}, {1536, 128}, {128}, {128}}, 1111);                // 1
  ret &= RunCase({{1000, 1024}, {1000, 1024}, {1000, 1024}, {1024}, {1024}}, 1101);           // 2
  ret &= RunCase({{1000, 2048}, {1000, 2048}, {1000, 2048}, {2048}, {2048}}, 1101);           // 3
  ret &= RunCase({{1000, 4096}, {1000, 4096}, {1000, 4096}, {4096}, {4096}}, 1101);           // 4
  ret &= RunCase({{1000, 8192}, {1000, 8192}, {1000, 8192}, {8192}, {8192}}, 1101);           // 5
  ret &= RunCase({{1000, 16384}, {1000, 16384}, {1000, 16384}, {16384}, {16384}}, 1111);      // 6
  ret &= RunCase({{1000, 32768}, {1000, 32768}, {1000, 32768}, {32768}, {32768}}, 1151);      // 7
  ret &= RunCase({{200, 65536}, {200, 65536}, {200, 65536}, {65536}, {65536}}, 1151);         // 8
  ret &= RunCase({{200, 131072}, {200, 131072}, {200, 131072}, {131072}, {131072}}, 1151);    // 9
  ret &= RunCase({{80, 262144}, {80, 262144}, {80, 262144}, {262144}, {262144}}, 1151);       // 10
  ret &= RunCase({{40, 524288}, {40, 524288}, {40, 524288}, {524288}, {524288}}, 1151);       // 11
  ret &= RunCase({{40, 1048576}, {40, 1048576}, {40, 1048576}, {1048576}, {1048576}}, 1151);  // 12
  ret &= RunCase({{960, 1024}, {960, 1024}, {960, 1024}, {1024}, {1024}}, 1101);              // 13
  ret &= RunCase({{1000, 23456}, {1000, 23456}, {1000, 23456}, {23456}, {23456}}, 1111);      // 14
  ret &= RunCase({{10000, 61}, {10000, 61}, {10000, 61}, {61}, {61}}, 1101);                  // 15
  ret &= RunCase({{500, 11000}, {500, 11000}, {500, 11000}, {11000}, {11000}}, 1101);         // 16
  ret &= RunCase({{8, 1234567}, {8, 1234567}, {8, 1234567}, {1234567}, {1234567}}, 1151);     // 17
  ret &= RunCase({{4567, 1567}, {4567, 1567}, {4567, 1567}, {1567}, {1567}}, 1101);           // 18
  ret &= RunCase({{4567, 2345}, {4567, 2345}, {4567, 2345}, {2345}, {2345}}, 1101);           // 19
  ret &= RunCase({{4321, 4567}, {4321, 4567}, {4321, 4567}, {4567}, {4567}}, 1101);           // 20
  ret &= RunCase({{64, 24, 128}, {64, 24, 128}, {64, 24, 128}, {128}, {128}}, 1111);          // 21
  return ret ? 0 : -1;
}