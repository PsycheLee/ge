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
int TestCase0() {
  Input x1 = Input(ge::GeShape({64, 24, 8}), ge::FORMAT_ND, ge::DT_FLOAT16);
  Input x2 = Input(ge::GeShape({64, 24, 8}), ge::FORMAT_ND, ge::DT_FLOAT16);
  Input bias = Input(ge::GeShape({64, 24, 8}), ge::FORMAT_ND, ge::DT_FLOAT16);
  Input gamma = Input(ge::GeShape({64, 24, 8}), ge::FORMAT_ND, ge::DT_FLOAT16);
  Input beta = Input(ge::GeShape({64, 24, 8}), ge::FORMAT_ND, ge::DT_FLOAT16);
  uint64_t output_num = 5;

  auto tiling_data = gert::TilingData::CreateCap(1024);
  auto workspace_size = gert::ContinuousVector::Create<size_t>(16);

  gert::KernelContextHolder tiling_context_holder;
  GetContext(tiling_context_holder, {x1, x2, gamma, beta, bias}, output_num, tiling_data.get(), workspace_size.get());
  gert::TilingContext *tiling_context = reinterpret_cast<gert::TilingContext *>(tiling_context_holder.context_);
  const auto status = GetCtxTiling(tiling_context);
  if ((status) == ge::GRAPH_SUCCESS) {
    GET_TILING_DATA(tmpTiling, tiling_context->GetRawTilingData()->GetData());
    PrintTilingData(tmpTiling);
    std::cout << "Case0 tiling func execute success." << std::endl;
    return 0;
  }
  std::cout << "Case0 tiling func execute failed." << std::endl;
  return -1;
}

int main() {
  auto ret0 = TestCase0();
  if (ret0 == 0) {
    return 0;
  }
  return -1;
}