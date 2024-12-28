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

#include "axes_priority_reg.h"
#include <string>
#include <algorithm>
#include <numeric>
#include "log.h"

namespace att {
static const std::string matMul = "MatMul";
static const std::string load = "Load";
static const std::string cast = "Cast";
static const std::string add = "Add";
static const std::string muls = "Muls";
static const std::string select = "Select";
static const std::string flashsoftmax = "FlashSoftmax";
static const std::string store = "Store";
static const std::string dropout = "Dropout";
static const std::string mul = "Mul";
static const std::string div = "Div";
static const std::string node0 = "node0";
static const std::string node1 = "node1";
static const std::string node2 = "node2";

static AxesPriority GetMatmulAxesPriority() {
  AxesPriority mm_axes_priority;
  mm_axes_priority.emplace_back(std::make_tuple(true, 0, 1));
  mm_axes_priority.emplace_back(std::make_tuple(true, 1, 1));
  mm_axes_priority.emplace_back(std::make_tuple(true, 0, 0));
  return mm_axes_priority;
}

static AxesPriority GetLoadAxesPriority() {
  AxesPriority load_axes_priority;
  return load_axes_priority;
}


static AxesPriority GetCastAxesPriority() {
  AxesPriority cast_axes_priority;
  return cast_axes_priority;
}

static AxesPriority GetAddAxesPriority() {
  AxesPriority add_axes_priority;
  add_axes_priority.emplace_back(std::make_tuple(true, 0, 1));
  add_axes_priority.emplace_back(std::make_tuple(true, 1, 1));
  add_axes_priority.emplace_back(std::make_tuple(false, 0, 1));
  return add_axes_priority;
}

static AxesPriority GetMulsAxesPriority() {
  AxesPriority muls_axes_priority;
  muls_axes_priority.emplace_back(std::make_tuple(true, 0, 1));
  muls_axes_priority.emplace_back(std::make_tuple(false, 0, 1));
  return muls_axes_priority;
}

static AxesPriority GetSelectAxesPriority() {
  AxesPriority select_axes_priority;
  select_axes_priority.emplace_back(std::make_tuple(true, 0, 1));
  select_axes_priority.emplace_back(std::make_tuple(false, 0, 1));
  return select_axes_priority;
}

static AxesPriority GetFlashSoftmaxAxesPriority() {
  AxesPriority flashsoftmax_axes_priority;
  flashsoftmax_axes_priority.emplace_back(std::make_tuple(true, 0, 1));
  flashsoftmax_axes_priority.emplace_back(std::make_tuple(true, 1, 1));
  flashsoftmax_axes_priority.emplace_back(std::make_tuple(true, 2, 1));
  flashsoftmax_axes_priority.emplace_back(std::make_tuple(false, 0, 1));
  flashsoftmax_axes_priority.emplace_back(std::make_tuple(false, 1, 1));
  return flashsoftmax_axes_priority;
}

static AxesPriority GetStoreAxesPriority() {
  AxesPriority store_axes_priority;
  return store_axes_priority;
}

static AxesPriority GetDropoutAxesPriority() {
  AxesPriority dropout_axes_priority;
  dropout_axes_priority.emplace_back(std::make_tuple(true, 0, 1));
  dropout_axes_priority.emplace_back(std::make_tuple(true, 1, 1));
  dropout_axes_priority.emplace_back(std::make_tuple(false, 0, 1));
  return dropout_axes_priority;
}

static AxesPriority GetMulAxesPriority() {
  AxesPriority mul_axes_priority;
  mul_axes_priority.emplace_back(std::make_tuple(true, 0, 1));
  mul_axes_priority.emplace_back(std::make_tuple(true, 1, 1));
  mul_axes_priority.emplace_back(std::make_tuple(false, 0, 1));
  return mul_axes_priority;
}

static AxesPriority GetDivAxesPriority() {
  AxesPriority div_axes_priority;
  div_axes_priority.emplace_back(std::make_tuple(true, 0, 1));
  div_axes_priority.emplace_back(std::make_tuple(true, 1, 1));
  div_axes_priority.emplace_back(std::make_tuple(false, 0, 1));
  return div_axes_priority;
}

static AxesPriority GetNode0AxesPriority()   //[a1t, k1, unreged0][k1, b1t, unreged1]
{
  AxesPriority node0_axes_priority;
  node0_axes_priority.emplace_back(std::make_tuple(true, 0, 1));
  node0_axes_priority.emplace_back(std::make_tuple(true, 1, 1));
  node0_axes_priority.emplace_back(std::make_tuple(true, 0, 0));
  return node0_axes_priority;
}

static AxesPriority GetNode1AxesPriority()   //[a1, b1]
{
  AxesPriority node1_axes_priority;
  node1_axes_priority.emplace_back(std::make_tuple(true, 0, 1));
  node1_axes_priority.emplace_back(std::make_tuple(true, 0, 0));
  return node1_axes_priority;
}

static AxesPriority GetNode2AxesPriority()   //[a1tt, b1tt]
{
  AxesPriority node2_axes_priority;
  node2_axes_priority.emplace_back(std::make_tuple(true, 0, 1));
  node2_axes_priority.emplace_back(std::make_tuple(true, 0, 0));
  return node2_axes_priority;
}

REGISTER_AXES_PRIORITY(matMul, GetMatmulAxesPriority());
REGISTER_AXES_PRIORITY(load, GetLoadAxesPriority());
REGISTER_AXES_PRIORITY(cast, GetCastAxesPriority());
REGISTER_AXES_PRIORITY(add, GetAddAxesPriority());
REGISTER_AXES_PRIORITY(muls, GetMulsAxesPriority());
REGISTER_AXES_PRIORITY(select, GetSelectAxesPriority());
REGISTER_AXES_PRIORITY(flashsoftmax, GetFlashSoftmaxAxesPriority());
REGISTER_AXES_PRIORITY(store, GetStoreAxesPriority());
REGISTER_AXES_PRIORITY(dropout, GetDropoutAxesPriority());
REGISTER_AXES_PRIORITY(mul, GetMulAxesPriority());
REGISTER_AXES_PRIORITY(div, GetDivAxesPriority());
REGISTER_AXES_PRIORITY(node0, GetNode0AxesPriority());
REGISTER_AXES_PRIORITY(node1, GetNode1AxesPriority());
REGISTER_AXES_PRIORITY(node2, GetNode2AxesPriority());
} // namespace att