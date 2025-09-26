/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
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
#include "gtest/gtest.h"

#include "graph/operator_reg.h"
#include "graph_utils_ex.h"
#include "node_utils.h"
#include "op_desc_utils.h"

#include "ascir.h"
#include "ascir_ops.h"
#include "ascir_utils.h"

#include "../test_util.h"
namespace ge {
namespace ascir {
extern std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcReduceTmpSizeV2(const ge::AscNode &node);

using namespace testing;
using namespace ge::ascir_op;

class CalcReduceTmpSizeV2Test : public ::testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};
template <DataType T>
void CreateGraphReduceWithInputMultiRefsARCase(AscGraph &graph, Expression &s0, Expression &s1, Expression &s2) {
  Expression One = Symbol(1);
  Expression Zero = Symbol(0);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x1("x1", graph);
  Load load1("load1");
  Max max0("max0");
  Store store("store");
  Output y("y");
  Store store1("store1");
  Output y1("y1");

  x1.attr.sched.axis = {z0.id, z1.id, z2.id};
  x1.y.dtype = T;
  *x1.y.axis = {z0.id, z1.id, z2.id};
  *x1.y.repeats = {s0, s1, s2};
  *x1.y.strides = {s1 * s2, s2, One};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.y.dtype = T;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, One};
  *load1.y.vectorized_axis = {z1.id, z2.id};

  max0.x = load1.y;
  max0.attr.sched.axis = {z0.id, z1.id, z2.id};
  max0.attr.sched.loop_axis = {z0.id};
  max0.y.dtype = T;
  *max0.y.axis = {z0.id, z1.id, z2.id};
  *max0.y.repeats = {s0, s1, One};
  *max0.y.strides = {s2, One, Zero};
  *max0.y.vectorized_axis = {z1.id, z2.id};

  store.x = max0.y;
  store.attr.sched.axis = {z0.id, z1.id, z2.id};
  store.y.dtype = T;
  *store.y.axis = {z0.id, z1.id, z2.id};
  *store.y.repeats = {s0, s1, s2};
  *store.y.strides = {s1 * s2, s2, One};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, z1.id, z2.id};
  y.y.dtype = T;
  *y.y.axis = {z0.id, z1.id, z2.id};
  *y.y.repeats = {s0, s1, s2};
  *y.y.strides = {s1 * s2, s2, One};

  store1.x = load1.y;
  store1.attr.sched.axis = {z0.id, z1.id, z2.id};
  store1.y.dtype = T;
  *store1.y.axis = {z0.id, z1.id, z2.id};
  *store1.y.repeats = {s0, s1, s2};
  *store1.y.strides = {s1 * s2, s2, One};

  y1.x = store1.y;
  y1.attr.sched.axis = {z0.id, z1.id, z2.id};
  y1.y.dtype = T;
  *y1.y.axis = {z0.id, z1.id, z2.id};
  *y1.y.repeats = {s0, s1, s2};
  *y1.y.strides = {s1 * s2, s2, One};
}

template <DataType T>
void CreateGraphReduceWithInputMultiRefsRACase(AscGraph &graph, Expression &s1, Expression &s2) {
  Expression One = Symbol(1);
  Expression Zero = Symbol(0);
  auto s0 = graph.CreateSizeVar("s0");
  s1 = graph.CreateSizeVar("s1");
  s2 = graph.CreateSizeVar("s2");
  s0 = Symbol(256);
  s1 = Symbol(50);
  s2 = Symbol(32);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x1("x1", graph);
  Load load1("load1");
  Max max0("max0");
  Store store("store");
  Output y("y");
  Store store1("store1");
  Output y1("y1");

  x1.attr.sched.axis = {z0.id, z1.id, z2.id};
  x1.y.dtype = T;
  *x1.y.axis = {z0.id, z1.id, z2.id};
  *x1.y.repeats = {s0, s1, s2};
  *x1.y.strides = {s1 * s2, s2, One};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.y.dtype = T;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, One};
  *load1.y.vectorized_axis = {z1.id, z2.id};

  max0.x = load1.y;
  max0.attr.sched.axis = {z0.id, z1.id, z2.id};
  max0.attr.sched.loop_axis = {z0.id};
  max0.y.dtype = T;
  *max0.y.axis = {z0.id, z1.id, z2.id};
  *max0.y.repeats = {One, s1, s2};
  *max0.y.strides = {Zero, s2, One};
  *max0.y.vectorized_axis = {z1.id, z2.id};

  store.x = max0.y;
  store.attr.sched.axis = {z0.id, z1.id, z2.id};
  store.y.dtype = T;
  *store.y.axis = {z0.id, z1.id, z2.id};
  *store.y.repeats = {s0, s1, s2};
  *store.y.strides = {s1 * s2, s2, One};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, z1.id, z2.id};
  y.y.dtype = T;
  *y.y.axis = {z0.id, z1.id, z2.id};
  *y.y.repeats = {s0, s1, s2};
  *y.y.strides = {s1 * s2, s2, One};

  store1.x = load1.y;
  store1.attr.sched.axis = {z0.id, z1.id, z2.id};
  store1.y.dtype = T;
  *store1.y.axis = {z0.id, z1.id, z2.id};
  *store1.y.repeats = {s0, s1, s2};
  *store1.y.strides = {s1 * s2, s2, One};

  y1.x = store1.y;
  y1.attr.sched.axis = {z0.id, z1.id, z2.id};
  y1.y.dtype = T;
  *y1.y.axis = {z0.id, z1.id, z2.id};
  *y1.y.repeats = {s0, s1, s2};
  *y1.y.strides = {s1 * s2, s2, One};
}

template <DataType T>
void CreateGraphReduceWithInputSingleRefARCase(AscGraph &graph, Expression &s0, Expression &s1, Expression &s2) {
  Expression One = Symbol(1);
  Expression Zero = Symbol(0);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x1("x1", graph);
  Load load1("load1");
  Max max0("max0");
  Store store("store");
  Output y("y");

  x1.attr.sched.axis = {z0.id, z1.id, z2.id};
  x1.y.dtype = T;
  *x1.y.axis = {z0.id, z1.id, z2.id};
  *x1.y.repeats = {s0, s1, s2};
  *x1.y.strides = {s1 * s2, s2, One};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.y.dtype = T;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, One};
  *load1.y.vectorized_axis = {z1.id, z2.id};

  max0.x = load1.y;
  max0.attr.sched.axis = {z0.id, z1.id, z2.id};
  max0.attr.sched.loop_axis = {z0.id};
  max0.y.dtype = T;
  *max0.y.axis = {z0.id, z1.id, z2.id};
  *max0.y.repeats = {s0, s1, One};
  *max0.y.strides = {s2, One, Zero};
  *max0.y.vectorized_axis = {z1.id, z2.id};

  store.x = max0.y;
  store.attr.sched.axis = {z0.id, z1.id, z2.id};
  store.y.dtype = T;
  *store.y.axis = {z0.id, z1.id, z2.id};
  *store.y.repeats = {s0, s1, s2};
  *store.y.strides = {s1 * s2, s2, One};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, z1.id, z2.id};
  y.y.dtype = T;
  *y.y.axis = {z0.id, z1.id, z2.id};
  *y.y.repeats = {s0, s1, s2};
  *y.y.strides = {s1 * s2, s2, One};
}

template <DataType T>
void CreateGraphReduceAccWithInputSingleRef(AscGraph &graph, Expression &s1, Expression &s2) {
  Expression One = Symbol(1);
  Expression Zero = Symbol(0);
  auto s0 = graph.CreateSizeVar("s0");
  s1 = graph.CreateSizeVar("s1");
  s2 = graph.CreateSizeVar("s2");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x1("x1", graph);
  Load load1("load1");
  Prod prod0("prod0");
  Store store("store");
  Output y("y");

  x1.attr.sched.axis = {z0.id, z1.id, z2.id};
  x1.y.dtype = T;
  *x1.y.axis = {z0.id, z1.id, z2.id};
  *x1.y.repeats = {s0, s1, s2};
  *x1.y.strides = {s1 * s2, s2, One};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.y.dtype = T;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, One};
  *load1.y.vectorized_axis = {z1.id, z2.id};

  prod0.x = load1.y;
  prod0.attr.sched.axis = {z0.id, z1.id, z2.id};
  prod0.attr.sched.loop_axis = {z0.id};
  prod0.y.dtype = T;
  *prod0.y.axis = {z0.id, z1.id, z2.id};
  *prod0.y.repeats = {s0, s1, One};
  *prod0.y.strides = {s2, One, Zero};
  *prod0.y.vectorized_axis = {z1.id, z2.id};

  store.x = prod0.y;
  store.attr.sched.axis = {z0.id, z1.id, z2.id};
  store.y.dtype = T;
  *store.y.axis = {z0.id, z1.id, z2.id};
  *store.y.repeats = {s0, s1, s2};
  *store.y.strides = {s1 * s2, s2, One};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, z1.id, z2.id};
  y.y.dtype = T;
  *y.y.axis = {z0.id, z1.id, z2.id};
  *y.y.repeats = {s0, s1, s2};
  *y.y.strides = {s1 * s2, s2, One};
}

template <ge::DataType T>
void CreateGraphReduceAccWithInputMultiRefsARCase(AscGraph &graph, Expression &s0, Expression &s1, Expression &s2) {
  Expression One = Symbol(1);
  Expression Zero = Symbol(0);

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x1("x1", graph);
  Load load1("load1");
  Prod prod0("prod0");
  Store store("store");
  Output y("y");
  Store store1("store1");
  Output y1("y1");

  x1.attr.sched.axis = {z0.id, z1.id, z2.id};
  x1.y.dtype = T;
  *x1.y.axis = {z0.id, z1.id, z2.id};
  *x1.y.repeats = {s0, s1, s2};
  *x1.y.strides = {s1 * s2, s2, One};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.y.dtype = T;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, One};
  *load1.y.vectorized_axis = {z1.id, z2.id};

  prod0.x = load1.y;
  prod0.attr.sched.axis = {z0.id, z1.id, z2.id};
  prod0.attr.sched.loop_axis = {z0.id};
  prod0.y.dtype = T;
  *prod0.y.axis = {z0.id, z1.id, z2.id};
  *prod0.y.repeats = {s0, s1, One};
  *prod0.y.strides = {s2, One, Zero};
  *prod0.y.vectorized_axis = {z1.id, z2.id};

  store.x = prod0.y;
  store.attr.sched.axis = {z0.id, z1.id, z2.id};
  store.y.dtype = T;
  *store.y.axis = {z0.id, z1.id, z2.id};
  *store.y.repeats = {s0, s1, s2};
  *store.y.strides = {s1 * s2, s2, One};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, z1.id, z2.id};
  y.y.dtype = T;
  *y.y.axis = {z0.id, z1.id, z2.id};
  *y.y.repeats = {s0, s1, s2};
  *y.y.strides = {s1 * s2, s2, One};

  store1.x = load1.y;
  store1.attr.sched.axis = {z0.id, z1.id, z2.id};
  store1.y.dtype = T;
  *store1.y.axis = {z0.id, z1.id, z2.id};
  *store1.y.repeats = {s0, s1, s2};
  *store1.y.strides = {s1 * s2, s2, One};

  y1.x = store1.y;
  y1.attr.sched.axis = {z0.id, z1.id, z2.id};
  y1.y.dtype = T;
  *y1.y.axis = {z0.id, z1.id, z2.id};
  *y1.y.repeats = {s0, s1, s2};
  *y1.y.strides = {s1 * s2, s2, One};
}

template <DataType T>
void CreateGraphReduceAccWithInputMultiRefsRACase(AscGraph &graph, Expression &s1, Expression &s2) {
  Expression One = Symbol(1);
  Expression Zero = Symbol(0);
  auto s0 = graph.CreateSizeVar("s0");
  s1 = graph.CreateSizeVar("s1");
  s2 = graph.CreateSizeVar("s2");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x1("x1", graph);
  Load load1("load1");
  Prod prod0("prod0");
  Store store("store");
  Output y("y");
  Store store1("store1");
  Output y1("y1");

  x1.attr.sched.axis = {z0.id, z1.id, z2.id};
  x1.y.dtype = T;
  *x1.y.axis = {z0.id, z1.id, z2.id};
  *x1.y.repeats = {s0, s1, s2};
  *x1.y.strides = {s1 * s2, s2, One};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.y.dtype = T;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, One};
  *load1.y.vectorized_axis = {z1.id, z2.id};

  prod0.x = load1.y;
  prod0.attr.sched.axis = {z0.id, z1.id, z2.id};
  prod0.attr.sched.loop_axis = {z0.id};
  prod0.y.dtype = T;
  *prod0.y.axis = {z0.id, z1.id, z2.id};
  *prod0.y.repeats = {One, s1, s2};
  *prod0.y.strides = {Zero, s2, One};
  *prod0.y.vectorized_axis = {z1.id, z2.id};

  store.x = prod0.y;
  store.attr.sched.axis = {z0.id, z1.id, z2.id};
  store.y.dtype = T;
  *store.y.axis = {z0.id, z1.id, z2.id};
  *store.y.repeats = {s0, s1, s2};
  *store.y.strides = {s1 * s2, s2, One};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, z1.id, z2.id};
  y.y.dtype = T;
  *y.y.axis = {z0.id, z1.id, z2.id};
  *y.y.repeats = {s0, s1, s2};
  *y.y.strides = {s1 * s2, s2, One};

  store1.x = load1.y;
  store1.attr.sched.axis = {z0.id, z1.id, z2.id};
  store1.y.dtype = T;
  *store1.y.axis = {z0.id, z1.id, z2.id};
  *store1.y.repeats = {s0, s1, s2};
  *store1.y.strides = {s1 * s2, s2, One};

  y1.x = store1.y;
  y1.attr.sched.axis = {z0.id, z1.id, z2.id};
  y1.y.dtype = T;
  *y1.y.axis = {z0.id, z1.id, z2.id};
  *y1.y.repeats = {s0, s1, s2};
  *y1.y.strides = {s1 * s2, s2, One};
}

template <DataType T>
void CreateGraphReduceSumWithInputMultiRefsARCase(AscGraph &graph, Expression &s0, Expression &s1, Expression &s2) {
  Expression One = Symbol(1);
  Expression Zero = Symbol(0);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x1("x1", graph);
  Load load1("load1");
  Sum sum0("sum0");
  Store store("store");
  Output y("y");
  Store store1("store1");
  Output y1("y1");

  x1.attr.sched.axis = {z0.id, z1.id, z2.id};
  x1.y.dtype = T;
  *x1.y.axis = {z0.id, z1.id, z2.id};
  *x1.y.repeats = {s0, s1, s2};
  *x1.y.strides = {s1 * s2, s2, One};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.y.dtype = T;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, One};
  *load1.y.vectorized_axis = {z1.id, z2.id};

  sum0.x = load1.y;
  sum0.attr.sched.axis = {z0.id, z1.id, z2.id};
  sum0.attr.sched.loop_axis = {z0.id};
  sum0.y.dtype = T;
  *sum0.y.axis = {z0.id, z1.id, z2.id};
  *sum0.y.repeats = {s0, s1, One};
  *sum0.y.strides = {s2, One, Zero};
  *sum0.y.vectorized_axis = {z1.id, z2.id};

  store.x = sum0.y;
  store.attr.sched.axis = {z0.id, z1.id, z2.id};
  store.y.dtype = T;
  *store.y.axis = {z0.id, z1.id, z2.id};
  *store.y.repeats = {s0, s1, s2};
  *store.y.strides = {s1 * s2, s2, One};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, z1.id, z2.id};
  y.y.dtype = T;
  *y.y.axis = {z0.id, z1.id, z2.id};
  *y.y.repeats = {s0, s1, s2};
  *y.y.strides = {s1 * s2, s2, One};

  store1.x = load1.y;
  store1.attr.sched.axis = {z0.id, z1.id, z2.id};
  store1.y.dtype = T;
  *store1.y.axis = {z0.id, z1.id, z2.id};
  *store1.y.repeats = {s0, s1, s2};
  *store1.y.strides = {s1 * s2, s2, One};

  y1.x = store1.y;
  y1.attr.sched.axis = {z0.id, z1.id, z2.id};
  y1.y.dtype = T;
  *y1.y.axis = {z0.id, z1.id, z2.id};
  *y1.y.repeats = {s0, s1, s2};
  *y1.y.strides = {s1 * s2, s2, One};
}

template <DataType T>
void CreateGraphReduceSumWithInputSingleRefARCase(AscGraph &graph, Expression &s0, Expression &s1, Expression &s2) {
  Expression One = Symbol(1);
  Expression Zero = Symbol(0);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x1("x1", graph);
  Load load1("load1");
  Sum sum0("sum0");
  Store store("store");
  Output y("y");

  x1.attr.sched.axis = {z0.id, z1.id, z2.id};
  x1.y.dtype = T;
  *x1.y.axis = {z0.id, z1.id, z2.id};
  *x1.y.repeats = {s0, s1, s2};
  *x1.y.strides = {s1 * s2, s2, One};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.y.dtype = T;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, One};
  *load1.y.vectorized_axis = {z1.id, z2.id};

  sum0.x = load1.y;
  sum0.attr.sched.axis = {z0.id, z1.id, z2.id};
  sum0.attr.sched.loop_axis = {z0.id};
  sum0.y.dtype = T;
  *sum0.y.axis = {z0.id, z1.id, z2.id};
  *sum0.y.repeats = {s0, s1, One};
  *sum0.y.strides = {s2, One, Zero};
  *sum0.y.vectorized_axis = {z1.id, z2.id};

  store.x = sum0.y;
  store.attr.sched.axis = {z0.id, z1.id, z2.id};
  store.y.dtype = T;
  *store.y.axis = {z0.id, z1.id, z2.id};
  *store.y.repeats = {s0, s1, s2};
  *store.y.strides = {s1 * s2, s2, One};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, z1.id, z2.id};
  y.y.dtype = T;
  *y.y.axis = {z0.id, z1.id, z2.id};
  *y.y.repeats = {s0, s1, s2};
  *y.y.strides = {s1 * s2, s2, One};
}

template <DataType T>
void CreateGraphReduceSumWithInputMultiRefsRACase(AscGraph &graph, Expression &s1, Expression &s2) {
  Expression One = Symbol(1);
  Expression Zero = Symbol(0);
  auto s0 = graph.CreateSizeVar("s0");
  s1 = graph.CreateSizeVar("s1");
  s2 = graph.CreateSizeVar("s2");
  s0 = Symbol(256);
  s1 = Symbol(50);
  s2 = Symbol(16);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x1("x1", graph);
  Load load1("load1");
  Sum sum0("sum0");
  Store store("store");
  Output y("y");
  Store store1("store1");
  Output y1("y1");

  x1.attr.sched.axis = {z0.id, z1.id, z2.id};
  x1.y.dtype = T;
  *x1.y.axis = {z0.id, z1.id, z2.id};
  *x1.y.repeats = {s0, s1, s2};
  *x1.y.strides = {s1 * s2, s2, One};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.y.dtype = T;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, One};
  *load1.y.vectorized_axis = {z1.id, z2.id};

  sum0.x = load1.y;
  sum0.attr.sched.axis = {z0.id, z1.id, z2.id};
  sum0.attr.sched.loop_axis = {z0.id};
  sum0.y.dtype = T;
  *sum0.y.axis = {z0.id, z1.id, z2.id};
  *sum0.y.repeats = {One, s1, s2};
  *sum0.y.strides = {Zero, s2, One};
  *sum0.y.vectorized_axis = {z1.id, z2.id};

  store.x = sum0.y;
  store.attr.sched.axis = {z0.id, z1.id, z2.id};
  store.y.dtype = T;
  *store.y.axis = {z0.id, z1.id, z2.id};
  *store.y.repeats = {s0, s1, s2};
  *store.y.strides = {s1 * s2, s2, One};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, z1.id, z2.id};
  y.y.dtype = T;
  *y.y.axis = {z0.id, z1.id, z2.id};
  *y.y.repeats = {s0, s1, s2};
  *y.y.strides = {s1 * s2, s2, One};

  store1.x = load1.y;
  store1.attr.sched.axis = {z0.id, z1.id, z2.id};
  store1.y.dtype = T;
  *store1.y.axis = {z0.id, z1.id, z2.id};
  *store1.y.repeats = {s0, s1, s2};
  *store1.y.strides = {s1 * s2, s2, One};

  y1.x = store1.y;
  y1.attr.sched.axis = {z0.id, z1.id, z2.id};
  y1.y.dtype = T;
  *y1.y.axis = {z0.id, z1.id, z2.id};
  *y1.y.repeats = {s0, s1, s2};
  *y1.y.strides = {s1 * s2, s2, One};
}

TEST_F(CalcReduceTmpSizeV2Test, CalcReduceTmpSizeV2_test_0) {
  AscGraph graph("testx");
  AscGraph graph1("testx1");
  AscGraph graph2("testx2");
  AscGraph graph3("testx3");
  AscGraph graph4("testx4");
  AscGraph graph5("testx5");
  AscGraph graph6("testx6");
  Expression One = ge::Symbol(1);
  Expression Zero = ge::Symbol(0);
  Expression s0 = Symbol(256);
  Expression s1 = Symbol(50);
  Expression s2 = Symbol(8);
  CreateGraphReduceWithInputMultiRefsARCase<DT_FLOAT>(graph, s0, s1, s2);
  std::shared_ptr<ge::AscNode> node = graph.FindNode("max0");
  node->inputs[0].attr.vectorized_strides = {s2, One};
  node->outputs[0].attr.vectorized_strides = {One, Zero};
  std::vector<std::unique_ptr<ge::TmpBufDesc>> result = CalcReduceTmpSizeV2(*node);
  ASSERT_EQ(result.size(), 2);

  CreateGraphReduceWithInputMultiRefsARCase<DT_FLOAT16>(graph4, s0, s1, s2);
  node = graph4.FindNode("max0");
  node->inputs[0].attr.vectorized_strides = {s2, One};
  node->outputs[0].attr.vectorized_strides = {One, Zero};
  result = CalcReduceTmpSizeV2(*node);
  ASSERT_EQ(result.size(), 2);

  CreateGraphReduceWithInputMultiRefsARCase<DT_INT32>(graph5, s0, s1, s2);
  node = graph5.FindNode("max0");
  node->inputs[0].attr.vectorized_strides = {s2, One};
  node->outputs[0].attr.vectorized_strides = {One, Zero};
  result = CalcReduceTmpSizeV2(*node);
  ASSERT_EQ(result.size(), 2);

  CreateGraphReduceWithInputSingleRefARCase<DT_FLOAT>(graph6, s0, s1, s2);
  node = graph6.FindNode("max0");
  node->inputs[0].attr.vectorized_strides = {s2, One};
  node->outputs[0].attr.vectorized_strides = {One, Zero};
  result = CalcReduceTmpSizeV2(*node);
  ASSERT_EQ(result.size(), 1);

  s2 = Symbol(32);
  CreateGraphReduceWithInputMultiRefsARCase<DT_FLOAT>(graph1, s0, s1, s2);
  node = graph1.FindNode("max0");
  node->inputs[0].attr.vectorized_strides = {s2, One};
  node->outputs[0].attr.vectorized_strides = {One, Zero};
  result = CalcReduceTmpSizeV2(*node);
  ASSERT_EQ(result.size(), 2);

  s2 = Symbol(70);
  CreateGraphReduceWithInputMultiRefsARCase<DT_FLOAT>(graph2, s0, s1, s2);
  node = graph2.FindNode("max0");
  node->inputs[0].attr.vectorized_strides = {s2, One};
  node->outputs[0].attr.vectorized_strides = {One, Zero};
  result = CalcReduceTmpSizeV2(*node);
  ASSERT_EQ(result.size(), 2);

  CreateGraphReduceWithInputMultiRefsRACase<DT_FLOAT>(graph3, s1, s2);
  node = graph3.FindNode("max0");
  node->inputs[0].attr.vectorized_strides = {s2, One};
  node->outputs[0].attr.vectorized_strides = {s2, One};
  result = CalcReduceTmpSizeV2(*node);
  ASSERT_EQ(result.size(), 2);
}

TEST_F(CalcReduceTmpSizeV2Test, CalcReduceTmpSize_test_1) {
  AscGraph graph("testx");
  Expression One = Symbol(1);
  Expression Zero = Symbol(0);
  Expression s0 = graph.CreateSizeVar("s0");
  Expression s1 = graph.CreateSizeVar("s1");
  Expression s2 = graph.CreateSizeVar("s2");
  CreateGraphReduceAccWithInputMultiRefsARCase<DT_FLOAT>(graph, s0, s1, s2);
  std::shared_ptr<ge::AscNode> node = graph.FindNode("prod0");
  node->inputs[0].attr.vectorized_strides = {s2, One};
  node->outputs[0].attr.vectorized_strides = {One, Zero};
  std::vector<std::unique_ptr<TmpBufDesc>> result = CalcReduceTmpSizeV2(*node);
  ASSERT_EQ(result.size(), 2);

  AscGraph graph1("testx1");
  CreateGraphReduceAccWithInputSingleRef<DT_FLOAT>(graph1, s1, s2);
  node = graph1.FindNode("prod0");
  node->inputs[0].attr.vectorized_strides = {s2, One};
  node->outputs[0].attr.vectorized_strides = {One, Zero};
  result = CalcReduceTmpSizeV2(*node);
  ASSERT_EQ(result.size(), 1);

  AscGraph graph2("testx2");
  CreateGraphReduceAccWithInputMultiRefsRACase<DT_FLOAT>(graph2, s1, s2);
  node = graph2.FindNode("prod0");
  node->inputs[0].attr.vectorized_strides = {s2, One};
  node->outputs[0].attr.vectorized_strides = {s2, One};
  result = CalcReduceTmpSizeV2(*node);
  ASSERT_EQ(result.size(), 2);

  AscGraph graph3("testx3");
  s0 = Symbol(256U);
  s1 = Symbol(50U);
  s2 = Symbol(32U);
  CreateGraphReduceAccWithInputMultiRefsARCase<DT_FLOAT>(graph3, s0, s1, s2);
  node = graph3.FindNode("prod0");
  node->inputs[0].attr.vectorized_strides = {s2, One};
  node->outputs[0].attr.vectorized_strides = {One, Zero};
  result = CalcReduceTmpSizeV2(*node);
  ASSERT_EQ(result.size(), 2);
}

TEST_F(CalcReduceTmpSizeV2Test, CalcReduceTmpSize_test_2) {
  AscGraph graph("testx");
  AscGraph graph1("testx1");
  Expression One = Symbol(1);
  Expression Zero = Symbol(0);
  Expression s0 = Symbol(256);
  Expression s1 = Symbol(50);
  Expression s2 = Symbol(16);
  CreateGraphReduceSumWithInputMultiRefsARCase<DT_FLOAT>(graph, s0, s1, s2);
  std::shared_ptr<ge::AscNode> node = graph.FindNode("sum0");
  node->inputs[0].attr.vectorized_strides = {s2, One};
  node->outputs[0].attr.vectorized_strides = {One, Zero};
  std::vector<std::unique_ptr<TmpBufDesc>> result = CalcReduceTmpSizeV2(*node);
  ASSERT_EQ(result.size(), 2);

  s2 = Symbol(70);
  CreateGraphReduceSumWithInputMultiRefsARCase<DT_FLOAT>(graph1, s0, s1, s2);
  node = graph1.FindNode("sum0");
  node->inputs[0].attr.vectorized_strides = {s2, One};
  node->outputs[0].attr.vectorized_strides = {One, Zero};
  result = CalcReduceTmpSizeV2(*node);
  ASSERT_EQ(result.size(), 2);

  AscGraph graph2("testx2");
  CreateGraphReduceSumWithInputSingleRefARCase<DT_FLOAT>(graph2, s0, s1, s2);
  node = graph2.FindNode("sum0");
  node->inputs[0].attr.vectorized_strides = {s2, One};
  node->outputs[0].attr.vectorized_strides = {One, Zero};
  result = CalcReduceTmpSizeV2(*node);
  ASSERT_EQ(result.size(), 1);

  AscGraph graph3("testx3");
  CreateGraphReduceSumWithInputMultiRefsRACase<DT_FLOAT>(graph3, s1, s2);
  node = graph3.FindNode("sum0");
  node->inputs[0].attr.vectorized_strides = {s2, One};
  node->outputs[0].attr.vectorized_strides = {s2, One};
  result = CalcReduceTmpSizeV2(*node);
  ASSERT_EQ(result.size(), 2);
}

}  // namespace ascir
}  // namespace ge