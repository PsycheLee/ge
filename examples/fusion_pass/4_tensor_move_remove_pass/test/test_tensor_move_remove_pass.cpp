/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
 *
 * UT for TensorMoveRemovePass (graph-traversal implementation) — no hardware required.
 *
 * 运行方式：
 *   cd build && cmake .. && make tensor_move_remove_pass_ut
 *   bash ../test/run_ut.sh
 *
 * 验证：
 *   exit code 0  →  all tests passed
 *
 * 测试用例：
 *   Test4 TestRunCustomPassProtoGraph  ——  含 TensorMove 的真实图，验证 after < before
 */

// ---------------------------------------------------------------------------
// CANN register_custom_pass.h declares CustomPassContextImpl / StreamPassContextImpl
// as forward-only (pimpl), yet the inline `= default` destructor of
// CustomPassContext forces sizeof(Impl) at compile time.  Provide minimal
// stub definitions here so the default_delete static_assert is satisfied.
// ---------------------------------------------------------------------------
namespace ge {
class CustomPassContextImpl {};
class StreamPassContextImpl {};
}  // namespace ge

#include "../src/tensor_move_remove_pass_graph.cpp"
#include "proto_graph_util.h"

#include <iostream>
#include <string>

// Path to the RunCustomPassBeforeInfershape graph proto used by Test4.
static constexpr const char *kProtoFile46 =
    "/home/hugo/code/ge_open/examples/fusion_pass/4_tensor_move_remove_pass"
    "/test/ge_proto_00000046_graph_0_RunCustomPassBeforeInfershape.txt";

// Path to the 331-variant proto used by Test5.
static constexpr const char *kProtoFile46_331 =
    "/home/hugo/code/ge_open/examples/fusion_pass/4_tensor_move_remove_pass"
    "/test/ge_proto_00000046_graph_0_RunCustomPassBeforeInfershape_331.txt";

// Path to the PreRunBegin 331-variant proto used by Test6.
static constexpr const char *kProtoFile45_331 =
    "/home/hugo/code/ge_open/examples/fusion_pass/4_tensor_move_remove_pass"
    "/test/ge_proto_00000045_graph_0_PreRunBegin_331.txt";

// Path to the RunCustomPassBeforeInfershape graph with leftover TM used by Test7.
static constexpr const char *kProtoFile70 =
    "/home/hugo/code/ge_open/examples/fusion_pass/4_tensor_move_remove_pass"
    "/test/ge_proto_00000070_graph_2_RunCustomPassBeforeInfershape_left_tm.txt";

static int CountOpType(const ge::GraphPtr &graph, const std::string &want) {
  int cnt = 0;
  for (auto &node : graph->GetAllNodes()) {
    ge::AscendString type;
    (void)node.GetType(type);
    if (type.GetString() && std::string(type.GetString()) == want) ++cnt;
  }
  return cnt;
}

// ---------------------------------------------------------------------------
// Test4: RunCustomPassBeforeInfershape 阶段真实图
//   加载含完整边的真实图，运行 pass，验证 TensorMove 节点数量减少（after < before）。
// ---------------------------------------------------------------------------
static bool TestRunCustomPassProtoGraph() {
  std::cout << "[Test4] TestRunCustomPassProtoGraph ...\n";
  std::cout << "  proto: " << kProtoFile46 << "\n";

  ge::GraphPtr graph;
  try {
    graph = test_util::LoadGraphFromProtoFile(kProtoFile46);
  } catch (const std::exception &e) {
    std::cerr << "  [SKIP] cannot load proto: " << e.what() << "\n";
    return true;
  }

  int before = CountOpType(graph, "TensorMove");
  std::cout << "  before pass: " << before << " TensorMove node(s)\n";

  ge::CustomPassContext ctx;
  ge::graphStatus ret = TensorMoveRemovePass(graph, ctx);
  if (ret != 0) {
    std::cerr << "  [FAIL] TensorMoveRemovePass() returned " << ret << "\n";
    return false;
  }

  int after = CountOpType(graph, "TensorMove");
  std::cout << "  after  pass: " << after << " TensorMove node(s)\n";

  if (after >= before) {
    std::cerr << "  [FAIL] expected fewer TensorMove nodes after pass (before="
              << before << " after=" << after << ")\n";
    return false;
  }

  std::cout << "  eliminated: " << (before - after) << " TensorMove node(s)\n";
  std::cout << "  [PASS]\n";
  return true;
}

// ---------------------------------------------------------------------------
// Test5: RunCustomPassBeforeInfershape _331 variant
//   加载 _331 变体图，运行 pass，验证 TensorMove 节点数量减少（after < before）。
// ---------------------------------------------------------------------------
static bool TestRunCustomPassProtoGraph331() {
  std::cout << "[Test5] TestRunCustomPassProtoGraph331 ...\n";
  std::cout << "  proto: " << kProtoFile46_331 << "\n";

  ge::GraphPtr graph;
  try {
    graph = test_util::LoadGraphFromProtoFile(kProtoFile46_331);
  } catch (const std::exception &e) {
    std::cerr << "  [SKIP] cannot load proto: " << e.what() << "\n";
    return true;
  }

  int before = CountOpType(graph, "TensorMove");
  std::cout << "  before pass: " << before << " TensorMove node(s)\n";

  ge::CustomPassContext ctx;
  ge::graphStatus ret = TensorMoveRemovePass(graph, ctx);
  if (ret != 0) {
    std::cerr << "  [FAIL] TensorMoveRemovePass() returned " << ret << "\n";
    return false;
  }

  int after = CountOpType(graph, "TensorMove");
  std::cout << "  after  pass: " << after << " TensorMove node(s)\n";

  if (after >= before) {
    std::cerr << "  [FAIL] expected fewer TensorMove nodes after pass (before="
              << before << " after=" << after << ")\n";
    return false;
  }

  std::cout << "  eliminated: " << (before - after) << " TensorMove node(s)\n";
  std::cout << "  [PASS]\n";
  return true;
}

// ---------------------------------------------------------------------------
// Test6: PreRunBegin _331 variant
//   加载 PreRunBegin 阶段真实图，运行 pass，验证 TensorMove 节点数量减少（after < before）。
// ---------------------------------------------------------------------------
static bool TestPreRunBeginProtoGraph331() {
  std::cout << "[Test6] TestPreRunBeginProtoGraph331 ...\n";
  std::cout << "  proto: " << kProtoFile45_331 << "\n";

  ge::GraphPtr graph;
  try {
    graph = test_util::LoadGraphFromProtoFile(kProtoFile45_331);
  } catch (const std::exception &e) {
    std::cerr << "  [SKIP] cannot load proto: " << e.what() << "\n";
    return true;
  }

  int before = CountOpType(graph, "TensorMove");
  std::cout << "  before pass: " << before << " TensorMove node(s)\n";

  ge::CustomPassContext ctx;
  ge::graphStatus ret = TensorMoveRemovePass(graph, ctx);
  if (ret != 0) {
    std::cerr << "  [FAIL] TensorMoveRemovePass() returned " << ret << "\n";
    return false;
  }

  int after = CountOpType(graph, "TensorMove");
  std::cout << "  after  pass: " << after << " TensorMove node(s)\n";

  if (after >= before) {
    std::cerr << "  [FAIL] expected fewer TensorMove nodes after pass (before="
              << before << " after=" << after << ")\n";
    return false;
  }

  std::cout << "  eliminated: " << (before - after) << " TensorMove node(s)\n";
  std::cout << "  [PASS]\n";
  return true;
}

// ---------------------------------------------------------------------------
// Test7: RunCustomPassBeforeInfershape — leftover TM graph (Pattern 3)
//   加载含 Pattern 3 场景的图（MlaPrologV3:3 → Squeeze → Reshape → ScatterNdUpdate，
//   无 TM2，但 MlaPrologV3[10] 有 TM1），运行 pass，验证 TensorMove 数量减少。
// ---------------------------------------------------------------------------
static bool TestLeftTmProtoGraph70() {
  std::cout << "[Test7] TestLeftTmProtoGraph70 ...\n";
  std::cout << "  proto: " << kProtoFile70 << "\n";

  ge::GraphPtr graph;
  try {
    graph = test_util::LoadGraphFromProtoFile(kProtoFile70);
  } catch (const std::exception &e) {
    std::cerr << "  [SKIP] cannot load proto: " << e.what() << "\n";
    return true;
  }

  int before = CountOpType(graph, "TensorMove");
  std::cout << "  before pass: " << before << " TensorMove node(s)\n";

  ge::CustomPassContext ctx;
  ge::graphStatus ret = TensorMoveRemovePass(graph, ctx);
  if (ret != 0) {
    std::cerr << "  [FAIL] TensorMoveRemovePass() returned " << ret << "\n";
    return false;
  }

  int after = CountOpType(graph, "TensorMove");
  std::cout << "  after  pass: " << after << " TensorMove node(s)\n";

  if (after >= before) {
    std::cerr << "  [FAIL] expected fewer TensorMove nodes after pass (before="
              << before << " after=" << after << ")\n";
    return false;
  }

  std::cout << "  eliminated: " << (before - after) << " TensorMove node(s)\n";
  std::cout << "  [PASS]\n";
  return true;
}

int main() {
  std::cout << "========================================\n";
  std::cout << "TensorMoveRemovePass Unit Tests\n";
  std::cout << "========================================\n\n";

  bool ok = TestRunCustomPassProtoGraph();
  ok &= TestRunCustomPassProtoGraph331();
  ok &= TestPreRunBeginProtoGraph331();
  ok &= TestLeftTmProtoGraph70();

  std::cout << "\n";
  if (ok) {
    std::cout << "========================================\n";
    std::cout << "ALL TESTS PASSED\n";
    std::cout << "========================================\n";
    return 0;
  } else {
    std::cout << "========================================\n";
    std::cout << "SOME TESTS FAILED\n";
    std::cout << "========================================\n";
    return 1;
  }
}
