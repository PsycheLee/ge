/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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

// ---------------------------------------------------------------------------
// TensorMoveRemovePass — graph-traversal implementation, strictly equivalent
// to the original PatternFusionPass.
//
// Matched pattern (must appear as a complete unit):
//
//   src ──► TM1 ──► MlaPrologV3[9]
//                   MlaPrologV3.ref_kv_cache
//                     ──► Reshape ──► Reshape ──► Reshape(R3)
//                                                   ├──► TM2 ──► ScatterNdUpdate[0]
//                                                   └──► IndexByTensor ──► ScatterNdUpdate[2]
//
// After the pass:
//   src ──────────── MlaPrologV3[9]
//                   MlaPrologV3.ref_kv_cache
//                     ──► Reshape ──► Reshape ──► R3
//                                                   ├──────────────────── ScatterNdUpdate[0]
//                                                   └──► IndexByTensor ──► ScatterNdUpdate[2]
//
// TM1 and TM2 are removed only when all elements of the pattern are present
// and connected through the same MlaPrologV3 / ScatterNdUpdate instance.
// ---------------------------------------------------------------------------

#include <iostream>
#include <string>
#include <vector>

#include "ge/fusion/pass/pattern_fusion_pass.h"   // provides REG_FUSION_PASS macro
#include "graph/graph.h"
#include "graph/gnode.h"

static std::string GNodeType(const ge::GNode &node) {
  ge::AscendString s;
  if (node.GetType(s) != 0 || s.GetString() == nullptr) return "";
  return s.GetString();
}

static std::string GNodeName(const ge::GNode &node) {
  ge::AscendString s;
  if (node.GetName(s) != 0 || s.GetString() == nullptr) return "";
  return s.GetString();
}

/*class TensorMoveRemovePass : public ge::fusion::FusionBasePass {
 public:
  ge::Status Run(ge::GraphPtr &graph, ge::CustomPassContext &ctx) override;
};*/
ge::graphStatus TensorMoveRemovePass(ge::GraphPtr &graph, ge::CustomPassContext &custom_context) {
  // Count all TensorMove nodes upfront for the summary line.
  int total_tm = 0;
  for (auto &n : graph->GetAllNodes()) {
    if (GNodeType(n) == "TensorMove") ++total_tm;
  }
  ge::AscendString graph_name;
  graph->GetName(graph_name);
  std::cout << "[TensorMoveRemovePass] begin — total TensorMove in graph: " << total_tm <<  graph_name.GetString() <<"\n";

  // Each matched pair stores all the edge info needed for removal so that the
  // graph is not queried again after we start modifying it.
  struct MatchedPair {
    ge::GNode tm1;
    ge::GNodePtr tm1_src;   int32_t tm1_src_port;  // edge: tm1_src[tm1_src_port] → TM1[0]
    ge::GNodePtr mla;       int32_t mla_in_port;   // edge: TM1[0] → mla[mla_in_port]  (==9)

    ge::GNode tm2;
    ge::GNodePtr r3;        int32_t r3_out_port;   // edge: R3[r3_out_port] → TM2[0]
    ge::GNodePtr scatter;   int32_t scatter_in_port; // edge: TM2[0] → scatter[scatter_in_port] (==0)
  };

  std::vector<MatchedPair> pairs;    // pattern 1 matches
  std::vector<MatchedPair> pairs2;   // pattern 2 matches
  int candidates = 0;   // TM nodes whose sole consumer is ScatterNdUpdate[0]
  int candidates2 = 0;  // pattern-2 candidates (pattern 1 failed)

  for (auto &node : graph->GetAllNodes()) {
    // -----------------------------------------------------------------------
    // Anchor on TM2 candidate: TensorMove whose sole output consumer is
    // ScatterNdUpdate at input 0.
    // -----------------------------------------------------------------------
    if (GNodeType(node) != "TensorMove") continue;

    const std::string tm2_name = GNodeName(node);

    auto down_tm2 = node.GetOutDataNodesAndPortIndexs(0);
    if (down_tm2.size() != 1U) continue;
    auto &[scatter_ptr, scatter_in_port] = down_tm2[0];
    if (!scatter_ptr || GNodeType(*scatter_ptr) != "ScatterNdUpdate" || scatter_in_port != 0) continue;

    // This TM is a TM2 candidate (feeds ScatterNdUpdate at input 0).
    ++candidates;
    std::cout << "[TensorMoveRemovePass] TM2 candidate: " << tm2_name
              << "  → " << GNodeName(*scatter_ptr) << "[" << scatter_in_port << "]\n";

    // -----------------------------------------------------------------------
    // Try Pattern 1: TM2 ← R3 ← R2 ← R1 ← MlaPrologV3, TM1 at MlaPrologV3[9]
    //                + IndexByTensor path R3 → IndexByTensor → ScatterNdUpdate[2]
    // -----------------------------------------------------------------------
    bool matched_p1 = false;
    do {
      auto [r3_ptr, r3_out_port] = node.GetInDataNodesAndPortIndexs(0);
      if (!r3_ptr || GNodeType(*r3_ptr) != "Reshape") {
        std::cout << "[TensorMoveRemovePass]   P1 skip " << tm2_name
                  << ": upstream of TM2 is '" << (r3_ptr ? GNodeType(*r3_ptr) : "null")
                  << "', expected Reshape(R3)\n";
        break;
      }

      auto [r2_ptr, r2_out_port] = r3_ptr->GetInDataNodesAndPortIndexs(0);
      if (!r2_ptr || GNodeType(*r2_ptr) != "Reshape") {
        std::cout << "[TensorMoveRemovePass]   P1 skip " << tm2_name
                  << ": upstream of R3(" << GNodeName(*r3_ptr) << ") is '"
                  << (r2_ptr ? GNodeType(*r2_ptr) : "null") << "', expected Reshape(R2)\n";
        break;
      }

      auto [r1_ptr, r1_out_port] = r2_ptr->GetInDataNodesAndPortIndexs(0);
      if (!r1_ptr || GNodeType(*r1_ptr) != "Reshape") {
        std::cout << "[TensorMoveRemovePass]   P1 skip " << tm2_name
                  << ": upstream of R2(" << GNodeName(*r2_ptr) << ") is '"
                  << (r1_ptr ? GNodeType(*r1_ptr) : "null") << "', expected Reshape(R1)\n";
        break;
      }

      auto [mla_ptr, mla_out_port] = r1_ptr->GetInDataNodesAndPortIndexs(0);
      if (!mla_ptr || GNodeType(*mla_ptr) != "MlaPrologV3") {
        std::cout << "[TensorMoveRemovePass]   P1 skip " << tm2_name
                  << ": upstream of R1(" << GNodeName(*r1_ptr) << ") is '"
                  << (mla_ptr ? GNodeType(*mla_ptr) : "null") << "', expected MlaPrologV3\n";
        break;
      }
      std::cout << "[TensorMoveRemovePass]   P1 R3←R2←R1←MlaPrologV3(" << GNodeName(*mla_ptr) << ") OK\n";

      auto [tm1_ptr, tm1_out_port] = mla_ptr->GetInDataNodesAndPortIndexs(9);
      if (!tm1_ptr || GNodeType(*tm1_ptr) != "TensorMove") {
        std::cout << "[TensorMoveRemovePass]   P1 skip " << tm2_name
                  << ": MlaPrologV3[9] is '" << (tm1_ptr ? GNodeType(*tm1_ptr) : "null")
                  << "', expected TensorMove(TM1)\n";
        break;
      }

      auto down_tm1 = tm1_ptr->GetOutDataNodesAndPortIndexs(tm1_out_port);
      if (down_tm1.size() != 1U) {
        std::cout << "[TensorMoveRemovePass]   P1 skip " << tm2_name
                  << ": TM1(" << GNodeName(*tm1_ptr) << ") has "
                  << down_tm1.size() << " consumer(s), expected exactly 1\n";
        break;
      }

      auto [tm1_src_ptr, tm1_src_port] = tm1_ptr->GetInDataNodesAndPortIndexs(0);
      if (!tm1_src_ptr) {
        std::cout << "[TensorMoveRemovePass]   P1 skip " << tm2_name
                  << ": TM1(" << GNodeName(*tm1_ptr) << ") has no upstream node\n";
        break;
      }

      const std::string scatter_name = GNodeName(*scatter_ptr);
      bool found_ibt = false;
      for (auto &[ibt_ptr, ibt_in_port] : r3_ptr->GetOutDataNodesAndPortIndexs(r3_out_port)) {
        if (!ibt_ptr || GNodeType(*ibt_ptr) != "IndexByTensor" || ibt_in_port != 0) continue;
        for (auto &[ibt_dn_ptr, ibt_dn_port] : ibt_ptr->GetOutDataNodesAndPortIndexs(0)) {
          if (ibt_dn_ptr && ibt_dn_port == 2 && GNodeName(*ibt_dn_ptr) == scatter_name) {
            found_ibt = true;
            break;
          }
        }
        if (found_ibt) break;
      }
      if (!found_ibt) {
        std::cout << "[TensorMoveRemovePass]   P1 skip " << tm2_name
                  << ": R3(" << GNodeName(*r3_ptr) << ") has no IndexByTensor→"
                  << scatter_name << "[2] path\n";
        break;
      }

      std::cout << "[TensorMoveRemovePass]   P1 MATCH: TM1=" << GNodeName(*tm1_ptr)
                << "  TM2=" << tm2_name << "\n";
      pairs.push_back({
        *tm1_ptr, tm1_src_ptr, tm1_src_port, mla_ptr, 9,
        node,     r3_ptr,      r3_out_port,  scatter_ptr, scatter_in_port
      });
      matched_p1 = true;
    } while (false);

    if (matched_p1) continue;

    // -----------------------------------------------------------------------
    // Try Pattern 2: TM2 ← Reshape ← Squeeze ← MlaPrologV3:3, TM1 at MlaPrologV3[10]
    // -----------------------------------------------------------------------
    ++candidates2;
    auto [reshape_ptr, reshape_out_port] = node.GetInDataNodesAndPortIndexs(0);
    if (!reshape_ptr || GNodeType(*reshape_ptr) != "Reshape") {
      std::cout << "[TensorMoveRemovePass]   P2 skip " << tm2_name
                << ": upstream of TM2 is '" << (reshape_ptr ? GNodeType(*reshape_ptr) : "null")
                << "', expected Reshape\n";
      continue;
    }

    auto [squeeze_ptr, squeeze_out_port] = reshape_ptr->GetInDataNodesAndPortIndexs(0);
    if (!squeeze_ptr || GNodeType(*squeeze_ptr) != "Squeeze") {
      std::cout << "[TensorMoveRemovePass]   P2 skip " << tm2_name
                << ": upstream of Reshape(" << GNodeName(*reshape_ptr) << ") is '"
                << (squeeze_ptr ? GNodeType(*squeeze_ptr) : "null") << "', expected Squeeze\n";
      continue;
    }

    auto [mla2_ptr, mla2_out_port] = squeeze_ptr->GetInDataNodesAndPortIndexs(0);
    if (!mla2_ptr || GNodeType(*mla2_ptr) != "MlaPrologV3" || mla2_out_port != 3) {
      std::cout << "[TensorMoveRemovePass]   P2 skip " << tm2_name
                << ": upstream of Squeeze(" << GNodeName(*squeeze_ptr) << ") is '"
                << (mla2_ptr ? GNodeType(*mla2_ptr) : "null") << "' port " << mla2_out_port
                << ", expected MlaPrologV3:3\n";
      continue;
    }
    std::cout << "[TensorMoveRemovePass]   P2 Reshape←Squeeze←MlaPrologV3("
              << GNodeName(*mla2_ptr) << "):3 OK\n";

    auto [tm1p2_ptr, tm1p2_out_port] = mla2_ptr->GetInDataNodesAndPortIndexs(10);
    if (!tm1p2_ptr || GNodeType(*tm1p2_ptr) != "TensorMove") {
      std::cout << "[TensorMoveRemovePass]   P2 skip " << tm2_name
                << ": MlaPrologV3[10] is '" << (tm1p2_ptr ? GNodeType(*tm1p2_ptr) : "null")
                << "', expected TensorMove(TM1)\n";
      continue;
    }

    auto down_tm1p2 = tm1p2_ptr->GetOutDataNodesAndPortIndexs(tm1p2_out_port);
    if (down_tm1p2.size() != 1U) {
      std::cout << "[TensorMoveRemovePass]   P2 skip " << tm2_name
                << ": TM1(" << GNodeName(*tm1p2_ptr) << ") has "
                << down_tm1p2.size() << " consumer(s), expected exactly 1\n";
      continue;
    }

    auto [tm1p2_src_ptr, tm1p2_src_port] = tm1p2_ptr->GetInDataNodesAndPortIndexs(0);
    if (!tm1p2_src_ptr) {
      std::cout << "[TensorMoveRemovePass]   P2 skip " << tm2_name
                << ": TM1(" << GNodeName(*tm1p2_ptr) << ") has no upstream node\n";
      continue;
    }

    std::cout << "[TensorMoveRemovePass]   P2 MATCH: TM1=" << GNodeName(*tm1p2_ptr)
              << "  TM2=" << tm2_name << "\n";
    pairs2.push_back({
      *tm1p2_ptr, tm1p2_src_ptr, tm1p2_src_port, mla2_ptr, 10,
      node,       reshape_ptr,   reshape_out_port, scatter_ptr, scatter_in_port
    });
  }

  // -------------------------------------------------------------------------
  // Apply all removals after the full scan to avoid iterator invalidation.
  // -------------------------------------------------------------------------
  for (auto &p : pairs) {
    std::cout << "[TensorMoveRemovePass] remove TM1: " << GNodeName(p.tm1)
              << "  TM2: " << GNodeName(p.tm2) << "\n";
    // Bypass TM1: tm1_src[tm1_src_port] → mla[9]
    graph->RemoveEdge(p.tm1,      0,              *p.mla,     p.mla_in_port);
    graph->RemoveEdge(*p.tm1_src, p.tm1_src_port,  p.tm1,     0);
    graph->AddDataEdge(*p.tm1_src, p.tm1_src_port, *p.mla,    p.mla_in_port);

    // Bypass TM2: r3[r3_out_port] → scatter[0]
    graph->RemoveEdge(p.tm2,   0,            *p.scatter, p.scatter_in_port);
    graph->RemoveEdge(*p.r3,   p.r3_out_port, p.tm2,     0);
    graph->AddDataEdge(*p.r3,  p.r3_out_port, *p.scatter, p.scatter_in_port);

    graph->RemoveNode(p.tm1);
    graph->RemoveNode(p.tm2);
  }

  for (auto &p : pairs2) {
    std::cout << "[TensorMoveRemovePass] P2 remove TM1: " << GNodeName(p.tm1)
              << "  TM2: " << GNodeName(p.tm2) << "\n";
    // Bypass TM1: tm1_src[tm1_src_port] → mla[10]
    graph->RemoveEdge(p.tm1,      0,              *p.mla,     p.mla_in_port);
    graph->RemoveEdge(*p.tm1_src, p.tm1_src_port,  p.tm1,     0);
    graph->AddDataEdge(*p.tm1_src, p.tm1_src_port, *p.mla,    p.mla_in_port);

    // Bypass TM2: reshape[reshape_out_port] → scatter[0]
    graph->RemoveEdge(p.tm2,  0,             *p.scatter, p.scatter_in_port);
    graph->RemoveEdge(*p.r3,  p.r3_out_port,  p.tm2,     0);
    graph->AddDataEdge(*p.r3, p.r3_out_port,  *p.scatter, p.scatter_in_port);

    graph->RemoveNode(p.tm1);
    graph->RemoveNode(p.tm2);
  }

  std::cout << "[TensorMoveRemovePass] done — candidates=" << candidates
            << "  matched_p1=" << pairs.size()
            << "  candidates2=" << candidates2
            << "  matched_p2=" << pairs2.size()
            << "  eliminated=" << (pairs.size() + pairs2.size()) * 2 << " TensorMove nodes\n";
  return ge::SUCCESS;
}
REGISTER_CUSTOM_PASS("TensorMoveRemovePass").CustomPassFn(TensorMoveRemovePass).Stage(ge::CustomPassStage::kBeforeInferShape);
