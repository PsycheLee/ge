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

#ifndef ATT_TEST_UTIL_H
#define ATT_TEST_UTIL_H
#include <vector>

inline void UpdateVectorizedStirde(const std::vector<int64_t> &axis, const std::vector<ge::Expression> &strides,
                                   const std::vector<int64_t> &vectorized_axis,
                                   std::vector<ge::Expression> &vectorized_strides) {
  for (auto axis_id : vectorized_axis) {
    int idx = 0;
    for (auto a : axis) {
      if (a == axis_id) {
        vectorized_strides.emplace_back(strides[idx]);
        break;
      }
      idx += 1;
    }
  }
}

inline void UpdateGraphVectorizedStirde(ge::AscGraph &graph) {
  for (auto x : graph.GetAllNodes()) {
    for (size_t i = 0; i < x->GetAllOutDataAnchorsSize(); i++) {
      UpdateVectorizedStirde(x->outputs[i].attr.axis, x->outputs[i].attr.strides, x->outputs[i].attr.vectorized_axis,
                             x->outputs[i].attr.vectorized_strides);
    }
  }
}

inline void UpdateGraphsVectorizedStirde(std::vector<ge::AscGraph> &impl_graphs) {
  for (auto &graph : impl_graphs) {
    for (auto x : graph.GetAllNodes()) {
      for (size_t i = 0; i < x->GetAllOutDataAnchorsSize(); i++) {
        UpdateVectorizedStirde(x->outputs[i].attr.axis, x->outputs[i].attr.strides, x->outputs[i].attr.vectorized_axis,
                               x->outputs[i].attr.vectorized_strides);
      }
    }
  }
}
#endif  // ATT_TEST_UTIL_H
