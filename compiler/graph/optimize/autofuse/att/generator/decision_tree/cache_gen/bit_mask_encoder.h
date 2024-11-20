/**
 * 版权所有 (c) 华为技术有限公司 2024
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

#ifndef ATT_CXX_ATT_GENERATOR_DECISION_TREE_CACHE_GEN_BIT_MASK_ENCODER_H_
#define ATT_CXX_ATT_GENERATOR_DECISION_TREE_CACHE_GEN_BIT_MASK_ENCODER_H_

#include <vector>
#include <cstdint>
#include <string>
#include "error_code.h"
namespace att {
class BitMaskEncoder {
 public:
  explicit BitMaskEncoder(const std::vector<std::vector<uint64_t>> &shapes);
  BitMaskEncoder() = delete;
  // used for encoding and check lower bound
  const std::vector<uint64_t> &GetMins() const;
  // used for check upper bound
  const std::vector<uint64_t> &GetMaxs() const;
  const std::vector<uint16_t> &GetBitNeeded() const;
  // used for encoding
  const std::vector<uint16_t> &GetEncodingValueOffset() const;
  // used for decoding
  const std::vector<uint64_t> &GetMaskIn() const;
  const std::vector<uint64_t> &GetEncodedShapes() const;
  std::vector<std::vector<uint64_t>> DecodeShapes() const;
  uint64_t GetColSize() const;
  std::string Debug() const;
 private:
  std::vector<uint64_t> DecodeShape(const uint64_t encoded) const;
  std::vector<uint64_t> EncodeShapes() const;
  const std::vector<std::vector<uint64_t>> &shapes_;
  std::vector<uint64_t> mins_;
  std::vector<uint64_t> maxs_;
  // to check uint8?
  std::vector<uint16_t> bit_needed_;
  std::vector<uint16_t> encoding_value_offset_;
  std::vector<uint64_t> mask_;
  std::vector<uint64_t> encoded_shapes_;
  uint64_t col_size_ = 0UL;
};
}

#endif  // ATT_CXX_ATT_GENERATOR_DECISION_TREE_CACHE_GEN_BIT_MASK_ENCODER_H_
