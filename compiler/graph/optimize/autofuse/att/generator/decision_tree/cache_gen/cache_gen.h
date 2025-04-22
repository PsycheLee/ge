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

#ifndef ATT_CXX_ATT_GENERATOR_DECISION_TREE_CACHE_GEN_CACHE_GEN_H_
#define ATT_CXX_ATT_GENERATOR_DECISION_TREE_CACHE_GEN_CACHE_GEN_H_

#include <string>
#include <vector>
#include <bitset>
#include "bit_mask_encoder.h"
#include "ge_common/ge_api_error_codes.h"

namespace att {
constexpr uint16_t kU64MaxBitWidth = 64U;
class CacheGen {
 public:
  CacheGen(const std::vector<std::vector<uint64_t>> &inputs,
           const std::vector<std::vector<uint64_t>> &outputs);
  // need define include file and INPUT_LENGTH/OUTPUT_LENGTH
  std::string GenCode() const;
 private:
  CacheGen() = delete;
  std::string GenEncoderInput() const;
  std::string GenEncoderOutput() const;
  std::string GenCacheData() const;
  std::string GenCacheUtilities() const;
  // call by construction
  ge::Status Init();
  // for GenEncoderInput
  std::string GenMinValsIn() const;
  std::string GenMaxValsIn() const;
  std::string GenOffsetsIn() const;
  std::string GenMasksIn() const;
  std::string GenCheckInputBounds() const;
  std::string GenPackValue() const;
  std::string GenUnpackValue() const;
  std::string GenEncode() const;
  // for GenEncoderOutput
  std::string GenMinValsOut() const;
  std::string GenOffsetsOut() const;
  std::string GenMasksOut() const;
  std::string GenDecodeOut() const;
  // for GenCacheData
  std::string GenCacheLen() const;
  std::string GenCacheOutLen() const;
  std::string GenUsingDefine() const;
  std::string GenCacheDefine() const;
  // for GenCacheUtilities
  std::string GenOutputCache() const;
  std::string GenCacheComparator() const;
  std::string GenSearchFunction() const;
  std::string GenAttCacheFunction() const;
  const std::vector<std::vector<uint64_t>> &inputs_;
  const std::vector<std::vector<uint64_t>> &outputs_;
  std::string encoded_type_;
  // determine gen wide of bitset
  uint16_t bit_needed_ = kU64MaxBitWidth;
  BitMaskEncoder bit_mask_encoder_in_;
  BitMaskEncoder bit_mask_encoder_out_;
  /** if bit needed is <= 64 **/
  // store outputs encoded values
  std::vector<uint64_t> cache_out_u64_;
  // store (inputs encoded values : cache_out_u64 position)
  std::vector<std::pair<uint64_t, uint16_t>> cache_u64_;
  /** if bit needed is > 64 性能较差，暂不支持 **/
};
}

#endif  // ATT_CXX_ATT_GENERATOR_DECISION_TREE_CACHE_GEN_CACHE_GEN_H_
