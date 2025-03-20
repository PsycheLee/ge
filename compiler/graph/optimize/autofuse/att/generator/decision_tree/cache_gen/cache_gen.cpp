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
#include "cache_gen.h"
#include <sstream>
#include <algorithm>
#include <numeric>
#include <map>
#include "error_code.h"
#include "ge_common/debug/log.h"
#include "common/checker.h"
namespace att {
namespace {
constexpr char kEncodedType[] = "uint64_t";  // need replace by bitset(std::bitset<max_bit_need>)
template <typename T>
std::string &AddArrayValuesToStr(const std::vector<T> &vals, std::string &str) {
  const auto max_size = vals.size();
  str.append(" ");
  for (size_t i = 0UL; i < max_size; i++) {
    str.append(" ").append(std::to_string(vals[i]));
    if (i != (max_size - 1UL)) {
      str.append(",");
    }
  }
  return str;
}

template <typename KEY, typename VAL>
inline void AddPairValuesToStr(const std::pair<KEY, VAL> &pair, std::string &str) {
  str.append("{ ").append(std::to_string(pair.first)).append(", ").append(std::to_string(pair.second)).append(" },\n");
}
}  // namespace
CacheGen::CacheGen(const std::vector<std::vector<uint64_t>> &inputs, const std::vector<std::vector<uint64_t>> &outputs)
    : inputs_(inputs),
      outputs_(outputs),
      encoded_type_(kEncodedType),
      bit_mask_encoder_in_(inputs),
      bit_mask_encoder_out_(outputs) {
  Init();
}
std::string CacheGen::GenEncoderInput() const {
  std::stringstream ss;
  ss << GenMinValsIn() << std::endl;
  ss << GenMaxValsIn() << std::endl;
  ss << GenOffsetsIn() << std::endl;
  ss << GenMasksIn() << std::endl;
  ss << GenCheckInputBounds() << std::endl;
  ss << GenPackValue() << std::endl;
  ss << GenUnpackValue() << std::endl;
  ss << GenEncode() << std::endl;
  return ss.str();
}

std::string CacheGen::GenEncoderOutput() const {
  std::stringstream ss;
  ss << GenMinValsOut() << std::endl;
  ss << GenOffsetsOut() << std::endl;
  ss << GenMasksOut() << std::endl;
  ss << GenDecodeOut() << std::endl;
  return ss.str();
}

std::string CacheGen::GenCacheData() const {
  std::stringstream ss;
  ss << GenCacheLen() << std::endl;
  ss << GenCacheOutLen() << std::endl;
  ss << GenUsingDefine() << std::endl;
  ss << GenCacheDefine() << std::endl;
  return ss.str();
}

std::string CacheGen::GenCacheUtilities() const {
  std::stringstream ss;
  ss << GenOutputCache() << std::endl;
  ss << GenCacheComparator() << std::endl;
  ss << GenSearchFunction() << std::endl;
  ss << GenAttCacheFunction() << std::endl;
  return ss.str();
}

std::string CacheGen::GenMinValsIn() const {
  std::string min_vals_in_str("constexpr std::array<uint64_t, INPUT_LENGTH> kMinValsIn = {\n");
  return AddArrayValuesToStr(bit_mask_encoder_in_.GetMins(), min_vals_in_str).append("\n};\n");
}

std::string CacheGen::GenMaxValsIn() const {
  std::string max_vals_in_str("constexpr std::array<uint64_t, INPUT_LENGTH> kMaxValsIn = {\n");
  return AddArrayValuesToStr(bit_mask_encoder_in_.GetMaxs(), max_vals_in_str).append("\n};\n");
}

std::string CacheGen::GenOffsetsIn() const {
  std::string offsets_in_str("constexpr std::array<uint16_t, INPUT_LENGTH> kOffsetsIn = {\n");
  return AddArrayValuesToStr(bit_mask_encoder_in_.GetEncodingValueOffset(), offsets_in_str).append("\n};\n");
}

std::string CacheGen::GenMasksIn() const {
  std::string mask_in_str("constexpr std::array<uint64_t, INPUT_LENGTH> kMasksIn = {\n");
  return AddArrayValuesToStr(bit_mask_encoder_in_.GetMaskIn(), mask_in_str).append("\n};\n");
}

std::string CacheGen::GenCheckInputBounds() const {
  std::string func_str;
  return func_str.append("static inline bool CheckInputBounds(const std::array<uint64_t, INPUT_LENGTH> &inputs) {\n")
      .append("  for (size_t i = 0UL; i < INPUT_LENGTH; i++) {\n")
      .append("    if ((inputs[i] < kMinValsIn[i]) || (inputs[i] > kMaxValsIn[i])) {\n")
      .append("      return false;\n")
      .append("    }\n")
      .append("  }\n")
      .append("  return true;\n")
      .append("}\n");
}

std::string CacheGen::GenPackValue() const {
  std::string func_str;
  return func_str.append("template<size_t LENGTH>\n")
      .append("static inline ")
      .append(encoded_type_)
      .append(" PackValue(const std::array<uint64_t, LENGTH> &mins,\n")
      .append("                                 const std::array<uint16_t, LENGTH> &offsets,\n")
      .append("                                 const std::array<uint64_t, LENGTH> &inputs) {\n")
      .append("  ")
      .append(encoded_type_)
      .append(" encoded = 0UL;\n")  // need modify
      .append("  for (size_t i = 0UL; i < LENGTH; i++) {\n")
      .append("    encoded |= static_cast<uint64_t>(inputs[i] - mins[i]) << offsets[i];\n")
      .append("  }\n")
      .append("  return encoded;\n")
      .append("}\n");
}

std::string CacheGen::GenUnpackValue() const {
  std::string func_str;
  return func_str.append("template<size_t LENGTH>\n")
      .append("static inline std::array<uint64_t, LENGTH> ")
      .append("UnpackValue(const std::array<uint64_t, LENGTH> &mins,\n")
      .append("                                                       const std::array<uint16_t, LENGTH> &offsets,\n")
      .append("                                                       const std::array<uint64_t, LENGTH> &masks,\n")
      .append("                                                       const ")
      .append(encoded_type_)
      .append(" enc_input) {\n")
      .append("  std::array<uint64_t, LENGTH> decoded;\n")
      .append("  for (size_t i = 0UL; i < LENGTH; i++) {\n")
      .append("    uint64_t value = (enc_input >> offsets[i]) & masks[i];\n")
      .append("    decoded[i] = static_cast<uint64_t>(value) + mins[i];\n")
      .append("  }\n")
      .append("  return decoded;\n")
      .append("}\n");
}

std::string CacheGen::GenEncode() const {
  std::string func_str;
  return func_str.append("static inline ")
      .append(encoded_type_)
      .append(" Encode(const std::array<uint64_t, INPUT_LENGTH> &inputs) {\n")
      .append("  return PackValue<INPUT_LENGTH>(kMinValsIn, kOffsetsIn, inputs);\n")
      .append("}\n");
}

std::string CacheGen::GenMinValsOut() const {
  std::string min_vals_out_str("constexpr std::array<uint64_t, OUTPUT_LENGTH> kMinValsOut = {\n");
  return AddArrayValuesToStr(bit_mask_encoder_out_.GetMins(), min_vals_out_str).append("\n};\n");
}

std::string CacheGen::GenOffsetsOut() const {
  std::string offsets_out_str("constexpr std::array<uint16_t, OUTPUT_LENGTH> kOffsetsOut = {\n");
  return AddArrayValuesToStr(bit_mask_encoder_out_.GetEncodingValueOffset(), offsets_out_str).append("\n};\n");
}

std::string CacheGen::GenMasksOut() const {
  std::string mask_out_str("constexpr std::array<uint64_t, OUTPUT_LENGTH> kMasksOut = {\n");
  return AddArrayValuesToStr(bit_mask_encoder_out_.GetMaskIn(), mask_out_str).append("\n};\n");
}

std::string CacheGen::GenDecodeOut() const {
  std::string func_str;
  return func_str.append("static inline std::array<uint64_t, OUTPUT_LENGTH> DecodeOut(")
      .append(encoded_type_)
      .append(" enc_output) {\n")
      .append("  return UnpackValue<OUTPUT_LENGTH>(kMinValsOut, kOffsetsOut, kMasksOut, enc_output);\n")
      .append("}\n");
}

std::string CacheGen::GenCacheLen() const {
  return std::string("constexpr size_t kCacheLen = ").append(std::to_string(cache_u64_.size())).append(";");
}

std::string CacheGen::GenCacheOutLen() const {
  return std::string("constexpr size_t kCacheOutLen = ").append(std::to_string(cache_out_u64_.size())).append(";");
}

std::string CacheGen::GenUsingDefine() const {
  std::string using_str("using CacheOffsT = uint16_t;\n");
  return using_str.append("using CacheElementT = std::pair<")
      .append(encoded_type_)
      .append(", CacheOffsT>;\n")
      .append("using CacheT = std::array<CacheElementT, kCacheLen>;\n")
      .append("using CacheOutT = std::array<")
      .append(encoded_type_)
      .append(", kCacheOutLen>;\n");
}

std::string CacheGen::GenCacheDefine() const {
  if (bit_needed_ <= kU64MaxBitWidth) {
    std::string cache_str("const CacheT cache = {{\n");
    for (const auto &cache_u64 : cache_u64_) {
      AddPairValuesToStr(cache_u64, cache_str);
    }
    cache_str.append("}};\n");
    return cache_str;
  } else {
    GELOGW("Not support bit needed > 64, bit needed is %u.", bit_needed_);
  }
  return "";
}

std::string CacheGen::GenOutputCache() const {
  std::string output_cache_str("const CacheOutT g_cache_out = {{\n");
  return AddArrayValuesToStr(cache_out_u64_, output_cache_str).append("\n}};\n");
}

std::string CacheGen::GenCacheComparator() const {
  std::string func_str("struct Comparator {\n");
  return func_str.append("  inline bool operator()(const CacheElementT &e1, const uint64_t e2) const noexcept {\n")
      .append("    return e1.first < e2;\n")
      .append("  }\n")
      .append("};\n");
}

std::string CacheGen::GenSearchFunction() const {
  std::string func_str("static inline bool BinarySearchCache(uint64_t key, const CacheT &cache, uint64_t &value) {\n");
  return func_str.append("  CacheT::const_iterator end = cache.cend();\n")
      .append("  CacheT::const_iterator it = std::lower_bound(cache.cbegin(), end, key, Comparator());\n")
      .append("  if (it == end) {\n")
      .append("    return false;\n")
      .append("  }\n")
      .append("  uint64_t first_value = it->first;\n")
      .append("  if (first_value != key) {\n")
      .append("    return false;\n")
      .append("  }\n")
      .append("  value = it->second;\n")
      .append("  return true;\n")
      .append("}\n");
}

std::string CacheGen::GenAttCacheFunction() const {
  std::string func_str("static inline bool AttCache(const std::array<uint64_t, INPUT_LENGTH> &inputs,\n");
  return func_str.append("                            std::array<uint64_t, OUTPUT_LENGTH> &outputs) {\n")
      .append("  if (!CheckInputBounds(inputs)) {\n")
      .append("    return false;\n")
      .append("  }\n")
      .append("  uint64_t encoded = Encode(inputs);\n")
      .append("  uint64_t value;\n")
      .append("  if (!BinarySearchCache(encoded, cache, value)) {\n")
      .append("    return false;\n")
      .append("  }\n")
      .append("  uint64_t encoded_out = g_cache_out[value];\n")
      .append("  outputs = DecodeOut(encoded_out);\n")
      .append("  return true;\n")
      .append("}\n");
}

Status CacheGen::Init() {
  GELOGD("Gen input encoder:\n%s.", bit_mask_encoder_in_.Debug().c_str());
  GELOGD("Gen output encoder:\n%s.", bit_mask_encoder_out_.Debug().c_str());
  const auto &cache_in_encoded = bit_mask_encoder_in_.GetEncodedShapes();
  if ((bit_mask_encoder_in_.DecodeShapes() != inputs_) || (bit_mask_encoder_out_.DecodeShapes() != outputs_)) {
    GELOGE(
        FAILED,
        "Decode mask encoder failed, decoded in size[%zu], inputs size[%zu], decoded out size[%zu], inputs size[%zu].",
        bit_mask_encoder_in_.DecodeShapes().size(), inputs_.size(), bit_mask_encoder_out_.DecodeShapes().size(),
        outputs_.size());
    return FAILED;
  }
  const auto &cache_out_encoded = bit_mask_encoder_out_.GetEncodedShapes();
  GE_ASSERT_TRUE(cache_in_encoded.size() == cache_out_encoded.size(),
                 "Cache in encoded size[%zu] must be same with cache out encoded size[%zu].", cache_in_encoded.size(),
                 cache_out_encoded.size());
  bit_needed_ = std::max(
      std::accumulate(bit_mask_encoder_in_.GetBitNeeded().cbegin(), bit_mask_encoder_in_.GetBitNeeded().cend(), 0),
      std::accumulate(bit_mask_encoder_out_.GetBitNeeded().cbegin(), bit_mask_encoder_out_.GetBitNeeded().cend(), 0));
  GE_CHK_BOOL_RET_SPECIAL_STATUS(bit_needed_ > kU64MaxBitWidth, SUCCESS, "Bit need[%u] is over %u, can not support.",
                                 bit_needed_, kU64MaxBitWidth);
  // generate cache val list
  std::vector<std::pair<uint64_t, uint64_t>> cache_vals_list;
  cache_vals_list.reserve(cache_in_encoded.size());
  for (size_t i = 0UL; i < cache_in_encoded.size(); i++) {
    cache_vals_list.emplace_back(cache_in_encoded[i], cache_out_encoded[i]);
  }
  std::sort(cache_vals_list.begin(), cache_vals_list.end(),
            [](const std::pair<uint64_t, uint64_t> &a, const std::pair<uint64_t, uint64_t> &b) -> bool {
              return a.first < b.first;
            });
  // record cache out
  for (const auto &cache_val : cache_vals_list) {
    cache_out_u64_.emplace_back(cache_val.second);
  }
  std::map<uint64_t, uint64_t> out_vals_to_pos;
  for (size_t i = 0; i < cache_out_u64_.size(); i++) {
    out_vals_to_pos.emplace(cache_out_u64_[i], i);
  }
  // record cache in to cache out pos
  for (const auto &cache_val : cache_vals_list) {
    cache_u64_.emplace_back(cache_val.first, out_vals_to_pos[cache_val.second]);
  }
  return SUCCESS;
}

std::string CacheGen::GenCode() const {
  GE_ASSERT_TRUE(bit_needed_ <= kU64MaxBitWidth, "Bit need[%u] is over %u, can not support.", bit_needed_,
                 kU64MaxBitWidth);
  std::string code;
  return code.append(GenEncoderInput()).append(GenEncoderOutput()).append(GenCacheData()).append(GenCacheUtilities());
}
}  // namespace att
