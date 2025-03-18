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
#include "bit_mask_encoder.h"
#include <cmath>
#include <algorithm>
#include "common/checker.h"

namespace att {
namespace {
template <typename T>
std::string VecToStr(const std::vector<T> &vec, const size_t max_size = 10UL) {
  std::string out("{ ");
  auto size = std::min(vec.size(), max_size);
  for (size_t i = 0UL; i < size; i++) {
    out.append(std::to_string(vec[i])).append(", ");
  }
  if (size < vec.size()) {
    out.append("...");
  }
  return out.append(" }");
}
}  // namespace
BitMaskEncoder::BitMaskEncoder(const std::vector<std::vector<uint64_t>> &shapes) : shapes_(shapes) {
  for (const auto &inputs_shape : shapes) {
    col_size_ = (col_size_ < inputs_shape.size()) ? inputs_shape.size() : col_size_;
  }
  mask_.resize(col_size_);
  encoding_value_offset_.resize(col_size_);
  bit_needed_.resize(col_size_);
  maxs_.resize(col_size_);
  mins_.resize(col_size_);
  for (const auto &row : shapes_) {
    for (size_t i = 0UL; i < col_size_; i++) {
      mins_[i] = std::min(mins_[i], row[i]);
      maxs_[i] = std::max(maxs_[i], row[i]);
    }
  }
  uint16_t offset_total = 0U;
  for (size_t i = 0UL; i < col_size_; i++) {
    offset_total += (i != 0UL) ? (bit_needed_[i - 1UL]) : 0U;
    encoding_value_offset_[i] = offset_total;
    uint64_t max = maxs_[i];
    uint64_t min = mins_[i];
    bit_needed_[i] = static_cast<uint16_t>(((max - min) != 0UL) ? std::ceil(std::log2(max - min + 1)) : 0UL);
    mask_[i] = (1UL << bit_needed_[i]) - 1UL;
  }
  encoded_shapes_ = EncodeShapes();
}

const std::vector<uint64_t> &BitMaskEncoder::GetMaskIn() const {
  return mask_;
}
const std::vector<uint16_t> &BitMaskEncoder::GetEncodingValueOffset() const {
  return encoding_value_offset_;
}

const std::vector<uint16_t> &BitMaskEncoder::GetBitNeeded() const {
  return bit_needed_;
}

const std::vector<uint64_t> &BitMaskEncoder::GetMaxs() const {
  return maxs_;
}

const std::vector<uint64_t> &BitMaskEncoder::GetMins() const {
  return mins_;
}

std::vector<uint64_t> BitMaskEncoder::EncodeShapes() const {
  std::vector<uint64_t> encodeds(shapes_.size(), 0UL);
  for (size_t input_id = 0UL; input_id < shapes_.size(); input_id++) {
    const auto &input = shapes_[input_id];
    // construct has make sure input.size() > mins_.size()
    for (size_t i = 0UL; i < input.size(); i++) {
      encodeds[input_id] |= (input[i] - mins_[i]) << encoding_value_offset_[i];
    }
  }
  return encodeds;
}

std::vector<std::vector<uint64_t>> BitMaskEncoder::DecodeShapes() const {
  std::vector<std::vector<uint64_t>> decoded_outs;
  for (const auto &encoded_shape : encoded_shapes_) {
    std::vector<uint64_t> decoded_out;
    decoded_outs.emplace_back(DecodeShape(encoded_shape));
  }
  return decoded_outs;
}

std::vector<uint64_t> BitMaskEncoder::DecodeShape(const uint64_t encoded) const {
  std::vector<uint64_t> decoded_out;
  decoded_out.resize(mins_.size());
  for (size_t i = 0UL; i < mins_.size(); i++) {
    uint64_t value = (encoded >> encoding_value_offset_[i]) & mask_[i];
    decoded_out[i] = value + mins_[i];
  }
  return decoded_out;
}

const std::vector<uint64_t> &BitMaskEncoder::GetEncodedShapes() const {
  return encoded_shapes_;
}

std::string BitMaskEncoder::Debug() const {
  std::string out;
  return out.append("ColSize:").append(std::to_string(col_size_)).append("\n")
      .append("Mins:").append(VecToStr(mins_)).append("\n")
      .append("Maxs:").append(VecToStr(maxs_)).append("\n")
      .append("BitNeed:").append(VecToStr(bit_needed_)).append("\n")
      .append("Offsets:").append(VecToStr(encoding_value_offset_)).append("\n")
      .append("MaskIns:").append(VecToStr(mask_)).append("\n")
      .append("EncodedShapes:").append(VecToStr(encoded_shapes_)).append("\n");
}

uint64_t BitMaskEncoder::GetColSize() const {
  return col_size_;
}
}  // namespace att