/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BASE_COMMON_HELPER_CUSTOM_OP_SO_LOADER_H_
#define BASE_COMMON_HELPER_CUSTOM_OP_SO_LOADER_H_

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <mutex>

#include "external/ge_common/ge_api_types.h"
#include "graph/op_so_bin.h"

namespace ge {
class CustomOpSoLoader {
 public:
  static CustomOpSoLoader &GetInstance();
  Status LoadCustomOpSoBins(const std::vector<OpSoBinPtr> &custom_so_bins);

 private:
  CustomOpSoLoader() = default;
  ~CustomOpSoLoader();
  CustomOpSoLoader(const CustomOpSoLoader &) = delete;
  CustomOpSoLoader &operator=(const CustomOpSoLoader &) = delete;

  struct SoBinFingerprint {
    uint32_t bin_size;
    uint64_t content_hash;

    bool operator==(const SoBinFingerprint &other) const {
      return (bin_size == other.bin_size) && (content_hash == other.content_hash);
    }
  };

  Status GetRestoreDir(std::string &restore_dir, bool &is_fallback_restore_dir);
  Status GetRestoreSoPath(const OpSoBinPtr &op_so_bin, const std::string &restore_dir, std::string &so_path) const;
  Status CalculateSoBinFingerprint(const OpSoBinPtr &op_so_bin, SoBinFingerprint &fingerprint) const;
  Status RestoreSoBin(const OpSoBinPtr &op_so_bin, const std::string &so_path) const;
  Status DlopenSo(const std::string &so_path);
  void Cleanup();
  bool IsPathUsable(const std::string &path) const;

  mutable std::mutex mutex_;
  std::unordered_map<std::string, void *> loaded_handles_;
  std::unordered_map<std::string, SoBinFingerprint> loaded_bin_fingerprints_;
  std::unordered_set<std::string> fallback_restore_dirs_;
  std::unordered_set<std::string> fallback_restore_so_paths_;
};
}  // namespace ge

#endif  // BASE_COMMON_HELPER_CUSTOM_OP_SO_LOADER_H_
