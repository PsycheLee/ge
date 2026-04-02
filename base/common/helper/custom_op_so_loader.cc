/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/helper/custom_op_so_loader.h"

#include <cerrno>
#include <cstdlib>
#include <cstdint>
#include <utility>
#include <vector>

#include "common/checker.h"
#include "common/helper/file_saver.h"
#include "framework/common/debug/log.h"
#include "graph/utils/file_utils.h"
#include "mmpa/mmpa_api.h"

namespace ge {
namespace {
constexpr const char_t *kCustomOpCacheDirEnv = "GE_CUSTOM_OP_CACHE_DIR";
constexpr const char_t *kFallbackRestoreRoot = "/tmp/ge_custom_ops/";
constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

uint64_t CalculateFnv1a64(const uint8_t *data, const size_t data_len) {
  uint64_t hash = kFnvOffsetBasis;
  for (size_t i = 0U; i < data_len; ++i) {
    hash ^= static_cast<uint64_t>(data[i]);
    hash *= kFnvPrime;
  }
  return hash;
}
}

CustomOpSoLoader &CustomOpSoLoader::GetInstance() {
  static CustomOpSoLoader instance;
  return instance;
}

CustomOpSoLoader::~CustomOpSoLoader() {
  Cleanup();
}

bool CustomOpSoLoader::IsPathUsable(const std::string &path) const {
  if (path.empty()) {
    return false;
  }
  if ((CreateDir(path) != 0) || (mmAccess2(path.c_str(), M_W_OK) != EN_OK)) {
    GELOGW("[CustomOpSoLoader] cache dir[%s] is not usable.", path.c_str());
    return false;
  }
  return true;
}

Status CustomOpSoLoader::GetRestoreDir(std::string &restore_dir, bool &is_fallback_restore_dir) {
  is_fallback_restore_dir = false;
  const char *cache_dir = std::getenv(kCustomOpCacheDirEnv);
  if ((cache_dir != nullptr) && IsPathUsable(cache_dir)) {
    restore_dir = cache_dir;
    return SUCCESS;
  }

  restore_dir = std::string(kFallbackRestoreRoot) + std::to_string(mmGetPid());
  GE_ASSERT_TRUE(IsPathUsable(restore_dir), "fallback restore dir[%s] is not usable.", restore_dir.c_str());
  is_fallback_restore_dir = true;
  return SUCCESS;
}

Status CustomOpSoLoader::GetRestoreSoPath(const OpSoBinPtr &op_so_bin, const std::string &restore_dir,
                                          std::string &so_path) const {
  GE_ASSERT_NOTNULL(op_so_bin);
  const std::string file_name =
      GetSanitizedName(op_so_bin->GetVendorName()) + "_" + GetSanitizedName(op_so_bin->GetSoName());
  so_path = restore_dir + "/" + file_name;
  return SUCCESS;
}

Status CustomOpSoLoader::CalculateSoBinFingerprint(const OpSoBinPtr &op_so_bin,
                                                   SoBinFingerprint &fingerprint) const {
  GE_ASSERT_NOTNULL(op_so_bin);
  GE_ASSERT_TRUE(op_so_bin->GetBinData() != nullptr, "so[%s] bin data is null.", op_so_bin->GetSoName().c_str());
  GE_ASSERT_TRUE(op_so_bin->GetBinDataSize() > 0U, "so[%s] bin data size is zero.", op_so_bin->GetSoName().c_str());

  const auto *bin_data = reinterpret_cast<const uint8_t *>(op_so_bin->GetBinData());
  fingerprint.bin_size = op_so_bin->GetBinDataSize();
  fingerprint.content_hash = CalculateFnv1a64(bin_data, fingerprint.bin_size);
  return SUCCESS;
}

Status CustomOpSoLoader::RestoreSoBin(const OpSoBinPtr &op_so_bin, const std::string &so_path) const {
  GE_ASSERT_NOTNULL(op_so_bin);
  GE_ASSERT_TRUE(op_so_bin->GetBinData() != nullptr, "so[%s] bin data is null.", op_so_bin->GetSoName().c_str());
  GE_ASSERT_TRUE(op_so_bin->GetBinDataSize() > 0U, "so[%s] bin data size is zero.", op_so_bin->GetSoName().c_str());

  GE_ASSERT_SUCCESS(FileSaver::SaveToFile(so_path, static_cast<const void *>(op_so_bin->GetBinData()),
                                          op_so_bin->GetBinDataSize(), false),
                    "save custom op so[%s] to file[%s] failed.", op_so_bin->GetSoName().c_str(), so_path.c_str());
  return SUCCESS;
}

Status CustomOpSoLoader::DlopenSo(const std::string &so_path) {
  if (loaded_handles_.find(so_path) != loaded_handles_.end()) {
    return SUCCESS;
  }
  const int32_t open_flag =
      static_cast<int32_t>(static_cast<uint32_t>(MMPA_RTLD_NOW) | static_cast<uint32_t>(MMPA_RTLD_GLOBAL));
  void *handle = mmDlopen(so_path.c_str(), open_flag);
  GE_ASSERT_TRUE(handle != nullptr, "dlopen custom op so[%s] failed, errmsg:%s", so_path.c_str(), mmDlerror());
  loaded_handles_[so_path] = handle;
  GELOGI("[CustomOpSoLoader] dlopen custom op so[%s] success.", so_path.c_str());
  return SUCCESS;
}

Status CustomOpSoLoader::LoadCustomOpSoBins(const std::vector<OpSoBinPtr> &custom_so_bins) {
  if (custom_so_bins.empty()) {
    return SUCCESS;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  std::string restore_dir;
  bool is_fallback_restore_dir = false;
  GE_ASSERT_SUCCESS(GetRestoreDir(restore_dir, is_fallback_restore_dir));
  if (is_fallback_restore_dir) {
    fallback_restore_dirs_.insert(restore_dir);
  }
  for (const auto &so_bin : custom_so_bins) {
    std::string so_path;
    GE_ASSERT_SUCCESS(GetRestoreSoPath(so_bin, restore_dir, so_path));
    SoBinFingerprint current_fingerprint;
    GE_ASSERT_SUCCESS(CalculateSoBinFingerprint(so_bin, current_fingerprint));
    const auto loaded_handle_it = loaded_handles_.find(so_path);
    if (loaded_handle_it != loaded_handles_.end()) {
      const auto loaded_fingerprint_it = loaded_bin_fingerprints_.find(so_path);
      GE_ASSERT_TRUE(loaded_fingerprint_it != loaded_bin_fingerprints_.end(),
                     "fingerprint for loaded custom op so[%s] is missing.", so_path.c_str());
      if (loaded_fingerprint_it->second == current_fingerprint) {
        GELOGI("[CustomOpSoLoader] custom op so[%s] already loaded with same content, skip reload.", so_path.c_str());
        continue;
      }
      GELOGE(FAILED, "[CustomOpSoLoader] custom op so path[%s] already loaded with different content.",
             so_path.c_str());
      return FAILED;
    }
    GE_ASSERT_SUCCESS(RestoreSoBin(so_bin, so_path));
    if (is_fallback_restore_dir) {
      fallback_restore_so_paths_.insert(so_path);
    }
    GE_ASSERT_SUCCESS(DlopenSo(so_path));
    loaded_bin_fingerprints_[so_path] = current_fingerprint;
  }
  return SUCCESS;
}

void CustomOpSoLoader::Cleanup() {
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto &loaded_handle : loaded_handles_) {
    if (loaded_handle.second == nullptr) {
      continue;
    }
    if (mmDlclose(loaded_handle.second) != 0) {
      GELOGW("[CustomOpSoLoader] dlclose custom op so[%s] failed, errmsg:%s", loaded_handle.first.c_str(), mmDlerror());
    }
  }
  loaded_handles_.clear();
  loaded_bin_fingerprints_.clear();

  for (const auto &so_path : fallback_restore_so_paths_) {
    if ((mmAccess2(so_path.c_str(), M_F_OK) == EN_OK) && (mmUnlink(so_path.c_str()) != 0)) {
      GELOGW("[CustomOpSoLoader] remove fallback custom op so[%s] failed, errno:%d", so_path.c_str(), errno);
    }
  }
  fallback_restore_so_paths_.clear();

  for (const auto &restore_dir : fallback_restore_dirs_) {
    if ((mmAccess2(restore_dir.c_str(), M_F_OK) == EN_OK) && (mmRmdir(restore_dir.c_str()) != 0)) {
      GELOGW("[CustomOpSoLoader] remove fallback restore dir[%s] failed, errno:%d", restore_dir.c_str(), errno);
    }
  }
  fallback_restore_dirs_.clear();
}
}  // namespace ge
