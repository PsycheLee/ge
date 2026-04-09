/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "file_const_loader.h"

#include <algorithm>
#include <fstream>
#include <vector>

#include "common/checker.h"
#include "ge/ge_error_codes.h"
#include "graph/utils/file_utils.h"
#include "runtime/mem.h"

namespace gert {
namespace {
ge::Status RtMallocAndCopyToDevice(const void *host_addr, size_t size, std::vector<void *> *owned_buffers, void *&device_addr) {
  device_addr = nullptr;
  if (size == 0U) {
    return ge::SUCCESS;
  }
  const auto malloc_ret = rtMalloc(&device_addr, size, RT_MEMORY_HBM, 0);
  if (malloc_ret != RT_ERROR_NONE) {
    GELOGE(ge::FAILED, "[OM2][Alloc] rtMalloc failed, size=%zu, rt_ret=%u", size, malloc_ret);
    return ge::FAILED;
  }
  const auto memcpy_ret = rtMemcpy(device_addr, size, host_addr, size, RT_MEMCPY_HOST_TO_DEVICE);
  if (memcpy_ret != RT_ERROR_NONE) {
    GELOGE(ge::FAILED, "[OM2][Memcpy] rtMemcpy H2D failed, size=%zu, rt_ret=%u", size, memcpy_ret);
    (void)rtFree(device_addr);
    device_addr = nullptr;
    return ge::FAILED;
  }
  if (owned_buffers != nullptr) {
    owned_buffers->push_back(device_addr);
  }
  return ge::SUCCESS;
}

ge::Status RtMallocAndCopyToDevice(const void *host_addr, size_t size, const FileConstContext &ctx, void *&device_addr) {
  GE_ASSERT_SUCCESS(RtMallocAndCopyToDevice(host_addr, size, nullptr, device_addr));
  if ((ctx.owned_buffers != nullptr) && (device_addr != nullptr)) {
    if (ctx.owned_buffers_mutex != nullptr) {
      const std::lock_guard<std::mutex> lock(*ctx.owned_buffers_mutex);
      ctx.owned_buffers->push_back(device_addr);
    } else {
      ctx.owned_buffers->push_back(device_addr);
    }
  }
  return ge::SUCCESS;
}

ge::Status ReadFileSlice(const std::string &file_path, size_t offset, size_t size, std::vector<uint8_t> &buffer) {
  std::ifstream ifs(file_path, std::ios::binary);
  GE_ASSERT_TRUE(ifs.is_open(), "[OM2][Open] Failed to open file const file.");
  (void)ifs.seekg(0, std::ifstream::end);
  const auto file_size = static_cast<size_t>(ifs.tellg());
  GE_ASSERT_TRUE((offset + size) <= file_size, "[OM2][Check] Invalid file const offset or size.");
  (void)ifs.seekg(static_cast<std::streamoff>(offset), std::ifstream::beg);
  buffer.resize(size);
  ifs.read(reinterpret_cast<char *>(buffer.data()), static_cast<std::streamsize>(size));
  GE_ASSERT_TRUE(ifs.good(), "[OM2][Read] Failed to read file const slice.");
  return ge::SUCCESS;
}

ge::Status ReadWholeFile(const std::string &file_path, std::vector<uint8_t> &buffer) {
  std::ifstream ifs(file_path, std::ios::binary);
  GE_ASSERT_TRUE(ifs.is_open(), "[OM2][Open] Failed to open combined file.");
  (void)ifs.seekg(0, std::ifstream::end);
  const auto file_size = static_cast<size_t>(ifs.tellg());
  (void)ifs.seekg(0, std::ifstream::beg);
  buffer.resize(file_size);
  if (file_size == 0U) {
    return ge::SUCCESS;
  }
  ifs.read(reinterpret_cast<char *>(buffer.data()), static_cast<std::streamsize>(file_size));
  GE_ASSERT_TRUE(ifs.good(), "[OM2][Read] Failed to read combined file.");
  return ge::SUCCESS;
}
}  // namespace

ge::Status BuildUserFileConstMemMap(const std::vector<ge::FileConstantMem> &file_constant_mems,
                                    std::map<std::string, ge::FileConstantMem> &file_name_to_mem) {
  file_name_to_mem.clear();
  for (const auto &mem : file_constant_mems) {
    GE_ASSERT_TRUE(!mem.file_name.empty(), "[OM2][Check] File const file_name must not be empty.");
    file_name_to_mem[mem.file_name] = mem;
  }
  return ge::SUCCESS;
}

ge::Status ResolveFileConstWeightDir(const ge::ModelData &model_data, std::string &weight_dir) {
  weight_dir.clear();
  if (!model_data.weight_path.empty()) {
    const auto real_weight_path = ge::RealPath(model_data.weight_path.c_str());
    GE_ASSERT_TRUE(!real_weight_path.empty(), "[OM2][Check] Invalid weight_path.");
    weight_dir = real_weight_path + "/";
    return ge::SUCCESS;
  }
  if (model_data.om_path.empty()) {
    return ge::SUCCESS;
  }
  const auto real_om_path = ge::RealPath(model_data.om_path.c_str());
  GE_ASSERT_TRUE(!real_om_path.empty(), "[OM2][Check] Invalid om_path.");
  std::string om_dir;
  std::string om_name;
  ge::SplitFilePath(real_om_path, om_dir, om_name);
  GE_ASSERT_TRUE(!om_name.empty(), "[OM2][Check] Invalid om_path.");
  weight_dir = om_dir + "/weight/";
  return ge::SUCCESS;
}

ge::Status ResolveFileConstFilePath(const std::string &weight_dir, const std::string &file_name, std::string &file_path) {
  GE_ASSERT_TRUE(!weight_dir.empty(), "[OM2][Check] weight_dir is empty.");
  GE_ASSERT_TRUE(!file_name.empty(), "[OM2][Check] file_name is empty.");
  file_path = weight_dir;
  if (!file_path.empty() && file_path.back() != '/') {
    file_path.push_back('/');
  }
  file_path += file_name;
  const auto real_file_path = ge::RealPath(file_path.c_str());
  GE_ASSERT_TRUE(!real_file_path.empty(), "[OM2][Check] Invalid file const file path.");
  file_path = real_file_path;
  return ge::SUCCESS;
}

ge::Status PrepareCombinedConst(const Om2ConstItem &const_item, const FileConstContext &ctx, void *&const_addr) {
  const_addr = nullptr;
  GE_ASSERT_TRUE(const_item.external == "COMBINED", "[OM2][Check] PrepareCombinedConst only supports COMBINED.");
  if ((ctx.user_file_const_mems != nullptr) && !ctx.user_file_const_mems->empty()) {
    const auto iter = ctx.user_file_const_mems->find(const_item.file_name);
    if (iter != ctx.user_file_const_mems->end()) {
      GE_ASSERT_TRUE(iter->second.device_mem != nullptr, "[OM2][Check] User combined device memory is nullptr.");
      GE_ASSERT_TRUE(iter->second.mem_size >= (const_item.offset + const_item.size),
                     "[OM2][Check] User combined device memory size is invalid.");
      const_addr = static_cast<uint8_t *>(const_cast<void *>(iter->second.device_mem)) + const_item.offset;
      return ge::SUCCESS;
    }
  }

  GE_ASSERT_NOTNULL(ctx.combined_file_bases);
  GE_ASSERT_NOTNULL(ctx.combined_file_sizes);
  GE_ASSERT_NOTNULL(ctx.combined_mutex);
  {
    const std::lock_guard<std::mutex> lock(*ctx.combined_mutex);
    const auto base_iter = ctx.combined_file_bases->find(const_item.file_name);
    if (base_iter != ctx.combined_file_bases->end()) {
      const auto size_iter = ctx.combined_file_sizes->find(const_item.file_name);
      GE_ASSERT_TRUE(size_iter != ctx.combined_file_sizes->end(), "[OM2][Check] Missing combined file size cache.");
      GE_ASSERT_TRUE((const_item.offset + const_item.size) <= size_iter->second,
                     "[OM2][Check] Invalid combined const offset or size.");
      const_addr = static_cast<uint8_t *>(base_iter->second) + const_item.offset;
      return ge::SUCCESS;
    }
  }

  std::string file_path;
  GE_ASSERT_SUCCESS(ResolveFileConstFilePath(ctx.weight_dir, const_item.file_name, file_path));
  std::vector<uint8_t> host_buffer;
  GE_ASSERT_SUCCESS(ReadWholeFile(file_path, host_buffer));
  GE_ASSERT_TRUE((const_item.offset + const_item.size) <= host_buffer.size(),
                 "[OM2][Check] Invalid combined const offset or size.");
  void *device_base = nullptr;
  GE_ASSERT_SUCCESS(RtMallocAndCopyToDevice(host_buffer.data(), host_buffer.size(), ctx, device_base));
  {
    const std::lock_guard<std::mutex> lock(*ctx.combined_mutex);
    auto [base_iter, inserted] = ctx.combined_file_bases->emplace(const_item.file_name, device_base);
    if (inserted) {
      (*ctx.combined_file_sizes)[const_item.file_name] = host_buffer.size();
    } else {
      if ((ctx.owned_buffers != nullptr) && (device_base != nullptr)) {
        auto owned_iter = std::find(ctx.owned_buffers->begin(), ctx.owned_buffers->end(), device_base);
        if (owned_iter != ctx.owned_buffers->end()) {
          ctx.owned_buffers->erase(owned_iter);
        }
      }
      (void)rtFree(device_base);
      device_base = base_iter->second;
    }
  }
  const_addr = static_cast<uint8_t *>(device_base) + const_item.offset;
  return ge::SUCCESS;
}

ge::Status PrepareIndividualConst(const Om2ConstItem &const_item, const FileConstContext &ctx, void *&const_addr) {
  const_addr = nullptr;
  GE_ASSERT_TRUE(const_item.external == "INDIVIDUAL", "[OM2][Check] PrepareIndividualConst only supports INDIVIDUAL.");
  if ((ctx.user_file_const_mems != nullptr) && !ctx.user_file_const_mems->empty()) {
    const auto iter = ctx.user_file_const_mems->find(const_item.file_name);
    GE_ASSERT_TRUE(iter != ctx.user_file_const_mems->end(), "[OM2][Check] User file const memory not found.");
    GE_ASSERT_TRUE(iter->second.device_mem != nullptr, "[OM2][Check] User file const device memory is nullptr.");
    GE_ASSERT_TRUE(iter->second.mem_size >= (const_item.offset + const_item.size),
                   "[OM2][Check] User file const device memory size is invalid.");
    const_addr = static_cast<uint8_t *>(const_cast<void *>(iter->second.device_mem)) + const_item.offset;
    return ge::SUCCESS;
  }

  std::string file_path;
  GE_ASSERT_SUCCESS(ResolveFileConstFilePath(ctx.weight_dir, const_item.file_name, file_path));
  std::vector<uint8_t> host_buffer;
  GE_ASSERT_SUCCESS(ReadFileSlice(file_path, const_item.offset, const_item.size, host_buffer));
  return RtMallocAndCopyToDevice(host_buffer.data(), host_buffer.size(), ctx, const_addr);
}
}  // namespace gert
