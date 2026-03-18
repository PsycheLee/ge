/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "custom_op_binary_loader.h"
#include <fstream>
#include <sstream>
#include <dirent.h>
#include <sys/stat.h>
#include "common/common_utils.h"
#include "framework/common/debug/ge_log.h"

namespace ge {
namespace cust {

namespace {
constexpr const char* kEnvCustomOpBinaryPath = "CUSTOM_OP_BINARY_PATH";
constexpr const char* kJsonSuffix = ".json";
constexpr const char* kOSuffix = ".o";
constexpr const char* kSoSuffix = ".so";
constexpr const char* kKernelNameKey = "kernelName";
constexpr const char* kBinFileNameKey = "binFileName";
constexpr const char* kBinFileSuffixKey = "binFileSuffix";
}

CustomOpBinaryLoader& CustomOpBinaryLoader::Instance() {
    static CustomOpBinaryLoader instance;
    return instance;
}

Status CustomOpBinaryLoader::Initialize(const std::string& custom_op_path) {
    if (custom_op_path.empty()) {
        GELOGD("Custom op path is empty, skip initialization");
        return SUCCESS;
    }

    GELOGI("CustomOpBinaryLoader initializing with path: %s", custom_op_path.c_str());

    std::string real_path = op_compile_adapter::RealPath(custom_op_path.c_str());
    if (real_path.empty()) {
        GELOGW("Custom op path does not exist: %s", custom_op_path.c_str());
        return SUCCESS;
    }

    DIR* dir = opendir(real_path.c_str());
    if (dir == nullptr) {
        GELOGW("Failed to open directory: %s", real_path.c_str());
        return SUCCESS;
    }

    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        std::string name = entry->d_name;
        if (name == "." || name == "..") {
            continue;
        }

        std::string sub_dir_path = real_path + "/" + name;
        struct stat stat_buf;
        if (stat(sub_dir_path.c_str(), &stat_buf) != 0) {
            continue;
        }

        if (!S_ISDIR(stat_buf.st_mode)) {
            continue;
        }

        std::string json_path = sub_dir_path + "/" + name + kJsonSuffix;
        if (access(json_path.c_str(), F_OK) != 0) {
            GELOGD("JSON file not found: %s, skip", json_path.c_str());
            continue;
        }

        Status ret = LoadCustomOp(json_path);
        if (ret != SUCCESS) {
            GELOGW("Failed to load custom op from: %s", json_path.c_str());
        }
    }

    closedir(dir);
    initialized_ = true;
    GELOGI("CustomOpBinaryLoader initialized, loaded %zu custom kernels", custom_kernels_.size());
    return SUCCESS;
}

Status CustomOpBinaryLoader::LoadCustomOp(const std::string& json_path) {
    nlohmann::json json_obj;
    Status ret = ParseJsonFile(json_path, json_obj);
    if (ret != SUCCESS) {
        GELOGW("Failed to parse JSON file: %s", json_path.c_str());
        return ret;
    }

    std::string kernel_name;
    std::string bin_file_name;
    std::string bin_file_suffix;

    if (!json_obj.contains(kKernelNameKey)) {
        GELOGW("JSON missing required field: %s, file: %s", kKernelNameKey, json_path.c_str());
        return FAILED;
    }
    kernel_name = json_obj[kKernelNameKey].get<std::string>();

    if (!json_obj.contains(kBinFileNameKey)) {
        GELOGW("JSON missing required field: %s, file: %s", kBinFileNameKey, json_path.c_str());
        return FAILED;
    }
    bin_file_name = json_obj[kBinFileNameKey].get<std::string>();

    if (!json_obj.contains(kBinFileSuffixKey)) {
        GELOGW("JSON missing required field: %s, file: %s", kBinFileSuffixKey, json_path.c_str());
        return FAILED;
    }
    bin_file_suffix = json_obj[kBinFileSuffixKey].get<std::string>();

    if (custom_kernels_.find(kernel_name) != custom_kernels_.end()) {
        GELOGW("Kernel name conflict: %s already loaded", kernel_name.c_str());
        return FAILED;
    }

    std::string json_dir = json_path.substr(0, json_path.rfind('/'));
    std::string bin_path = json_dir + "/" + bin_file_name + bin_file_suffix;

    std::vector<char> buffer;
    if (bin_file_suffix == kOSuffix) {
        ret = LoadFromOFile(bin_path, buffer);
    } else if (bin_file_suffix == kSoSuffix) {
        ret = LoadFromSoFile(bin_path, buffer);
    } else {
        GELOGW("Unsupported bin file suffix: %s", bin_file_suffix.c_str());
        return FAILED;
    }

    if (ret != SUCCESS) {
        GELOGW("Failed to load binary file: %s", bin_path.c_str());
        return ret;
    }

    OpKernelBinPtr kernel_bin = std::make_shared<OpKernelBin>(kernel_name, std::move(buffer));
    if (kernel_bin == nullptr) {
        GELOGW("Failed to create OpKernelBin for: %s", kernel_name.c_str());
        return FAILED;
    }

    custom_kernels_[kernel_name] = kernel_bin;
    GELOGI("Loaded custom op kernel: %s, size: %zu", kernel_name.c_str(), kernel_bin->GetBinDataSize());
    return SUCCESS;
}

Status CustomOpBinaryLoader::ParseJsonFile(const std::string& json_path, nlohmann::json& json_obj) {
    std::ifstream ifs(json_path);
    if (!ifs.is_open()) {
        GELOGW("Failed to open JSON file: %s", json_path.c_str());
        return FAILED;
    }

    try {
        ifs >> json_obj;
    } catch (const std::exception& e) {
        GELOGW("Failed to parse JSON file: %s, error: %s", json_path.c_str(), e.what());
        ifs.close();
        return FAILED;
    }

    ifs.close();
    return SUCCESS;
}

Status CustomOpBinaryLoader::LoadFromOFile(const std::string& o_path, std::vector<char>& buffer) {
    std::ifstream ifs(o_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        GELOGW("Failed to open .o file: %s", o_path.c_str());
        return FAILED;
    }

    std::streamsize size = ifs.tellg();
    if (size <= 0) {
        GELOGW("Invalid .o file size: %s", o_path.c_str());
        ifs.close();
        return FAILED;
    }

    ifs.seekg(0, std::ios::beg);
    buffer.resize(size);
    if (!ifs.read(buffer.data(), size)) {
        GELOGW("Failed to read .o file: %s", o_path.c_str());
        ifs.close();
        return FAILED;
    }

    ifs.close();
    return SUCCESS;
}

Status CustomOpBinaryLoader::LoadFromSoFile(const std::string& so_path, std::vector<char>& buffer) {
    std::ifstream ifs(so_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        GELOGW("Failed to open .so file: %s", so_path.c_str());
        return FAILED;
    }

    std::streamsize size = ifs.tellg();
    if (size <= 0) {
        GELOGW("Invalid .so file size: %s", so_path.c_str());
        ifs.close();
        return FAILED;
    }

    ifs.seekg(0, std::ios::beg);
    buffer.resize(size);
    if (!ifs.read(buffer.data(), size)) {
        GELOGW("Failed to read .so file: %s", so_path.c_str());
        ifs.close();
        return FAILED;
    }

    ifs.close();
    return SUCCESS;
}

OpKernelBinPtr CustomOpBinaryLoader::GetCustomOpKernel(const std::string& kernel_name) const {
    auto it = custom_kernels_.find(kernel_name);
    if (it != custom_kernels_.end()) {
        return it->second;
    }
    return nullptr;
}

bool CustomOpBinaryLoader::IsCustomOpKernel(const std::string& kernel_name) const {
    return custom_kernels_.find(kernel_name) != custom_kernels_.end();
}

}  // namespace cust
}  // namespace ge
