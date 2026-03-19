/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUSTOM_OP_BINARY_LOADER_H_
#define CUSTOM_OP_BINARY_LOADER_H_

#include <string>
#include <unordered_map>
#include <vector>
#include <memory>
#include "graph/op_kernel_bin.h"
#include "ge_common/ge_api_types.h"
#include "nlohmann/json.hpp"

namespace ge {
namespace cust {

class CustomOpBinaryLoader {
public:
    static CustomOpBinaryLoader& Instance();

    Status Initialize(const std::string& custom_op_path);

    OpKernelBinPtr GetCustomOpKernel(const std::string& kernel_name) const;

    bool IsCustomOpKernel(const std::string& kernel_name) const;

    bool IsInitialized() const { return initialized_; }

private:
    CustomOpBinaryLoader() = default;
    ~CustomOpBinaryLoader() = default;
    CustomOpBinaryLoader(const CustomOpBinaryLoader&) = delete;
    CustomOpBinaryLoader& operator=(const CustomOpBinaryLoader&) = delete;

    Status LoadCustomOp(const std::string& json_path);

    Status LoadFromOFile(const std::string& o_path, std::vector<char>& buffer);

    Status LoadFromSoFile(const std::string& so_path, std::vector<char>& buffer);

    Status ParseJsonFile(const std::string& json_path, nlohmann::json& json_obj);

    std::unordered_map<std::string, OpKernelBinPtr> custom_kernels_;
    bool initialized_ = false;
};

}  // namespace cust
}  // namespace ge

#endif  // CUSTOM_OP_BINARY_LOADER_H_
