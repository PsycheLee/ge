/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#ifndef BASE_COMMON_HELPER_OM2_OM2_UTILS
#define BASE_COMMON_HELPER_OM2_OM2_UTILS

#include "common/model/ge_model.h"
#include "common/helper/om2/json_file.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "ge_common/ge_api_types.h"
#include "graph/op_desc.h"
#include "framework/common/taskdown_common.h"

namespace ge {
class Om2Utils {
 public:
  static Status GetAscendHomePath(std::string &home_path);
  static Status GetOm2WorkspaceDir(std::string &opp_dir, const std::string &sub_dir);
  static Status CreateOm2WorkspaceDir(std::string &opp_dir, const std::string &sub_dir);
  static Status RmOm2WorkspaceDir(const std::string &ws_dir);
  static std::string GetKernelNameWithExtension(const std::string &kernel_name);
  static std::string GetOpName(const OpDescPtr &op_desc);
  static Status GetMagic(const OpDescPtr &op_desc, std::string &magic);
  static bool IsSupportedTask(ModelTaskType model_task_type);
  static bool IsAllKernel(const ModelTaskType task_type);
  static bool IsAICoreKernel(const ge::ccKernelType kernel_type);
  static Status CompileGeneratedCppToSo(const std::vector<std::string> &cpp_file_paths, const std::string &so_output_path,
                          bool is_release = true);
};
} // namespace ge

#endif // BASE_COMMON_HELPER_OM2_OM2_UTILS