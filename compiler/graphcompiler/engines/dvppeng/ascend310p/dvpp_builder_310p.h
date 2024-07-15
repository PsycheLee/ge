/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef DVPP_ENGINE_ASCEND310P_DVPP_BUILDER_310P_H_
#define DVPP_ENGINE_ASCEND310P_DVPP_BUILDER_310P_H_

#include "common/dvpp_builder.h"
#include "proto/dvpp_node_def.pb.h"

namespace dvpp {
class DvppBuilder310P : public DvppBuilder {
 public:
  /**
   * @brief make the task info details
   *        then GE will alloc the address and send task by runtime
   * @param node node info
   * @param context run context from GE
   * @param tasks make the task return to GE
   * @return status whether success
   */
  DvppErrorCode GenerateTask(const ge::Node& node, ge::RunContext& context,
      std::vector<domi::TaskDef>& tasks) override;

 private:
  /**
   * @brief config kernel
   * @param node node info
   * @param kernel output kernel
   * @return status whether success
   */
  DvppErrorCode BuildKernel(
      const ge::Node& node, domi::KernelDef*& kernel) const;

  /**
   * @brief config ext_info, current not use
   * @param op_desc_ptr OpDesc pointer
   * @param kernel_ext_info output kernel ext_info
   * @return status whether success
   */
  DvppErrorCode BuildKernelExtInfo(
      ge::OpDescPtr& op_desc_ptr, std::vector<uint8_t>& kernel_ext_info) const;

  /**
   * @brief config args
   * @param node node info
   * @param args output args
   * @param args_size output args size
   * @return status whether success
   */
  DvppErrorCode BuildArgs(
      const ge::Node& node, std::string& args, uint32_t& args_size) const;

  /**
   * @brief config node_def
   * @param op_desc_ptr OpDesc pointer
   * @param node_def output node_def
   * @return status whether success
   */
  DvppErrorCode BuildNodeDef(
      const ge::OpDescPtr& op_desc_ptr, dvppops::NodeDef& node_def) const;

  /**
   * @brief set op channel resource
   * @param op_desc_ptr OpDesc pointer
   * @return status whether success
   */
  DvppErrorCode SetAttrResource(ge::OpDescPtr& op_desc_ptr) const override;
}; // class DvppBuilder310P
} // namespace dvpp

#endif // DVPP_ENGINE_ASCEND310P_DVPP_BUILDER_310P_H_