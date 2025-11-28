/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "aicore_kernel_handle.h"
#include <unordered_map>
#include "graph/debug/ge_attr_define.h"
#include "common/tbe_handle_store/kernel_store.h"
#include "common/ge_common/ge_types.h"
#include "ge/ge_api_error_codes.h"
#include "common/checker.h"
#include "graph/utils/attr_utils.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "framework/common/types.h"

namespace ge {
namespace {
constexpr const ge::char_t *kAttrMemsetKernelBinId = "_memset_kernel_bin_id";
const std::string kStaticBinKeySuffix = "_static_bin";

bool IsNeedAtomicCleanTask(const OpDescPtr &op_desc, const domi::TaskDef &task_def) {
  if (task_def.type() != static_cast<uint32_t>(ModelTaskType::MODEL_TASK_KERNEL)) {
    return false;
  }
  auto kernel_name = task_def.kernel().kernel_name();
  const std::string attr_key_kernel_name = op_desc->GetName() + "_atomic_kernelname";
  std::string attr_val_kernel_name;
  if (!(ge::AttrUtils::GetStr(op_desc, attr_key_kernel_name, "_atomic_kernelname", attr_val_kernel_name) &&
      (kernel_name.compare(attr_val_kernel_name) == 0))) {
    return false;
  }
  bool need_gentask_atomic = false;
  (void)ge::AttrUtils::GetBool(op_desc, ATTR_NAME_NEED_GENTASK_ATOMIC, need_gentask_atomic);
  bool is_soft_sync = false;
  (void)AttrUtils::GetBool(op_desc, ATTR_NAME_STATIC_TO_DYNAMIC_SOFT_SYNC_OP, is_soft_sync);
  std::string atomic_kernel_name;
  return (need_gentask_atomic || is_soft_sync) &&
      (AttrUtils::GetStr(op_desc, ATOMIC_ATTR_TBE_KERNEL_NAME, atomic_kernel_name));
}

graphStatus GetBinaryMagic(const OpDescPtr &op_desc, bool is_atomic_node, int32_t &binary_magic) {
  static const std::unordered_map<std::string, uint32_t> binary_magics = {
      {"RT_DEV_BINARY_MAGIC_ELF", RT_DEV_BINARY_MAGIC_ELF},
      {"RT_DEV_BINARY_MAGIC_ELF_AIVEC", RT_DEV_BINARY_MAGIC_ELF_AIVEC},
      {"RT_DEV_BINARY_MAGIC_ELF_AICUBE", RT_DEV_BINARY_MAGIC_ELF_AICUBE}};
  std::string tvm_magic_attr;
  if (is_atomic_node) {
    tvm_magic_attr = kAtomicPrefix + TVM_ATTR_NAME_MAGIC;
  } else {
    tvm_magic_attr = TVM_ATTR_NAME_MAGIC;
  }
  std::string magic_value;
  (void)AttrUtils::GetStr(op_desc, tvm_magic_attr, magic_value);
  auto iter = binary_magics.find(magic_value);
  GE_ASSERT_TRUE(iter != binary_magics.end(),
      "[%s][%s] magic value: %s get from attr %s is invalid.",
      op_desc->GetNamePtr(), op_desc->GetTypePtr(), magic_value.c_str(), tvm_magic_attr.c_str());
  binary_magic = iter->second;
  return SUCCESS;
}
}

graphStatus AicoreKernelHandle::RegisterKernel(const domi::TaskDef &task_def,
    const OpDescPtr &op_desc, const std::string &bin_handle_name) {
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(!bin_handle_name.empty());
  {
    std::lock_guard<std::mutex> lock(mtx_);
    auto iter = global_bin_store_.find(bin_handle_name);
    if (iter != global_bin_store_.end()) {
        GELOGI("[%s][%s] Aicore kernel has been register, kernel bin_handle_name: %s",
            op_desc->GetNamePtr(), op_desc->GetTypePtr(), bin_handle_name.c_str());
        local_refer_cnt_[bin_handle_name]++;
        iter->second.refer_cnt++;
        return SUCCESS;
    }
  }
  std::string kernel_bin_attr = OP_EXTATTR_NAME_TBE_KERNEL;
  const bool is_atomic_node = IsNeedAtomicCleanTask(op_desc, task_def);
  if (is_atomic_node) {
    kernel_bin_attr = kAtomicPrefix + kernel_bin_attr;
  }
  auto aicore_bin_ptr = op_desc->TryGetExtAttr(kernel_bin_attr, TBEKernelPtr());
  GE_ASSERT_NOTNULL(aicore_bin_ptr, "[%s][%s] Get aicore kernel bin from attr %s failed.",
      op_desc->GetNamePtr(), op_desc->GetTypePtr(), kernel_bin_attr.c_str());

  rtLoadBinaryConfig_t load_options;
  rtLoadBinaryOption_t option;
  load_options.numOpt = 1;
  load_options.options = &option;
  option.optionId = RT_LOAD_BINARY_OPT_MAGIC;
  int32_t binary_magic;
  GE_ASSERT_SUCCESS(GetBinaryMagic(op_desc, is_atomic_node, binary_magic));
  option.value.magic = binary_magic;
  rtBinHandle bin_handle;
  GE_ASSERT_RT_OK(rtsBinaryLoadFromData(aicore_bin_ptr->GetBinData(), aicore_bin_ptr->GetBinDataSize(),
      &load_options, &bin_handle));

  KernelBinInfo kernel_bin_handle;
  kernel_bin_handle.bin_handle = bin_handle;
  kernel_bin_handle.refer_cnt = 1;
  local_refer_cnt_[bin_handle_name] = 1;
  std::lock_guard<std::mutex> lock(mtx_);
  global_bin_store_.emplace(bin_handle_name, kernel_bin_handle);
  GELOGI("[%s][%s] Aicore kernel register success, kernel bin_handle_name: %s",
      op_desc->GetNamePtr(), op_desc->GetTypePtr(), bin_handle_name.c_str());
  return SUCCESS;
}

std::string AicoreKernelHandle::GenerateKey(const domi::TaskDef &task_def,
    const OpDescPtr &op_desc, uint32_t model_id) {
  (void)model_id;
  GE_ASSERT_NOTNULL(op_desc);
  std::string kernel_id_attr;
  if (IsNeedAtomicCleanTask(op_desc, task_def)) {
    kernel_id_attr = kAttrMemsetKernelBinId;
  } else {
    kernel_id_attr = ATTR_NAME_KERNEL_BIN_ID;
  }
  std::string kernel_id;
  GE_ASSERT_TRUE(AttrUtils::GetStr(op_desc, kernel_id_attr, kernel_id),
      "[%s][%s] Get kernel id from attr %s failed.",
      op_desc->GetNamePtr(), op_desc->GetTypePtr(), kernel_id_attr.c_str());
  const std::string bin_handle_name = kernel_id + "_AicoreKernel";
  GELOGI("[%s][%s] Aicore kernel generate bin_handle_name: %s",
      op_desc->GetNamePtr(), op_desc->GetTypePtr(), bin_handle_name.c_str());
  return bin_handle_name;
}
}