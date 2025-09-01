/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "external/ge/ge_continuous_tensor_list_api.h"
#include <mutex>
#include "runtime/rt_mem_queue.h"
#include "runtime/rt_error_codes.h"
#include "mmpa/mmpa_api.h"
#include "common/util/mem_utils.h"
#include "common/debug/ge_log.h"
#include "common/debug/log.h"
#include "common/utils/executor_utils.h"
#include "graph/utils/tensor_adapter.h"
#include "graph/utils/tensor_utils.h"
#include "framework/common/util.h"


namespace ge {
namespace {
constexpr int32_t kTimeout = 3000;
constexpr int64_t kDefaultPadSize = 512;

Status InitGroup() {
  const auto buff_cfg = MakeShared<rtMemBuffCfg_t>();
  GE_CHECK_NOTNULL(buff_cfg);
  auto ret = rtMbufInit(buff_cfg.get());
  // check group alread exist
  if (ret == ACL_ERROR_RT_REPEATED_INIT) {
    return SUCCESS;
  }
  GE_CHK_BOOL_RET_STATUS(((ret == ACL_RT_SUCCESS) || (ret == ACL_ERROR_RT_FEATURE_NOT_SUPPORT)),
                         RT_FAILED, "Invoke rtMbufInit failed, ret = %d", ret);
  const std::string group_name = std::string("DM_QS_GROUP_") + std::to_string(mmGetPid());
  rtMemGrpConfig_t cfg = {};
  ret = rtMemGrpCreate(group_name.c_str(), &cfg);
  GE_CHK_BOOL_RET_STATUS(((ret == ACL_RT_SUCCESS) || (ret == ACL_ERROR_RT_FEATURE_NOT_SUPPORT)),
                         RT_FAILED, "Invoke rtMemGrpCreate failed, ret = %d", ret);
  rtMemGrpShareAttr_t attr = {};
  attr.admin = 1U;
  attr.alloc = 1U;
  attr.read = 1U;
  attr.write = 1U;
  ret = rtMemGrpAddProc(group_name.c_str(), mmGetPid(), &attr);
  GE_CHK_BOOL_RET_STATUS(((ret == ACL_RT_SUCCESS) ||
                          (ret == ACL_ERROR_RT_REPEATED_INIT) ||
                          (ret == ACL_ERROR_RT_FEATURE_NOT_SUPPORT)),
                         RT_FAILED, "Invoke rtMemGrpAddProc failed, ret = %d", ret);
  ret = rtMemGrpAttach(group_name.c_str(), kTimeout);
  GE_CHK_BOOL_RET_STATUS(((ret == ACL_RT_SUCCESS) ||
                          (ret == ACL_ERROR_RT_REPEATED_INIT) ||
                          (ret == ACL_ERROR_RT_FEATURE_NOT_SUPPORT)),
                         RT_FAILED, "Invoke rtMemGrpAttach failed, ret = %d", ret);
  GEEVENT("Init group success.");
  return SUCCESS;
}
}  // namespace

class ContinuousTensorListImpl {
 public:
  ~ContinuousTensorListImpl() {
    if (is_inited_) {
      (void)Finalize();
    }
  }

  explicit ContinuousTensorListImpl(const std::vector<TensorDesc> &tensor_desc_list) {
    tensor_desc_list_ = tensor_desc_list;
  }

  graphStatus Initialize() {
    if (is_inited_) {
      GELOGI("The impl is already inited.");
      return ge::GRAPH_SUCCESS;
    }

    Status init_ret = SUCCESS;
    static std::once_flag flag;
    std::call_once(flag, [&init_ret]() {
      init_ret = InitGroup();
    });
    GE_CHK_BOOL_RET_STATUS(init_ret == ge::SUCCESS, ge::GRAPH_FAILED, "Failed to init group.");

    for (const auto &tensor_desc : tensor_desc_list_) {
      const GeTensorDesc ge_tensor_desc = TensorAdapter::TensorDesc2GeTensorDesc(tensor_desc);
      int64_t tensor_raw_size = -1;
      const auto ret = TensorUtils::CalcTensorMemSize(ge_tensor_desc.GetShape(),
                                                      ge_tensor_desc.GetFormat(),
                                                      ge_tensor_desc.GetDataType(),
                                                      tensor_raw_size);
      GE_CHK_BOOL_RET_STATUS(ret == ge::GRAPH_SUCCESS, ge::GRAPH_FAILED, "Failed to calc tensor raw size");
      int64_t pad_size = tensor_raw_size % kDefaultPadSize;
      pad_size = (pad_size == 0) ? 0 : (kDefaultPadSize - pad_size); // padding to 512 byte
      const int64_t data_size = tensor_raw_size + pad_size;
      data_offset_list_.emplace_back(buff_size_);
      buff_size_ += sizeof(RuntimeTensorDesc);
      data_size_list_.emplace_back(static_cast<size_t>(tensor_raw_size));
      data_padded_size_list_.emplace_back(static_cast<size_t>(data_size));
      buff_size_ += static_cast<uint64_t>(data_size);
    }
    const auto rt_ret = rtBuffAlloc(buff_size_, &buff_);
    GE_CHK_BOOL_RET_STATUS(rt_ret == RT_ERROR_NONE, ge::GRAPH_FAILED, "Call rtBuffAlloc failed, ret = %d.", rt_ret);
    GE_DISMISSABLE_GUARD(mbuf, ([this]() { GE_CHK_RT(rtMbufFree(buff_)); }));

    const auto buffer_addr = PtrToPtr<void, uint8_t>(buff_);
    for (size_t i = 0U; i < tensor_desc_list_.size(); ++i) {
      const auto &tensor_desc = tensor_desc_list_[i];
      const GeTensorDesc ge_tensor_desc = TensorAdapter::TensorDesc2GeTensorDesc(tensor_desc);
      const auto tensor_base = PtrAdd(buffer_addr, buff_size_, data_offset_list_[i]);
      auto runtime_desc = PtrToPtr<uint8_t, RuntimeTensorDesc>(tensor_base);
      const auto ret = ExecutorUtils::FillRuntimeTensorDesc(ge_tensor_desc, *runtime_desc);
      runtime_desc->data_size = static_cast<uint64_t>(data_padded_size_list_[i]);
      GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ge::GRAPH_FAILED, "Failed to fill runtime tensor desc.");
      auto tensor_data = PtrAdd(tensor_base, buff_size_ - data_offset_list_[i], sizeof(RuntimeTensorDesc));
      ge::Tensor tensor(tensor_desc);
      const AlignedPtr::Deleter deleter = [](const uint8_t *const ptr){ (void)ptr; };
      const auto graph_ret = tensor.SetData(tensor_data, data_size_list_[i], deleter);
      GE_CHK_BOOL_RET_STATUS(graph_ret == ge::GRAPH_SUCCESS, ge::GRAPH_FAILED, "Failed to set tensor data.");
      tensor_list_.emplace_back(tensor);
      data_list_.emplace_back(tensor_data);
    }
    GE_DISMISS_GUARD(mbuf);
    is_inited_ = true;
    return GRAPH_SUCCESS;
  }

  graphStatus Finalize() noexcept {
    if (!is_inited_) {
      GELOGI("The impl is already Finalized or not Initialize.");
      return GRAPH_SUCCESS;
    }

    if (buff_ != nullptr) {
      GE_CHK_RT_RET(rtBuffFree(buff_));
      buff_ = nullptr;
    }
    buff_size_ = 0UL;
    tensor_list_.clear();
    tensor_desc_list_.clear();
    data_offset_list_.clear();
    data_list_.clear();
    data_size_list_.clear();
    data_padded_size_list_.clear();
    is_inited_ = false;
    return GRAPH_SUCCESS;
  }

  const std::vector<TensorDesc> &GetTensorDescList() const {
    return tensor_desc_list_;
  }

  const std::vector<Tensor> &GetTensorList() const {
    return tensor_list_;
  }

  std::vector<uint8_t *> GetDataList() const {
    return data_list_;
  }

  std::vector<size_t> GetSizeList() const {
    return data_size_list_;
  }

  uint64_t GetBufferSize() const {
    return buff_size_;
  }

  const void *GetBuffer() const {
    return buff_;
  }

 private:
  std::vector<ge::Tensor> tensor_list_;
  std::vector<ge::TensorDesc> tensor_desc_list_;
  std::vector<uint64_t> data_offset_list_;
  std::vector<uint8_t *> data_list_;
  std::vector<size_t> data_size_list_;
  std::vector<size_t> data_padded_size_list_;
  void *buff_ = nullptr;
  uint64_t buff_size_ = 0UL;
  bool is_inited_ = false;
};

ContinuousTensorList::ContinuousTensorList(const std::vector<TensorDesc> &tensor_desc_list) {
  impl_ = MakeShared<ContinuousTensorListImpl>(tensor_desc_list);
}

ContinuousTensorList::~ContinuousTensorList() {}

graphStatus ContinuousTensorList::Initialize() {
  if (impl_ != nullptr) {
    return impl_->Initialize();
  }
  return GRAPH_FAILED;
}

graphStatus ContinuousTensorList::Finalize() {
  if (impl_ != nullptr) {
    return impl_->Finalize();
  }
  return GRAPH_FAILED;
}

const std::vector<TensorDesc> &ContinuousTensorList::GetTensorDescList() const {
  if (impl_ != nullptr) {
    return impl_->GetTensorDescList();
  }
  static std::vector<TensorDesc> empty_desc_list;
  return empty_desc_list;
}

const std::vector<Tensor> &ContinuousTensorList::GetTensorList() const {
  if (impl_ != nullptr) {
    return impl_->GetTensorList();
  }
  static std::vector<Tensor> empty_tensor_list;
  return empty_tensor_list;
}

std::vector<uint8_t *> ContinuousTensorList::GetDataList() const {
  if (impl_ != nullptr) {
    return impl_->GetDataList();
  }
  return std::vector<uint8_t *>();
}

std::vector<size_t> ContinuousTensorList::GetSizeList() const {
  if (impl_ != nullptr) {
    return impl_->GetSizeList();
  }
  return std::vector<size_t>();
}

size_t ContinuousTensorList::GetBufferSize() const {
  if (impl_ != nullptr) {
    return impl_->GetBufferSize();
  }
  return 0U;
}

const void *ContinuousTensorList::GetBuffer() const {
  if (impl_ != nullptr) {
    return impl_->GetBuffer();
  }
  return nullptr;
}
}  // namespace ge
