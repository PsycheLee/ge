/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_TESTS_DEPENDS_MMPA_SRC_META_FLOW_FUNC_STUB_H_
#define AIR_TESTS_DEPENDS_MMPA_SRC_META_FLOW_FUNC_STUB_H_
#include "flow_func/meta_flow_func.h"
#include <map>
#include <mutex>
namespace FlowFunc {
class FuncMap {
 public:
  static FuncMap &GetInstance();
  void RegisterFlowFunc(const char *flowFuncName, const FLOW_FUNC_CREATOR_FUNC &func);
  FLOW_FUNC_CREATOR_FUNC GetFlowFunc(std::string flowFuncName);

 private:
  FuncMap() = default;
  ~FuncMap() {
    func_map_.clear();
  }
  std::map<std::string, FlowFunc::FLOW_FUNC_CREATOR_FUNC> func_map_;
  std::mutex guard_mutex_;
};

class MetaContextChild : public MetaContext {
  std::shared_ptr<FlowMsg> AllocTensorMsg(const std::vector<int64_t> &shape, TensorDataType dataType){
      return nullptr;
  };
  int32_t SetOutput(uint32_t outIdx, std::shared_ptr<FlowMsg> outMsg){
    return 0;
  };
  std::shared_ptr<const AttrValue> GetAttr(const char *attrName) const {
    return nullptr;
  };
  size_t GetInputNum() const {
    return 0;
  };
  size_t GetOutputNum() const {
    return 0;
  };
  std::shared_ptr<FlowMsg> AllocEmptyDataMsg(MsgType msgType) {
    return nullptr;
  };
  int32_t RunFlowModel(const char *modelKey, const std::vector<std::shared_ptr<FlowMsg>> &inputMsgs,
                       std::vector<std::shared_ptr<FlowMsg>> &outputMsgs, int32_t timeout) {
    return 0;
  };
  const char *GetWorkPath() const {
    return nullptr;
  };
  int32_t GetRunningDeviceId() const {
    return 0;
  };
  int32_t GetUserData(void *data, size_t size, size_t offset = 0U) const {
    return 0;
  }
};
}  // namespace FlowFunc
#endif  // AIR_TESTS_DEPENDS_MMPA_SRC_META_FLOW_FUNC_STUB_H_
