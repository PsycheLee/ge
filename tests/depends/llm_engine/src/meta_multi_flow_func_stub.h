/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_TESTS_DEPENDS_MMPA_SRC_META_MULTI_FLOW_FUNC_STUB_H_
#define AIR_TESTS_DEPENDS_MMPA_SRC_META_MULTI_FLOW_FUNC_STUB_H_
#include <map>
#include <mutex>
#include "flow_func/meta_multi_func.h"
#include "flow_func/meta_flow_func.h"
#include "flow_func/flow_func_log.h"
#include "flow_func/ascend_string.h"
#include "ge_log.h"
#include "graph/aligned_ptr.h"
#include "graph/attr_store.h"
#include "graph/utils/type_utils.h"

namespace FlowFunc {
class FlowFuncLoggerChild;
class OutOptions;
class MockTensor : public FlowFunc::Tensor, ge::Tensor {
 public:
  MockTensor(const ge::TensorDesc &tensor_desc, const std::vector<int64_t> &shape, const TensorDataType data_type,
             const uint8_t *data, size_t size) {
    shape_ = shape;
    data_type_ = data_type;
    data_size_ = size;
    tensor_ = ge::Tensor(tensor_desc, data, size);
  }

  const std::vector<int64_t> &GetShape() const override {
    return shape_;
  }

  TensorDataType GetDataType() const override {
    return data_type_;
  }

  void *GetData() const override {
    return const_cast<void *>(static_cast<const void *>(tensor_.GetData()));
  }

  uint64_t GetDataSize() const override {
    return data_size_;
  }

  int64_t GetElementCnt() const override {
    // 计算元素数量的逻辑
    return 0;
  }

 private:
  ge::Tensor tensor_;
  std::vector<int64_t> shape_;
  TensorDataType data_type_;
  std::shared_ptr<ge::AlignedPtr> data_;
  uint64_t data_size_;
};

class MockFlowMsg : public FlowMsg {
 public:
  MockFlowMsg(MsgType msgType, std::shared_ptr<MockTensor> &tensor, int32_t retCode)
      : msgType_(msgType),
        tensor_(std::move(tensor)),
        retCode_(retCode),
        startTime_(0),
        endTime_(0),
        flowFlags_(0),
        routeLabel_(0) {}
  MsgType GetMsgType() const override {
    return msgType_;
  }

  Tensor *GetTensor() const override {
    return reinterpret_cast<Tensor *>(tensor_.get());
  }

  int32_t GetRetCode() const override {
    return retCode_;
  }

  void SetRetCode(int32_t retCode) override {
    retCode_ = retCode;
  }

  void SetStartTime(uint64_t startTime) override {
    startTime_ = startTime;
  }

  uint64_t GetStartTime() const override {
    return startTime_;
  }

  void SetEndTime(uint64_t endTime) override {
    endTime_ = endTime;
  }

  uint64_t GetEndTime() const override {
    return endTime_;
  }

  void SetFlowFlags(uint32_t flags) override {
    flowFlags_ = flags;
  }

  uint32_t GetFlowFlags() const override {
    return flowFlags_;
  }

  void SetRouteLabel(uint32_t routeLabel) override {
    routeLabel_ = routeLabel;
  }

  int32_t SetUserData(const void *data, size_t size, size_t offset = 0U) {
    return 0;
  }

  int32_t GetUserData(void *data, size_t size, size_t offset = 0U) const {
    return 0;
  }

 private:
  MsgType msgType_;
  std::shared_ptr<MockTensor> tensor_{nullptr};
  int32_t retCode_{0};
  uint64_t startTime_{0UL};
  uint64_t endTime_{0UL};
  uint32_t flowFlags_{0U};
  uint32_t routeLabel_{0U};
};

class FlowFuncManager {
 public:
  FlowFuncManager() = default;
  ~FlowFuncManager();
  static FlowFuncManager &GetInstance();
  void Register(const std::string &flow_func_name, const FLOW_FUNC_CREATOR_FUNC &func);
  void Register(const std::string &flow_func_name, const MULTI_FUNC_CREATOR_FUNC &multi_func);

  std::shared_ptr<FlowFunc::MetaFlowFunc> GetFlowFunc(const std::string &name);
  MULTI_FUNC_CREATOR_FUNC GetMultiFlowFunc(const std::string &name);

 private:
  static std::unique_ptr<FlowFuncManager> instance_;
  std::map<std::string, FlowFunc::FLOW_FUNC_CREATOR_FUNC> func_map_;
  std::map<std::string, FlowFunc::MULTI_FUNC_CREATOR_FUNC> multi_func_map_;
  std::mutex guard_mutex_;
};

class MetaRunContextChild : public MetaRunContext {
  std::shared_ptr<FlowMsg> AllocTensorMsg(const std::vector<int64_t> &shape, TensorDataType dataType) {
    GEEVENT("stub AllocTensorMsg");
    uint32_t type_size = 1U;
    (void) ge::TypeUtils::GetDataTypeLength(static_cast<ge::DataType>(dataType), type_size);
    int64_t tensor_size = static_cast<int64_t>(type_size);
    for (const auto &ele : shape) {
      if (ele == -1) {
        return nullptr;
      }
      tensor_size *= ele;
    }
    GEEVENT("tensor size :%ld", tensor_size);
    // 分配数据内存块
    std::unique_ptr<uint8_t[]> mock_data(new uint8_t[tensor_size]);
    // 创建 MockTensor 对象并使用 std::make_shared 初始化 shared_ptr
    ge::TensorDesc req_tensor_desc(ge::Shape(shape), ge::FORMAT_ND, static_cast<ge::DataType>(dataType));
    std::shared_ptr<MockTensor> mock_tensor =
        std::make_shared<MockTensor>(req_tensor_desc, shape, dataType, mock_data.get(), tensor_size);
    // 创建 MockFlowMsg 对象并使用 std::make_shared 初始化 shared_ptr
    std::shared_ptr<MockFlowMsg> mock_msg =
        std::make_shared<MockFlowMsg>(MsgType::MSG_TYPE_TENSOR_DATA, mock_tensor, 0);
    return mock_msg;
  }

  std::shared_ptr<FlowMsg> AllocEmptyDataMsg(MsgType msgType) {
    return nullptr;
  }

  int32_t SetOutput(uint32_t outIdx, std::shared_ptr<FlowMsg> outMsg) {
    return 0;
  }

  int32_t RunFlowModel(const char *modelKey, const std::vector<std::shared_ptr<FlowMsg>> &inputMsgs,
                       std::vector<std::shared_ptr<FlowMsg>> &outputMsgs, int32_t timeout) {
    GEEVENT("stub RunFlowModel.");
    std::vector<int64_t> shape{4};
    auto data_type = TensorDataType::DT_UINT64;
    const uint64_t tensor_size = 1024UL;
    std::unique_ptr<uint8_t[]> mock_data(new uint8_t[tensor_size]);
    // 创建 MockTensor 对象并使用 std::make_shared 初始化 shared_ptr
    ge::TensorDesc req_tensor_desc(ge::Shape(shape), ge::FORMAT_ND, static_cast<ge::DataType>(data_type));
    std::shared_ptr<MockTensor> mock_tensor =
        std::make_shared<MockTensor>(req_tensor_desc, shape, data_type, mock_data.get(), tensor_size);
    // 创建 MockFlowMsg 对象并使用 std::make_shared 初始化 shared_ptr
    std::shared_ptr<MockFlowMsg> mock_msg =
        std::make_shared<MockFlowMsg>(MsgType::MSG_TYPE_TENSOR_DATA, mock_tensor, 0);
    outputMsgs.emplace_back(mock_msg);
    return 0;
  }
  int32_t GetUserData(void *data, size_t size, size_t offset = 0U) const {
    return 0;
  }
  int32_t SetOutput(uint32_t outIdx, std::shared_ptr<FlowMsg> outMsg, const OutOptions &options) {
    return 0;
  }
  int32_t SetMultiOutputs(uint32_t outIdx, const std::vector<std::shared_ptr<FlowMsg>> &outMsgs,
                          const OutOptions &options) {
    return 0;
  }
};

class FailedMetaRunContextChild : public MetaRunContextChild {
  std::shared_ptr<FlowMsg> AllocTensorMsg(const std::vector<int64_t> &shape, TensorDataType dataType) {
    GEEVENT("stub AllocTensorMsg");
    int64_t tensor_size = 1;
    for (const auto &ele : shape) {
      if (ele == -1) {
        return nullptr;
      }
      tensor_size *= ele;
    }
    GEEVENT("tensor size :%ld", tensor_size);
    // 分配数据内存块
    std::unique_ptr<uint8_t[]> mock_data(new uint8_t[tensor_size]);
    // 创建 MockTensor 对象并使用 std::make_shared 初始化 shared_ptr
    ge::TensorDesc req_tensor_desc(ge::Shape(shape), ge::FORMAT_ND, static_cast<ge::DataType>(dataType));
    std::shared_ptr<MockTensor> mock_tensor =
        std::make_shared<MockTensor>(req_tensor_desc, shape, dataType, mock_data.get(), tensor_size);
    // 创建 MockFlowMsg 对象并使用 std::make_shared 初始化 shared_ptr
    std::shared_ptr<MockFlowMsg> mock_msg =
        std::make_shared<MockFlowMsg>(MsgType::MSG_TYPE_TENSOR_DATA, mock_tensor, 0);
    return mock_msg;
  }

  std::shared_ptr<FlowMsg> AllocEmptyDataMsg(MsgType msgType) {
    return nullptr;
  }

  int32_t SetOutput(uint32_t outIdx, std::shared_ptr<FlowMsg> outMsg) {
    return 0;
  }

  int32_t RunFlowModel(const char *modelKey, const std::vector<std::shared_ptr<FlowMsg>> &inputMsgs,
                       std::vector<std::shared_ptr<FlowMsg>> &outputMsgs, int32_t timeout) {
    GEEVENT("Failed RunFlowModel return with FLOW_FUNC_FAILED.");
    return FLOW_FUNC_FAILED;
  }
  int32_t GetUserData(void *data, size_t size, size_t offset = 0U) const {
    return 0;
  }
};

class MetaParamsChild : public MetaParams {
 public:
  MetaParamsChild() = default;
  ~MetaParamsChild() = default;
  const char *GetName() const override;
  std::shared_ptr<const AttrValue> GetAttr(const char *attrName) const override;
  int32_t SetAttr(const char *attrName, const std::shared_ptr<AttrValue> &value);

  void SetInitParam(const char *attr_name, const AscendString &value);
  void SetInitParam(const char *attr_name, const char *value);
  void SetInitParam(const char *attr_name, const std::vector<AscendString> &value);
  void SetInitParam(const char *attr_name, const int64_t &value);
  void SetInitParam(const char *attr_name, const std::vector<int64_t> &value);
  void SetInitParam(const char *attr_name, const std::vector<std::vector<int64_t>> &value);
  void SetInitParam(const char *attr_name, const float &value);
  void SetInitParam(const char *attr_name, const std::vector<float> &value);
  void SetInitParam(const char *attr_name, const bool &value);
  void SetInitParam(const char *attr_name, const std::vector<bool> &value);
  void SetInitParam(const char *attr_name, const ge::DataType &value);
  void SetInitParam(const char *attr_name, const std::vector<ge::DataType> &value);

  size_t GetInputNum() const;
  size_t GetOutputNum() const;
  const char *GetWorkPath() const;
  int32_t GetRunningDeviceId() const;

 private:
  std::unordered_map<std::string, std::shared_ptr<AttrValue>> attrMap_;
};

class MyAttrValue : public AttrValue {
  int32_t GetVal(AscendString &value) const {
    return 0;
  };
  int32_t GetVal(std::vector<AscendString> &value) const {
    return 0;
  };
  int32_t GetVal(int64_t &value) const {
    return 0;
  };
  int32_t GetVal(std::vector<int64_t> &value) const {
    return 0;
  };
  int32_t GetVal(std::vector<std::vector<int64_t>> &value) const {
    return 0;
  };
  int32_t GetVal(float &value) const {
    return 0;
  };
  int32_t GetVal(std::vector<float> &value) const {
    return 0;
  };
  int32_t GetVal(bool &value) const {
    return 0;
  };
  int32_t GetVal(std::vector<bool> &value) const {
    return 0;
  };
  int32_t GetVal(TensorDataType &value) const {
    return 0;
  };
  int32_t GetVal(std::vector<TensorDataType> &value) const {
    return 0;
  };
};

class MockInt64AttrValue : public MyAttrValue {
 public:
  MockInt64AttrValue(int64_t value) : value_(value) {}

  int32_t GetVal(int64_t &value) const override {
    value = value_;
    return 0;
  }

 private:
  int64_t value_;
};

class MockInt64VectorAttrValue : public MyAttrValue {
 public:
  MockInt64VectorAttrValue(const std::vector<int64_t> &value) : value_(value) {}
  int32_t GetVal(std::vector<int64_t> &value) const override {
    value = value_;
    return 0;
  }

 private:
  std::vector<int64_t> value_;
};

class MockFloatAttrValue : public MyAttrValue {
 public:
  MockFloatAttrValue(float value) : value_(value) {}

  int32_t GetVal(float &value) const override {
    value = value_;
    return 0;
  }

 private:
  float value_;
};

class MockFloatVectorAttrValue : public MyAttrValue {
 public:
  MockFloatVectorAttrValue(const std::vector<float> &value) : value_(value) {}

  int32_t GetVal(std::vector<float> &value) const override {
    value = value_;
    return 0;
  }

 private:
  std::vector<float> value_;
};

class MockBoolAttrValue : public MyAttrValue {
 public:
  MockBoolAttrValue(bool value) : value_(value) {}

  int32_t GetVal(bool &value) const override {
    value = value_;
    return 0;
  }

 private:
  bool value_;
};

class MockBoolVectorAttrValue : public MyAttrValue {
 public:
  MockBoolVectorAttrValue(const std::vector<bool> &value) : value_(value) {}

  int32_t GetVal(std::vector<bool> &value) const override {
    value = value_;
    return 0;
  }

 private:
  std::vector<bool> value_;
};

class MockAscendStringAttrValue : public MyAttrValue {
 public:
  MockAscendStringAttrValue(AscendString value) : value_(value) {}

  int32_t GetVal(AscendString &value) const {
    value = value_;
    return 0;
  }

 private:
  AscendString value_;
};

class MockAscendStringVectorAttrValue : public MyAttrValue {
 public:
  MockAscendStringVectorAttrValue(const std::vector<AscendString> &value) : value_(value) {}

  int32_t GetVal(std::vector<AscendString> &value) const {
    value = value_;
    return 0;
  }

 private:
  std::vector<AscendString> value_;
};

class MockDataTypeAttrValue : public MyAttrValue {
 public:
  MockDataTypeAttrValue(ge::DataType value) : value_(value) {}

  int32_t GetVal(ge::DataType &value) const {
    value = value_;
    return 0;
  }

 private:
  ge::DataType value_;
};

class MockDataTypeVectorAttrValue : public MyAttrValue {
 public:
  MockDataTypeVectorAttrValue(const std::vector<ge::DataType> &value) : value_(value) {}

  int32_t GetVal(std::vector<ge::DataType> &value) const {
    value = value_;
    return 0;
  }

 private:
  std::vector<ge::DataType> value_;
};
class FlowFuncLoggerChild : public FlowFuncLogger {
 public:
  FlowFuncLoggerChild() = default;
  explicit FlowFuncLoggerChild(FlowFuncLogType type) : type_(type) {}
  ~FlowFuncLoggerChild() override = default;
  FlowFuncLogger &GetLogger(FlowFuncLogType type) {
    static FlowFuncLoggerChild instance;
    return instance;
  }

  static const char *GetLogExtHeader() {
    return "FlowFuncLoggerChild";
  }

  bool IsLogEnable(FlowFuncLogLevel level) {
    return true;
  }

  void Error(const char *fmt, ...) override {
    return;
  }

  void Warn(const char *fmt, ...) override {
    return;
  }

  void Info(const char *fmt, ...) override {
    return;
  }

  void Debug(const char *fmt, ...) override {
    return;
  }

 private:
  FlowFuncLogType type_;
};
}  // namespace FlowFunc
#endif  // AIR_TESTS_DEPENDS_MMPA_SRC_META_MULTI_FLOW_FUNC_STUB_H_
