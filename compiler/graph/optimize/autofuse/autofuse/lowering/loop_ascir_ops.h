// Generated from asc-ir definition files, any modification made to this file may be overwritten after compile.
// If you want to add self-defined asc-ir, please create a seperated header file.
#ifndef ASCIR_OPS_ASCIR_OPS_H_
#define ASCIR_OPS_ASCIR_OPS_H_

#include "ascend_ir/ascend_ir_core/ascend_ir.h"

#include "ascend_ir/ascend_reg_ops.h"

#include "utils/cg_utils.h"

#include "graph/type/tensor_type_impl.h"

#include "graph/type/sym_dtype.h"

#include <variant>
#include <type_traits>
#include <tuple>

// Defined at ascir_builtin_ops.cpp:24
namespace ge {
REG_OP(Data)
    .REQUIRED_ATTR(index, Int)
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Data)
}
namespace ge {
namespace ascir_op {
struct Data : public ge::op::Data {
  static constexpr const char *Type = "Data";
  AscNodeAttr &attr;
  using AscDataIrAttrDef = ge::AscDataIrAttrDef;
  AscDataIrAttrDef &ir_attr;
  AscOpOutput y;
  inline Data(const char *name, AscGraph &graph) : ge::op::Data(name), attr(AscNodeAttr::Create<AscDataIrAttrDef>(*this)), ir_attr(dynamic_cast<AscDataIrAttrDef&>(*(attr.ir_attr))),
    y(this, 0) {
    graph.AddNode(*this) ;
  }
  inline Data(const char *name) : ge::op::Data(name), attr(AscNodeAttr::Create<AscDataIrAttrDef>(*this)), ir_attr(dynamic_cast<AscDataIrAttrDef&>(*(attr.ir_attr))),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 0U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      GELOGW("Output ir_index [0] has multi result {DT_FLOAT, DT_FLOAT16, DT_INT8, DT_INT32, DT_UINT8, DT_INT16, DT_UINT16, DT_UINT32, DT_INT64, DT_UINT64}, can not infer.");
      return FAILED;
    }
    // 输出外部指定，生成校验的代码
    static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT8, DT_INT32, DT_UINT8, DT_INT16, DT_UINT16, DT_UINT32, DT_INT64, DT_UINT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(expect_output_dtypes[0]) != support_dtypes_of_sym_T.end());
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:27
namespace ge {
REG_OP(Scalar)
    .REQUIRED_ATTR(value, String)
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Scalar)
}
namespace ge {
namespace ascir_op {
struct Scalar : public ge::op::Scalar {
  static constexpr const char *Type = "Scalar";
  AscNodeAttr &attr;
  struct AscScalarIrAttrDef: public AscIrAttrDefBase {
    ~AscScalarIrAttrDef() override = default;
    graphStatus GetValue(std::string&  value) const {
      auto attr_value = attr_store_.GetAnyValue("value");
      GE_WARN_ASSERT(attr_value != nullptr);
      return attr_value->GetValue(value);
    }
    graphStatus SetValue(std::string value) {
      auto attr_value = attr_store_.GetOrCreateAnyValue("value");
      ASCIR_ASSERT_NOTNULL(attr_value);
      return attr_value->SetValue(value);
    }
  };
  AscScalarIrAttrDef &ir_attr;
  AscOpOutput y;
  inline Scalar(const char *name, AscGraph &graph) : ge::op::Scalar(name), attr(AscNodeAttr::Create<AscScalarIrAttrDef>(*this)), ir_attr(dynamic_cast<AscScalarIrAttrDef&>(*(attr.ir_attr))),
    y(this, 0) {
    graph.AddNode(*this) ;
  }
  inline Scalar(const char *name) : ge::op::Scalar(name), attr(AscNodeAttr::Create<AscScalarIrAttrDef>(*this)), ir_attr(dynamic_cast<AscScalarIrAttrDef&>(*(attr.ir_attr))),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 0U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      GELOGW("Output ir_index [0] has multi result {DT_FLOAT, DT_FLOAT16, DT_INT8, DT_INT32, DT_UINT8, DT_INT16, DT_UINT16, DT_UINT32, DT_INT64, DT_UINT64}, can not infer.");
      return FAILED;
    }
    // 输出外部指定，生成校验的代码
    static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT8, DT_INT32, DT_UINT8, DT_INT16, DT_UINT16, DT_UINT32, DT_INT64, DT_UINT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(expect_output_dtypes[0]) != support_dtypes_of_sym_T.end());
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:30
namespace ge {
REG_OP(IndexExpr)
    .REQUIRED_ATTR(expr, Int)
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(IndexExpr)
}
namespace ge {
namespace ascir_op {
struct IndexExpr : public ge::op::IndexExpr {
  static constexpr const char *Type = "IndexExpr";
  AscNodeAttr &attr;
  struct AscIndexExprIrAttrDef: public AscIrAttrDefBase {
    ~AscIndexExprIrAttrDef() override = default;
    graphStatus GetExpr(int64_t&  expr) const {
      auto attr_value = attr_store_.GetAnyValue("expr");
      GE_WARN_ASSERT(attr_value != nullptr);
      return attr_value->GetValue(expr);
    }
    graphStatus SetExpr(int64_t expr) {
      auto attr_value = attr_store_.GetOrCreateAnyValue("expr");
      ASCIR_ASSERT_NOTNULL(attr_value);
      return attr_value->SetValue(expr);
    }
  };
  AscIndexExprIrAttrDef &ir_attr;
  AscOpOutput y;
  inline IndexExpr(const char *name, AscGraph &graph) : ge::op::IndexExpr(name), attr(AscNodeAttr::Create<AscIndexExprIrAttrDef>(*this)), ir_attr(dynamic_cast<AscIndexExprIrAttrDef&>(*(attr.ir_attr))),
    y(this, 0) {
    graph.AddNode(*this) ;
  }
  inline IndexExpr(const char *name) : ge::op::IndexExpr(name), attr(AscNodeAttr::Create<AscIndexExprIrAttrDef>(*this)), ir_attr(dynamic_cast<AscIndexExprIrAttrDef&>(*(attr.ir_attr))),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 0U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      GELOGW("Output ir_index [0] has multi result {DT_FLOAT, DT_FLOAT16, DT_INT8, DT_INT32, DT_UINT8, DT_INT16, DT_UINT16, DT_UINT32, DT_INT64, DT_UINT64}, can not infer.");
      return FAILED;
    }
    // 输出外部指定，生成校验的代码
    static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT8, DT_INT32, DT_UINT8, DT_INT16, DT_UINT16, DT_UINT32, DT_INT64, DT_UINT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(expect_output_dtypes[0]) != support_dtypes_of_sym_T.end());
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:34
namespace ge {
REG_OP(Output)
    .REQUIRED_ATTR(index, Int)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Output)
}
namespace ge {
namespace ascir_op {
struct Output : public ge::op::Output {
  static constexpr const char *Type = "Output";
  AscNodeAttr &attr;
  struct AscOutputIrAttrDef: public AscIrAttrDefBase {
    ~AscOutputIrAttrDef() override = default;
    graphStatus GetIndex(int64_t&  index) const {
      auto attr_value = attr_store_.GetAnyValue("index");
      GE_WARN_ASSERT(attr_value != nullptr);
      return attr_value->GetValue(index);
    }
    graphStatus SetIndex(int64_t index) {
      auto attr_value = attr_store_.GetOrCreateAnyValue("index");
      ASCIR_ASSERT_NOTNULL(attr_value);
      return attr_value->SetValue(index);
    }
  };
  AscOutputIrAttrDef &ir_attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Output(const char *name) : ge::op::Output(name), attr(AscNodeAttr::Create<AscOutputIrAttrDef>(*this)), ir_attr(dynamic_cast<AscOutputIrAttrDef&>(*(attr.ir_attr))),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT8, DT_INT32, DT_UINT8, DT_INT16, DT_UINT16, DT_UINT32, DT_INT64, DT_UINT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:37
namespace ge {
REG_OP(Workspace)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Workspace)
}
namespace ge {
namespace ascir_op {
struct Workspace : public ge::op::Workspace {
  static constexpr const char *Type = "Workspace";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Workspace(const char *name, AscGraph &graph) : ge::op::Workspace(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {
    graph.AddNode(*this) ;
  }
  inline Workspace(const char *name) : ge::op::Workspace(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT8, DT_INT32, DT_UINT8, DT_INT16, DT_UINT16, DT_UINT32, DT_INT64, DT_UINT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:40
namespace ge {
REG_OP(Load)
    .REQUIRED_ATTR(offset, String)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Load)
}
namespace ge {
namespace ascir_op {
struct Load : public ge::op::Load {
  static constexpr const char *Type = "Load";
  AscNodeAttr &attr;
  struct AscLoadIrAttrDef: public AscIrAttrDefBase {
    ~AscLoadIrAttrDef() override = default;
    graphStatus GetOffset(std::string&  offset) const {
      auto attr_value = attr_store_.GetAnyValue("offset");
      GE_WARN_ASSERT(attr_value != nullptr);
      return attr_value->GetValue(offset);
    }
    graphStatus SetOffset(std::string offset) {
      auto attr_value = attr_store_.GetOrCreateAnyValue("offset");
      ASCIR_ASSERT_NOTNULL(attr_value);
      return attr_value->SetValue(offset);
    }
  };
  AscLoadIrAttrDef &ir_attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Load(const char *name) : ge::op::Load(name), attr(AscNodeAttr::Create<AscLoadIrAttrDef>(*this)), ir_attr(dynamic_cast<AscLoadIrAttrDef&>(*(attr.ir_attr))),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT8, DT_INT32, DT_UINT8, DT_INT16, DT_UINT16, DT_UINT32};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:43
namespace ge {
REG_OP(Store)
    .REQUIRED_ATTR(offset, String)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Store)
}
namespace ge {
namespace ascir_op {
struct Store : public ge::op::Store {
  static constexpr const char *Type = "Store";
  AscNodeAttr &attr;
  struct AscStoreIrAttrDef: public AscIrAttrDefBase {
    ~AscStoreIrAttrDef() override = default;
    graphStatus GetOffset(std::string&  offset) const {
      auto attr_value = attr_store_.GetAnyValue("offset");
      GE_WARN_ASSERT(attr_value != nullptr);
      return attr_value->GetValue(offset);
    }
    graphStatus SetOffset(std::string offset) {
      auto attr_value = attr_store_.GetOrCreateAnyValue("offset");
      ASCIR_ASSERT_NOTNULL(attr_value);
      return attr_value->SetValue(offset);
    }
  };
  AscStoreIrAttrDef &ir_attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Store(const char *name) : ge::op::Store(name), attr(AscNodeAttr::Create<AscStoreIrAttrDef>(*this)), ir_attr(dynamic_cast<AscStoreIrAttrDef&>(*(attr.ir_attr))),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT8, DT_INT32, DT_UINT8, DT_INT16, DT_UINT16, DT_UINT32};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:46
namespace ge {
REG_OP(Broadcast)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Broadcast)
}
namespace ge {
namespace ascir_op {
struct Broadcast : public ge::op::Broadcast {
  static constexpr const char *Type = "Broadcast";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Broadcast(const char *name) : ge::op::Broadcast(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT32, DT_UINT8, DT_INT16, DT_INT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:48
namespace ge {
REG_OP(Nop)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Nop)
}
namespace ge {
namespace ascir_op {
struct Nop : public ge::op::Nop {
  static constexpr const char *Type = "Nop";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Nop(const char *name) : ge::op::Nop(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT8, DT_INT32, DT_UINT8, DT_INT16, DT_UINT16, DT_UINT32, DT_INT64, DT_UINT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:51
namespace ge {
REG_OP(Cast)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Cast)
}
namespace ge {
namespace ascir_op {
struct Cast : public ge::op::Cast {
  static constexpr const char *Type = "Cast";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Cast(const char *name) : ge::op::Cast(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    const static std::map<ge::DataType, std::set<ge::DataType>> results = {
        {DT_FLOAT, {DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT16, DT_INT64, DT_BF16}},
        {DT_FLOAT16, {DT_FLOAT, DT_INT8, DT_INT32, DT_UINT8, DT_INT16, DT_INT4}},
        {DT_INT8, {DT_FLOAT16}},
        {DT_INT32, {DT_FLOAT, DT_FLOAT16, DT_INT16, DT_INT64}},
        {DT_UINT8, {DT_FLOAT16}},
        {DT_INT16, {DT_FLOAT, DT_FLOAT16}},
        {DT_INT64, {DT_FLOAT, DT_INT32}},
        {DT_BF16, {DT_FLOAT, DT_INT32}},
        {DT_INT4, {DT_FLOAT16}}
    };
    auto iter = results.find(input_dtypes[0]);
    GE_WARN_ASSERT(iter != results.end());
    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      GE_WARN_ASSERT(iter->second.size() == 1U);
      expect_output_dtypes.push_back(*(iter->second.begin()));
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(iter->second.find(expect_output_dtypes[0]) != iter->second.end());

    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:55
namespace ge {
REG_OP(Abs)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Abs)
}
namespace ge {
namespace ascir_op {
struct Abs : public ge::op::Abs {
  static constexpr const char *Type = "Abs";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Abs(const char *name) : ge::op::Abs(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:57
namespace ge {
REG_OP(Exp)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Exp)
}
namespace ge {
namespace ascir_op {
struct Exp : public ge::op::Exp {
  static constexpr const char *Type = "Exp";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Exp(const char *name) : ge::op::Exp(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:59
namespace ge {
REG_OP(Sqrt)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Sqrt)
}
namespace ge {
namespace ascir_op {
struct Sqrt : public ge::op::Sqrt {
  static constexpr const char *Type = "Sqrt";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Sqrt(const char *name) : ge::op::Sqrt(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:61
namespace ge {
REG_OP(Rsqrt)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Rsqrt)
}
namespace ge {
namespace ascir_op {
struct Rsqrt : public ge::op::Rsqrt {
  static constexpr const char *Type = "Rsqrt";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Rsqrt(const char *name) : ge::op::Rsqrt(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:63
namespace ge {
REG_OP(Reciprocal)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Reciprocal)
}
namespace ge {
namespace ascir_op {
struct Reciprocal : public ge::op::Reciprocal {
  static constexpr const char *Type = "Reciprocal";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Reciprocal(const char *name) : ge::op::Reciprocal(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:65
namespace ge {
REG_OP(Erf)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Erf)
}
namespace ge {
namespace ascir_op {
struct Erf : public ge::op::Erf {
  static constexpr const char *Type = "Erf";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Erf(const char *name) : ge::op::Erf(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:67
namespace ge {
REG_OP(Sign)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Sign)
}
namespace ge {
namespace ascir_op {
struct Sign : public ge::op::Sign {
  static constexpr const char *Type = "Sign";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Sign(const char *name) : ge::op::Sign(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:69
namespace ge {
REG_OP(Tanh)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Tanh)
}
namespace ge {
namespace ascir_op {
struct Tanh : public ge::op::Tanh {
  static constexpr const char *Type = "Tanh";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Tanh(const char *name) : ge::op::Tanh(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:71
namespace ge {
REG_OP(Isnan)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Isnan)
}
namespace ge {
namespace ascir_op {
struct Isnan : public ge::op::Isnan {
  static constexpr const char *Type = "Isnan";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Isnan(const char *name) : ge::op::Isnan(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:73
namespace ge {
REG_OP(Relu)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Relu)
}
namespace ge {
namespace ascir_op {
struct Relu : public ge::op::Relu {
  static constexpr const char *Type = "Relu";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Relu(const char *name) : ge::op::Relu(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT32};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:75
namespace ge {
REG_OP(Neg)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Neg)
}
namespace ge {
namespace ascir_op {
struct Neg : public ge::op::Neg {
  static constexpr const char *Type = "Neg";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Neg(const char *name) : ge::op::Neg(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:77
namespace ge {
REG_OP(LogicalNot)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(LogicalNot)
}
namespace ge {
namespace ascir_op {
struct LogicalNot : public ge::op::LogicalNot {
  static constexpr const char *Type = "LogicalNot";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline LogicalNot(const char *name) : ge::op::LogicalNot(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:80
namespace ge {
REG_OP(Max)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Max)
}
namespace ge {
namespace ascir_op {
struct Max : public ge::op::Max {
  static constexpr const char *Type = "Max";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Max(const char *name) : ge::op::Max(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:82
namespace ge {
REG_OP(Sum)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Sum)
}
namespace ge {
namespace ascir_op {
struct Sum : public ge::op::Sum {
  static constexpr const char *Type = "Sum";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Sum(const char *name) : ge::op::Sum(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:84
namespace ge {
REG_OP(Min)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Min)
}
namespace ge {
namespace ascir_op {
struct Min : public ge::op::Min {
  static constexpr const char *Type = "Min";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Min(const char *name) : ge::op::Min(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:86
namespace ge {
REG_OP(Mean)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Mean)
}
namespace ge {
namespace ascir_op {
struct Mean : public ge::op::Mean {
  static constexpr const char *Type = "Mean";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Mean(const char *name) : ge::op::Mean(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:88
namespace ge {
REG_OP(Prod)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Prod)
}
namespace ge {
namespace ascir_op {
struct Prod : public ge::op::Prod {
  static constexpr const char *Type = "Prod";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Prod(const char *name) : ge::op::Prod(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:90
namespace ge {
REG_OP(Sigmoid)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Sigmoid)
}
namespace ge {
namespace ascir_op {
struct Sigmoid : public ge::op::Sigmoid {
  static constexpr const char *Type = "Sigmoid";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Sigmoid(const char *name) : ge::op::Sigmoid(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:93
namespace ge {
REG_OP(Add)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Add)
}
namespace ge {
namespace ascir_op {
struct Add : public ge::op::Add {
  static constexpr const char *Type = "Add";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Add(const char *name) : ge::op::Add(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:95
namespace ge {
REG_OP(Sub)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Sub)
}
namespace ge {
namespace ascir_op {
struct Sub : public ge::op::Sub {
  static constexpr const char *Type = "Sub";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Sub(const char *name) : ge::op::Sub(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:97
namespace ge {
REG_OP(Div)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Div)
}
namespace ge {
namespace ascir_op {
struct Div : public ge::op::Div {
  static constexpr const char *Type = "Div";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Div(const char *name) : ge::op::Div(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:99
namespace ge {
REG_OP(Mul)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Mul)
}
namespace ge {
namespace ascir_op {
struct Mul : public ge::op::Mul {
  static constexpr const char *Type = "Mul";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Mul(const char *name) : ge::op::Mul(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:101
namespace ge {
REG_OP(Minimum)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Minimum)
}
namespace ge {
namespace ascir_op {
struct Minimum : public ge::op::Minimum {
  static constexpr const char *Type = "Minimum";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Minimum(const char *name) : ge::op::Minimum(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:103
namespace ge {
REG_OP(Maximum)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Maximum)
}
namespace ge {
namespace ascir_op {
struct Maximum : public ge::op::Maximum {
  static constexpr const char *Type = "Maximum";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Maximum(const char *name) : ge::op::Maximum(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:105
namespace ge {
REG_OP(TrueDiv)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(TrueDiv)
}
namespace ge {
namespace ascir_op {
struct TrueDiv : public ge::op::TrueDiv {
  static constexpr const char *Type = "TrueDiv";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline TrueDiv(const char *name) : ge::op::TrueDiv(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:107
namespace ge {
REG_OP(LogicalOr)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(LogicalOr)
}
namespace ge {
namespace ascir_op {
struct LogicalOr : public ge::op::LogicalOr {
  static constexpr const char *Type = "LogicalOr";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline LogicalOr(const char *name) : ge::op::LogicalOr(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT16, DT_INT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:109
namespace ge {
REG_OP(LogicalAnd)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(LogicalAnd)
}
namespace ge {
namespace ascir_op {
struct LogicalAnd : public ge::op::LogicalAnd {
  static constexpr const char *Type = "LogicalAnd";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline LogicalAnd(const char *name) : ge::op::LogicalAnd(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT16, DT_INT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:111
namespace ge {
REG_OP(Pow)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Pow)
}
namespace ge {
namespace ascir_op {
struct Pow : public ge::op::Pow {
  static constexpr const char *Type = "Pow";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Pow(const char *name) : ge::op::Pow(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT32};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:114
namespace ge {
REG_OP(ClipByValue)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .INPUT(x3, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(ClipByValue)
}
namespace ge {
namespace ascir_op {
struct ClipByValue : public ge::op::ClipByValue {
  static constexpr const char *Type = "ClipByValue";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpInput<2> x3;
  AscOpOutput y;
  inline ClipByValue(const char *name) : ge::op::ClipByValue(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    x3(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 3U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    GE_WARN_ASSERT(input_dtypes[1] == input_dtypes[2]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:117
namespace ge {
REG_OP(Ge)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Ge)
}
namespace ge {
namespace ascir_op {
struct Ge : public ge::op::Ge {
  static constexpr const char *Type = "Ge";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Ge(const char *name) : ge::op::Ge(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:119
namespace ge {
REG_OP(Eq)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Eq)
}
namespace ge {
namespace ascir_op {
struct Eq : public ge::op::Eq {
  static constexpr const char *Type = "Eq";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Eq(const char *name) : ge::op::Eq(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:121
namespace ge {
REG_OP(Ne)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Ne)
}
namespace ge {
namespace ascir_op {
struct Ne : public ge::op::Ne {
  static constexpr const char *Type = "Ne";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Ne(const char *name) : ge::op::Ne(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:123
namespace ge {
REG_OP(Gt)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Gt)
}
namespace ge {
namespace ascir_op {
struct Gt : public ge::op::Gt {
  static constexpr const char *Type = "Gt";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Gt(const char *name) : ge::op::Gt(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:125
namespace ge {
REG_OP(Le)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Le)
}
namespace ge {
namespace ascir_op {
struct Le : public ge::op::Le {
  static constexpr const char *Type = "Le";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Le(const char *name) : ge::op::Le(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:128
namespace ge {
REG_OP(Muls)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Muls)
}
namespace ge {
namespace ascir_op {
struct Muls : public ge::op::Muls {
  static constexpr const char *Type = "Muls";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Muls(const char *name) : ge::op::Muls(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:130
namespace ge {
REG_OP(Concat)
    .DYNAMIC_INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Concat)
}
namespace ge {
namespace ascir_op {
struct Concat : public ge::op::Concat {
  static constexpr const char *Type = "Concat";
  AscNodeAttr &attr;
  AscOpDynamicInput<0> x;
  AscOpOutput y;
  inline Concat(const char *name) : ge::op::Concat(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT8, DT_INT32, DT_UINT8, DT_INT16, DT_UINT16, DT_UINT32, DT_INT64, DT_UINT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:133
namespace ge {
REG_OP(Select)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .INPUT(x3, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Select)
}
namespace ge {
namespace ascir_op {
struct Select : public ge::op::Select {
  static constexpr const char *Type = "Select";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpInput<2> x3;
  AscOpOutput y;
  inline Select(const char *name) : ge::op::Select(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    x3(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 3U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    GE_WARN_ASSERT(input_dtypes[1] == input_dtypes[2]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT16, DT_INT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:135
namespace ge {
REG_OP(Where)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .INPUT(x3, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Where)
}
namespace ge {
namespace ascir_op {
struct Where : public ge::op::Where {
  static constexpr const char *Type = "Where";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpInput<2> x3;
  AscOpOutput y;
  inline Where(const char *name) : ge::op::Where(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    x3(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 3U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    GE_WARN_ASSERT(input_dtypes[0] == input_dtypes[1]);
    GE_WARN_ASSERT(input_dtypes[1] == input_dtypes[2]);
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT16, DT_INT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:137
namespace ge {
REG_OP(ZerosLike)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(ZerosLike)
}
namespace ge {
namespace ascir_op {
struct ZerosLike : public ge::op::ZerosLike {
  static constexpr const char *Type = "ZerosLike";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline ZerosLike(const char *name) : ge::op::ZerosLike(name), attr(AscNodeAttr::Create(*this)),
    x(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 1U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致
    const static std::set<ge::DataType> support_dtypes_of_sym_T = {DT_FLOAT, DT_FLOAT16, DT_INT8, DT_INT32, DT_UINT8, DT_INT16, DT_UINT16, DT_UINT32, DT_INT64, DT_UINT64};
    GE_WARN_ASSERT(support_dtypes_of_sym_T.find(input_dtypes[0]) != support_dtypes_of_sym_T.end());

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      expect_output_dtypes.push_back(input_dtypes[0]);
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    GE_WARN_ASSERT(input_dtypes[0] == expect_output_dtypes[0]);
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:141
namespace ge {
REG_OP(Dropout)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Dropout)
}
namespace ge {
namespace ascir_op {
struct Dropout : public ge::op::Dropout {
  static constexpr const char *Type = "Dropout";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Dropout(const char *name) : ge::op::Dropout(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:143
namespace ge {
REG_OP(FlashSoftmax)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .INPUT(x3, TensorType::ALL())
    .OUTPUT(y1, TensorType::ALL())
    .OUTPUT(y2, TensorType::ALL())
    .OUTPUT(y3, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(FlashSoftmax)
}
namespace ge {
namespace ascir_op {
struct FlashSoftmax : public ge::op::FlashSoftmax {
  static constexpr const char *Type = "FlashSoftmax";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpInput<2> x3;
  AscOpOutput y1;
  AscOpOutput y2;
  AscOpOutput y3;
  inline FlashSoftmax(const char *name) : ge::op::FlashSoftmax(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    x3(this),
    y1(this, 0),
    y2(this, 1),
    y3(this, 2) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 3U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 3U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:147
namespace ge {
REG_OP(TbufData)
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(TbufData)
}
namespace ge {
namespace ascir_op {
struct TbufData : public ge::op::TbufData {
  static constexpr const char *Type = "TbufData";
  AscNodeAttr &attr;
  AscOpOutput y;
  inline TbufData(const char *name, AscGraph &graph) : ge::op::TbufData(name), attr(AscNodeAttr::Create(*this)),
    y(this, 0) {
    graph.AddNode(*this) ;
  }
  inline TbufData(const char *name) : ge::op::TbufData(name), attr(AscNodeAttr::Create(*this)),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 0U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    return SUCCESS;
  };
};
}
}

// Defined at ascir_builtin_ops.cpp:149
namespace ge {
REG_OP(MatMul)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(MatMul)
}
namespace ge {
namespace ascir_op {
struct MatMul : public ge::op::MatMul {
  static constexpr const char *Type = "MatMul";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline MatMul(const char *name) : ge::op::MatMul(name), attr(AscNodeAttr::Create(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
  inline static Status InferDataType(const std::vector<DataType>& input_dtypes,
                                     std::vector<DataType>& expect_output_dtypes) {
    // 校验入参容器的元素个数是否合法
    GE_ASSERT_EQ(input_dtypes.size(), 2U);
    GE_ASSERT_TRUE(expect_output_dtypes.empty() || expect_output_dtypes.size() == 1U);

    // 校验同sym的输入的dtype是否在注册范围内并且一致

    // 输出外部不指定的时候，生成推导的代码
    if (expect_output_dtypes.empty()) {
      return SUCCESS;
    }
    // 输出外部指定，生成校验的代码
    return SUCCESS;
  };
};
}
}

namespace ge {
namespace ascir {
namespace cg {
inline AscOpOutput Data(const char* name, ge::AscGraph &graph, const int64_t &index) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Data>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.ir_attr.SetIndex(index);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput  Data(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::AxisId> &axis_ids, const std::vector<ge::Expression> &repeats, const std::vector<ge::Expression> &strides, const int64_t &index) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Data>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.ir_attr.SetIndex(index);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  *op.y.axis = axis_ids;
  *op.y.repeats = repeats;
  *op.y.strides = strides;

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput ContiguousData(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::Axis> &axes, const int64_t &index) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Data>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.ir_attr.SetIndex(index);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.SetContiguousView(axes);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Data(const char* name, ge::AscGraph &graph) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Data>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput  Data(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::AxisId> &axis_ids, const std::vector<ge::Expression> &repeats, const std::vector<ge::Expression> &strides) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Data>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  *op.y.axis = axis_ids;
  *op.y.repeats = repeats;
  *op.y.strides = strides;

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput ContiguousData(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::Axis> &axes) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Data>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.SetContiguousView(axes);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Scalar(const char* name, ge::AscGraph &graph, const std::string &value) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Scalar>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.ir_attr.SetValue(value);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput  Scalar(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::AxisId> &axis_ids, const std::vector<ge::Expression> &repeats, const std::vector<ge::Expression> &strides, const std::string &value) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Scalar>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.ir_attr.SetValue(value);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  *op.y.axis = axis_ids;
  *op.y.repeats = repeats;
  *op.y.strides = strides;

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput ContiguousScalar(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::Axis> &axes, const std::string &value) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Scalar>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.ir_attr.SetValue(value);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.SetContiguousView(axes);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Scalar(const char* name, ge::AscGraph &graph) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Scalar>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput  Scalar(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::AxisId> &axis_ids, const std::vector<ge::Expression> &repeats, const std::vector<ge::Expression> &strides) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Scalar>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  *op.y.axis = axis_ids;
  *op.y.repeats = repeats;
  *op.y.strides = strides;

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput ContiguousScalar(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::Axis> &axes) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Scalar>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.SetContiguousView(axes);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput IndexExpr(const char* name, ge::AscGraph &graph, const int64_t &expr) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::IndexExpr>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.ir_attr.SetExpr(expr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput  IndexExpr(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::AxisId> &axis_ids, const std::vector<ge::Expression> &repeats, const std::vector<ge::Expression> &strides, const int64_t &expr) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::IndexExpr>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.ir_attr.SetExpr(expr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  *op.y.axis = axis_ids;
  *op.y.repeats = repeats;
  *op.y.strides = strides;

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput ContiguousIndexExpr(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::Axis> &axes, const int64_t &expr) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::IndexExpr>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.ir_attr.SetExpr(expr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.SetContiguousView(axes);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput IndexExpr(const char* name, ge::AscGraph &graph) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::IndexExpr>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput  IndexExpr(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::AxisId> &axis_ids, const std::vector<ge::Expression> &repeats, const std::vector<ge::Expression> &strides) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::IndexExpr>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  *op.y.axis = axis_ids;
  *op.y.repeats = repeats;
  *op.y.strides = strides;

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput ContiguousIndexExpr(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::Axis> &axes) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::IndexExpr>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.SetContiguousView(axes);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Output(const char* name, const ge::AscOpOutput &x_in, const int64_t &index) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Output>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.ir_attr.SetIndex(index);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Output(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Output>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Workspace(const char* name, ge::AscGraph &graph) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Workspace>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput  Workspace(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::AxisId> &axis_ids, const std::vector<ge::Expression> &repeats, const std::vector<ge::Expression> &strides) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Workspace>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  *op.y.axis = axis_ids;
  *op.y.repeats = repeats;
  *op.y.strides = strides;

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput ContiguousWorkspace(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::Axis> &axes) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Workspace>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.SetContiguousView(axes);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Load(const char* name, const ge::AscOpOutput &x_in, const std::string &offset) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Load>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.ir_attr.SetOffset(offset);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Load(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Load>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Store(const char* name, const ge::AscOpOutput &x_in, const std::string &offset) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Store>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.ir_attr.SetOffset(offset);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline void Store(const char *name, const ge::AscOpOutput &ub_in, ge::AscOpOutput &gm_output, const std::string &offset) {
  auto store_out = Store(name, ub_in, offset);
  auto &gm_producer = const_cast<Operator &>(gm_output.GetOwnerOp());
  auto &store_op = const_cast<Operator &>(store_out.GetOwnerOp());
  gm_producer.SetInput(0U, store_op, 0U);
  AddEdgeForNode(store_op, 0U, gm_producer, 0U);
  auto *gm_producer_attr = CodeGenUtils::GetOwnerOpAscAttr(gm_producer);
  gm_producer_attr->sched.exec_order = CodeGenUtils::GenNextExecId(store_op);
}
inline AscOpOutput Store(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Store>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline void Store(const char *name, const ge::AscOpOutput &ub_in, ge::AscOpOutput &gm_output) {
  auto store_out = Store(name, ub_in);
  auto &gm_producer = const_cast<Operator &>(gm_output.GetOwnerOp());
  auto &store_op = const_cast<Operator &>(store_out.GetOwnerOp());
  gm_producer.SetInput(0U, store_op, 0U);
  AddEdgeForNode(store_op, 0U, gm_producer, 0U);
  auto *gm_producer_attr = CodeGenUtils::GetOwnerOpAscAttr(gm_producer);
  gm_producer_attr->sched.exec_order = CodeGenUtils::GenNextExecId(store_op);
}
inline AscOpOutput Broadcast(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Broadcast>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Nop(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Nop>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Cast(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Cast>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Abs(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Abs>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Exp(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Exp>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Sqrt(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Sqrt>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Rsqrt(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Rsqrt>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Reciprocal(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Reciprocal>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Erf(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Erf>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Sign(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Sign>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Tanh(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Tanh>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Isnan(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Isnan>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Relu(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Relu>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Neg(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Neg>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput LogicalNot(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::LogicalNot>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Max(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Max>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Sum(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Sum>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Min(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Min>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Mean(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Mean>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Prod(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Prod>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Sigmoid(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Sigmoid>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Add(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Add>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Sub(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Sub>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Div(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Div>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Mul(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Mul>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Minimum(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Minimum>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Maximum(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Maximum>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput TrueDiv(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::TrueDiv>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput LogicalOr(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::LogicalOr>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput LogicalAnd(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::LogicalAnd>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Pow(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Pow>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput ClipByValue(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in, const ge::AscOpOutput &x3_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::ClipByValue>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;
  op.x3 = x3_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Ge(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Ge>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Eq(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Eq>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Ne(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Ne>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Gt(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Gt>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Le(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Le>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Muls(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Muls>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);
  // set tmp view to store input view and apply view transform
  View x_tmp = {*x_in.axis, *x_in.repeats, *x_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y.GetOwnerOp())->trans_info_road;
  auto y_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y_in_api_sched_axis, op.attr.sched.axis, std::move(x_tmp)).second;
    std::tie(*op.y.axis, *op.y.repeats, *op.y.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Concat(const char* name) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Concat>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);


  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Select(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in, const ge::AscOpOutput &x3_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Select>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;
  op.x3 = x3_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Where(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in, const ge::AscOpOutput &x3_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Where>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;
  op.x3 = x3_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput ZerosLike(const char* name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::ZerosLike>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput Dropout(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Dropout>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline std::tuple<AscOpOutput, AscOpOutput, AscOpOutput> FlashSoftmax(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in, const ge::AscOpOutput &x3_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::FlashSoftmax>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;
  op.x3 = x3_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y1.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y2.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y3.dtype = static_cast<ge::DataType>(x1_in.dtype);

  op.y1.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y2.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y3.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y1));
  THROW(PadOutputViewToSched(op.y2));
  THROW(PadOutputViewToSched(op.y3));
  *op.y1.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y1.axis, op.attr.sched.loop_axis);
  *op.y2.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y2.axis, op.attr.sched.loop_axis);
  *op.y3.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y3.axis, op.attr.sched.loop_axis);

  return std::make_tuple(op.y1 ,op.y2 ,op.y3);
}
inline AscOpOutput TbufData(const char* name, ge::AscGraph &graph) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::TbufData>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput  TbufData(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::AxisId> &axis_ids, const std::vector<ge::Expression> &repeats, const std::vector<ge::Expression> &strides) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::TbufData>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  *op.y.axis = axis_ids;
  *op.y.repeats = repeats;
  *op.y.strides = strides;

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput ContiguousTbufData(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::Axis> &axes) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::TbufData>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.SetContiguousView(axes);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline AscOpOutput MatMul(const char* name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::MatMul>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
}
}
}

#endif  // ASCIR_OPS_ASCIR_OPS_H_
