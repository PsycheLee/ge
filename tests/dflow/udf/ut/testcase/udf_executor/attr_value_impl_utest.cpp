/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "model/attr_value_impl.h"

namespace FlowFunc {
class AttrValueImplUTest : public testing::Test {
protected:
    virtual void SetUp()
    {
    }

    virtual void TearDown()
    {
    }
};

TEST_F(AttrValueImplUTest, get_float_success)
{
    ff::udf::AttrValue protoAttr;
    protoAttr.set_f(1.0f);
    AttrValueImpl impl(protoAttr);
    float floatVal;
    auto ret = impl.GetVal(floatVal);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_FLOAT_EQ(floatVal, 1.0f);
}

TEST_F(AttrValueImplUTest, get_float_failed)
{
    ff::udf::AttrValue protoAttr;
    protoAttr.set_i(1);
    AttrValueImpl impl(protoAttr);
    float floatVal;
    auto ret = impl.GetVal(floatVal);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_ATTR_TYPE_MISMATCH);
}

TEST_F(AttrValueImplUTest, get_int_success)
{
    ff::udf::AttrValue protoAttr;
    protoAttr.set_i(1024);
    AttrValueImpl impl(protoAttr);
    int64_t intVal;
    auto ret = impl.GetVal(intVal);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(intVal, 1024);
}

TEST_F(AttrValueImplUTest, get_int_failed)
{
    ff::udf::AttrValue protoAttr;
    protoAttr.set_f(1.0f);
    AttrValueImpl impl(protoAttr);
    int64_t intVal;
    auto ret = impl.GetVal(intVal);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_ATTR_TYPE_MISMATCH);
}

TEST_F(AttrValueImplUTest, get_bool_success)
{
    ff::udf::AttrValue protoAttr;
    protoAttr.set_b(true);
    AttrValueImpl impl(protoAttr);
    bool boolVal;
    auto ret = impl.GetVal(boolVal);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_TRUE(boolVal);
}

TEST_F(AttrValueImplUTest, get_bool_failed)
{
    ff::udf::AttrValue protoAttr;
    protoAttr.set_f(1.0f);
    AttrValueImpl impl(protoAttr);
    bool boolVal;
    auto ret = impl.GetVal(boolVal);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_ATTR_TYPE_MISMATCH);
}

TEST_F(AttrValueImplUTest, get_string_success)
{
    ff::udf::AttrValue protoAttr;
    AscendString val = "ssssssssss";
    protoAttr.set_s(val.GetString());
    AttrValueImpl impl(protoAttr);
    AscendString strVal;
    auto ret = impl.GetVal(strVal);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(strVal, val);
}

TEST_F(AttrValueImplUTest, get_string_with_len_success)
{
    ff::udf::AttrValue protoAttr;
    std::string with_terminal_str("abc\0def", 7);
    AscendString with_terminal("abc\0def", 7);
    protoAttr.set_s(with_terminal_str);
    AttrValueImpl impl(protoAttr);
    AscendString strVal;
    auto ret = impl.GetVal(strVal);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(strVal, with_terminal);
    EXPECT_EQ(strVal.GetLength(), 7);
}

TEST_F(AttrValueImplUTest, get_string_failed)
{
    ff::udf::AttrValue protoAttr;
    protoAttr.set_f(1.0f);
    AttrValueImpl impl(protoAttr);
    AscendString strVal;
    auto ret = impl.GetVal(strVal);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_ATTR_TYPE_MISMATCH);
}

TEST_F(AttrValueImplUTest, get_type_success)
{
    ff::udf::AttrValue protoAttr;
    TensorDataType type = TensorDataType::DT_DOUBLE;
    protoAttr.set_type(static_cast<int32_t>(type));
    AttrValueImpl impl(protoAttr);
    TensorDataType typeVal;
    auto ret = impl.GetVal(typeVal);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(typeVal, type);
}

TEST_F(AttrValueImplUTest, get_type_failed)
{
    ff::udf::AttrValue protoAttr;
    protoAttr.set_f(1.0f);
    AttrValueImpl impl(protoAttr);
    TensorDataType typeVal;
    auto ret = impl.GetVal(typeVal);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_ATTR_TYPE_MISMATCH);
}

TEST_F(AttrValueImplUTest, get_type_list_success)
{
    ff::udf::AttrValue protoAttr;
    auto array = protoAttr.mutable_array();
    array->add_type(static_cast<int32_t>(TensorDataType::DT_DOUBLE));
    array->add_type(static_cast<int32_t>(TensorDataType::DT_INT64));
    AttrValueImpl impl(protoAttr);
    std::vector<TensorDataType> listTypeVal;
    auto ret = impl.GetVal(listTypeVal);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    std::vector<TensorDataType> expectList = {TensorDataType::DT_DOUBLE, TensorDataType::DT_INT64};
    EXPECT_EQ(listTypeVal, expectList);
}

TEST_F(AttrValueImplUTest, get_type_list_failed)
{
    ff::udf::AttrValue protoAttr;
    AttrValueImpl impl(protoAttr);
    std::vector<TensorDataType> listTypeVal;
    auto ret = impl.GetVal(listTypeVal);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_ATTR_TYPE_MISMATCH);
}

TEST_F(AttrValueImplUTest, get_string_list_success)
{
    std::vector<AscendString> expectStr = {"111", "222", "333"};
    ff::udf::AttrValue protoAttr;
    auto array = protoAttr.mutable_array();
    for (auto &s:expectStr) {
        array->add_s(s.GetString());
    }
    AttrValueImpl impl(protoAttr);
    std::vector<AscendString> listStrVal;
    auto ret = impl.GetVal(listStrVal);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(listStrVal, expectStr);
}

TEST_F(AttrValueImplUTest, get_string_list_failed)
{
    ff::udf::AttrValue protoAttr;
    AttrValueImpl impl(protoAttr);
    std::vector<AscendString> listStrVal;
    auto ret = impl.GetVal(listStrVal);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_ATTR_TYPE_MISMATCH);
}

TEST_F(AttrValueImplUTest, get_float_list_success)
{
    std::vector<float> expectFloatList = {1.0f, 2.0f, 3.0f};
    ff::udf::AttrValue protoAttr;
    auto array = protoAttr.mutable_array();
    for (auto &f:expectFloatList) {
        array->add_f(f);
    }
    AttrValueImpl impl(protoAttr);
    std::vector<float> listFloatVal;
    auto ret = impl.GetVal(listFloatVal);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(listFloatVal, expectFloatList);
}

TEST_F(AttrValueImplUTest, get_float_list_failed)
{
    ff::udf::AttrValue protoAttr;
    AttrValueImpl impl(protoAttr);
    std::vector<float> listFloatVal;
    auto ret = impl.GetVal(listFloatVal);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_ATTR_TYPE_MISMATCH);
}

TEST_F(AttrValueImplUTest, get_int_list_success)
{
    std::vector<int64_t> expectIntList = {1, 2, 3};
    ff::udf::AttrValue protoAttr;
    auto array = protoAttr.mutable_array();
    for (auto &i:expectIntList) {
        array->add_i(i);
    }
    AttrValueImpl impl(protoAttr);
    std::vector<int64_t> listIntVal;
    auto ret = impl.GetVal(listIntVal);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(listIntVal, expectIntList);
}

TEST_F(AttrValueImplUTest, get_int_list_failed)
{
    ff::udf::AttrValue protoAttr;
    AttrValueImpl impl(protoAttr);
    std::vector<int64_t> listIntVal;
    auto ret = impl.GetVal(listIntVal);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_ATTR_TYPE_MISMATCH);
}

TEST_F(AttrValueImplUTest, get_bool_list_success)
{
    std::vector<bool> expectBoolList = {true, false, true};
    ff::udf::AttrValue protoAttr;
    auto array = protoAttr.mutable_array();
    for (auto b:expectBoolList) {
        array->add_b(b);
    }
    AttrValueImpl impl(protoAttr);
    std::vector<bool> listBoolVal;
    auto ret = impl.GetVal(listBoolVal);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(listBoolVal, expectBoolList);
}

TEST_F(AttrValueImplUTest, get_bool_list_failed)
{
    ff::udf::AttrValue protoAttr;
    AttrValueImpl impl(protoAttr);
    std::vector<bool> listBoolVal;
    auto ret = impl.GetVal(listBoolVal);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_ATTR_TYPE_MISMATCH);
}

TEST_F(AttrValueImplUTest, get_list_list_int_success)
{
    std::vector<std::vector<int64_t>> expectList = {{1, 2, 3},
                                                    {4, 5, 6}};
    ff::udf::AttrValue protoAttr;
    auto list_list = protoAttr.mutable_list_list_i();
    for (auto &list_i:expectList) {
        auto proto_list_i = list_list->add_list_i();
        for (auto i:list_i) {
            proto_list_i->add_i(i);
        }
    }
    AttrValueImpl impl(protoAttr);
    std::vector<std::vector<int64_t>> listListVal;
    auto ret = impl.GetVal(listListVal);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(listListVal, expectList);
}

TEST_F(AttrValueImplUTest, get_list_list_int_failed)
{
    ff::udf::AttrValue protoAttr;
    AttrValueImpl impl(protoAttr);
    std::vector<std::vector<int64_t>> listListVal;
    auto ret = impl.GetVal(listListVal);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_ATTR_TYPE_MISMATCH);
}
}