/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "flow_func/ascend_string.h"

namespace FlowFunc {
class AscendStringSTest : public testing::Test {
protected:
    virtual void SetUp()
    {
    }

    virtual void TearDown()
    {
    }
};

TEST_F(AscendStringSTest, string_equal)
{
    AscendString srcStr("abc");
    AscendString targetStr("abc");
    AscendString emptyStr1;
    AscendString emptyStr2;
    EXPECT_EQ(emptyStr1 == emptyStr2, true);
    EXPECT_EQ(srcStr == emptyStr2, false);
    EXPECT_EQ(emptyStr2 == srcStr, false);
    EXPECT_EQ(srcStr == targetStr, true);
}

TEST_F(AscendStringSTest, string_not_equal)
{
    AscendString srcStr("abc");
    AscendString targetStr("def");
    AscendString emptyStr1;
    AscendString emptyStr2;
    EXPECT_NE(emptyStr1, srcStr);
    EXPECT_NE(srcStr, emptyStr1);
    EXPECT_NE(srcStr, targetStr);
    EXPECT_EQ(emptyStr1 != srcStr, true);
    EXPECT_EQ(srcStr != emptyStr1, true);
    EXPECT_EQ(targetStr != srcStr, true);
    EXPECT_EQ(emptyStr1 != emptyStr2, false);
}

TEST_F(AscendStringSTest, string_large_than)
{
    AscendString srcStr("abc");
    AscendString targetStr("aaa");
    AscendString emptyStr1;
    AscendString emptyStr2;
    EXPECT_EQ(emptyStr1 > emptyStr2, false);
    EXPECT_EQ(emptyStr1 < emptyStr2, false);
    EXPECT_EQ(srcStr > emptyStr1, true);
    EXPECT_EQ(emptyStr1 > srcStr, false);
    EXPECT_EQ(emptyStr1 < srcStr, true);
    EXPECT_EQ(srcStr < emptyStr1, false);
    EXPECT_EQ(srcStr < targetStr, false);
}

TEST_F(AscendStringSTest, string_large_equal_than)
{
    AscendString srcStr("abc");
    AscendString targetStr("abc");
    AscendString emptyStr1;
    AscendString emptyStr2;
    EXPECT_EQ(emptyStr1 >= emptyStr2, true);
    EXPECT_EQ(emptyStr1 <= emptyStr2, true);
    EXPECT_EQ(srcStr >= emptyStr1, true);
    EXPECT_EQ(emptyStr1 >= srcStr, false);
    EXPECT_EQ(emptyStr1 <= srcStr, true);
    EXPECT_EQ(srcStr <= emptyStr1, false);
    EXPECT_EQ(srcStr <= targetStr, true);
    EXPECT_EQ(srcStr >= targetStr, true);
}

TEST_F(AscendStringSTest, with_length) {
    size_t trunk_size = strlen("strcmp");
    AscendString strcmp1("strcmp1", trunk_size);
    AscendString strcmp2("strcmp2", trunk_size);
    AscendString strcmp3("strcmp1");
    ASSERT_EQ(strcmp1.GetLength(), trunk_size);
    ASSERT_EQ(strcmp2.GetLength(), trunk_size);
    ASSERT_GT(strcmp3.GetLength(), trunk_size);
    ASSERT_TRUE(strcmp1 == strcmp2);
    ASSERT_FALSE(strcmp1 == strcmp3);
}

TEST_F(AscendStringSTest, null_size) {
    AscendString strcmp1(nullptr, 1);
    ASSERT_EQ(strcmp1.GetLength(), 0);
}

TEST_F(AscendStringSTest, with_terminal) {
    std::string with_terminal_str("abc\0def", 7);
    AscendString with_terminal("abc\0def", 7);
    AscendString without_terminal("abc\0def");
    ASSERT_EQ(with_terminal.GetLength(), with_terminal_str.length());
    ASSERT_GT(with_terminal.GetLength(), without_terminal.GetLength());
    std::string re_build_str(with_terminal.GetString(), with_terminal.GetLength());
    ASSERT_EQ(re_build_str, with_terminal_str);
}
}