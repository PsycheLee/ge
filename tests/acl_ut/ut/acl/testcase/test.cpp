#include <gtest/gtest.h>
#include <gmock/gmock.h>

int main(int argc, char **argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    // 屏蔽 MOCK WARNING, 部分未调用的接口没有设置 EXPECT_CALL
    ::testing::FLAGS_gmock_verbose = "error";
    return RUN_ALL_TESTS();
}
