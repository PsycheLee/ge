/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include <fstream>
#include "gtest/gtest.h"
#include "mockcpp/mockcpp.hpp"

#define private public

#include "execute/memory_statistic_manager.h"

#undef private

#include "common/scope_guard.h"

namespace FlowFunc {
class MemoryStatisticManagerUTest : public testing::Test {
protected:
    virtual void SetUp()
    {
        ResetStatistic();
    }

    virtual void TearDown()
    {
        ResetStatistic();
        GlobalMockObject::verify();
    }

    void ResetStatistic()
    {
        auto &instance = MemoryStatisticManager::Instance();
        instance.Finalize();
        instance.rss_avg_ = 0;
        instance.rss_hwm_ = 0;
        instance.rss_statistic_count_ = 0;

        instance.xsmem_avg_ = 0;
        instance.xsmem_hwm_ = 0;
        instance.xsmem_statistic_count_ = 0;
    }
};

TEST_F(MemoryStatisticManagerUTest, StatisticRss)
{
    MemoryStatisticManager::Instance().process_status_file_name_ =
        MemoryStatisticManager::Instance().GetProcessStatusFile();
    MemoryStatisticManager::Instance().StatisticRss();
    EXPECT_EQ(MemoryStatisticManager::Instance().rss_statistic_count_, 1);
    EXPECT_EQ(MemoryStatisticManager::Instance().rss_hwm_,
        static_cast<int64_t>(MemoryStatisticManager::Instance().rss_avg_));
    MemoryStatisticManager::Instance().StatisticRss();
    EXPECT_EQ(MemoryStatisticManager::Instance().rss_statistic_count_, 2);
    EXPECT_GE(MemoryStatisticManager::Instance().rss_hwm_,
        static_cast<int64_t>(MemoryStatisticManager::Instance().rss_avg_));
}

TEST_F(MemoryStatisticManagerUTest, StatisticRss_file_not_exist)
{
    MemoryStatisticManager::Instance().process_status_file_name_ = "/test/xxxx/not_exits_statistic_file_name";
    MemoryStatisticManager::Instance().StatisticRss();
    EXPECT_EQ(MemoryStatisticManager::Instance().rss_statistic_count_, 0);
}

TEST_F(MemoryStatisticManagerUTest, StatisticRss_avoid_division_by_zero)
{
    MemoryStatisticManager::Instance().process_status_file_name_ =
        MemoryStatisticManager::Instance().GetProcessStatusFile();
    MemoryStatisticManager::Instance().rss_statistic_count_ = UINT32_MAX;
    MemoryStatisticManager::Instance().StatisticRss();
    EXPECT_EQ(MemoryStatisticManager::Instance().rss_statistic_count_, 1);
    EXPECT_EQ(MemoryStatisticManager::Instance().rss_hwm_,
        static_cast<int64_t>(MemoryStatisticManager::Instance().rss_avg_));
}

TEST_F(MemoryStatisticManagerUTest, testReadXsmem)
{
    std::string mockSummaryFile = std::string("./test_summary_") + std::to_string(getpid());
    {
        std::ofstream outFile(mockSummaryFile);
        outFile << "task pid 555010 pool cnt 1\n" <<
                "pool id(name): alloc_size real_size\n" <<
                "2(DM_QS_GROUP_555010_18446604357349956096) 73276925 73276928 262569984\n" <<
                "summary: 73276925 73276928";
    }
    ScopeGuard gd([&mockSummaryFile]() { remove(mockSummaryFile.c_str()); });
    MemoryStatisticManager::Instance().xsmem_group_name_ = "DM_QS_GROUP_555010";
    MemoryStatisticManager::Instance().xsmem_summary_file_name_ = mockSummaryFile;
    uint64_t xsmem = 0;
    uint64_t xsmemPeakSize = 0;
    EXPECT_TRUE(MemoryStatisticManager::Instance().ReadXsmemValue(xsmem, xsmemPeakSize));
    EXPECT_EQ(xsmem, 73276928);
    EXPECT_EQ(xsmemPeakSize, 262569984);
}

TEST_F(MemoryStatisticManagerUTest, testReadXsmem_not_exist)
{
    std::string mockSummaryFile = "./test_summary_not_exist";
    MemoryStatisticManager::Instance().xsmem_group_name_ = "DM_QS_GROUP_555010";
    MemoryStatisticManager::Instance().xsmem_summary_file_name_ = mockSummaryFile;
    uint64_t xsmem = 0;
    uint64_t xsmemPeakSize = 0;
    EXPECT_FALSE(MemoryStatisticManager::Instance().ReadXsmemValue(xsmem, xsmemPeakSize));
}

TEST_F(MemoryStatisticManagerUTest, testReadXsmem_format_error_no_group)
{
    std::string mockSummaryFile = std::string("./test_summary_") + std::to_string(getpid());
    {
        std::ofstream outFile(mockSummaryFile);
        outFile << "task pid 555010 pool cnt 1\n" <<
                "pool id(name): alloc_size real_size\n" <<
                "2(DM_QS_GROUP_11111_18446604357349956096) 73276925 73276928\n";
    }
    ScopeGuard gd([&mockSummaryFile]() { remove(mockSummaryFile.c_str()); });
    MemoryStatisticManager::Instance().xsmem_group_name_ = "DM_QS_GROUP_555010";
    MemoryStatisticManager::Instance().xsmem_summary_file_name_ = mockSummaryFile;
    uint64_t xsmem = 0;
    uint64_t xsmemPeakSize = 0;
    EXPECT_FALSE(MemoryStatisticManager::Instance().ReadXsmemValue(xsmem, xsmemPeakSize));
}

TEST_F(MemoryStatisticManagerUTest, testReadXsmem_format_error_summary)
{
    std::string mockSummaryFile = std::string("./test_summary_") + std::to_string(getpid());
    {
        std::ofstream outFile(mockSummaryFile);
        outFile << "task pid 555010 pool cnt 1\n" <<
                "pool id(name): alloc_size real_size\n" <<
                "2(DM_QS_GROUP_555010_18446604357349956096) 73276925 \n" <<
                "summary: 73276925 ";
    }
    ScopeGuard gd([&mockSummaryFile]() { remove(mockSummaryFile.c_str()); });
    MemoryStatisticManager::Instance().xsmem_group_name_ = "DM_QS_GROUP_555010";
    MemoryStatisticManager::Instance().xsmem_summary_file_name_ = mockSummaryFile;
    uint64_t xsmem = 0;
    uint64_t xsmemPeakSize = 0;
    EXPECT_FALSE(MemoryStatisticManager::Instance().ReadXsmemValue(xsmem, xsmemPeakSize));
}

TEST_F(MemoryStatisticManagerUTest, testReadXsmem_ignore_zero)
{
    std::string mockSummaryFile = std::string("./test_summary_") + std::to_string(getpid());
    {
        std::ofstream outFile(mockSummaryFile);
        outFile << "task pid 555010 pool cnt 1\n" <<
                "pool id(name): alloc_size real_size\n" <<
                "2(DM_QS_GROUP_555010_18446604357349956096) 73276925 0\n" <<
                "summary: 0 0";
    }
    ScopeGuard gd([&mockSummaryFile]() { remove(mockSummaryFile.c_str()); });
    MemoryStatisticManager::Instance().xsmem_group_name_ = "DM_QS_GROUP_555010";
    MemoryStatisticManager::Instance().xsmem_summary_file_name_ = mockSummaryFile;
    uint64_t xsmem = 0;
    uint64_t xsmemPeakSize = 0;
    EXPECT_FALSE(MemoryStatisticManager::Instance().ReadXsmemValue(xsmem, xsmemPeakSize));
}

TEST_F(MemoryStatisticManagerUTest, testReadXsmem_ignore_other_group)
{
    std::string mockSummaryFile = std::string("./test_summary_") + std::to_string(getpid());
    {
        std::ofstream outFile(mockSummaryFile);
        outFile << "task pid 555010 pool cnt 1\n" <<
                "pool id(name): alloc_size real_size\n" <<
                "2(DM_QS_GROUP_11111_18446604357349956096) 1023 1024 2048\n" <<
                "2(DM_QS_GROUP_22222_18446604357349956096) 2043 2048 3072\n" <<
                "2(DM_QS_GROUP_33333_18446604357349956096) 4090 4096 4096\n" <<
                "summary: 0 0";
    }
    ScopeGuard gd([&mockSummaryFile]() { remove(mockSummaryFile.c_str()); });
    MemoryStatisticManager::Instance().xsmem_group_name_ = "DM_QS_GROUP_22222";
    MemoryStatisticManager::Instance().xsmem_summary_file_name_ = mockSummaryFile;
    uint64_t xsmem = 0;
    uint64_t xsmemPeakSize = 0;
    EXPECT_TRUE(MemoryStatisticManager::Instance().ReadXsmemValue(xsmem, xsmemPeakSize));
    EXPECT_EQ(xsmem, 2048);
    EXPECT_EQ(xsmemPeakSize, 3072);
}

TEST_F(MemoryStatisticManagerUTest, StatisticXsmem)
{
    std::string mockSummaryFile0 = std::string("./test_summary0_") + std::to_string(getpid());
    std::string mockSummaryFile1 = std::string("./test_summary1_") + std::to_string(getpid());
    std::string mockSummaryFile2 = std::string("./test_summary2_") + std::to_string(getpid());
    std::string mockSummaryFile3 = std::string("./test_summary3_") + std::to_string(getpid());
    {
        std::ofstream outFile0(mockSummaryFile0);
        outFile0 << "task pid 555010 pool cnt 1\n" <<
                 "pool id(name): alloc_size real_size\n" <<
                 "2(DM_QS_GROUP_555010_18446604357349956096) 0 0 0\n" <<
                 "summary: 0 0";
        std::ofstream outFile1(mockSummaryFile1);
        outFile1 << "task pid 555010 pool cnt 1\n" <<
                 "pool id(name): alloc_size real_size\n" <<
                 "2(DM_QS_GROUP_555010_18446604357349956096) 100 150 150\n" <<
                 "summary: 100 150";
        std::ofstream outFile2(mockSummaryFile2);
        outFile2 << "task pid 555010 pool cnt 1\n" <<
                 "pool id(name): alloc_size real_size\n" <<
                 "2(DM_QS_GROUP_555010_18446604357349956096) 200 300 300\n" <<
                 "summary: 200 300";
        std::ofstream outFile3(mockSummaryFile3);
        outFile3 << "task pid 555010 pool cnt 1\n" <<
                 "pool id(name): alloc_size real_size\n" <<
                 "2(DM_QS_GROUP_555010_18446604357349956096) 100 150 150\n" <<
                 "summary: 100 150";
    }
    ScopeGuard gd([&mockSummaryFile0, &mockSummaryFile1, &mockSummaryFile2, &mockSummaryFile3]() {
        remove(mockSummaryFile0.c_str());
        remove(mockSummaryFile1.c_str());
        remove(mockSummaryFile2.c_str());
        remove(mockSummaryFile3.c_str());
    });

    MemoryStatisticManager::Instance().xsmem_group_name_ = "DM_QS_GROUP_555010";
    MemoryStatisticManager::Instance().xsmem_summary_file_name_ = mockSummaryFile0;
    MemoryStatisticManager::Instance().StatisticXsmem();
    MemoryStatisticManager::Instance().xsmem_summary_file_name_ = mockSummaryFile1;
    MemoryStatisticManager::Instance().StatisticXsmem();
    MemoryStatisticManager::Instance().xsmem_summary_file_name_ = mockSummaryFile2;
    MemoryStatisticManager::Instance().StatisticXsmem();
    MemoryStatisticManager::Instance().xsmem_summary_file_name_ = mockSummaryFile3;
    MemoryStatisticManager::Instance().StatisticXsmem();
    // value 0 is ignore
    EXPECT_EQ(MemoryStatisticManager::Instance().xsmem_statistic_count_, 3);
    EXPECT_EQ(MemoryStatisticManager::Instance().xsmem_hwm_, 300);
    EXPECT_EQ(static_cast<int64_t>(MemoryStatisticManager::Instance().xsmem_avg_), (150 + 300 + 150) / 3);
}

TEST_F(MemoryStatisticManagerUTest, StatisticXsmem_avoid_division_by_zero)
{
    std::string mockSummaryFile = std::string("./test_summary0_") + std::to_string(getpid());
    {
        std::ofstream outFile(mockSummaryFile);
        outFile << "task pid 555010 pool cnt 1\n" <<
                "pool id(name): alloc_size real_size\n" <<
                "2(DM_QS_GROUP_555010_18446604357349956096) 100 200\n" <<
                "summary: 100 200";
    }
    ScopeGuard gd([&mockSummaryFile]() {
        remove(mockSummaryFile.c_str());
    });
    MemoryStatisticManager::Instance().xsmem_statistic_count_ = UINT32_MAX;
    MemoryStatisticManager::Instance().xsmem_group_name_ = "DM_QS_GROUP_555010";
    MemoryStatisticManager::Instance().xsmem_summary_file_name_ = mockSummaryFile;
    MemoryStatisticManager::Instance().StatisticXsmem();
    EXPECT_EQ(MemoryStatisticManager::Instance().xsmem_statistic_count_, 1);
    EXPECT_EQ(MemoryStatisticManager::Instance().xsmem_hwm_, 200);
    EXPECT_EQ(static_cast<int64_t>(MemoryStatisticManager::Instance().xsmem_avg_), 200);
}
}