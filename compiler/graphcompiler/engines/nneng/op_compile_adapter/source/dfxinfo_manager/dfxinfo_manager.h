/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2023. All rights reserved.
 * Description: dfxinfo_manager.h
 */
#ifndef TEFUSION_DXF_INFO_MANAGER_H
#define TEFUSION_DXF_INFO_MANAGER_H

#include <memory>
#include <unordered_map>
#include <array>
#include <vector>
#include <mutex>

namespace te {
namespace fusion {
enum class StatisticsType {
    DISK_CACHE = 0,
    ONLINE_COMPILE,
    BINARY_REUSE,
    BOTTOM
};

enum class RecordEventType {
    MATCH = 0,
    REUSE_SUCC,
    REUSE_FAIL,
    RESUE_CHECK_FAIL,
    COPY,
    COPY_SUCC,
    COPY_FAIL,
    JSON_INVALID,
    UPDATE_ACCESS_FAIL,
    FILE_LOCK_FAIL,
    CACHE_NOT_EXIST,
    SHA256_FAIL,
    SIMKEY_MISMATCH,
    STATICKEY_MISMATCH,
    OM_MISMATCH,
    VERSION_MISMATCH,
    TASK_SUBMIT,
    TASK_SUCC,
    TASK_FAIL,
    BOTTOM
};

using StatisticsRecorder = std::array<uint64_t, static_cast<size_t>(RecordEventType::BOTTOM)>;

class DfxInfoManager {
public:
    static DfxInfoManager &Instance()
    {
        static DfxInfoManager instance;
        return instance;
    }
    DfxInfoManager() : isInit_(false) {}
    ~DfxInfoManager() = default;
    void Initialize();
    void Finalize();
    void RecordStatistics(const StatisticsType statType, const RecordEventType recordType);
    void GetStatisticsMsgs(std::vector<std::string> &statisticsMsg) const;
private:
    void ResetStatisticsRecorders();
    static void AddStatisticsMsgOfOneRecorder(const StatisticsType statisticsType,
                                              const StatisticsRecorder &statisticsRecorder,
                                              std::vector<std::string> &statisticsMsg);
private:
    bool isInit_;
    std::array<StatisticsRecorder, static_cast<size_t>(StatisticsType::BOTTOM)> statisticsRecorders_;
    mutable std::mutex statisticsMutex_;
};
}  // namespace fusion
}  // namespace te
#endif