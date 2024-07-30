/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_COMMON_PROFILING_PROFILING_MANAGER_H_
#define GE_COMMON_PROFILING_PROFILING_MANAGER_H_

#include <mutex>
#include <map>
#include <string>
#include <vector>
#include <atomic>
#include "securec.h"
#include "mmpa/mmpa_api.h"
#include "graph/op_desc.h"
#include "framework/common/ge_inner_error_codes.h"
#include "framework/common/ge_types.h"
#include "external/register/register_types.h"
#include "runtime/stream.h"
#include "toolchain/prof_api.h"
#include "toolchain/prof_common.h"
#include "common/profiling/profiling_properties.h"
#include "framework/common/debug/ge_log.h"
#include "framework/runtime/subscriber/global_profiler.h"
#include "framework/runtime/model_v2_executor.h"

#define RECORD_PROFILING_START(event)                                                                                  \
  mmTimespec event##ts;                                                                                                \
  int64_t event##start_time = 0;                                                                                       \
  if (ProfilingProperties::Instance().IsTaskEventProfiling() &&                                                        \
      ProfilingManager::Instance().ProfilingModelLoadOn()) {                                                           \
    event##ts = mmGetTickCount();                                                                                      \
    event##start_time = static_cast<int64_t>((event##ts.tv_sec * 1000 * 1000 * 1000) + event##ts.tv_nsec);             \
  }

#define RECORD_PROFILING_END(event, event_name)                                                          \
  do {                                                                                                   \
    if (ProfilingProperties::Instance().IsTaskEventProfiling() &&                                        \
        ProfilingManager::Instance().ProfilingModelLoadOn() &&                                           \
        (profiling::ProfilingContext::GetInstance().GetProfiler() != nullptr)) {                         \
      event_name##ts = mmGetTickCount();                                                                 \
      const int64_t event_name##end_time =                                                               \
          static_cast<int64_t>((event_name##ts.tv_sec * 1000 * 1000 * 1000) + event_name##ts.tv_nsec);   \
      ProfilingManager::Instance().Record(                                                               \
          0U, profiling::ProfilingContext::GetInstance().GetProfiler()->GetStringHashes()[(event)].hash, \
          event_name##start_time, event_name##end_time);                                                 \
    }                                                                                                    \
  } while (false)

#define RECORD_SHELL_PROFILING_START(event)  RECORD_PROFILING_START(event)

#define RECORD_SHELL_PROFILING_END(event, element, event_name)                                           \
  do {                                                                                                   \
    if (ProfilingProperties::Instance().IsTaskEventProfiling() &&                                        \
        ProfilingManager::Instance().ProfilingModelLoadOn()) {                                           \
      event_name##ts = mmGetTickCount();                                                                 \
      if (profiling::ProfilingContext::GetInstance().GetProfiler() != nullptr) {                         \
        const int64_t event_name##end_time =                                                             \
            static_cast<int64_t>((event_name##ts.tv_sec * 1000 * 1000 * 1000) + event_name##ts.tv_nsec); \
        ProfilingManager::Instance().Record(                                                             \
            profiling::ProfilingContext::GetInstance().GetProfiler()->GetStringHashes()[(element)].hash, \
            profiling::ProfilingContext::GetInstance().GetProfiler()->GetStringHashes()[(event)].hash,   \
            event_name##start_time, event_name##end_time);                                               \
      }                                                                                                  \
    }                                                                                                    \
  } while (false)

#define RT2_RECORD_SHELL_PROFILING_START(event) RECORD_PROFILING_START(event)

#define RT2_RECORD_SHELL_PROFILING_END(element, event_name)                                                     \
  do {                                                                                                          \
    if (gert::GlobalProfilingWrapper::GetInstance()->IsEnabled(gert::ProfilingType::kCannHost)) {               \
      event_name##ts = mmGetTickCount();                                                                        \
      const std::string prof_event_name = #event_name;                                                          \
      const uint64_t event_hash_id = MsprofGetHashId(prof_event_name.c_str(), prof_event_name.length());        \
      uint64_t idx = static_cast<uint64_t>((element));                                                          \
      if ((element) < 0) {                                                                                      \
        idx = static_cast<uint64_t>(gert::profiling::kUnknownName);                                             \
      }                                                                                                         \
      if (idx < static_cast<uint64_t>(gert::GlobalProfilingWrapper::GetInstance()->GetIdxToStr().size())) {     \
        const std::string &element_str = gert::GlobalProfilingWrapper::GetInstance()->GetIdxToStr()[idx];       \
        uint64_t element_hash_id = MsprofGetHashId(element_str.c_str(), element_str.length());                  \
        const int64_t event_name##end_time =                                                                    \
            static_cast<int64_t>((event_name##ts.tv_sec * 1000 * 1000 * 1000) + event_name##ts.tv_nsec);        \
        ProfilingManager::Record(element_hash_id, event_hash_id, event_name##start_time, event_name##end_time); \
      }                                                                                                         \
    }                                                                                                           \
  } while (false)

#define REPORT_TASK_PROFILING_DETAIL(task_ctx, graph_ctx) \
  do {                                 \
  if ((ProfilingManager::Instance().ProfilingModelLoadOn() || ProfilingManager::Instance().ProfilingSubscribeOn()) && \
      (!(task_ctx).NeedCallback())) { \
      (void)NodeDoneCallback::ReportTaskDetailInfo((task_ctx), (graph_ctx));   \
    }                                  \
  } while (false)

namespace ge {
class ProfilingManager {
 public:
  ProfilingManager();
  virtual ~ProfilingManager() = default;
  static ProfilingManager &Instance();
  static void RegisterElement(int64_t &idx, const std::string &element);

  // Ctrl from ModelManager.
  Status ProfInit(const uint64_t module);
  Status ProfFinalize();
  static void Record(const uint64_t element, const uint64_t event, const int64_t start, const int64_t end);
  void ProfOpDetailProfiling(const uint64_t module, const uint32_t cache_flag) const;
  Status ProfStartProfiling(const uint64_t module, const std::map<std::string, std::string> &config_para,
                            const uint32_t cache_flag = 0U);
  Status ProfStopProfiling(const uint64_t module, const std::map<std::string, std::string> &config_para);
  Status CheckInitForSubscribe(const uint64_t module, const uint32_t device, const uint32_t model_id);
  Status ProfModelUnsubscribe(const uint32_t device, const uint32_t model_id);

  // report model load profiling data flag, data contain task desc info, step info, model load fusion op info
  bool ProfilingModelLoadOn() const { return ProfilingProperties::Instance().IsLoadProfiling(); }
  // report model execute profiling data flag, data contain model execute time info
  bool ProfilingModelExecuteOn() const;
  // profiling subscribe is set
  bool ProfilingSubscribeOn() const;
  // is_execute_profiling_ only used by ge option and env
  void ReportProfilingData(const uint32_t model_id, const std::vector<TaskDescInfo> &task_desc_info);
  Status PluginInit();
  void PluginUnInit() const;

  void GetOpInputOutputInfo(const OpDescPtr &op, TaskDescInfo &task_desc_info) const;
  void ReportData(const int32_t device_id, void *const data, const size_t data_size, const std::string &tag_name);
  Status ProfileStepInfo(const uint64_t index_id, const uint32_t model_id, const uint16_t tag_id,
                         rtStream_t const stream, const uint32_t device_id);
  void SetStepInfoIndex(const int64_t index_id) { index_id_ = index_id; }
  int64_t GetStepInfoIndex() const { return index_id_; }
  void RecordLoadedModelId(const uint32_t model_id_) {
    const std::lock_guard<std::mutex> lock(mutex_);
    loaded_model_id_.insert(model_id_);
  }

  void RemoveUnloadedModelId(const uint32_t model_id) {
    const std::lock_guard<std::mutex> lock(mutex_);
    loaded_model_id_.erase(model_id);
  }

  void RemoveFromGraphIdMap(const uint32_t model_id);

  void SetGraphIdToDeviceMap(const uint32_t graph_id, const uint32_t device_id);
  Status GetDeviceIdFromGraph(const uint32_t graph_id, uint32_t &device_id);
  void SetGraphIdToModelMap(const uint32_t graph_id, const uint32_t model_id);
  Status GetModelIdFromGraph(const uint32_t graph_id, uint32_t &model_id);
  bool IsGraphProfReported(const uint32_t graph_id);
  void InsertReportedGraphId(const uint32_t graph_id);
  void ProfilingTaskDescInfo(const uint32_t model_id, const int32_t device_id,
                             const std::vector<TaskDescInfo> &task_desc_info);

  template <typename T>
  void SetAlternativeValue(const int32_t property_len, const std::string &value, T &property) const {
    if (value.size() < static_cast<size_t>(property_len)) {
      property.type = static_cast<uint8_t>(MSPROF_MIX_DATA_STRING);
      const auto ret = strncpy_s(property.data.dataStr, static_cast<size_t>(property_len), value.c_str(), value.size());
      if (ret != 0) {
        GELOGE(FAILED, "[Profiling] Strcpy value [%s] error!", value.c_str());
        return;
      }
    } else {
      property.type = static_cast<uint8_t>(MSPROF_MIX_DATA_HASH_ID);
      property.data.hashId = MsprofGetHashId(value.c_str(), value.length());
    }
  }
 private:
  Status ProfParseParam(const std::map<std::string, std::string> &config_para, int32_t &device_num,
                        std::vector<int32_t> &device_list) const;
  Status ProfParseDeviceId(const std::map<std::string, std::string> &config_para,
                           std::vector<int32_t> &device_list) const;
  void GetOpInputInfo(const OpDescPtr &op, TaskDescInfo &task_desc_info) const;
  void GetOpOutputInfo(const OpDescPtr &op, TaskDescInfo &task_desc_info) const;
  void ProfilingOpInputOutInfo(const TaskDescInfo &task, const uint32_t model_id, const int32_t device_id,
                               const uint64_t timestamp, const std::string &tag_name);

  Status CallMsprofReport(ReporterData &reporter_data) const;

  std::vector<int32_t> device_id_;
  std::mutex mutex_;
  std::mutex mutex_report_;
  std::mutex mutex_hash_;
  uint32_t reporter_max_len_{1U};
  int64_t index_id_{std::numeric_limits<int64_t>::max()};
  std::map<uint32_t, uint32_t> device_id_map_; // key: graph_id, value: device_id
  std::map<uint32_t, uint32_t> model_id_map_; // key: graph_id, value: model_id
  std::unordered_set<uint32_t> reported_graph_id_;
  std::set<uint32_t> loaded_model_id_;
};

class ProfilerCollector {
 public:
  ProfilerCollector(const uint32_t model_id, const uint32_t graph_id);
  ge::Status RecordStart(const rtStream_t stream) const;
  ge::Status RecordEnd(const rtStream_t stream);

  bool host_cpu_flag_ = false;
 private:
  uint32_t model_id_;
  uint32_t graph_id_;
  uint32_t index_id_;
};
}  // namespace ge
#endif  // GE_COMMON_PROFILING_PROFILING_MANAGER_H_
