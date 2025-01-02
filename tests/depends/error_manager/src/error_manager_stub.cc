/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/util/error_manager/error_manager.h"

using namespace error_message;

thread_local Context ErrorManager::error_context_ = {0, "", "", ""};

namespace error_message {
// first stage
const std::string kInitialize   = "INIT";
const std::string kModelCompile = "COMP";
const std::string kModelLoad    = "LOAD";
const std::string kModelExecute = "EXEC";
const std::string kFinalize     = "FINAL";

// SecondStage
// INITIALIZE
const std::string kParser               = "PARSER";
const std::string kOpsProtoInit         = "OPS_PRO";
const std::string kSystemInit           = "SYS";
const std::string kEngineInit           = "ENGINE";
const std::string kOpsKernelInit        = "OPS_KER";
const std::string kOpsKernelBuilderInit = "OPS_KER_BLD";
// MODEL_COMPILE
const std::string kPrepareOptimize    = "PRE_OPT";
const std::string kOriginOptimize     = "ORI_OPT";
const std::string kSubGraphOptimize   = "SUB_OPT";
const std::string kMergeGraphOptimize = "MERGE_OPT";
const std::string kPreBuild           = "PRE_BLD";
const std::string kStreamAlloc        = "STM_ALLOC";
const std::string kMemoryAlloc        = "MEM_ALLOC";
const std::string kTaskGenerate       = "TASK_GEN";
// COMMON
const std::string kOther = "DEFAULT";

#ifdef __GNUC__
std::string TrimPath(const std::string &str) {
  if (str.find_last_of('/') != std::string::npos) {
    return str.substr(str.find_last_of('/') + 1U);
  }
  return str;
}
#else
std::string TrimPath(const std::string &str) {
  if (str.find_last_of('\\') != std::string::npos) {
    return str.substr(str.find_last_of('\\') + 1U);
  }
  return str;
}
#endif

int FormatErrorMessage(char *str_dst, size_t dst_max, const char *format, ...) {
  return 1;
}

void ReportInnerError(const char_t *file_name, const char_t *func, uint32_t line, const std::string error_code,
                      const char_t *format, ...) {
  ErrorManager::GetInstance().ReportInterErrMessage(error_code, format);
  return;
}
}

  ErrorManager &ErrorManager::GetInstance() {
    static ErrorManager instance;
    return instance;
  }

int ErrorManager::Init() {
  std::lock_guard<std::mutex> lock(mutex_);
  error_message_process_.clear();
}
  ///
  /// @brief init
  /// @param [in] path: current so path
  /// @return int 0(success) -1(fail)
  ///
  int ErrorManager::Init(std::string path) { return 0; }

  ///
  /// @brief Report error message
  /// @param [in] error_code: error code
  /// @param [in] args_map: parameter map
  /// @return int 0(success) -1(fail)
  ///
  int ErrorManager::ReportErrMessage(std::string error_code, const std::map<std::string, std::string> &args_map) {
    return 0;
  }

  std::string ErrorManager::GetErrorMessage() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!error_message_process_.empty()) {
      return error_message_process_.front().error_message;
    } else {
      return std::string();
    }
  }

  std::vector<ErrorItem> ErrorManager::GetRawErrorMessages() {
    return {};
  }

  std::string ErrorManager::GetWarningMessage() {
    return std::string();
  }

int ErrorManager::ReportInterErrMessage(std::string error_code, const std::string &error_msg) {
  std::lock_guard<std::mutex> lock(mutex_);
  ErrorItem item = {error_code, error_msg};
  error_message_process_.emplace_back(item);
  return 0;
}

  ///
  /// @brief output error message
  /// @param [in] handle: print handle
  /// @return int 0(success) -1(fail)
  ///
  int ErrorManager::OutputErrMessage(int handle) { return 0; }

  ///
  /// @brief output  message
  /// @param [in] handle: print handle
  /// @return int 0(success) -1(fail)
  ///
  int ErrorManager::OutputMessage(int handle) { return 0; }

  ///
  /// @brief Report error message
  /// @param [in] key: vector parameter key
  /// @param [in] value: vector parameter value
  ///
  void ErrorManager::ATCReportErrMessage(std::string error_code, const std::vector<std::string> &key,
                                         const std::vector<std::string> &value) {
  }

  ///
  /// @brief report graph compile failed message such as error code and op_name in mstune case
  /// @param [in] msg: failed message map, key is error code, value is op_name
  /// @return int 0(success) -1(fail)
  ///
  int ErrorManager::ReportMstuneCompileFailedMsg(const std::string &root_graph_name,
		                                 const std::map<std::string, std::string> &msg) { return 0; }

  ///
  /// @brief get graph compile failed message in mstune case
  /// @param [in] graph_name: graph name
  /// @param [out] msg_map: failed message map, key is error code, value is op_name list
  /// @return int 0(success) -1(fail)
  ///
  int ErrorManager::GetMstuneCompileFailedMsg(const std::string &graph_name, std::map<std::string, std::vector<std::string>> &msg_map) { return 0; }


  void ErrorManager::GenWorkStreamIdDefault() {}

  void ErrorManager::GenWorkStreamIdBySessionGraph(uint64_t session_id, uint64_t graph_id) {}

  const std::string &ErrorManager::GetLogHeader() { return error_context_.log_header; }

  struct error_message::Context &ErrorManager::GetErrorManagerContext() {
    static struct error_message::Context error_context;
    return error_context;
  }

void ErrorManager::SetErrorContext(struct error_message::Context error_context) {}

void ErrorManager::SetStage(const std::string &first_stage, const std::string &second_stage) {}
