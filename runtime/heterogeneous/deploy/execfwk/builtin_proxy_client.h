/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_HETEROGENEOUS_DEPLOY_EXECFWK_BUILTIN_PROXY_CLIENT_H_
#define AIR_RUNTIME_HETEROGENEOUS_DEPLOY_EXECFWK_BUILTIN_PROXY_CLIENT_H_

#include <mutex>
#include "deploy/execfwk/builtin_executor_client.h"
#include "common/message_handle/message_client.h"

namespace ge {
class BuiltinProxyClient : public BuiltinExecutorClient {
 public:
  explicit BuiltinProxyClient(int32_t device_id);
  ~BuiltinProxyClient() override = default;

 protected:
  Status ForAndInit(int32_t device_id, std::unique_ptr<ExecutorMessageClient> &message_client) override;
  void Shutdown() override;
  Status DoForkChildProcess(int32_t device_id,
                            uint32_t req_msg_queue_id,
                            uint32_t rsp_msg_queue_id,
                            const std::string &group_name) override;
  ProcStatus GetSubProcStat() override;
  void GetAbnormalModelInsName(std::map<uint32_t, std::vector<std::string>> &abnormal_model_instances_name) override {
    (void) abnormal_model_instances_name;
  }
  Status GetPidOwningIoQueues(bool is_dynamic, int32_t &pid) override;
  Status PreLoadProcess(const deployer::ExecutorRequest_BatchLoadModelMessage &load_model_desc) override;
  Status AfterLoadProcess(const deployer::ExecutorRequest_BatchLoadModelMessage &load_model_desc) override;
  Status GenerateKvArgs(std::map<std::string, std::string> &kv_args) override {
    (void) kv_args;
    return SUCCESS;
  };
  pid_t GetPid() const override { return pid_; }

 private:
  std::mutex mu_;
  pid_t pid_ = -1;
};
}  // namespace ge
#endif  // AIR_RUNTIME_HETEROGENEOUS_DEPLOY_EXECFWK_BUILTIN_PROXY_CLIENT_H_
