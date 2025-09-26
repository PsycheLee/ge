/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_RUNTIME_TILE_FWK_HIDDEN_INPUT_H_
#define FUSION_ENGINE_OPTIMIZER_RUNTIME_TILE_FWK_HIDDEN_INPUT_H_

#include <vector>
#include <unordered_map>
#include <runtime/rt.h>
#include <common/fe_log.h>
#include <common/fe_error_code.h>
#include <graph/op_desc.h>

namespace fe
{
#pragma pack (8)
struct DeviceArgs {
    uint32_t nrAic;
    uint32_t nrAiv;
    uint32_t nrAicpu;
    uint32_t nrValidAic;
    uint64_t opaque;          // store device global data, must be init with zero
    uint64_t devQueueAddr;    // pcie/XLink mem, used between host and device, `DEVICE_QUEUE_SIZE`
    uint64_t sharedBuffer;    // SHARED_BUFFER_SIZE per core, aics first
    uint64_t coreRegAddr;     // core reg addr, uint64_t per core, aic first
    uint64_t corePmuRegAddr;  // pmu reg addr, uint64_t per core, aic first
    uint64_t corePmuAddr;     // pmu data addr, PAGE_SIZE per core, aic first
    uint64_t pmuEventAddr;    // pmu event addr
    uint64_t taskType : 4;    // initial task type
    uint64_t machineConfig : 8; // machine config
    uint64_t taskId   : 52;   // initial task id
    uint64_t taskData;        // initial task data
    uint64_t taskWastTime{0};

    uint64_t GetBlockNum() const { return nrValidAic * (nrAiv / nrAic + 1); }
};

struct DevAscendProgram {
    DeviceArgs devArgs;
    uint64_t workspaceSize;
};
#pragma pack ()

bool GetPgmsk(uint64_t &valid, int32_t &deviceId);

ge::graphStatus TileFwkHiddenInputsFunc(const ge::OpDescPtr &op_desc, std::vector<void *> &contexts);

class AicoreRtManager {
public:
    AicoreRtManager() {}
    AicoreRtManager(AicoreRtManager &other) = delete;
    void operator=(const AicoreRtManager &other) = delete;
    ~AicoreRtManager() {
        FE_LOGD("DeInit with mem size %zu.", allocated_addrs_.size());
        for (uint8_t* addr : allocated_addrs_) {
            rtFree(addr);
        }
        allocated_addrs_.clear();
        op_to_hiddeninput_.clear();
    }

    static AicoreRtManager &Instance() {
        static AicoreRtManager Inst;
        return Inst;
    }
    bool AllocDevAddr(uint8_t **dev_addr, size_t size);
    void InsertHiddenInput(const int64_t &op_id, void *hidden_input);
    void* GetHiddenInput(const int64_t &op_id);
    bool GetAicoreRegInfo(const ge::OpDescPtr &op_desc, std::vector<int64_t> &aic, std::vector<int64_t> &aiv) const;
    bool InitDyBinData(const ge::OpDescPtr &op_desc, std::vector<int64_t> &aic, std::vector<int64_t> &aiv,
                       DevAscendProgram *host_args) const;
    ge::graphStatus TileFwkHiddenInput(const ge::OpDescPtr &op_desc, std::vector<void *> &contexts) const;

private:
    std::vector<uint8_t *> allocated_addrs_;
    std::unordered_map<int64_t, void *> op_to_hiddeninput_;
};
} // namespace fe

#endif