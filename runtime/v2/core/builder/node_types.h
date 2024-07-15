/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_CORE_BUILDER_NODE_TYPES_H_
#define AIR_CXX_RUNTIME_V2_CORE_BUILDER_NODE_TYPES_H_
#include <string>
#include "common/types.h"
#include "graph/utils/node_utils.h"
#include "exe_graph/lowering/builtin_node_types.h"

namespace gert {
inline bool IsFeedType(const std::string &node_type) {
  return node_type == ge::DATA_TYPE || node_type == ge::AIPP_DATA_TYPE;
}
inline bool IsConstFeedType(const std::string &node_type) {
  return node_type == kConstData;
}
inline bool IsInnerDataType(const std::string &node_type) {
  return IsTypeInnerData(node_type.c_str());
}
inline bool IsInnerOutput(const std::string &node_type) {
  return IsTypeInnerNetOutput(node_type.c_str());
}
inline bool IsOutputType(const std::string &node_type) {
  return node_type == ge::NETOUTPUT;
}
inline bool IsConstType(const std::string &node_type) {
  return node_type == ge::CONSTANT || node_type == ge::CONSTANTOP;
}
inline bool IsIfOrCaseType(const std::string &node_type) {
  return (ge::kIfOpTypes.count(node_type) != 0U) || (ge::kCaseOpTypes.count(node_type) != 0U);
}
inline bool IsWhileType(const std::string &node_type) {
  return (ge::kWhileOpTypes.count(node_type) != 0U);
}
inline bool IsWaitAnyone(const std::string &node_type) {
  return node_type == "WaitAnyone";
}
inline bool IsInferShapeNode(const std::string &node_type) {
  return node_type == "InferShape" || node_type == "CompatibleInferShape";
}
inline bool IsPureInferShapeNode(const std::string &node_type) {
  return node_type == "InferShape";
}
inline bool IsLaunchWithHandleNode(const std::string &node_type) {
  return (node_type == "LaunchKernelWithHandle") || (node_type == "LaunchMixKernelWithHandle");
}
inline bool IsLaunchWithFlagNode(const std::string &node_type) {
  return (node_type == "LaunchKernelWithFlag") || (node_type == "LaunchMixKernelWithFlag");
}
inline bool IsLaunchFFTSPlusTaskNode(const std::string &node_type) {
  return node_type == "LaunchFFTSPlusTask" || node_type == "LaunchFFTSPlusTaskNoCopy";
}
inline bool IsFFTSUpdateAICoreArgsNode(const std::string &node_type) {
  return node_type == "FFTSUpdateAICoreArgs";
}
inline bool IsAICoreUpdateContextNode(const std::string &node_type) {
  return node_type == "AICoreUpdateContext";
}
inline bool IsAICpuUpdateContextNode(const std::string &node_type) {
  return node_type == "AICpuUpdateContext";
}
inline bool IsFFTSUpdateAutoAICoreArgsNode(const std::string &node_type) {
  return node_type == "FFTSUpdateAutoAICoreArgs";
}
inline bool IsStaAutoUpdateContext(const std::string &node_type) {
  return node_type == "StaAutoUpdateContext";
}
inline bool IsMixL2UpdateContext(const std::string &node_type) {
  return node_type == "MixL2UpdateContext";
}
inline bool IsUpdateContext(const std::string &node_type) {
  return IsAICoreUpdateContextNode(node_type) ||
         IsAICpuUpdateContextNode(node_type) ||
         IsStaAutoUpdateContext(node_type) ||
         IsMixL2UpdateContext(node_type);
}
inline bool IsAtomicLaunchNode(const std::string &node_type) {
  return node_type == "AtomicLaunchKernelWithFlag";
}
inline bool IsAiCoreLaunchNode(const std::string &node_type) {
  return IsLaunchWithHandleNode(node_type) || IsLaunchWithFlagNode(node_type) || IsAtomicLaunchNode(node_type);
}
inline bool IsAiCpuLaunchTfNode(const std::string &node_type) {
  return node_type == "AicpuLaunchTfKernel";
}
inline bool IsAiCpuLaunchCCNode(const std::string &node_type) {
  return node_type == "AicpuLaunchCCKernel";
}
inline bool IsHcomLaunchNode(const std::string &node_type) {
  return node_type == "LaunchHcomKernel";
}
inline bool IsAiCpuLaunchNode(const std::string &node_type) {
  return IsAiCpuLaunchTfNode(node_type) || IsAiCpuLaunchCCNode(node_type);
}
inline bool IsHostAicpuCpuLaunchNode(const std::string &node_type) {
  return node_type == "AicpuHostCompute";
}
inline bool IsDavinciModelExecuteNode(const std::string &node_type) {
  return node_type == "DavinciModelExecute";
}
inline bool IsSendEventsNode(const std::string &node_type) {
  return node_type == "SendEvents";
}
inline bool IsExecuteOpFuncNode(const std::string &node_type) {
  return node_type == "ExecuteOpFunc";
}

inline bool IsLaunchNode(const std::string &node_type) {
  return IsAiCoreLaunchNode(node_type) || IsAiCpuLaunchNode(node_type) || node_type == "StarsTaskLaunchKernel" ||
         IsLaunchFFTSPlusTaskNode(node_type) || IsHcomLaunchNode(node_type) || IsDavinciModelExecuteNode(node_type) ||
         IsExecuteOpFuncNode(node_type);
}

inline bool IsCalcSizeNode(const std::string &node_type) {
  return node_type == "CalcTensorSizeFromShape" || node_type == "CalcTensorSizeFromStorage" ||
         node_type == "CalcUnalignedTensorSizeFromStorage";
}

inline bool IsModelOutZeroCopyEnabledAllocNode(const std::string &node_type) {
  return node_type == "AllocMemory" || node_type == "AllocMemHbm" || node_type == "AllocMemHost";
}

inline bool IsAllocNode(const std::string &node_type) {
  static std::set<std::string> kAllocKernels = {"AllocMemory", "AllocMemHbm", "AllocMemHost", "AllocBatchHbm",
                                               "AllocateFftsMem", "AllocateBatchFftsMems"};
  return kAllocKernels.count(node_type) > 0UL;
}
inline bool IsFreeNode(const std::string &node_type) {
  static std::set<std::string> kFreeKernels = {"FreeMemory", "FreeMemHbm", "FreeBatchHbm", "FreeTensorMemory",
                                               "FreeFftsMem", "FreeBatchFftsMems"};
  return kFreeKernels.count(node_type) > 0UL;
}
inline bool IsInitNode(const std::string &node_type) {
  return node_type == "Init";
}
inline bool IsTilingNode(const std::string &node_type) {
  return node_type == "Tiling" || node_type == "CompatibleTiling";
}
inline bool IsTilingAppendWorkspace(const std::string &node_type) {
  return node_type == "TilingAppendWorkspace";
}
inline bool IsSwitchNotifyNode(const std::string &node_type) {
  return node_type == "SwitchNotify";
}
inline bool IsCondSwitchNotifyNode(const std::string &node_type) {
  return node_type == "CondSwitchNotify";
}
inline bool IsWatcherPlaceholderNode(const std::string &node_type) {
  return node_type == "WatcherPlaceholder";
}
inline bool IsBranchPivot(const std::string &node_type) {
  return node_type == "BranchPivot";
}
inline bool IsSyncStreamNode(const std::string &node_type) {
  return node_type == "SyncStream";
}
}  // namespace gert
#endif  // AIR_CXX_RUNTIME_V2_CORE_BUILDER_NODE_TYPES_H_
