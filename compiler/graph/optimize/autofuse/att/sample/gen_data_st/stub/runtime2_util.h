/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef SAMPLEPROJECT_ATT_SAMPLE_GEN_DATA_ST_STUB_H
#define SAMPLEPROJECT_ATT_SAMPLE_GEN_DATA_ST_STUB_H
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"

namespace platform_ascendc {
uint32_t PlatformAscendC::GetCoreNum(void) const {
  return 48u;
}
/**
 * Get Core Number AiCore
 * @return ai_core_num
 */
uint32_t PlatformAscendC::GetCoreNumAic(void) const {
  return 24u;
}
/**
 * Get Core Number VectorCore
 * @return vector_core_num
 */
uint32_t PlatformAscendC::GetCoreNumAiv(void) const {
  return 48u;
}
/**
 * Get Core Number VectorCore for m200
 * @return vector_core_num if m200, otherwise 0
 */
uint32_t PlatformAscendC::GetCoreNumVector(void) const {
  return 40u;
}
/**
 * Calc task schedule block dim
 * @sliceNum number slice of data division
 * @aicCoreNum value of GetCoreNumAic() if used cube API, otherwise 0
 * @aivCoreNum value of GetCoreNumAiv() if used vector API, otherwise 0
 * @return task schedule block dim
 */
uint32_t PlatformAscendC::GetLibApiWorkSpaceSize(void) const {
  return 0u;
}
uint32_t PlatformAscendC::GetResCubeGroupWorkSpaceSize(void) const {
  return 0u;
}
uint32_t PlatformAscendC::GetResGroupBarrierWorkSpaceSize(void) const {
  return 0u;
}
void PlatformAscendC::GetCoreMemSize(const CoreMemType &memType, uint64_t &size) const {
  if (memType == CoreMemType::L0_A) {
    size = 64 * 1024;
    return;
  }
  if (memType == CoreMemType::L0_B) {
    size = 64 * 1024;
    return;
  }
  if (memType == CoreMemType::L0_C) {
    size = 128 * 1024;
    return;
  }
  if (memType == CoreMemType::L1) {
    size = 512 * 1024;
    return;
  }
  if (memType == CoreMemType::L2) {
    size = 192 * 1024 * 1024;
    return;
  }
  if (memType == CoreMemType::UB) {
    size = 240 * 1024;
    return;
  }
  if (memType == CoreMemType::HBM) {
    size = 10 * 1024 * 1024;
    return;
  }
  return;
}
void PlatformAscendC::GetCoreMemBw(const CoreMemType &memType, uint64_t &bwSize) const {
  bwSize = 64u;
}
}  // namespace platform_ascendc
#endif // SAMPLEPROJECT_ATT_SAMPLE_GEN_DATA_ST_STUB_H