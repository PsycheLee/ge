/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef SAMPLEPROJECT_ATT_SAMPLE_ST_PROJECT_STUB_TILING_CONTEXT_H_
#define SAMPLEPROJECT_ATT_SAMPLE_ST_PROJECT_STUB_TILING_CONTEXT_H_
#include <cstdint>
namespace ge {
enum class graphStatus { SUCCESS = 0, FAILED = 1 };
}

namespace fe {
class PlatFormInfos {};
}  // namespace fe

namespace gert {
/**
 * tiling kernel的context
 */
class TilingContext {
 public:
  ge::graphStatus SetTilingKey(const uint64_t tiling_key) {
    tiling_key_ = tiling_key;
    return ge::graphStatus::SUCCESS;
  }
  /**
   * 获取tiling key
   * @return tiling key，获取失败时
   */
  uint64_t GetTilingKey() const {
    return tiling_key_;
  }
  /**
   * 设置block dim
   * @param block_dim block dim
   * @return 成功时返回ge::GRAPH_SUCCESS
   */
  ge::graphStatus SetBlockDim(const uint32_t block_dim) {
    block_dim_ = block_dim;
    return ge::graphStatus::SUCCESS;
  }
  /**
   * 获取block dim
   * @return block dim
   */
  uint32_t GetBlockDim() const {
    return block_dim_;
  }
  /**
   * 获取 fe::PlatFormInfos 指针
   * @return fe::PlatFormInfos 指针
   */
  fe::PlatFormInfos *GetPlatformInfo() const {
    fe::PlatFormInfos *platform_info = new fe::PlatFormInfos();
    return platform_info;
  }

 private:
  uint32_t block_dim_{1u};
  uint64_t tiling_key_{0u};
};

}  // namespace gert
#endif  // SAMPLEPROJECT_ATT_SAMPLE_ST_PROJECT_STUB_TILING_CONTEXT_H_
