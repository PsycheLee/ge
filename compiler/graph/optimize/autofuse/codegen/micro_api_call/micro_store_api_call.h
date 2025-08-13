/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef __AUTOFUSE_MICRO_STORE_API_CALL_H__
#define __AUTOFUSE_MICRO_STORE_API_CALL_H__

#include "micro_api_call.h"

namespace codegen {
const std::unordered_map<int64_t, std::string> STORE_DIST_ENUM2STRING = {{0, "DIST_NORM_B8"},
                                                                         {1, "DIST_NORM_B16"},
                                                                         {2, "DIST_NORM_B32"},
                                                                         {3, "DIST_FIRST_ELEMENT_B8"},
                                                                         {4, "DIST_FIRST_ELEMENT_B16"},
                                                                         {5, "DIST_FIRST_ELEMENT_B32"},
                                                                         {6, "DIST_PACK_B16"},
                                                                         {7, "DIST_PACK_B32"},
                                                                         {8, "DIST_INTLV_B8"},
                                                                         {9, "DIST_INTLV_B16"},
                                                                         {10, "DIST_PACK_B64"},
                                                                         {11, "DIST_INTLV_B32"},
                                                                         {12, "DIST_PACK4_B32"},
                                                                         {13, "DIST_MRG4CHN_B8"},
                                                                         {14, "DIST_MRG2CHN_B8"},
                                                                         {15, "DIST_MRG2CHN_B16"},
                                                                         {16, "DIST_NORM"}};
class MicroStoreApiCall final : public MicroApiCall {
 public:
  explicit MicroStoreApiCall(const std::string &api_name) : MicroApiCall(api_name) {}
  ~MicroStoreApiCall() = default;
  Status Init(const ascir::NodeView &node) override;
  Status Generate(const TensorManager &tensor_mng, const TPipe &tpipe, CallParam &param, std::string &result) override;

 private:
  std::string dist_ = "";
};
}  // namespace codegen

#endif  // __AUTOFUSE_MICRO_STORE_API_CALL_H__