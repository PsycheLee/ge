/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef __AUTOFUSE_MICRO_LOAD_API_CALL_H__
#define __AUTOFUSE_MICRO_LOAD_API_CALL_H__

#include "micro_api_call.h"

namespace codegen {
const std::unordered_map<int64_t, std::string> LOAD_DIST_ENUM2STRING = {
    {0, "DIST_NORM"},          {1, "DIST_BRC_B8"},         {2, "DIST_BRC_B16"},     {3, "DIST_BRC_B32"},
    {6, "DIST_US_B8"},         {7, "DIST_US_B16"},         {8, "DIST_DS_B8"},       {9, "DIST_DS_B16"},
    {10, "DIST_BDINTLV"},      {11, "DIST_DINTLV_B8"},     {12, "DIST_DINTLV_B16"}, {13, "DIST_UNPACK_B8"},
    {14, "DIST_UNPACK_B16"},   {15, "DIST_BLK"},           {16, "DIST_E2B_B16"},    {17, "DIST_E2B_B32"},
    {18, "DIST_UNPACK_B32"},   {19, "DIST_DINTLV_B32"},    {20, "DIST_UNPACK4_B8"}, {21, "DIST_SPLIT4CHN_B8"},
    {22, "DIST_SPLIT2CHN_B8"}, {23, "DIST_SPLIT2CHN_B16"},
};
class MicroLoadApiCall final : public MicroApiCall {
 public:
  explicit MicroLoadApiCall(const std::string &api_name) : MicroApiCall(api_name) {}
  ~MicroLoadApiCall() = default;
  Status Init(const ascir::NodeView &node) override;
  Status Generate(const TensorManager &tensor_mng, const TPipe &tpipe, CallParam &param, std::string &result) override;

 private:
  std::string dist_ = "";
};
}  // namespace codegen

#endif  // __AUTOFUSE_MICRO_LOAD_API_CALL_H__