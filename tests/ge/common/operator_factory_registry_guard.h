/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TESTS_GE_COMMON_OPERATOR_FACTORY_REGISTRY_GUARD_H_
#define TESTS_GE_COMMON_OPERATOR_FACTORY_REGISTRY_GUARD_H_

#include <map>
#include <memory>
#include <string>
#include "graph/operator_factory_impl.h"

namespace ge {
struct OperatorFactoryRegistryGuard {
  static void Save() {
    backup_operator_creators_v2_ = ge::OperatorFactoryImpl::operator_creators_v2_;
    backup_operator_creators_ = ge::OperatorFactoryImpl::operator_creators_;
    backup_operator_infershape_funcs_ = ge::OperatorFactoryImpl::operator_infershape_funcs_;
    backup_operator_inferformat_funcs_ = ge::OperatorFactoryImpl::operator_inferformat_funcs_;
    backup_operator_verify_funcs_ = ge::OperatorFactoryImpl::operator_verify_funcs_;
    backup_operator_infer_data_slice_funcs_ = ge::OperatorFactoryImpl::operator_infer_data_slice_funcs_;
    backup_operator_infer_value_range_paras_ = ge::OperatorFactoryImpl::operator_infer_value_range_paras_;
    backup_operator_infer_axis_slice_funcs_ = ge::OperatorFactoryImpl::operator_infer_axis_slice_funcs_;
    backup_operator_infer_axis_type_info_funcs_ = ge::OperatorFactoryImpl::operator_infer_axis_type_info_funcs_;
    backup_operator_infer_shape_v2_func_ = ge::OperatorFactoryImpl::operator_infer_shape_v2_func_;
    backup_operator_infer_datatype_func_ = ge::OperatorFactoryImpl::operator_infer_datatype_func_;
    backup_operator_infer_shape_range_func_ = ge::OperatorFactoryImpl::operator_infer_shape_range_func_;
    backup_operator_infer_format_v2_func_ = ge::OperatorFactoryImpl::operator_infer_format_v2_func_;
    backup_is_infer_format_v2_registered_func_ = ge::OperatorFactoryImpl::is_infer_format_v2_registered_func_;
    backup_is_infer_shape_v2_registered_func_ = ge::OperatorFactoryImpl::is_infer_shape_v2_registered_func_;
  }

  static void Restore() {
    ge::OperatorFactoryImpl::operator_creators_v2_ = std::move(backup_operator_creators_v2_);
    ge::OperatorFactoryImpl::operator_creators_ = std::move(backup_operator_creators_);
    ge::OperatorFactoryImpl::operator_infershape_funcs_ = std::move(backup_operator_infershape_funcs_);
    ge::OperatorFactoryImpl::operator_inferformat_funcs_ = std::move(backup_operator_inferformat_funcs_);
    ge::OperatorFactoryImpl::operator_verify_funcs_ = std::move(backup_operator_verify_funcs_);
    ge::OperatorFactoryImpl::operator_infer_data_slice_funcs_ = std::move(backup_operator_infer_data_slice_funcs_);
    ge::OperatorFactoryImpl::operator_infer_value_range_paras_ = std::move(backup_operator_infer_value_range_paras_);
    ge::OperatorFactoryImpl::operator_infer_axis_slice_funcs_ = std::move(backup_operator_infer_axis_slice_funcs_);
    ge::OperatorFactoryImpl::operator_infer_axis_type_info_funcs_ = std::move(backup_operator_infer_axis_type_info_funcs_);
    ge::OperatorFactoryImpl::operator_infer_shape_v2_func_ = backup_operator_infer_shape_v2_func_;
    ge::OperatorFactoryImpl::operator_infer_datatype_func_ = backup_operator_infer_datatype_func_;
    ge::OperatorFactoryImpl::operator_infer_shape_range_func_ = backup_operator_infer_shape_range_func_;
    ge::OperatorFactoryImpl::operator_infer_format_v2_func_ = backup_operator_infer_format_v2_func_;
    ge::OperatorFactoryImpl::is_infer_format_v2_registered_func_ = backup_is_infer_format_v2_registered_func_;
    ge::OperatorFactoryImpl::is_infer_shape_v2_registered_func_ = backup_is_infer_shape_v2_registered_func_;
  }

 private:
  static std::shared_ptr<std::map<std::string, ge::OpCreatorV2>> backup_operator_creators_v2_;
  static std::shared_ptr<std::map<std::string, OpCreator>> backup_operator_creators_;
  static std::shared_ptr<std::map<std::string, InferShapeFunc>> backup_operator_infershape_funcs_;
  static std::shared_ptr<std::map<std::string, InferFormatFunc>> backup_operator_inferformat_funcs_;
  static std::shared_ptr<std::map<std::string, VerifyFunc>> backup_operator_verify_funcs_;
  static std::shared_ptr<std::map<std::string, InferDataSliceFunc>> backup_operator_infer_data_slice_funcs_;
  static std::shared_ptr<std::map<std::string, InferValueRangePara>> backup_operator_infer_value_range_paras_;
  static std::shared_ptr<std::map<std::string, InferAxisSliceFunc>> backup_operator_infer_axis_slice_funcs_;
  static std::shared_ptr<std::map<std::string, InferAxisTypeInfoFunc>> backup_operator_infer_axis_type_info_funcs_;
  static InferShapeV2Func backup_operator_infer_shape_v2_func_;
  static InferDataTypeFunc backup_operator_infer_datatype_func_;
  static InferShapeRangeFunc backup_operator_infer_shape_range_func_;
  static InferFormatV2Func backup_operator_infer_format_v2_func_;
  static IsInferFormatV2RegisteredFunc backup_is_infer_format_v2_registered_func_;
  static IsInferShapeV2RegisteredFunc backup_is_infer_shape_v2_registered_func_;
};
}  // namespace ge

#endif  // TESTS_GE_COMMON_OPERATOR_FACTORY_REGISTRY_GUARD_H_
