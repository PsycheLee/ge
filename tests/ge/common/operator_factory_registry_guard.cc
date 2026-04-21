/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "tests/ge/common/operator_factory_registry_guard.h"

namespace ge {
std::shared_ptr<std::map<std::string, ge::OpCreatorV2>> OperatorFactoryRegistryGuard::backup_operator_creators_v2_;
std::shared_ptr<std::map<std::string, OpCreator>> OperatorFactoryRegistryGuard::backup_operator_creators_;
std::shared_ptr<std::map<std::string, InferShapeFunc>> OperatorFactoryRegistryGuard::backup_operator_infershape_funcs_;
std::shared_ptr<std::map<std::string, InferFormatFunc>> OperatorFactoryRegistryGuard::backup_operator_inferformat_funcs_;
std::shared_ptr<std::map<std::string, VerifyFunc>> OperatorFactoryRegistryGuard::backup_operator_verify_funcs_;
std::shared_ptr<std::map<std::string, InferDataSliceFunc>> OperatorFactoryRegistryGuard::backup_operator_infer_data_slice_funcs_;
std::shared_ptr<std::map<std::string, InferValueRangePara>> OperatorFactoryRegistryGuard::backup_operator_infer_value_range_paras_;
std::shared_ptr<std::map<std::string, InferAxisSliceFunc>> OperatorFactoryRegistryGuard::backup_operator_infer_axis_slice_funcs_;
std::shared_ptr<std::map<std::string, InferAxisTypeInfoFunc>> OperatorFactoryRegistryGuard::backup_operator_infer_axis_type_info_funcs_;
InferShapeV2Func OperatorFactoryRegistryGuard::backup_operator_infer_shape_v2_func_ = nullptr;
InferDataTypeFunc OperatorFactoryRegistryGuard::backup_operator_infer_datatype_func_ = nullptr;
InferShapeRangeFunc OperatorFactoryRegistryGuard::backup_operator_infer_shape_range_func_ = nullptr;
InferFormatV2Func OperatorFactoryRegistryGuard::backup_operator_infer_format_v2_func_ = nullptr;
IsInferFormatV2RegisteredFunc OperatorFactoryRegistryGuard::backup_is_infer_format_v2_registered_func_ = nullptr;
IsInferShapeV2RegisteredFunc OperatorFactoryRegistryGuard::backup_is_infer_shape_v2_registered_func_ = nullptr;
}  // namespace ge
