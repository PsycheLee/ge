/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "backend_utils.h"
#include "common/checker.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/ge_tensor.h"
#include "graph/symbolic.h"
#include "graph/utils/type_utils.h"
#include "graph/debug/ge_util.h"
#include "graph/utils/graph_utils.h"
#include "graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "common/util/mem_utils.h"
#include "mmpa/mmpa_api.h"
#include "utils/autofuse_utils.h"
#include "graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "graph/attribute_group/attr_group_symbolic_desc.h"
#include "can_fuse/strategy/fusion_strategy_registry.h"
#include "utils/autofuse_attrs.h"
#include "post_process/post_process_util.h"
#include "ascir_ops.h"

namespace ge {
// 用data和load的输出tensor信息判断是否是单纯不包括view操作的load
bool BackendUtils::IsSimplestLoad(const NodePtr &load_node, const NodePtr &data_node) {
  auto data_op_desc = data_node->GetOpDesc();
  GE_ASSERT_NOTNULL(data_op_desc);
  auto data_output_desc = data_op_desc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(data_output_desc);
  auto data_output_attr = data_output_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(data_output_attr);
  const auto &input_repeats = data_output_attr->repeats;
  const auto &input_strides = data_output_attr->strides;
  AscNodeAttr *data_node_attr = data_op_desc->GetAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(data_node_attr);
  if (input_repeats.empty()) {
    GELOGD("data node %s(%s) no tensor, no view op.", data_node->GetNamePtr(), data_node->GetType().c_str());
    return true;
  }

  auto op_desc = load_node->GetOpDesc();
  auto output_desc = op_desc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(output_desc);
  auto output_attr = output_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(output_attr);
  const auto &output_repeats = output_attr->repeats;
  const auto &output_strides = output_attr->strides;
  AscNodeAttr *load_node_attr = op_desc->GetAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(load_node_attr);

  GELOGD(
      "data node %s(%s) axis:%s, out repeats:%s, output strides:%s, load node %s(%s) axis:%s, out repeats:%s, output "
      "strides:%s.", data_node->GetNamePtr(), data_node->GetType().c_str(),
      AutofuseUtils::VectorToStr(data_node_attr->sched.axis).c_str(), AutofuseUtils::VectorToStr(input_repeats).c_str(),
      AutofuseUtils::VectorToStr(input_strides).c_str(), load_node->GetNamePtr(), load_node->GetType().c_str(),
      AutofuseUtils::VectorToStr(load_node_attr->sched.axis).c_str(),
      AutofuseUtils::VectorToStr(output_repeats).c_str(), AutofuseUtils::VectorToStr(output_strides).c_str());
  if (input_repeats.size() != output_repeats.size()) {
    return false;
  }
  if (input_strides.size() != output_strides.size()) {
    return false;
  }
  for (size_t i = 0U; i < input_repeats.size(); ++i) {
    if (input_repeats[i] != output_repeats[i]) {
      return false;
    }
  }
  for (size_t i = 0U; i < input_strides.size(); ++i) {
    if (input_strides[i] != output_strides[i]) {
      return false;
    }
  }
  GELOGD("data node %s(%s) and load node %s(%s) is simplest op, no view.", data_node->GetNamePtr(),
         data_node->GetType().c_str(), load_node->GetNamePtr(), load_node->GetType().c_str());
  return true;
}
// Broadcast 反推处理函数
Status BackendUtils::BackSteppingViewOpBroadcast(TensorAttrInfo &temp_data_attr, TensorAttrInfo &temp_load_attr,
                                                 ViewOpAttrInfo &attr_info) {
  // 1.反推出 broadcast_info
  auto &broadcast_info = attr_info.broadcast_info;
  auto &data_repeats = temp_data_attr.repeats;
  auto &data_strides = temp_data_attr.strides;
  const auto &data_axis = temp_data_attr.axis;
  const auto &load_repeats = temp_load_attr.repeats;
  const auto &load_rstrides = temp_load_attr.strides;

  GELOGD("data_repeats: %s, data_strides: %s.",
          AutofuseUtils::VectorToStr(data_repeats).c_str(),
          AutofuseUtils::VectorToStr(data_strides).c_str());
  for (auto index = 0U; index < data_repeats.size(); index++) {
    if ((data_repeats[index] == kSymbolOne) && (data_strides[index] == kSymbolZero)) {
      const auto axis_id = data_axis[index];
      if (load_repeats[index] == kSymbolOne) {
        continue;
      }
      broadcast_info.push_back(axis_id);
    }
  }
  GELOGD("back stepping view op broadcast axis id:%s.",
         AutofuseUtils::VectorToStr(attr_info.broadcast_info).c_str());

  // 2.根据反推结果还原临时 attr_info ，为下一次反推处理准备attr_info
  GELOGD("before apply, temp data attr repeats:%s strides:%s.",
         AutofuseUtils::VectorToStr(temp_data_attr.repeats).c_str(),
         AutofuseUtils::VectorToStr(temp_data_attr.strides).c_str());
  for (const auto broadcast_axis : broadcast_info) {
    auto it = std::find(data_axis.begin(), data_axis.end(), broadcast_axis);
    GE_ASSERT_TRUE(it != data_axis.end());
    int32_t index = std::distance(data_axis.begin(), it);
    data_repeats[index] = load_repeats[index];
    data_strides[index] = load_rstrides[index];
  }
  GELOGD("after apply, temp data attr repeats:%s strides:%s.",
         AutofuseUtils::VectorToStr(temp_data_attr.repeats).c_str(),
         AutofuseUtils::VectorToStr(temp_data_attr.strides).c_str());
  return SUCCESS;
}

// Transpose 反推处理函数
Status BackendUtils::BackSteppingViewOpTranspose(TensorAttrInfo &temp_data_attr, TensorAttrInfo &temp_load_attr,
                                                 ViewOpAttrInfo &attr_info) {
  auto &transpose_info = attr_info.transpose_info;
  auto &data_axis = temp_data_attr.axis;
  auto &data_repeats = temp_data_attr.repeats;
  auto &data_strides = temp_data_attr.strides;
  GELOGD("before apply, temp data attr axis:%s repeats:%s strides:%s.",
         AutofuseUtils::VectorToStr(temp_data_attr.axis).c_str(),
         AutofuseUtils::VectorToStr(temp_data_attr.repeats).c_str(),
         AutofuseUtils::VectorToStr(temp_data_attr.strides).c_str());
  // 反推出 transpose_info 并 根据反推结果还原临时 attr_info ，为下一次反推处理准备attr_info
  for (size_t i = 0; i < data_axis.size() - 1; ++i) {
    size_t minIndex = i;

    for (size_t j = i + 1; j < data_axis.size(); ++j) {
      if (data_axis[j] < data_axis[minIndex]) {
        minIndex = j;
      }
    }

    if (minIndex != i) {
      // 1.反推出 transpose_info
      transpose_info.push_back(std::make_pair(data_axis[minIndex], data_axis[i]));
      GELOGD("back stepping view op transpose axis id pair:(%lld, %lld).", data_axis[minIndex], data_axis[i]);
      // 2.根据反推结果还原临时 attr_info，当前的还原逻辑不完整，待方案确定后完善
      std::swap(data_axis[i], data_axis[minIndex]);
      std::swap(data_repeats[i], data_repeats[minIndex]);
      std::swap(data_strides[i], data_strides[minIndex]);
    }
  }
  GELOGD("after apply, temp data attr axis:%s repeats:%s strides:%s.",
         AutofuseUtils::VectorToStr(temp_data_attr.axis).c_str(),
         AutofuseUtils::VectorToStr(temp_data_attr.repeats).c_str(),
         AutofuseUtils::VectorToStr(temp_data_attr.strides).c_str());

  return SUCCESS;
}

// Slice 反推处理函数
Status SliceGetNodeOffset(const NodePtr &load_node, Expression &load_offset, bool &slice_op_flag) {
  GE_ASSERT_NOTNULL(load_node->GetOpDesc());
  const auto &attr = load_node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(attr);
  auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(attr->ir_attr.get());
  GE_ASSERT_NOTNULL(load_attr);
  if (load_attr->GetOffset(load_offset) != SUCCESS) {
    slice_op_flag = false;
    return SUCCESS;
  }
  slice_op_flag = true;
  return SUCCESS;
}

Status SliceCalcOffsetAndStridePerAxis(TensorAttrInfo &temp_data_attr, TensorAttrInfo &temp_load_attr,
                                       ViewOpAttrInfo &attr_info, Expression &offset, int32_t pre_node_flag) {
  auto &slice_info = attr_info.slice_info;
  auto &data_repeats = temp_data_attr.repeats;
  auto &data_strides = temp_data_attr.strides;
  const auto &load_repeats = temp_load_attr.repeats;
  const auto &load_rstrides = temp_load_attr.strides;
  Expression strides_temp;

  // 计算对应每根轴的原始stride
  for (auto index = 0U; index < data_repeats.size(); index++) {
    strides_temp = data_repeats[index] == kSymbolOne ? Symbol(0)
                   : (ge::sym::Floor(load_rstrides[index] / data_strides[index])).Simplify();
    if (pre_node_flag == true) {
      slice_info.pre_load_strides.push_back(strides_temp);
    } else {
      slice_info.load_strides.push_back(strides_temp);
    }
  }
  GELOGD("slice_info.pre_load_strides: %s, slice_info.load_strides: %s.",
         AutofuseUtils::VectorToStr(slice_info.pre_load_strides).c_str(),
         AutofuseUtils::VectorToStr(slice_info.load_strides).c_str());

  if (pre_node_flag == true) {
    slice_info.pre_load_offsets.push_back(offset);
    return SUCCESS;
  }

  Expression offset_remain = offset;
  Expression offset_temp;
  for (auto index = 0U; index < data_repeats.size(); index++) {
    offset_temp =  data_repeats[index] == kSymbolOne ? Symbol(0)
                   : (ge::sym::Floor(offset_remain / data_strides[index])).Simplify();
    offset_remain = (offset_remain - offset_temp * data_strides[index]).Simplify();
    slice_info.load_offsets.push_back(offset_temp);
  }
  GELOGD("slice_info.load_offsets: %s.", AutofuseUtils::VectorToStr(slice_info.load_offsets).c_str());
  return SUCCESS;
}

Status SlicePreLoadDataNodePro(TensorAttrInfo &temp_data_attr, TensorAttrInfo &temp_load_attr,
                               ViewOpAttrInfo &attr_info, Expression &offset) {
  auto &slice_info = attr_info.slice_info;
  auto &data_repeats = temp_data_attr.repeats;
  auto &data_strides = temp_data_attr.strides;
  const auto &load_repeats = temp_load_attr.repeats;
  const auto &load_rstrides = temp_load_attr.strides;

  for (auto index = 0U; index < data_repeats.size(); index++) {
    slice_info.pre_data_repeat_save.push_back(data_repeats[index]);
    slice_info.pre_data_strides_save.push_back(data_strides[index]);
    slice_info.pre_load_strides_save.push_back(load_rstrides[index]);
  }
  GE_ASSERT_SUCCESS(SliceCalcOffsetAndStridePerAxis(temp_data_attr, temp_load_attr, attr_info, offset, true));
  return SUCCESS;
}

Status ApplyViewOpFinalInfoSlice(TensorAttrInfo &temp_data_attr, TensorAttrInfo &temp_load_attr,
                                 ViewOpAttrInfo &attr_info) {
  auto &slice_info = attr_info.slice_info;
  auto &data_repeats = temp_data_attr.repeats;
  Expression offset_orign = slice_info.pre_load_offsets[0];
  Expression strides_temp;

  for (auto index = 0U; index < data_repeats.size(); index++) {
    strides_temp = ((slice_info.load_strides[index] * slice_info.pre_load_strides[index]) *
                    slice_info.pre_data_strides_save[index])
                       .Simplify();
    slice_info.backend_strides.push_back(strides_temp);
    offset_orign = (offset_orign + slice_info.load_offsets[index] * slice_info.pre_load_strides_save[index]).Simplify();
  }
  slice_info.offset_backend = offset_orign;
  return SUCCESS;
}

bool IsSlice(TensorAttrInfo &temp_data_attr, TensorAttrInfo &temp_load_attr, ViewOpAttrInfo &attr_info) {
  auto &slice_info = attr_info.slice_info;
  auto &data_repeats = temp_data_attr.repeats;
  auto &load_repeats = temp_load_attr.repeats;

  if((attr_info.broadcast_info.size() != 0U) || (attr_info.transpose_info.size() != 0U)) {
    return false;
  }
  GELOGD("temp data attr repeats:%s, temp load attr repeats:%s.",
         AutofuseUtils::VectorToStr(data_repeats).c_str(),
         AutofuseUtils::VectorToStr(load_repeats).c_str());
  
  for (auto index = 0U; index < data_repeats.size(); index++) {
    if(load_repeats[index] != data_repeats[index]) {
      return true;
    }
  }
  return false;
}
Status BackendUtils::BackSteppingViewOpSlice(TensorAttrInfo &temp_data_attr, TensorAttrInfo &temp_load_attr,
                                             const NodePtr &load_node, ViewOpAttrInfo &attr_info) {
  // 1.反推出slice_info
  bool pre_node_slice_op_flag = false;
  Expression pre_load_offset;
  attr_info.slice_info.two_slice_node_flag = false;

  GELOGD("before apply, temp data attr axis:%s repeats:%s strides:%s.",
         AutofuseUtils::VectorToStr(temp_data_attr.axis).c_str(),
         AutofuseUtils::VectorToStr(temp_data_attr.repeats).c_str(),
         AutofuseUtils::VectorToStr(temp_data_attr.strides).c_str());

  pre_node_slice_op_flag = IsSlice(temp_data_attr, temp_load_attr, attr_info);
  if (pre_node_slice_op_flag == false) {
    return SUCCESS;
  }

  attr_info.slice_info.two_slice_node_flag = true;
  GE_ASSERT_SUCCESS(SliceGetNodeOffset(load_node, pre_load_offset, pre_node_slice_op_flag));

  // 2.根据反推结果还原临时 attr_info ，为下一次反推处理准备attr_info
  // 2. 计算pre节点的偏移直接使用，累加在curr节点计算出在前序节点上的实际偏移即是融合后的偏移
  GE_ASSERT_SUCCESS(SlicePreLoadDataNodePro(temp_data_attr, temp_load_attr, attr_info, pre_load_offset));
  return SUCCESS;
}

// Broadcast apply处理函数
Status BackendUtils::ApplyViewOpBroadcast(const AscNodeAttr *node_attr, AscTensorAttr *output_attr,
                                          const ViewOpAttrInfo &attr_info) {
  auto &broadcast_info = attr_info.broadcast_info;
  for (const auto broadcast_axis : broadcast_info) {
    auto it = std::find(node_attr->sched.axis.begin(), node_attr->sched.axis.end(), broadcast_axis);
    GE_ASSERT_TRUE(it != node_attr->sched.axis.end());
    int32_t index = std::distance(node_attr->sched.axis.begin(), it);
    output_attr->repeats[index] = kSymbolOne;
    output_attr->strides[index] = kSymbolZero;
  }
  return SUCCESS;
}

// Transpose apply处理函数
Status BackendUtils::ApplyViewOpTranspose(const AscNodeAttr *node_attr, AscTensorAttr *output_attr,
                                          const ViewOpAttrInfo &attr_info) {
  auto &transpose_info = attr_info.transpose_info;
  for (const auto &transpose_axis : transpose_info) {
    auto it = std::find(node_attr->sched.axis.begin(), node_attr->sched.axis.end(), transpose_axis.first);
    GE_ASSERT_TRUE(it != node_attr->sched.axis.end());
    int32_t index1 = std::distance(node_attr->sched.axis.begin(), it);
    it = std::find(node_attr->sched.axis.begin(), node_attr->sched.axis.end(), transpose_axis.second);
    GE_ASSERT_TRUE(it != node_attr->sched.axis.end());
    int32_t index2 = std::distance(node_attr->sched.axis.begin(), it);
    ge::Expression tmp_strides = output_attr->strides[index1];
    output_attr->strides[index1] = output_attr->strides[index2];
    output_attr->strides[index2] = tmp_strides;
  }
  return SUCCESS;
}

Status SliceGetNodeAttr(TensorAttrInfo &temp_data_attr, TensorAttrInfo &temp_load_attr,
                        const NodePtr &data_node, const NodePtr &load_node) {
  const auto data_op_desc = data_node->GetOpDesc();
  const auto data_output_desc = data_op_desc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(data_output_desc);
  const auto data_output_attr = data_output_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(data_output_attr);
  GE_ASSERT_TRUE(data_output_attr->axis.size() == data_output_attr->repeats.size());
  GE_ASSERT_TRUE(data_output_attr->axis.size() == data_output_attr->strides.size());
  AscNodeAttr *data_node_attr = data_op_desc->GetAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(data_node_attr);

  const auto load_op_desc = load_node->GetOpDesc();
  const auto load_output_desc = load_op_desc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(load_output_desc);
  const auto load_output_attr = load_output_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(load_output_attr);
  // 考虑到后续增加transpose反推，data和load的axis可能不一致，删除data和load的axis一致校验
  GE_ASSERT_TRUE(load_output_attr->axis.size() == load_output_attr->repeats.size());
  AscNodeAttr *load_node_attr = load_op_desc->GetAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(load_node_attr);

  temp_data_attr.axis = data_output_attr->axis;
  temp_data_attr.repeats = data_output_attr->repeats;
  temp_data_attr.strides = data_output_attr->strides;

  temp_load_attr.axis = load_output_attr->axis;
  temp_load_attr.repeats = load_output_attr->repeats;
  temp_load_attr.strides = load_output_attr->strides;

  GELOGD("SliceGetNodeAttr: before back step, data node %s(%s), data_output_attr repeats:%s strides:%s "
         "axis:%s, sched axis:%s. load node %s(%s), load_output_attr repeats:%s strides:%s axis:%s, sched axis:%s.",
         data_node->GetNamePtr(), data_node->GetType().c_str(),
         AutofuseUtils::VectorToStr(data_output_attr->repeats).c_str(),
         AutofuseUtils::VectorToStr(data_output_attr->strides).c_str(),
         AutofuseUtils::VectorToStr(data_output_attr->axis).c_str(),
         AutofuseUtils::VectorToStr(data_node_attr->sched.axis).c_str(), load_node->GetNamePtr(),
         load_node->GetType().c_str(), AutofuseUtils::VectorToStr(load_output_attr->repeats).c_str(),
         AutofuseUtils::VectorToStr(load_output_attr->strides).c_str(),
         AutofuseUtils::VectorToStr(load_output_attr->axis).c_str(),
         AutofuseUtils::VectorToStr(load_node_attr->sched.axis).c_str());
  return SUCCESS;
}

// slice的load apply view的处理
Status ApplyViewOpSliceLoad(const NodePtr &load_node, ViewOpAttrInfo &attr_info) {
  auto op_desc = load_node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  AscNodeAttr *node_attr = op_desc->GetAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(node_attr);
  auto output_desc = op_desc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(output_desc);
  auto output_attr = output_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(output_attr);
  GE_ASSERT_TRUE(node_attr->sched.axis.size() == output_attr->repeats.size());

  auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(node_attr->ir_attr.get());
  GE_ASSERT_NOTNULL(load_attr);
  Expression offset_origin;
  (void)load_attr->GetOffset(offset_origin);
  GELOGD("slice load node apply viewop before, node %s(%s) output repeats:%s strides:%s offset:%s.",
         load_node->GetNamePtr(), load_node->GetType().c_str(),
         AutofuseUtils::VectorToStr(output_attr->repeats).c_str(),
         AutofuseUtils::VectorToStr(output_attr->strides).c_str(), offset_origin.Serialize().get());

  auto &slice_info = attr_info.slice_info;
  for (auto index = 0U; index < slice_info.backend_strides.size(); index++) {
    output_attr->strides[index] = slice_info.backend_strides[index];
  }

  GE_ASSERT_SUCCESS(load_attr->SetOffset(slice_info.offset_backend));
  GELOGD("slice load node apply view op after, node %s(%s) output repeats:%s strides:%s offset:%s.",
         load_node->GetNamePtr(), load_node->GetType().c_str(),
         AutofuseUtils::VectorToStr(output_attr->repeats).c_str(),
         AutofuseUtils::VectorToStr(output_attr->strides).c_str(), slice_info.offset_backend.Serialize().get());
  return SUCCESS;
}

// Slice apply处理函数
Status BackendUtils::ApplyViewOpSlice(const AscNodeAttr *node_attr, AscTensorAttr *output_attr, const NodePtr &data_node,
                                      const NodePtr &load_node, ViewOpAttrInfo &attr_info) {
  bool curr_node_slice_op_flag = false;
  Expression curr_load_offset;
  if (!attr_info.slice_info.two_slice_node_flag) {
    return SUCCESS;
  }

  // 将原始的 axis、repeats、strides 保存到临时变量, 每一次反推后修改temp_data_attr后，把temp_data_attr给下一次反推用
  TensorAttrInfo temp_data_attr;
  TensorAttrInfo temp_load_attr;
  SliceGetNodeAttr(temp_data_attr, temp_load_attr, data_node, load_node);

  curr_node_slice_op_flag = IsSlice(temp_data_attr, temp_load_attr, attr_info);
  if (!curr_node_slice_op_flag) {
    return SUCCESS;
  }
  GE_ASSERT_SUCCESS(SliceGetNodeOffset(load_node, curr_load_offset, curr_node_slice_op_flag));

  GE_ASSERT_SUCCESS(SliceCalcOffsetAndStridePerAxis(temp_data_attr, temp_load_attr, attr_info, curr_load_offset, false));
  // 计算最终需要更新的offset以及stride
  GE_ASSERT_SUCCESS(ApplyViewOpFinalInfoSlice(temp_data_attr, temp_load_attr, attr_info));

  // 需要将pre_data的节点信息更新到data节点的输出属性上
  auto &slice_info = attr_info.slice_info;
  for (auto index = 0U; index < slice_info.pre_data_repeat_save.size(); index++) {
    output_attr->repeats[index] = slice_info.pre_data_repeat_save[index];
    output_attr->strides[index] = slice_info.pre_data_strides_save[index];
  }

  // 将前面反推出来的offset以及stride更新到load节点上信息更新到当前节点的信息上
  GE_ASSERT_SUCCESS(ApplyViewOpSliceLoad(load_node, attr_info));
  return SUCCESS;
}

Status BackendUtils::BackSteppingViewOpPro(TensorAttrInfo &temp_data_attr, TensorAttrInfo &temp_load_attr,
                                           const NodePtr &load_node, ViewOpAttrInfo &attr_info) {
  GE_ASSERT_SUCCESS(BackSteppingViewOpBroadcast(temp_data_attr, temp_load_attr, attr_info));
  GE_ASSERT_SUCCESS(BackSteppingViewOpTranspose(temp_data_attr, temp_load_attr, attr_info));
  GE_ASSERT_SUCCESS(BackSteppingViewOpSlice(temp_data_attr, temp_load_attr, load_node, attr_info));
  return SUCCESS;
}

Status BackendUtils::ApplyViewOpPro(const AscNodeAttr *node_attr, AscTensorAttr *output_attr, const NodePtr &data_node,
                                    const NodePtr &load_node, ViewOpAttrInfo &attr_info) {
  GE_ASSERT_SUCCESS(ApplyViewOpBroadcast(node_attr, output_attr, attr_info));
  GE_ASSERT_SUCCESS(ApplyViewOpTranspose(node_attr, output_attr, attr_info));
  GE_ASSERT_SUCCESS(ApplyViewOpSlice(node_attr, output_attr, data_node, load_node, attr_info));
  return SUCCESS;
}

Status BackendUtils::BackSteppingViewOp(const NodePtr &data_node, const NodePtr &load_node, ViewOpAttrInfo &attr_info) {
  // 将原始的 axis、repeats、strides 保存到临时变量, 每一次反推后修改temp_data_attr后，把temp_data_attr给下一次反推用
  TensorAttrInfo temp_data_attr;
  TensorAttrInfo temp_load_attr;
  SliceGetNodeAttr(temp_data_attr, temp_load_attr, data_node, load_node);

  // 调用对应的处理函数
  GE_ASSERT_SUCCESS(BackSteppingViewOpPro(temp_data_attr, temp_load_attr, load_node, attr_info));

  return SUCCESS;
}

Status BackendUtils::ApplyViewOp(const NodePtr &data_node, const NodePtr &load_node, ViewOpAttrInfo &attr_info) {
  auto op_desc = data_node->GetOpDesc();
  AscNodeAttr *node_attr = op_desc->GetAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(node_attr);

  const auto data_desc = op_desc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(data_desc);
  const auto data_attr = data_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(data_attr);

  auto output_desc = op_desc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(output_desc);
  auto output_attr = output_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(output_attr);
  GE_ASSERT_TRUE(node_attr->sched.axis.size() == output_attr->repeats.size());
  GELOGD("apply viewop before, node %s(%s) output repeats:%s strides:%s.", data_node->GetNamePtr(),
         data_node->GetType().c_str(), AutofuseUtils::VectorToStr(output_attr->repeats).c_str(),
         AutofuseUtils::VectorToStr(output_attr->strides).c_str());

  GE_ASSERT_SUCCESS(ApplyViewOpPro(node_attr, output_attr, data_node, load_node, attr_info));
  GELOGD("apply view op after, node %s(%s) output repeats:%s strides:%s.", data_node->GetNamePtr(),
         data_node->GetType().c_str(), AutofuseUtils::VectorToStr(output_attr->repeats).c_str(),
         AutofuseUtils::VectorToStr(output_attr->strides).c_str());

  return SUCCESS;
}

// 把一个node的输出Tensor信息转移到其他节点
Status BackendUtils::TransferOutputTensorToOtherNode(const NodePtr &src_node, const NodePtr &node,
                                                     const std::vector<int64_t> &broadcast_info) {
  auto src_op_desc = src_node->GetOpDesc();
  GE_ASSERT_NOTNULL(src_op_desc);
  auto src_output_desc = src_op_desc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(src_output_desc);
  auto src_output_attr = src_output_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(src_output_attr);
  AscNodeAttr *src_node_attr = src_op_desc->GetAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(src_node_attr);
  auto op_desc = node->GetOpDesc();
  auto output_desc = op_desc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(output_desc);
  auto output_attr = output_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(output_attr);
  AscNodeAttr *node_attr = op_desc->GetAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(node_attr);
  output_attr->repeats = src_output_attr->repeats;
  output_attr->strides = src_output_attr->strides;
  output_attr->axis = src_output_attr->axis;
  node_attr->sched.axis = src_node_attr->sched.axis;
  for (const auto &axis_id : broadcast_info) {
    GE_ASSERT_TRUE(static_cast<size_t>(axis_id) < output_attr->strides.size(), "%lu VS %zu", axis_id,
                   output_attr->strides.size());
    output_attr->strides[axis_id] = kSymbolZero;
  }
  GELOGD(
      "transfer node %s(%s) output repeats:%s strides:%s axis:%s sched axis:%s to node %s(%s) output repeats:%s "
      "strides:%s axis:%s  sched axis:%s.",
      src_node->GetNamePtr(), src_node->GetType().c_str(), AutofuseUtils::VectorToStr(src_output_attr->repeats).c_str(),
      AutofuseUtils::VectorToStr(src_output_attr->strides).c_str(),
      AutofuseUtils::VectorToStr(src_output_attr->axis).c_str(),
      AutofuseUtils::VectorToStr(src_node_attr->sched.axis).c_str(), node->GetNamePtr(), node->GetType().c_str(),
      AutofuseUtils::VectorToStr(output_attr->repeats).c_str(),
      AutofuseUtils::VectorToStr(output_attr->strides).c_str(), AutofuseUtils::VectorToStr(output_attr->axis).c_str(),
      AutofuseUtils::VectorToStr(node_attr->sched.axis).c_str());
  
  GELOGD("src_node->GetType():%s node->GetType():%s ", src_node->GetType().c_str(), node->GetType().c_str());
  if((src_node->GetType() == kLoadType) && (node->GetType() == kLoadType)) {
    auto node_attr_ptr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(node_attr->ir_attr.get());
    GE_ASSERT_NOTNULL(node_attr_ptr);
    auto src_node_attr_ptr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(src_node_attr->ir_attr.get());
    GE_ASSERT_NOTNULL(src_node_attr_ptr);
    Expression offset;
    (void)src_node_attr_ptr->GetOffset(offset);
    node_attr_ptr->SetOffset(offset);
  }
  return SUCCESS;
}

Status BackendUtils::FindPrefaceLoadNodes(const OutDataAnchorPtr &o_anchor, std::vector<NodePtr> &nodes) {
  auto node = o_anchor->GetOwnerNode();
  if (node->GetType() == "Load") {
    nodes.push_back(node);
    GELOGD("find ascgraph pre load node %s(%s).", node->GetNamePtr(), node->GetType().c_str());
    return SUCCESS;
  }

  for (size_t i = 0U; i < node->GetInDataNodesSize(); i++) {
    const auto in_anchor = node->GetInDataAnchor(i);
    const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
    GE_ASSERT_SUCCESS(FindPrefaceLoadNodes(peer_out_anchor, nodes));
  }
  return SUCCESS;
}

Status BackendUtils::ProcessViewOps(const NodePtr &store_peer_node, const NodePtr &data_node,
                                    const NodePtr &load_node) {
  std::vector<NodePtr> load_nodes;
  GE_ASSERT_SUCCESS(FindPrefaceLoadNodes(store_peer_node->GetOutDataAnchor(0), load_nodes));
  for (const auto &pre_load_node : load_nodes) {
    const auto &load_in_anchor = pre_load_node->GetInDataAnchor(0);
    GE_ASSERT_NOTNULL(load_in_anchor);
    const auto node_out_anchor = load_in_anchor->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(node_out_anchor);
    const auto pre_data_node = node_out_anchor->GetOwnerNode();
    GE_ASSERT_NOTNULL(pre_data_node);
    if (IsSimplestLoad(pre_load_node, pre_data_node)) {
      // 如果前序的load是不包含view操作，直接更新data output tensor
      GELOGD(
          "data node: %s(%s) is view , pre graph not reduction, and pre data node: %s(%s) is no view, transfer "
          "data output tensor to pre data node.",
          data_node->GetNamePtr(), data_node->GetType().c_str(), pre_data_node->GetNamePtr(),
          pre_data_node->GetType().c_str());
      GE_ASSERT_SUCCESS(TransferOutputTensorToOtherNode(data_node, pre_data_node));
      GE_ASSERT_SUCCESS(TransferOutputTensorToOtherNode(load_node, pre_load_node));
    } else {
      // 如果前序load包含view操作，需要先反推出view具体操作，然后应用到当前data上
      GELOGD(
          "data node: %s(%s) is view , pre graph not reduction, and pre data node: %s(%s) is view, "
          "back step cur view and apply pre view.",
          data_node->GetNamePtr(), data_node->GetType().c_str(), pre_data_node->GetNamePtr(),
          pre_data_node->GetType().c_str());
      ViewOpAttrInfo attr_info;
      GE_ASSERT_SUCCESS(BackSteppingViewOp(pre_data_node, pre_load_node, attr_info));
      GE_ASSERT_SUCCESS(ApplyViewOp(data_node, load_node, attr_info));
      GE_ASSERT_SUCCESS(TransferOutputTensorToOtherNode(data_node, pre_data_node));
      GE_ASSERT_SUCCESS(TransferOutputTensorToOtherNode(load_node, pre_load_node));
    }
  }
  return SUCCESS;
}

Status BackendUtils::DeleteInvalidLoad(const NodePtr &store_peer_node, const OutDataAnchorPtr &in_anchor_peer,
                                       const NodePtr &data_node, bool is_reduction) {
  const auto size = store_peer_node->GetAllOutDataAnchors().size();
  GE_ASSERT_TRUE(size > 0U);
  std::vector<int32_t> node_output_map(size, -1);
  GE_ASSERT_TRUE(static_cast<size_t>(in_anchor_peer->GetIdx()) < node_output_map.size(), "size %d VS size %zu",
                 in_anchor_peer->GetIdx(), node_output_map.size());
  node_output_map[in_anchor_peer->GetIdx()] = 0;

  bool is_replaced = false;
  for (auto load_in_anchor : in_anchor_peer->GetPeerInDataAnchors()) {
    GE_ASSERT_NOTNULL(load_in_anchor);
    auto load_node = load_in_anchor->GetOwnerNode();
    GE_ASSERT_NOTNULL(load_node);
    if (load_node->GetType() != kLoadType) {
      continue;
    }
    // 如果load包含了view操作，我们不能删除load节点
    if (!IsSimplestLoad(load_node, data_node)) {
      if (is_reduction) {
        GELOGD(
            "data node: %s(%s) is view and pre graph have view node, transfer data output tensor to store peer node.",
            data_node->GetNamePtr(), data_node->GetType().c_str());
        // 如果是reduction的输出需要把data输出Tensor更新到store_peer_node节点上
        GE_ASSERT_SUCCESS(TransferOutputTensorToOtherNode(data_node, store_peer_node));
        continue;
      } else {
        // 如果load有多个只需用一个去刷新前序load，存在多个load场景说明合并过，view操作一定都是相同的
        if (!is_replaced) {
          is_replaced = true;
          // 如果是非reduction场景的话需要把这个data信息更新到前序子图的data上
          GE_ASSERT_SUCCESS(ProcessViewOps(store_peer_node, data_node, load_node));
        }
      }
    }
    GELOGI("delete load node %s(%s), input map {}, output map %s.", load_node->GetNamePtr(),
           load_node->GetType().c_str(), AutofuseUtils::VectorToStr(node_output_map).c_str());
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::ReplaceNodeDataAnchors(store_peer_node, load_node, {}, node_output_map));
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveNodeWithoutRelink(load_node->GetOwnerComputeGraph(), load_node));
    NodeUtils::UnlinkAll(*load_node);
  }
  return SUCCESS;
}

Status BackendUtils::CreateSubGraphInput(const ComputeGraphPtr &sub_graph, const NodePtr &node, uint32_t in_nums,
                                         const std::vector<std::pair<ge::NodePtr, int32_t>> &pre_nodes,
                                         bool need_inherit_pre_node_tensor) {
  for (auto input_idx = 0U; input_idx < in_nums; input_idx++) {
    OpDescBuilder op_desc_builder("data_" + std::to_string(AutofuseUtils::GenUniqueNumber()), kDataType);
    op_desc_builder.AddInput("x");
    op_desc_builder.AddOutput("y");
    const auto &op_desc = op_desc_builder.Build();
    const auto &data_node = sub_graph->AddNode(op_desc);
    GE_ASSERT_SUCCESS(data_node->SetOwnerComputeGraph(sub_graph));
    GE_ASSERT_NOTNULL(data_node);

    // fused中data需要继承前序node的输出tensor，但是序列化的时候不需要继承该信息
    if (need_inherit_pre_node_tensor) {
      GE_ASSERT_TRUE(static_cast<size_t>(input_idx) < pre_nodes.size(), "size %u VS size %zu", input_idx,
                     pre_nodes.size());
      auto pre_node_op_desc = pre_nodes[input_idx].first->GetOpDescBarePtr();
      auto pre_node_desc = pre_node_op_desc->MutableOutputDesc(pre_nodes[input_idx].second);
      GE_ASSERT_NOTNULL(pre_node_desc);
      auto pre_node_attr = pre_node_desc->GetAttrsGroup<ge::SymbolicDescAttr>();
      GE_ASSERT_NOTNULL(pre_node_attr);
      auto data_desc = op_desc->MutableOutputDesc(0);
      GE_ASSERT_NOTNULL(data_desc);
      auto data_attr = data_desc->GetOrCreateAttrsGroup<ge::SymbolicDescAttr>();
      GE_ASSERT_NOTNULL(data_attr);
      *data_attr = *pre_node_attr;
    }
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), node->GetInDataAnchor(input_idx)));
  }
  GELOGD("node %s(%s) in num(%u), create subgraph input success.", node->GetNamePtr(), node->GetType().c_str(),
         in_nums);
  return SUCCESS;
}

NodePtr BackendUtils::CreateNetOutput(const ComputeGraphPtr &sub_graph, uint32_t out_nums) {
  OpDescBuilder op_desc_builder("netoutput_" + std::to_string(AutofuseUtils::GenUniqueNumber()), kNetOutputType);
  for (auto output_idx = 0U; output_idx < out_nums; output_idx++) {
    op_desc_builder.AddInput("x_" + std::to_string(output_idx));
    op_desc_builder.AddOutput("y_" + std::to_string(output_idx));
  }
  const auto &op_desc = op_desc_builder.Build();
  const auto &net_output_node = sub_graph->AddNode(op_desc);
  GE_ASSERT_SUCCESS(net_output_node->SetOwnerComputeGraph(sub_graph));
  GE_ASSERT_NOTNULL(net_output_node);
  for (auto output_idx = 0U; output_idx < out_nums; output_idx++) {
    auto input_desc = op_desc->MutableInputDesc(output_idx);
    GE_ASSERT_NOTNULL(input_desc);
    auto input_attr = input_desc->GetOrCreateAttrsGroup<ge::SymbolicDescAttr>();
    GE_ASSERT_NOTNULL(input_attr);
    auto output_desc = op_desc->MutableOutputDesc(output_idx);
    GE_ASSERT_NOTNULL(output_desc);
    auto output_attr = output_desc->GetOrCreateAttrsGroup<ge::SymbolicDescAttr>();
    GE_ASSERT_NOTNULL(output_attr);
  }
  return net_output_node;
}

Status BackendUtils::CreateSubGraphOutput(const ComputeGraphPtr &sub_graph, const NodePtr &node, uint32_t out_nums,
                                          const std::vector<uint32_t> &node_output_index) {
  const auto net_output_node = CreateNetOutput(sub_graph, out_nums);
  GE_ASSERT_NOTNULL(net_output_node);
  for (auto output_idx = 0U; output_idx < out_nums; output_idx++) {
    GE_ASSERT_TRUE(static_cast<size_t>(output_idx) < node_output_index.size(), "size %zu VS size %zu", output_idx,
                   node_output_index.size());
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(node->GetOutDataAnchor(node_output_index[output_idx]),
                                                net_output_node->GetInDataAnchor(output_idx)));
    auto op_desc = net_output_node->GetOpDescBarePtr();
    auto input_desc = op_desc->MutableInputDesc(output_idx);
    GE_ASSERT_NOTNULL(input_desc);
    auto input_attr = input_desc->GetAttrsGroup<ge::SymbolicDescAttr>();
    GE_ASSERT_NOTNULL(input_attr);
    auto node_op_desc = node->GetOpDescBarePtr();
    auto node_output_desc = node_op_desc->MutableOutputDesc(node_output_index[output_idx]);
    GE_ASSERT_NOTNULL(node_output_desc);
    auto node_attr = node_output_desc->GetAttrsGroup<ge::SymbolicDescAttr>();
    GE_ASSERT_NOTNULL(node_attr);
    *input_attr = *node_attr;
  }
  GELOGD("node %s(%s) out num(%u), create subgraph output success.", node->GetNamePtr(), node->GetType().c_str(),
         out_nums);
  return SUCCESS;
}

bool BackendUtils::IsOutputNode(const NodePtr &node) {
  if (node->GetType() == kOutputType) {
    return true;
  }
  return false;
}

bool BackendUtils::IsInputNode(const NodePtr &node) {
  if (node->GetType() == kDataType) {
    return true;
  }
  return false;
}

bool BackendUtils::IsNetOutputNode(const NodePtr &node) {
  if (node->GetType() == kNetOutputType) {
    return true;
  }
  return false;
}

bool BackendUtils::IsCanFuseBlackList(const NodePtr &node) {
  if (IsNetOutputNode(node) || IsInputNode(node) || IsOutputNode(node)) {
    GELOGI("node %s(%s) no need fuse.", node->GetNamePtr(), node->GetType().c_str());
    return true;
  }
  return false;
}

AutoFuseAttrs *BackendUtils::GetNodeAutoFuseAttr(const NodePtr &node) {
  auto op_desc = node->GetOpDescBarePtr();
  GE_ASSERT_NOTNULL(op_desc);
  auto attr = op_desc->GetAttrsGroup<AutoFuseAttrs>();
  return attr;
}

bool BackendUtils::IsBackendFuseNode(const NodePtr &node) {
  auto attr = GetNodeAutoFuseAttr(node);
  if (attr == nullptr) {
    GELOGI("node %s(%s) auto fuse attr is null, no need fuse.", node->GetNamePtr(), node->GetType().c_str());
    return false;
  }
  auto fuse_asc_graph = attr->GetAscGraph();
  auto fuse_compute_graph = attr->GetFuseComputeGraph();
  if (fuse_asc_graph == nullptr && fuse_compute_graph == nullptr) {
    GELOGD("node %s(%s) fused graph attr null, no need fuse.", node->GetNamePtr(), node->GetType().c_str());
    return false;
  }
  return true;
}

const std::shared_ptr<AscGraph> BackendUtils::GetNodeFusedAscGraph(const NodePtr &node) {
  auto attr = GetNodeAutoFuseAttr(node);
  GE_ASSERT_NOTNULL(attr);
  return attr->GetAscGraph();
}

ComputeGraphPtr BackendUtils::GetNodeFusedComputeGraph(const NodePtr &node) {
  auto attr = GetNodeAutoFuseAttr(node);
  GE_ASSERT_NOTNULL(attr);
  return attr->GetFuseComputeGraph();
}

Status BackendUtils::AddInputOutputNodesForAscGraph(const ComputeGraphPtr &asc_graph) {
  auto index = 0U;
  if (!asc_graph->GetInputNodes().empty() && !asc_graph->GetOutputNodes().empty()) {
    return SUCCESS;
  }
  for (const auto &asc_node : asc_graph->GetAllNodes()) {
    if (IsInputNode(asc_node)) {
      GE_ASSERT_NOTNULL(asc_graph->AddInputNode(asc_node));
    } else if (IsOutputNode(asc_node)) {
      GE_ASSERT_NOTNULL(asc_graph->AddOutputNodeByIndex(asc_node, index++));
    }
  }
  return SUCCESS;
}

Status BackendUtils::GetNodeFusedGraph(const NodePtr &node, ComputeGraphPtr &fused_graph) {
  if (node->GetType() == kFusedAscBackendType) {
    auto graph = GetNodeFusedComputeGraph(node);
    fused_graph = graph;
  } else if (node->GetType() == kAscBackendType) {
    auto asc_graph = GetNodeFusedAscGraph(node);
    GE_ASSERT_NOTNULL(asc_graph);
    fused_graph = AscGraphUtils::GetComputeGraph(*asc_graph);
    GE_ASSERT_SUCCESS(AddInputOutputNodesForAscGraph(fused_graph));
  } else {
    return FAILED;
  }
  GE_ASSERT_NOTNULL(fused_graph);
  return SUCCESS;
}

void BackendUtils::GetOutputMap(const std::vector<std::pair<int32_t, int32_t>> &link_map,
                                const uint32_t node_out_node_size, std::vector<int32_t> &node_output_map) {
  for (auto i = 0U; i < node_out_node_size; i++) {
    auto it = std::find_if(link_map.begin(), link_map.end(), [i](const std::pair<int32_t, int32_t> &pair) {
      return static_cast<uint32_t>(pair.first) == i;
    });
    if (it != link_map.end()) {
      continue;
    }

    node_output_map.push_back(i);
  }
}

// 更新子图的fused_subgraph_outputs属性，保证融合后的节点输出和ascgraph的输出节点对应，简化对子图输出的管理
Status BackendUtils::UpdateSubgraphOutputAttr(const ComputeGraphPtr &subgraph, const NodePtr &node) {
  if ((node->GetType() != kAscBackendType)) {
    GELOGD("node %s(%s) no need update subgraph output attr.", node->GetNamePtr(), node->GetType().c_str());
    return SUCCESS;
  }
  GE_ASSERT_SUCCESS(AddInputOutputNodesForAscGraph(subgraph));
  auto autofuse_attr = GetNodeAutoFuseAttr(node);
  GE_ASSERT_NOTNULL(autofuse_attr);
  auto &outputs = GetInterAttrs(autofuse_attr).fused_subgraph_outputs;
  auto subgraph_outputs = subgraph->GetOutputNodes();
  if (outputs.empty()) {
    const auto node_out_data_size = node->GetAllOutDataAnchorsSize();
    for (auto node_output = 0U; node_output < node_out_data_size; node_output++) {
      const auto node_out_anchor = node->GetOutDataAnchor(node_output);
      GE_ASSERT_NOTNULL(node_out_anchor);
      const auto &node_peer_anchors = node_out_anchor->GetPeerInDataAnchors();
      for (size_t i = 0U; i < node_peer_anchors.size(); i++) {
        GE_ASSERT_TRUE(static_cast<size_t>(node_output) < subgraph_outputs.size(), "size %zu VS size %zu", node_output,
                       subgraph_outputs.size());
        outputs.push_back(subgraph_outputs.at(node_output));
      }
      if (node_peer_anchors.empty()) {
        outputs.push_back(subgraph_outputs.at(node_output));
      }
    }
  } else {
    GE_ASSERT_SUCCESS(ResetFusedSubgraphOutputsAttr(node));
  }
  return SUCCESS;
}

Status BackendUtils::UpdateSubGraphOutput(std::vector<ge::NodePtr> &outputs,
                                          const std::vector<std::pair<int32_t, int32_t>> &subgraph_link_map) {
  std::set<size_t, std::greater<size_t>> positions_to_remove;
  for (const auto &link : subgraph_link_map) {
    GELOGD("need delete subgraph output node index=%u.", link.first);
    positions_to_remove.emplace(link.first);
  }
  for (const size_t pos : positions_to_remove) {
    GE_ASSERT_TRUE(static_cast<size_t>(pos) < outputs.size(), "size %zu VS size %zu", pos, outputs.size());
    outputs.erase(outputs.begin() + pos);
  }
  return SUCCESS;
}

Status BackendUtils::CreateNewNodeInputDescAttr(const NodePtr &new_node, const NodePtr &node1, const NodePtr &node2,
                                                const std::vector<int32_t> &node1_input_map,
                                                const std::vector<int32_t> &node2_input_map) {
  auto op_desc = new_node->GetOpDescBarePtr();
  GE_ASSERT_NOTNULL(op_desc);
  auto input_idx = 0U;
  for (input_idx = 0U; input_idx < node1_input_map.size(); input_idx++) {
    auto input_desc = op_desc->MutableInputDesc(input_idx);
    GE_ASSERT_NOTNULL(input_desc);
    auto input_attr = input_desc->GetOrCreateAttrsGroup<ge::SymbolicDescAttr>();
    GE_ASSERT_NOTNULL(input_attr);

    auto node1_op_desc = node1->GetOpDescBarePtr();
    const auto node1_input_desc = node1_op_desc->MutableInputDesc(node1_input_map[input_idx]);
    GE_ASSERT_NOTNULL(node1_input_desc);
    auto node1_attr = node1_input_desc->GetOrCreateAttrsGroup<ge::SymbolicDescAttr>();
    GE_ASSERT_NOTNULL(node1_attr);

    input_desc->SetOriginShape(node1_input_desc->GetOriginShape());
    input_desc->SetShape(node1_input_desc->GetShape());
    input_desc->SetDataType(node1_input_desc->GetDataType());
    input_desc->SetOriginDataType(node1_input_desc->GetOriginDataType());
    *input_attr = *node1_attr;
  }
  for (; input_idx < node2_input_map.size(); input_idx++) {
    auto input_desc = op_desc->MutableInputDesc(input_idx);
    GE_ASSERT_NOTNULL(input_desc);
    auto input_attr = input_desc->GetOrCreateAttrsGroup<ge::SymbolicDescAttr>();
    GE_ASSERT_NOTNULL(input_attr);

    auto node2_op_desc = node2->GetOpDescBarePtr();
    const auto node2_input_desc = node2_op_desc->MutableInputDesc(node2_input_map[input_idx]);
    GE_ASSERT_NOTNULL(node2_input_desc);
    auto node2_attr = node2_input_desc->GetOrCreateAttrsGroup<ge::SymbolicDescAttr>();
    GE_ASSERT_NOTNULL(node2_attr);

    input_desc->SetOriginShape(node2_input_desc->GetOriginShape());
    input_desc->SetShape(node2_input_desc->GetShape());
    input_desc->SetDataType(node2_input_desc->GetDataType());
    input_desc->SetOriginDataType(node2_input_desc->GetOriginDataType());
    *input_attr = *node2_attr;
  }
  return SUCCESS;
}

Status BackendUtils::CreateNewNodeOutputDescAttr(const NodePtr &new_node, const NodePtr &node1, const NodePtr &node2,
                                                 const std::vector<int32_t> &node1_output_map,
                                                 const std::vector<int32_t> &node2_output_map) {
  auto op_desc = new_node->GetOpDescBarePtr();
  GE_ASSERT_NOTNULL(op_desc);
  auto output_idx = 0U;
  for (output_idx = 0U; output_idx < node1_output_map.size(); output_idx++) {
    auto output_desc = op_desc->MutableOutputDesc(output_idx);
    GE_ASSERT_NOTNULL(output_desc);
    auto output_attr = output_desc->GetOrCreateAttrsGroup<ge::SymbolicDescAttr>();
    GE_ASSERT_NOTNULL(output_attr);

    auto node1_op_desc = node1->GetOpDescBarePtr();
    auto node1_output_desc = node1_op_desc->MutableOutputDesc(node1_output_map[output_idx]);
    GE_ASSERT_NOTNULL(node1_output_desc);
    auto node1_attr = node1_output_desc->GetOrCreateAttrsGroup<ge::SymbolicDescAttr>();
    GE_ASSERT_NOTNULL(node1_attr);

    output_desc->SetOriginShape(node1_output_desc->GetOriginShape());
    output_desc->SetShape(node1_output_desc->GetShape());
    output_desc->SetDataType(node1_output_desc->GetDataType());
    output_desc->SetOriginDataType(node1_output_desc->GetOriginDataType());
    *output_attr = *node1_attr;
  }
  for (; output_idx < node2_output_map.size(); output_idx++) {
    auto output_desc = op_desc->MutableOutputDesc(output_idx);
    GE_ASSERT_NOTNULL(output_desc);
    auto output_attr = output_desc->GetOrCreateAttrsGroup<ge::SymbolicDescAttr>();
    GE_ASSERT_NOTNULL(output_attr);

    auto node2_op_desc = node2->GetOpDescBarePtr();
    auto node2_output_desc = node2_op_desc->MutableOutputDesc(node2_output_map[output_idx]);
    GE_ASSERT_NOTNULL(node2_output_desc);
    auto node2_attr = node2_output_desc->GetOrCreateAttrsGroup<ge::SymbolicDescAttr>();
    GE_ASSERT_NOTNULL(node2_attr);

    output_desc->SetOriginShape(node2_output_desc->GetOriginShape());
    output_desc->SetShape(node2_output_desc->GetShape());
    output_desc->SetDataType(node2_output_desc->GetDataType());
    output_desc->SetOriginDataType(node2_output_desc->GetOriginDataType());
    *output_attr = *node2_attr;
  }
  return SUCCESS;
}

Status BackendUtils::TryRemoveNodesCtrEdges(const NodePtr &node1, const NodePtr &node2) {
  auto node1_out_anchor = node1->GetOutControlAnchor();
  GE_ASSERT_NOTNULL(node1_out_anchor);
  for (const auto &in_anchor : node1_out_anchor->GetPeerInControlAnchors()) {
    auto peer_node = in_anchor->GetOwnerNode();
    if (peer_node == node2) {
      GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(node1_out_anchor, in_anchor));
    }
  }
  return SUCCESS;
}

NodePtr BackendUtils::GetDataNextNode(const NodePtr &data) {
  auto data_out_anchor = data->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(data_out_anchor);
  auto data_out_size = data_out_anchor->GetPeerInDataAnchors().size();
  GE_ASSERT_TRUE(data_out_size > 0U);
  auto data_out_anchor_peer = data_out_anchor->GetPeerInDataAnchors().at(0);
  GE_ASSERT_NOTNULL(data_out_anchor_peer);
  return data_out_anchor_peer->GetOwnerNode();
}

Status BackendUtils::DumpAscGraph(const NodePtr &node) {
  if (!IsLogEnable(GE_MODULE_NAME, DLOG_DEBUG)) {
    return SUCCESS;
  }
  if (node->GetType() == kAscBackendType) {
    ComputeGraphPtr graph;
    GE_ASSERT_SUCCESS(GetNodeFusedGraph(node, graph));
    GELOGD("\n  ascgraph name:(%s)", graph->GetName().c_str());
    for (const auto &asc_node : graph->GetAllNodes()) {
      auto asc_node_op_desc = asc_node->GetOpDesc();
      GE_ASSERT_NOTNULL(asc_node_op_desc);
      AscNodeAttr *asc_node_attr = asc_node_op_desc->GetAttrsGroup<AscNodeAttr>();
      GE_ASSERT_NOTNULL(asc_node_attr);
      GELOGD("\n    node name:%s(%s)\n     sched axis(%s)", asc_node->GetName().c_str(), asc_node->GetType().c_str(),
             AutofuseUtils::VectorToStr(asc_node_attr->sched.axis).c_str());
      for (auto index = 0U; index < asc_node_op_desc->GetAllOutputsDescSize(); index++) {
        auto asc_node_output_desc = asc_node_op_desc->MutableOutputDesc(index);
        GE_ASSERT_NOTNULL(asc_node_output_desc);
        auto asc_node_tensor_attr = asc_node_output_desc->GetAttrsGroup<AscTensorAttr>();
        GE_ASSERT_NOTNULL(asc_node_tensor_attr);
        GELOGD("\n        tensor[%u]: repeats(%s), strides(%s), axis(%s).", index,
               AutofuseUtils::VectorToStr(asc_node_tensor_attr->repeats).c_str(),
               AutofuseUtils::VectorToStr(asc_node_tensor_attr->strides).c_str(),
               AutofuseUtils::VectorToStr(asc_node_tensor_attr->axis).c_str());
      }
    }

    auto graph_attr = graph->GetAttrsGroup<AscGraphAttr>();
    GE_ASSERT_NOTNULL(graph_attr);
    for (auto &axis_info : graph_attr->axis) {
      GELOGD("\n  axis info: axis name(%s), axis id(%ld), axis size(%s).", axis_info->name.c_str(), axis_info->id,
             std::string(axis_info->size.Str().get()).c_str());
    }
  } else if (node->GetType() == kFusedAscBackendType) {
    ComputeGraphPtr graph;
    GE_ASSERT_SUCCESS(GetNodeFusedGraph(node, graph));
    GELOGD("\nfusedascgraph name:(%s)", graph->GetName().c_str());
    for (const auto &asc_node : graph->GetAllNodes()) {
      GE_ASSERT_SUCCESS(DumpAscGraph(asc_node));
    }
  } else {
    // nothing
  }
  return SUCCESS;
}

Status BackendUtils::GetAscGraphAxisGroup(const NodePtr &node, optimize::autoschedule::AxisGroup &axes_group,
                                          const AxisPairSet &axis_map) {
  auto attr = GetNodeAutoFuseAttr(node);
  GE_ASSERT_NOTNULL(attr);
  if (GetInterAttrs(attr).axis_group.y_group.empty()) {
    if ((node->GetType() != kAscBackendType)) {
      GELOGD("node(%s) fusedascbackend node no axis group info.", node->GetNamePtr());
      return FAILED;
    }
    auto asc_graph = GetNodeFusedAscGraph(node);
    GE_ASSERT_NOTNULL(asc_graph);
    GE_ASSERT_SUCCESS(GenAscGraphAxisGroup(*asc_graph, axes_group));
    GetInterAttrs(attr).axis_group = axes_group;
  } else {
    axes_group = GetInterAttrs(attr).axis_group;
  }
  GELOGD("node:%s(%s) origin group info:%s.", node->GetNamePtr(), node->GetType().c_str(),
         axes_group.ToString().c_str());
  if (ConvertAxis(axis_map, axes_group.x_group, true) != SUCCESS) {
    GELOGD("node(%s) convert xgroup axis failed.", node->GetNamePtr());
    return FAILED;
  }
  if (ConvertAxis(axis_map, axes_group.y_group, true) != SUCCESS) {
    GELOGD("node(%s) convert ygroup axis failed.", node->GetNamePtr());
    return FAILED;
  }
  if (ConvertAxis(axis_map, axes_group.r_group, true) != SUCCESS) {
    GELOGD("node(%s) convert rgroup axis failed.", node->GetNamePtr());
    return FAILED;
  }
  if (ConvertAxis(axis_map, axes_group.n_group, true) != SUCCESS) {
    GELOGD("node(%s) convert ngroup axis failed.", node->GetNamePtr());
    return FAILED;
  }
  GELOGD("node:%s(%s) convert group info:%s.", node->GetNamePtr(), node->GetType().c_str(),
         axes_group.ToString().c_str());
  return SUCCESS;
}

void BackendUtils::MergeAxesOrder(optimize::autoschedule::AxisGroup &group1,
                                  optimize::autoschedule::AxisGroup &group2) {
  std::set<size_t> merged_set;
  merged_set.insert(group1.axes_order.begin(), group1.axes_order.end());
  merged_set.insert(group2.axes_order.begin(), group2.axes_order.end());

  bool is_group1_subset = (group2.axes_order.size() == merged_set.size());
  bool is_group2_subset = (group1.axes_order.size() == merged_set.size());
  if (is_group1_subset && is_group2_subset) {
    // 如果两者互为子集，说明它们完全相同，无需合并
    // no op
  } else if (is_group1_subset) {
    // 如果 group1 是 group2 的子集，将 group2 的差异元素追加到 group1.axes_order 中
    std::vector<size_t> difference;
    std::set_difference(group2.axes_order.begin(), group2.axes_order.end(), group1.axes_order.begin(),
                        group1.axes_order.end(), std::back_inserter(difference));
    group1.axes_order.insert(group1.axes_order.end(), difference.begin(), difference.end());
    GELOGD("complete group1 axes_order size:%zu, group2 axes_order size:%zu.", group1.axes_order.size(),
           group2.axes_order.size());
  } else if (is_group2_subset) {
    // 如果 group2 是 group1 的子集，将 group1 的差异元素追加到 group2.axes_order 中
    std::vector<size_t> difference;
    std::set_difference(group1.axes_order.begin(), group1.axes_order.end(), group2.axes_order.begin(),
                        group2.axes_order.end(), std::back_inserter(difference));
    group2.axes_order.insert(group2.axes_order.end(), difference.begin(), difference.end());
    GELOGD("complete group1 axes_order size:%zu, group2 axes_order size:%zu.", group1.axes_order.size(),
           group2.axes_order.size());
  } else {
    // 如果两者都不是对方的子集，无需合并
    GELOGD("axes_order not map, can merge failed.");
  }
}

bool BackendUtils::IsCanMergeAxisGroup(optimize::autoschedule::AxisGroup &group1,
                                       optimize::autoschedule::AxisGroup &group2,
                                       optimize::autoschedule::AxisGroup &merged_axes_group) {
  GELOGD("origin group1 info:%s, group2 info:%s.", group1.ToString().c_str(), group2.ToString().c_str());

  // 两个group可能轴个数不同，比如reduce+elemwise垂直融合
  auto collect_elements = [](const std::vector<int64_t> &vec1, const std::vector<int64_t> &vec2,
                             const std::vector<int64_t> &vec3, const std::vector<int64_t> &vec4) {
    std::set<int64_t> result;
    result.insert(vec1.begin(), vec1.end());
    result.insert(vec2.begin(), vec2.end());
    result.insert(vec3.begin(), vec3.end());
    result.insert(vec4.begin(), vec4.end());
    return result;
  };
  auto group1_all_elements = collect_elements(group1.x_group, group1.y_group, group1.r_group, group1.n_group);
  auto group2_all_elements = collect_elements(group2.x_group, group2.y_group, group2.r_group, group2.n_group);

  std::set<int64_t> merged_set;
  merged_set.insert(group1_all_elements.begin(), group1_all_elements.end());
  merged_set.insert(group2_all_elements.begin(), group2_all_elements.end());

  bool is_group1_subset = (group2_all_elements.size() == merged_set.size());
  bool is_group2_subset = (group1_all_elements.size() == merged_set.size());
  if (is_group1_subset && is_group2_subset) {
    // 如果两者互为子集，说明它们完全相同，无需合并
    // no op
  } else if (is_group1_subset) {
    // 如果 group1 是 group2 的子集，将 group2 的差异元素追加到 group1.y_group 中
    std::vector<int64_t> difference;
    std::set_difference(group2_all_elements.begin(), group2_all_elements.end(), group1_all_elements.begin(),
                        group1_all_elements.end(), std::back_inserter(difference));
    group1.y_group.insert(group1.y_group.end(), difference.begin(), difference.end());
    GELOGD("complete group1 info:%s, group2 info:%s.", group1.ToString().c_str(), group2.ToString().c_str());
  } else if (is_group2_subset) {
    // 如果 group2 是 group1 的子集，将 group1 的差异元素追加到 group2.y_group 中
    std::vector<int64_t> difference;
    std::set_difference(group1_all_elements.begin(), group1_all_elements.end(), group2_all_elements.begin(),
                        group2_all_elements.end(), std::back_inserter(difference));
    group2.y_group.insert(group2.y_group.end(), difference.begin(), difference.end());
    GELOGD("complete group1 info:%s, group2 info:%s.", group1.ToString().c_str(), group2.ToString().c_str());
  } else {
    // 如果两者都不是对方的子集，无需合并
    GELOGD("axis group not map, can merge failed.");
    return false;
  }

  // 补齐axes_order
  MergeAxesOrder(group1, group2);

  auto ret = CanMergeAxisGroup(group1, group2, merged_axes_group);
  GELOGD("merged group info:%s.", merged_axes_group.ToString().c_str());
  return ret;
}

bool BackendUtils::CheckAxisSubsetRelation(const std::vector<int64_t> &axis1, const std::vector<int64_t> &axis2) {
  size_t i = 0U;
  size_t j = 0U;
  while (i < axis1.size() && j < axis2.size()) {
    if (axis1[i] == axis2[j]) {
      ++i;
    }
    ++j;
  }
  if (i == axis1.size()) {
    return true;  // axis1 是 axis2 的循序子集
  }
  i = 0U;
  j = 0U;
  while (i < axis2.size() && j < axis1.size()) {
    if (axis2[i] == axis1[j]) {
      ++i;
    }
    ++j;
  }
  if (i == axis2.size()) {
    return true;  // axis2 是 axis1 的循序子集
  }

  return false;
}

bool BackendUtils::TryAscDataNodeMerge(const NodePtr &node1, const NodePtr &node2) {
  auto asc_node_op_desc1 = node1->GetOpDesc();
  GE_ASSERT_NOTNULL(asc_node_op_desc1);
  auto asc_node_output_desc1 = asc_node_op_desc1->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(asc_node_output_desc1);
  auto asc_node_output_tensor_attr1 = asc_node_output_desc1->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(asc_node_output_tensor_attr1);
  const auto load_node1 = GetDataNextNode(node1);
  GE_ASSERT_NOTNULL(load_node1);

  auto asc_node_op_desc2 = node2->GetOpDesc();
  GE_ASSERT_NOTNULL(asc_node_op_desc2);
  auto asc_node_output_desc2 = asc_node_op_desc2->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(asc_node_output_desc2);
  auto asc_node_output_tensor_attr2 = asc_node_output_desc2->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(asc_node_output_tensor_attr2);
  const auto load_node2 = GetDataNextNode(node2);
  GE_ASSERT_NOTNULL(load_node2);
  if ((asc_node_output_tensor_attr1->repeats == asc_node_output_tensor_attr2->repeats) &&
      (asc_node_output_tensor_attr1->axis == asc_node_output_tensor_attr2->axis) &&
      (asc_node_output_tensor_attr1->strides == asc_node_output_tensor_attr2->strides)) {
    GELOGD("data node: %s(%s) and data node: %s(%s) same, data node can fuse.", node1->GetNamePtr(),
           node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str());
    return true;
  }
  // 如果有一个是view，可以把view拷贝到融合后的graph上进行融合
  if (IsSimplestLoad(load_node1, node1) && !IsSimplestLoad(load_node2, node2)) {
    GE_ASSERT_SUCCESS(TransferOutputTensorToOtherNode(node2, node1));
    const auto data1_out_anchor = node1->GetOutDataAnchor(0);
    for (const auto &node_peer_anchor : data1_out_anchor->GetPeerInDataAnchors()) {
      GE_ASSERT_NOTNULL(node_peer_anchor);
      const auto load_node = node_peer_anchor->GetOwnerNode();
      GE_ASSERT_NOTNULL(load_node);
      ViewOpAttrInfo attr_info;
      GE_ASSERT_SUCCESS(BackSteppingViewOp(node2, load_node2, attr_info));
      GE_ASSERT_SUCCESS(TransferOutputTensorToOtherNode(load_node2, load_node, attr_info.broadcast_info));
    }
    GELOGD("data node: %s(%s) is no view and data node: %s(%s) is view, data node can fuse.", node1->GetNamePtr(),
           node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str());
    return true;
  } else if (!IsSimplestLoad(load_node1, node1) && IsSimplestLoad(load_node2, node2)) {
    GELOGD("data node: %s(%s) is view and data node: %s(%s) is no view, data node can fuse.", node1->GetNamePtr(),
           node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str());
    GE_ASSERT_SUCCESS(TransferOutputTensorToOtherNode(load_node1, load_node2));
    return true;
  }
  GELOGD("data node: %s(%s) and data node: %s(%s) mismatch, data node can't fuse.", node1->GetNamePtr(),
         node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str());
  return false;
}

Status BackendUtils::ConvertAxis(const AxisPairSet &node_map, std::vector<int64_t> &base_line_axis, bool need_flash) {
  if (node_map.empty()) {
    return SUCCESS;
  }
  for (auto i = 0U; i < base_line_axis.size(); i++) {
    auto axis_id = base_line_axis[i];
    auto it = std::find_if(node_map.begin(), node_map.end(),
                           [axis_id](const std::pair<int64_t, int64_t> &pair) { return pair.first == axis_id; });
    if (it != node_map.end()) {
      if (need_flash) {
        base_line_axis[i] = it->second;
      }
    } else {
      GELOGW("subgraph can't find axis=%ld map info.", axis_id);
      return FAILED;
    }
  }
  return SUCCESS;
}

Status BackendUtils::ConvertAxis(const AxisPairSet &node_map, int64_t &axis_id, bool need_flash) {
  if (node_map.empty()) {
    return SUCCESS;
  }
  std::vector<int64_t> base_line_axis;
  base_line_axis.push_back(axis_id);
  if (ConvertAxis(node_map, base_line_axis, need_flash) != SUCCESS) {
    return FAILED;
  }
  axis_id = base_line_axis.back();
  return SUCCESS;
}

std::string BackendUtils::AscAxisToStr(const std::vector<AxisPtr> &axis) {
  std::ostringstream oss;
  oss << "[";
  auto i = 0U;
  for (const auto &axis_info : axis) {
    oss << "(axis name:" << axis_info->name.c_str() << ", axis id:" << axis_info->id
        << ", axis size:" << std::string(axis_info->size.Str().get()).c_str() << ")";
    if (i < axis.size() - 1U) {
      oss << ", ";
    }
    i++;
  }
  oss << "]";
  return oss.str();
}


NodePtr BackendUtils::GetFusedAscBackendInputNode(const NodePtr &node, const int32_t index, int32_t &in_anchor_idx) {
  ComputeGraphPtr graph;
  GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(node, graph));
  const auto subgraph_input_nodes = graph->GetInputNodes();
  GE_ASSERT_TRUE(subgraph_input_nodes.size() > static_cast<size_t>(index));
  auto data_node = subgraph_input_nodes.at(index);
  GE_ASSERT_NOTNULL(data_node);
  const auto data_out_anchor = data_node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(data_out_anchor);
  const auto node_in_anchor = data_out_anchor->GetPeerInDataAnchors().at(0);
  GE_ASSERT_NOTNULL(node_in_anchor);
  in_anchor_idx = node_in_anchor->GetIdx();
  return node_in_anchor->GetOwnerNode();
}

//                     __________________
//                    | FusedAscBackend  |
//                    |     Data   Data  |
//                    |      |      |    |
//                    |      A      B    |
//         Node1 ---  |       \    /     |
//         /  \       |     NetOutput    |
//      Node2 Node3   |__________________|
// Node1是AscBackend时直接取Node1的属性，Node1是FusedAscBackend时，获取子图内部和Node2对应的节点属性
// 如：Node2获取到的是节点A的属性，Node3获取到的是节点B的属性
AutoFuseAttrs *BackendUtils::GetAscGraphOutputAttr(const NodePtr &node1, const NodePtr &node2) {
  auto attr1 = BackendUtils::GetNodeAutoFuseAttr(node1);
  GE_ASSERT_NOTNULL(attr1);
  // 获取子图内部和node2的对应的节点
  if (node1->GetType() == kFusedAscBackendType) {
    int32_t anchor_index = -1;
    for (const auto node1_out_anchor : node1->GetAllOutDataAnchorsPtr()) {
      GE_ASSERT_NOTNULL(node1_out_anchor);
      for (const auto &node1_peer_anchor : node1_out_anchor->GetPeerInDataAnchorsPtr()) {
        if (node2 == node1_peer_anchor->GetOwnerNode()) {
          anchor_index = node1_out_anchor->GetIdx();
          GELOGI("node1:%s out:%d --> node2:%s.", node1->GetNamePtr(), anchor_index, node2->GetNamePtr());
          break;
        }
      }
      if (anchor_index != -1) {
        break;
      }
    }

    if (anchor_index != -1) {
      ComputeGraphPtr graph;
      GetNodeFusedGraph(node1, graph);
      GE_ASSERT_NOTNULL(graph);
      const auto netoutput = graph->GetOrUpdateNetOutputNode();
      GE_ASSERT_NOTNULL(netoutput);
      auto netoutput_in_anchor = netoutput->GetInDataAnchor(anchor_index);
      GE_ASSERT_NOTNULL(netoutput_in_anchor);
      const auto &netoutput_peer_out_anchor = netoutput_in_anchor->GetPeerOutAnchor();
      GE_ASSERT_NOTNULL(netoutput_peer_out_anchor);
      auto asc_node = netoutput_peer_out_anchor->GetOwnerNode();
      GE_ASSERT_NOTNULL(asc_node);
      attr1 = BackendUtils::GetNodeAutoFuseAttr(asc_node);
      GE_ASSERT_NOTNULL(attr1);
      GELOGI("Get %s's %p attr %p.", asc_node->GetNamePtr(), asc_node.get(), attr1);
    }
  }
  return attr1;
}

bool BackendUtils::CanFuseByStrategy(const NodePtr &node1, const NodePtr &node2, uint32_t &max_fusion_node_input_size) {
  const auto fuse_type = BackendUtils::GetAllFuseType(node1, node2);
  uint64_t max_fusion_nodes_size = 0U;
  for (const auto fusion_strategy : FusionStrategyRegistry::Instance().Get(fuse_type)) {
    if (fusion_strategy != nullptr) {
      if (!fusion_strategy->CanFuse(node1, node2)) {
        return false;
      }
      const uint32_t strategy_max_fusion_node_input_size = fusion_strategy->GetMaxFusionNodeInputSize(node1, node2);
      if (strategy_max_fusion_node_input_size > max_fusion_node_input_size) {
        max_fusion_node_input_size = strategy_max_fusion_node_input_size;
      }
      const uint64_t strategy_max_fusion_nodes_size = fusion_strategy->GetMaxFusionNodesSize(node1, node2);
      if (strategy_max_fusion_nodes_size > max_fusion_nodes_size) {
        max_fusion_nodes_size = strategy_max_fusion_nodes_size;
      }
    }
  }

  auto attr1 = BackendUtils::GetNodeAutoFuseAttr(node1);
  GE_ASSERT_NOTNULL(attr1);
  auto attr2 = BackendUtils::GetNodeAutoFuseAttr(node2);
  GE_ASSERT_NOTNULL(attr2);

  // 融合后节点数超过总数限制不做融合
  if ((attr1->GetFusionNodesSize() + attr2->GetFusionNodesSize()) > max_fusion_nodes_size) {
    GELOGI("cannot fuse %s with %s: exceeds max fusion:%lu, node1 size:%zu, node2 size:%lu.", node1->GetNamePtr(),
           node2->GetNamePtr(), max_fusion_nodes_size, attr1->GetFusionNodesSize(), attr2->GetFusionNodesSize());
    return false;
  }
  return true;
}

bool BackendUtils::CanMergeLoopByStrategy(const NodePtr &node1, const NodePtr &node2) {
  const auto fuse_type = BackendUtils::GetAllFuseType(node1, node2);
  for (const auto fusion_strategy : FusionStrategyRegistry::Instance().Get(fuse_type)) {
    if (fusion_strategy != nullptr) {
      if (!fusion_strategy->CanMergeLoop(node1, node2)) {
        return false;
      }
    }
  }
  return true;
}

uint64_t BackendUtils::GetAllFuseType(const NodePtr &node1, const NodePtr &node2) {
  const auto attr1 = BackendUtils::GetNodeAutoFuseAttr(node1);
  GE_ASSERT_NOTNULL(attr1);
  const auto attr2 = BackendUtils::GetNodeAutoFuseAttr(node2);
  GE_ASSERT_NOTNULL(attr2);
  const auto fuse_type1 = attr1->GetAllFuseType();
  const auto fuse_type2 = attr2->GetAllFuseType();
  const auto fuse_type = fuse_type1 | fuse_type2;
  GELOGD("node1:%s and node2:%s fuse_type:%u.", node1->GetNamePtr(), node2->GetNamePtr(), fuse_type);
  return fuse_type;
}

bool BackendUtils::IsVertical(const NodePtr &node1, const NodePtr &node2) {
  for (const auto node1_out_anchor : node1->GetAllOutDataAnchorsPtr()) {
    GE_ASSERT_NOTNULL(node1_out_anchor);
    for (const auto &node1_peer_anchor : node1_out_anchor->GetPeerInDataAnchorsPtr()) {
      if (node2 == node1_peer_anchor->GetOwnerNode()) {
        return true;
      }
    }
  }
  return false;
}

Status BackendUtils::ResetFusedSubgraphOutputsAttr(const NodePtr &node) {
  // 如果ascbackend和fusedascbackend融合，ascbackend原来依赖输出一个引用，fusedascbackend链接的这个输入可能是多个引用，这个时候如果需要
  // ascbackend被融合进fusedascbackend，fused_subgraph_outputs就不对了，需要重置fused_subgraph_outputs属性
  const auto autofuse_attr = BackendUtils::GetNodeAutoFuseAttr(node);
  GE_ASSERT_NOTNULL(autofuse_attr);
  auto output_nodes = GetInterAttrs(autofuse_attr).fused_subgraph_outputs;
  asc_adapt::RemoveDuplicates(output_nodes); // output_nodes去重
  const auto node_out_data_size = node->GetAllOutDataAnchorsSize();
  std::vector<ge::NodePtr> new_outputs;
  for (auto node_output = 0U; node_output < node_out_data_size; node_output++) {
    const auto node_out_anchor = node->GetOutDataAnchor(node_output);
    GE_ASSERT_NOTNULL(node_out_anchor);
    const auto &node_peer_anchors = node_out_anchor->GetPeerInDataAnchors();
    for (size_t i = 0U; i < node_peer_anchors.size(); i++) {
      new_outputs.push_back(output_nodes.at(node_output));
    }
    if (node_peer_anchors.empty()) {
      new_outputs.push_back(output_nodes.at(node_output));
    }
  }
  GetInterAttrs(autofuse_attr).fused_subgraph_outputs = new_outputs;
  GELOGI("reset node %s(%s) fused subgraph outputs attr success, new fused subgraph outputs size: %zu.",
         node->GetName().c_str(), node->GetType().c_str(), new_outputs.size());
  return SUCCESS;
}
}  // namespace ge
