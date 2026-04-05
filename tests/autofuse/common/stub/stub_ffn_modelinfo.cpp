/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include "stub_ffn_modelinfo.h"

namespace {
using att::AttAxis;
using att::AttAxisPtr;
using att::AxisPosition;
using att::CreateExpr;
using att::Expr;
using att::HardwareDef;
using att::ModelInfo;
using att::PipeType;
using att::SymInfoPtr;
using att::SymVarInfo;
using att::SymVarInfoPtr;
using att::kFatherToChildNoTail;

Expr NonZeroExpr(const Expr &expr) {
  return ge::sym::Max(ge::sym::kSymbolOne, expr);
}

AttAxisPtr CreateOriginAxis(const std::string &name, const SymInfoPtr &sym) {
  AttAxisPtr axis = std::make_shared<AttAxis>();
  axis->name = name;
  axis->axis_pos = AxisPosition::ORIGIN;
  axis->bind_multicore = false;
  axis->is_last = false;
  axis->is_node_innerest_dim = false;
  axis->size = sym;
  return axis;
}

AttAxisPtr CreateInnerAxis(const std::string &name, const SymInfoPtr &sym, AttAxis *orig_axis, AttAxis *from_axis,
                          const bool is_last, const bool is_innerest_dim) {
  AttAxisPtr axis = std::make_shared<AttAxis>();
  axis->name = name;
  axis->axis_pos = AxisPosition::INNER;
  axis->bind_multicore = false;
  axis->is_last = is_last;
  axis->is_node_innerest_dim = is_innerest_dim;
  axis->size = sym;
  axis->orig_axis.push_back(orig_axis);
  axis->from_axis = {from_axis};
  return axis;
}

void AppendMAxes(Expr &expr_max_tokens, Expr &expr_basem1, Expr &expr_basem2, Expr &expr_ubm, AttAxisPtr &max_tokens,
                 AttAxisPtr &basem1, AttAxisPtr &basem2, AttAxisPtr &ubm) {
  expr_max_tokens = CreateExpr("maxTokens");
  expr_basem1 = CreateExpr("base_m1");
  expr_basem2 = CreateExpr("base_m2");
  expr_ubm = CreateExpr("ub_m");
  SymVarInfoPtr sym_max_tokens = std::make_shared<SymVarInfo>(expr_max_tokens);
  SymVarInfoPtr sym_basem1 = std::make_shared<SymVarInfo>(expr_basem1);
  SymVarInfoPtr sym_basem2 = std::make_shared<SymVarInfo>(expr_basem2);
  SymVarInfoPtr sym_ubm = std::make_shared<SymVarInfo>(expr_ubm);
  sym_basem1->align = ge::Symbol(8);
  sym_basem1->related_scope = {HardwareDef::L0C};
  sym_basem2->align = ge::Symbol(8);
  sym_basem2->related_scope = {HardwareDef::L0C};
  sym_ubm->align = ge::Symbol(8);
  sym_ubm->related_scope = {HardwareDef::UB};
  max_tokens = CreateOriginAxis("maxTokens", sym_max_tokens);
  basem1 = CreateInnerAxis("base_m1", sym_basem1, max_tokens.get(), max_tokens.get(), false, false);
  ubm = CreateInnerAxis("ub_m", sym_ubm, max_tokens.get(), basem1.get(), true, false);
  basem2 = CreateInnerAxis("base_m2", sym_basem2, max_tokens.get(), max_tokens.get(), true, false);
}

void AppendN1Axes(Expr &expr_n1, Expr &expr_basen1, AttAxisPtr &n1, AttAxisPtr &basen1) {
  expr_n1 = CreateExpr("N1");
  expr_basen1 = CreateExpr("base_n1");
  SymVarInfoPtr sym_n1 = std::make_shared<SymVarInfo>(expr_n1);
  SymVarInfoPtr sym_basen1 = std::make_shared<SymVarInfo>(expr_basen1);
  sym_basen1->align = ge::Symbol(8);
  sym_basen1->related_scope = {HardwareDef::L0C, HardwareDef::UB, HardwareDef::BTBUF};
  n1 = CreateOriginAxis("N1", sym_n1);
  basen1 = CreateInnerAxis("base_n1", sym_basen1, n1.get(), n1.get(), true, true);
}

void AppendK1Axis(Expr &expr_k1, AttAxisPtr &k1) {
  expr_k1 = CreateExpr("K1");
  SymVarInfoPtr sym_k1 = std::make_shared<SymVarInfo>(expr_k1);
  k1 = CreateOriginAxis("K1", sym_k1);
}

void AppendN2Axes(Expr &expr_n2, Expr &expr_basen2, AttAxisPtr &n2, AttAxisPtr &basen2) {
  expr_n2 = CreateExpr("N2");
  expr_basen2 = CreateExpr("base_n2");
  SymVarInfoPtr sym_n2 = std::make_shared<SymVarInfo>(expr_n2);
  SymVarInfoPtr sym_basen2 = std::make_shared<SymVarInfo>(expr_basen2);
  sym_basen2->align = ge::Symbol(8);
  sym_basen2->related_scope = {HardwareDef::L0C, HardwareDef::BTBUF};
  n2 = CreateOriginAxis("N2", sym_n2);
  basen2 = CreateInnerAxis("base_n2", sym_basen2, n2.get(), n2.get(), true, true);
}

void FillHardwareConstraints(ModelInfo &model_info, const Expr &expr_basen1, const Expr &expr_basen2,
                             const Expr &expr_basem1, const Expr &expr_basem2, const Expr &expr_ubm) {
  model_info.hardware_cons[HardwareDef::BTBUF] = ge::sym::Max((CreateExpr(4) * expr_basen1), (CreateExpr(4) * expr_basen2));
  model_info.hardware_cons[HardwareDef::L0C] =
      ge::sym::Max((CreateExpr(4) * expr_basen1 * expr_basem1), (CreateExpr(4) * expr_basen2 * expr_basem2));
  model_info.hardware_cons[HardwareDef::UB] = CreateExpr(4) * expr_basen1 * expr_ubm;
}

void BuildCountExprs(const Expr &expr_max_tokens, const Expr &expr_basem1, const Expr &expr_basem2, const Expr &expr_n1,
                     const Expr &expr_basen1, const Expr &expr_n2, const Expr &expr_basen2, const Expr &expr_ubm,
                     Expr &m1_cnt, Expr &m2_cnt, Expr &n1_cnt, Expr &n2_cnt, Expr &ubm_cnt) {
  m1_cnt = ge::sym::Ceiling(expr_max_tokens / NonZeroExpr(expr_basem1));
  m2_cnt = ge::sym::Ceiling(expr_max_tokens / NonZeroExpr(expr_basem2));
  n1_cnt = ge::sym::Ceiling(expr_n1 / NonZeroExpr(expr_basen1));
  n2_cnt = ge::sym::Ceiling(expr_n2 / NonZeroExpr(expr_basen2));
  ubm_cnt = ge::sym::Ceiling(expr_basem1 / NonZeroExpr(expr_ubm));
}

Expr BuildVecExpr(const Expr &expr_basen1, const Expr &expr_ubm, const Expr &expr_basem1, const Expr &expr_basem2,
                  const Expr &expr_basen2, const Expr &m1_cnt, const Expr &n1_cnt, const Expr &ubm_cnt,
                  const Expr &m2_cnt, const Expr &n2_cnt) {
  Expr vec_ub = ((CreateExpr(4) * expr_basen1 * expr_ubm) / NonZeroExpr(CreateExpr(-1) + expr_basen1)) + CreateExpr(4);
  Expr vec_m1n1 =
      ((CreateExpr(8) * expr_basem1 * expr_basen1) / NonZeroExpr(CreateExpr(-1) + expr_basen1)) + CreateExpr(4);
  Expr vec_m2n2 =
      ((CreateExpr(8) * expr_basem2 * expr_basen2) / NonZeroExpr(CreateExpr(-1) + expr_basen2)) + CreateExpr(4);
  return (vec_ub * (m1_cnt * n1_cnt * ubm_cnt)) + (vec_m1n1 * (m1_cnt * n1_cnt)) + (vec_m2n2 * (m2_cnt * n2_cnt));
}

Expr BuildMte3Expr(const Expr &expr_basen1, const Expr &expr_ubm, const Expr &m1_cnt, const Expr &n1_cnt,
                   const Expr &ubm_cnt) {
  Expr mte3_ub = (CreateExpr(0.01741f) * expr_basen1 * expr_ubm) + CreateExpr(0.22f);
  return mte3_ub * (m1_cnt * n1_cnt * ubm_cnt);
}

Expr BuildCubeMte2Expr(const Expr &expr_base_m, const Expr &expr_base_n, const Expr &expr_k, const Expr &n_cnt,
                       const Expr &m_cnt) {
  Expr expr_mn = ((((CreateExpr(0.05624f) * expr_base_m) + CreateExpr(0.3984f)) * CreateExpr(6.2712e-05f) * expr_k *
                   expr_base_n) +
                  (CreateExpr(0.0008295f) * expr_k * expr_base_n));
  Expr expr_nm = ((((CreateExpr(0.05940f) * expr_base_n) + CreateExpr(20.0944f)) * CreateExpr(6.2712e-05f) * expr_k *
                   expr_base_m) +
                  (CreateExpr(0.0008295f) * expr_k * expr_base_m));
  Expr weight_mn = (CreateExpr(0.05761f) * expr_base_n) + CreateExpr(0.0f);
  Expr weight_nm = (CreateExpr(0.07543f) * expr_k) + CreateExpr(0.0f);
  Expr weight1 = (CreateExpr(0.000216f) * expr_base_n) + (CreateExpr(0.0003614f) * expr_base_m) +
                 (CreateExpr(0.0005757f) * expr_k);
  Expr weight2 = (CreateExpr(0.0f) * expr_k * expr_base_m) + (CreateExpr(0.0f) * expr_base_m * expr_base_n) +
                 (CreateExpr(0.0f) * expr_k * expr_base_n);
  return ((expr_mn * weight_mn) + (expr_nm * weight_nm)) * (n_cnt * m_cnt) / NonZeroExpr(weight1 + weight2);
}

Expr BuildMte2Expr(const Expr &expr_basen1, const Expr &expr_basen2, const Expr &expr_ubm, const Expr &m1_cnt,
                   const Expr &m2_cnt, const Expr &n1_cnt, const Expr &n2_cnt, const Expr &ubm_cnt,
                   const Expr &expr_basem1, const Expr &expr_basem2, const Expr &expr_k1, const Expr &expr_n1) {
  Expr mte2_n1 = ((CreateExpr(5.01f) / (CreateExpr(27240.69f) + expr_basen1)) + CreateExpr(1051.66f)) *
                 (expr_basen1 / CreateExpr(30421.24f));
  Expr mte2_n2 = ((CreateExpr(5.01f) / (CreateExpr(27240.69f) + expr_basen2)) + CreateExpr(1051.66f)) *
                 (expr_basen2 / CreateExpr(30421.24f));
  Expr mte2_ub = (CreateExpr(0.007f) * expr_basen1 * expr_ubm) + CreateExpr(7.97f);
  Expr aiv_mte2 = mte2_n1 * n1_cnt + mte2_n2 * n2_cnt + mte2_ub * (m1_cnt * n1_cnt * ubm_cnt);
  Expr cube1 = BuildCubeMte2Expr(expr_basem1, expr_basen1, expr_k1, n1_cnt, m1_cnt);
  Expr cube2 = BuildCubeMte2Expr(expr_basem2, expr_basen2, expr_n1, n2_cnt, m2_cnt);
  return aiv_mte2 + cube1 + cube2;
}

void FillFFNMeta(ModelInfo &model_info, const Expr &expr_basem1, const Expr &expr_ubm, const AttAxisPtr &max_tokens,
                 const AttAxisPtr &basen1, const AttAxisPtr &basen2, const AttAxisPtr &n1, const AttAxisPtr &basem1,
                 const AttAxisPtr &k1, const AttAxisPtr &n2, const AttAxisPtr &basem2, const AttAxisPtr &ubm) {
  model_info.tiling_case_id = 0;
  model_info.eq_exprs[kFatherToChildNoTail].push_back(std::pair(expr_basem1, expr_ubm));
  model_info.output_size = 1;
  model_info.arg_list.emplace_back(max_tokens);
  model_info.arg_list.emplace_back(basen1);
  model_info.arg_list.emplace_back(basen2);
  model_info.arg_list.emplace_back(n1);
  model_info.arg_list.emplace_back(basem1);
  model_info.arg_list.emplace_back(k1);
  model_info.arg_list.emplace_back(n2);
  model_info.arg_list.emplace_back(basem2);
  model_info.arg_list.emplace_back(ubm);
}
}  // namespace

namespace att {
ModelInfo GenFFNModelInfo() {
  ModelInfo model_info;
  Expr expr_max_tokens;
  Expr expr_basem1;
  Expr expr_basem2;
  Expr expr_ubm;
  Expr expr_n1;
  Expr expr_basen1;
  Expr expr_k1;
  Expr expr_n2;
  Expr expr_basen2;
  Expr m1_cnt;
  Expr m2_cnt;
  Expr n1_cnt;
  Expr n2_cnt;
  Expr ubm_cnt;
  AttAxisPtr max_tokens;
  AttAxisPtr basem1;
  AttAxisPtr basem2;
  AttAxisPtr ubm;
  AttAxisPtr n1;
  AttAxisPtr basen1;
  AttAxisPtr k1;
  AttAxisPtr n2;
  AttAxisPtr basen2;
  AppendMAxes(expr_max_tokens, expr_basem1, expr_basem2, expr_ubm, max_tokens, basem1, basem2, ubm);
  AppendN1Axes(expr_n1, expr_basen1, n1, basen1);
  AppendK1Axis(expr_k1, k1);
  AppendN2Axes(expr_n2, expr_basen2, n2, basen2);
  FillHardwareConstraints(model_info, expr_basen1, expr_basen2, expr_basem1, expr_basem2, expr_ubm);
  BuildCountExprs(expr_max_tokens, expr_basem1, expr_basem2, expr_n1, expr_basen1, expr_n2, expr_basen2, expr_ubm,
                  m1_cnt, m2_cnt, n1_cnt, n2_cnt, ubm_cnt);
  model_info.objects[PipeType::AIV_VEC] =
      BuildVecExpr(expr_basen1, expr_ubm, expr_basem1, expr_basem2, expr_basen2, m1_cnt, n1_cnt, ubm_cnt, m2_cnt,
                   n2_cnt);
  model_info.objects[PipeType::AIV_MTE3] = BuildMte3Expr(expr_basen1, expr_ubm, m1_cnt, n1_cnt, ubm_cnt);
  Expr all_mte2 = BuildMte2Expr(expr_basen1, expr_basen2, expr_ubm, m1_cnt, m2_cnt, n1_cnt, n2_cnt, ubm_cnt,
                                expr_basem1, expr_basem2, expr_k1, expr_n1);
  Expr mte2_n1 = ((CreateExpr(5.01f) / (CreateExpr(27240.69f) + expr_basen1)) + CreateExpr(1051.66f)) *
                 (expr_basen1 / CreateExpr(30421.24f));
  Expr mte2_n2 = ((CreateExpr(5.01f) / (CreateExpr(27240.69f) + expr_basen2)) + CreateExpr(1051.66f)) *
                 (expr_basen2 / CreateExpr(30421.24f));
  Expr mte2_ub = (CreateExpr(0.007f) * expr_basen1 * expr_ubm) + CreateExpr(7.97f);
  Expr aiv_mte2 = mte2_n1 * n1_cnt + mte2_n2 * n2_cnt + mte2_ub * (m1_cnt * n1_cnt * ubm_cnt);
  model_info.objects[PipeType::AIV_MTE2] = all_mte2;
  model_info.objects[PipeType::AIC_MTE2] = all_mte2 - aiv_mte2;
  FillFFNMeta(model_info, expr_basem1, expr_ubm, max_tokens, basen1, basen2, n1, basem1, k1, n2, basem2, ubm);
  return model_info;
}
}  // namespace att
