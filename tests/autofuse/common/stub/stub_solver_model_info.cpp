/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "stub_solver_model_info.h"

namespace {
using att::AttAxis;
using att::AttAxisPtr;
using att::AxisPosition;
using att::CreateExpr;
using att::Expr;
using att::HardwareDef;
using att::ModelInfo;
using att::PipeType;
using att::SymConstInfo;
using att::SymConstInfoPtr;
using att::SymInfoPtr;
using att::SymVarInfo;
using att::SymVarInfoPtr;
using att::kFatherToChildLarger;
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
                          const bool bind_multicore, const bool is_last, const bool is_innerest_dim) {
  AttAxisPtr axis = std::make_shared<AttAxis>();
  axis->name = name;
  axis->axis_pos = AxisPosition::INNER;
  axis->bind_multicore = bind_multicore;
  axis->is_last = is_last;
  axis->is_node_innerest_dim = is_innerest_dim;
  axis->size = sym;
  axis->orig_axis.push_back(orig_axis);
  axis->from_axis = {from_axis};
  return axis;
}

Expr BuildDefaultExpr(const ge::ExprType expr_type, bool &is_const) {
  is_const = true;
  if (expr_type == ge::ExprType::kExprConstantRation) {
    return ge::Symbol(8, "tmp") / ge::Symbol(3, "tmp");
  }
  if (expr_type == ge::ExprType::kExprConstantInteger) {
    return ge::Symbol(16, "tmp");
  }
  is_const = false;
  return Expr();
}

void AppendMAxes(ModelInfo &model_info, const Expr &default_expr, const bool is_const, const uint32_t m_align,
                 Expr &expr_m, Expr &expr_tilem, Expr &expr_stepm, Expr &expr_basem) {
  expr_m = is_const ? default_expr : CreateExpr("m_size");
  expr_tilem = is_const ? default_expr : CreateExpr("tilem_size");
  expr_stepm = is_const ? default_expr : CreateExpr("stepm_size");
  expr_basem = CreateExpr("basem_size");
  SymVarInfoPtr sym_m = std::make_shared<SymVarInfo>(expr_m);
  SymVarInfoPtr sym_tilem = std::make_shared<SymVarInfo>(expr_tilem);
  SymVarInfoPtr sym_stepm = std::make_shared<SymVarInfo>(expr_stepm);
  SymVarInfoPtr sym_basem = std::make_shared<SymVarInfo>(expr_basem);
  sym_m->value_range.first = 1;
  sym_m->value_range.second = 10000;
  sym_m->align = ge::Symbol(m_align);
  sym_tilem->align = ge::Symbol(16);
  sym_tilem->related_scope = {HardwareDef::L2};
  sym_stepm->align = ge::Symbol(16);
  sym_stepm->related_scope = {HardwareDef::L1, HardwareDef::CORENUM};
  sym_basem->align = ge::Symbol(16);
  sym_basem->related_scope = {HardwareDef::L0A, HardwareDef::L0C};
  AttAxisPtr m = CreateOriginAxis("m", sym_m);
  AttAxisPtr tilem = CreateInnerAxis("tilem", sym_tilem, m.get(), m.get(), false, false, true);
  AttAxisPtr stepm = CreateInnerAxis("stepm", sym_stepm, m.get(), tilem.get(), true, false, true);
  AttAxisPtr basem = CreateInnerAxis("basem", sym_basem, m.get(), stepm.get(), false, true, true);
  model_info.arg_list.emplace_back(m);
  model_info.arg_list.emplace_back(tilem);
  model_info.arg_list.emplace_back(stepm);
  model_info.arg_list.emplace_back(basem);
}

void AppendNAxes(ModelInfo &model_info, const Expr &default_expr, const bool is_const, Expr &expr_n, Expr &expr_tilen,
                 Expr &expr_stepn, Expr &expr_basen) {
  expr_n = is_const ? default_expr : CreateExpr("n_size");
  expr_tilen = is_const ? default_expr : CreateExpr("tilen_size");
  expr_stepn = is_const ? default_expr : CreateExpr("stepn_size");
  expr_basen = is_const ? default_expr : CreateExpr("basen_size");
  SymVarInfoPtr sym_n = std::make_shared<SymVarInfo>(expr_n);
  SymVarInfoPtr sym_tilen = std::make_shared<SymVarInfo>(expr_tilen);
  SymVarInfoPtr sym_stepn = std::make_shared<SymVarInfo>(expr_stepn);
  SymVarInfoPtr sym_basen = std::make_shared<SymVarInfo>(expr_basen);
  sym_tilen->align = ge::Symbol(16);
  sym_tilen->related_scope = {HardwareDef::L2};
  sym_stepn->align = ge::Symbol(128);
  sym_stepn->related_scope = {HardwareDef::L1, HardwareDef::CORENUM};
  sym_basen->align = ge::Symbol(16);
  sym_basen->related_scope = {HardwareDef::L0B, HardwareDef::L0C};
  AttAxisPtr n = CreateOriginAxis("n", sym_n);
  AttAxisPtr tilen = CreateInnerAxis("tilen", sym_tilen, n.get(), n.get(), false, false, true);
  AttAxisPtr stepn = CreateInnerAxis("stepn", sym_stepn, n.get(), tilen.get(), true, false, true);
  AttAxisPtr basen = CreateInnerAxis("basen", sym_basen, n.get(), stepn.get(), false, true, true);
  model_info.arg_list.emplace_back(n);
  model_info.arg_list.emplace_back(tilen);
  model_info.arg_list.emplace_back(stepn);
  model_info.arg_list.emplace_back(basen);
}

Expr AppendKAxis(ModelInfo &model_info) {
  Expr expr_k = CreateExpr("k_size");
  SymConstInfoPtr sym_k = std::make_shared<SymConstInfo>(expr_k);
  sym_k->const_value = 128u;
  model_info.arg_list.emplace_back(CreateOriginAxis("k", sym_k));
  return expr_k;
}

void FillSolverModelInfoMeta(ModelInfo &model_info, const Expr &expr_m, const Expr &expr_tilem, const Expr &expr_stepm,
                             const Expr &expr_basem, const Expr &expr_n, const Expr &expr_tilen,
                             const Expr &expr_stepn, const Expr &expr_basen, const Expr &expr_k) {
  model_info.hardware_cons[HardwareDef::L0A] = expr_basem * expr_k * CreateExpr(4);
  model_info.hardware_cons[HardwareDef::L0B] = expr_k * expr_basen * CreateExpr(4);
  model_info.hardware_cons[HardwareDef::L0C] = expr_basem * expr_basen * CreateExpr(4);
  model_info.hardware_cons[HardwareDef::L1] = (expr_k * expr_stepm * CreateExpr(4)) +
                                              (expr_k * expr_stepn * CreateExpr(4));
  model_info.hardware_cons[HardwareDef::L2] = (expr_tilen * expr_tilem * CreateExpr(2)) +
                                              ((expr_tilen + expr_tilem) * expr_k * CreateExpr(2));
  model_info.hardware_cons[HardwareDef::UB] = expr_m * CreateExpr(10);
  model_info.hardware_cons[HardwareDef::CORENUM] =
      (expr_tilem / NonZeroExpr(expr_stepm)) * (expr_tilen / NonZeroExpr(expr_stepn));
  model_info.objects[PipeType::AIC_MAC] = (expr_basem * expr_basen * expr_k) / (CreateExpr(16) * CreateExpr(256));
  model_info.objects[PipeType::AIC_MTE2] =
      ((expr_stepm * expr_k) / CreateExpr(32)) + ((expr_stepn * expr_k) / CreateExpr(32));
  model_info.tiling_case_id = 0;
  model_info.eq_exprs[kFatherToChildNoTail].push_back(std::pair(expr_stepm, expr_basem));
  model_info.eq_exprs[kFatherToChildNoTail].push_back(std::pair(expr_stepn, expr_basen));
  model_info.leq_exprs[kFatherToChildLarger].push_back((expr_tilem - expr_stepm));
  model_info.leq_exprs[kFatherToChildLarger].push_back((expr_tilen - expr_stepn));
  model_info.container_exprs["Q1"] = (expr_m + expr_n);
  model_info.tensor_exprs["MATMUL_OUTPUT1"] = (expr_m + expr_n);
  model_info.output_size = 1;
}
}  // namespace

namespace att {
ModelInfo CreateModelInfo(const uint32_t m_align, const ge::ExprType expr_type) {
  ModelInfo model_info;
  bool is_const = true;
  Expr expr_m;
  Expr expr_tilem;
  Expr expr_stepm;
  Expr expr_basem;
  Expr expr_n;
  Expr expr_tilen;
  Expr expr_stepn;
  Expr expr_basen;
  Expr default_expr = BuildDefaultExpr(expr_type, is_const);
  AppendMAxes(model_info, default_expr, is_const, m_align, expr_m, expr_tilem, expr_stepm, expr_basem);
  AppendNAxes(model_info, default_expr, is_const, expr_n, expr_tilen, expr_stepn, expr_basen);
  Expr expr_k = AppendKAxis(model_info);
  FillSolverModelInfoMeta(model_info, expr_m, expr_tilem, expr_stepm, expr_basem, expr_n, expr_tilen, expr_stepn,
                          expr_basen, expr_k);
  return model_info;
}
}  // namespace att
