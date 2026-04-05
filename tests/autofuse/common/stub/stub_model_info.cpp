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
#include "stub_model_info.h"
#include "reuse_group_utils/reuse_group_utils.h"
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

void AppendMAxes(ModelInfo &model_info, const Expr &default_expr, const bool is_const, Expr &expr_m, Expr &expr_tilem,
                 Expr &expr_stepm, Expr &expr_basem) {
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

void AppendNAxes(ModelInfo &model_info, Expr &expr_n, Expr &expr_tilen, Expr &expr_stepn, Expr &expr_basen) {
  expr_n = CreateExpr("n_size");
  expr_tilen = CreateExpr("tilen_size");
  expr_stepn = CreateExpr("stepn_size");
  expr_basen = CreateExpr("basen_size");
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

void FillCreateModelInfoMeta(ModelInfo &model_info, const Expr &expr_m, const Expr &expr_tilem, const Expr &expr_stepm,
                             const Expr &expr_basem, const Expr &expr_n, const Expr &expr_tilen,
                             const Expr &expr_stepn, const Expr &expr_basen, const Expr &expr_k) {
  model_info.hardware_cons[HardwareDef::L0A] = expr_basem * expr_k * CreateExpr(4);
  model_info.hardware_cons[HardwareDef::L0B] = expr_k * expr_basen * CreateExpr(4);
  model_info.hardware_cons[HardwareDef::L0C] = expr_basem * expr_basen * CreateExpr(4);
  model_info.hardware_cons[HardwareDef::L1] = (expr_k * expr_stepm * CreateExpr(4)) +
                                              (expr_k * expr_stepn * CreateExpr(4));
  model_info.hardware_cons[HardwareDef::L2] = (expr_tilen * expr_tilem * CreateExpr(2)) +
                                              ((expr_tilen + expr_tilem) * expr_k * CreateExpr(2));
  model_info.hardware_cons[HardwareDef::CORENUM] =
      (expr_tilem / NonZeroExpr(expr_stepm)) * (expr_tilen / NonZeroExpr(expr_stepn));
  model_info.hardware_cons[HardwareDef::UB] = CreateExpr(0L);
  model_info.objects[PipeType::AIC_MAC] = (expr_basem * expr_basen * expr_k) / (CreateExpr(16) * CreateExpr(256));
  model_info.objects[PipeType::AIC_MTE2] =
      ((expr_stepm * expr_k) / CreateExpr(32)) + ((expr_stepn * expr_k) / CreateExpr(32));
  model_info.tiling_case_id = 0;
  model_info.eq_exprs[kFatherToChildNoTail].push_back(std::pair(expr_stepm, expr_basem));
  model_info.eq_exprs[kFatherToChildNoTail].push_back(std::pair(expr_stepn, expr_basen));
  model_info.leq_exprs[kFatherToChildLarger].push_back((expr_tilem - expr_m));
  model_info.leq_exprs[kFatherToChildLarger].push_back((expr_stepm - expr_tilem));
  model_info.leq_exprs[kFatherToChildLarger].push_back((expr_tilen - expr_n));
  model_info.leq_exprs[kFatherToChildLarger].push_back((expr_stepn - expr_tilen));
  model_info.output_size = 1;
}

void AppendCeilingAxes(ModelInfo &model_info, Expr &expr_s1, Expr &expr_s2, Expr &expr_s2t, Expr &expr_s1s2Tb) {
  expr_s1 = CreateExpr("s1_size");
  expr_s2 = CreateExpr("s2_size");
  expr_s2t = CreateExpr("s2t_size");
  expr_s1s2Tb = CreateExpr("s1s2Tb_size");
  SymVarInfoPtr sym_s1 = std::make_shared<SymVarInfo>(expr_s1);
  SymVarInfoPtr sym_s2 = std::make_shared<SymVarInfo>(expr_s2);
  SymVarInfoPtr sym_s2t = std::make_shared<SymVarInfo>(expr_s2t);
  SymVarInfoPtr sym_s1s2Tb = std::make_shared<SymVarInfo>(expr_s1s2Tb);
  AttAxisPtr s1 = CreateOriginAxis("s1", sym_s1);
  AttAxisPtr s2 = CreateOriginAxis("s2", sym_s2);
  AttAxisPtr s2t = CreateInnerAxis("s2t", sym_s2t, s2.get(), s2.get(), false, false, false);
  AttAxisPtr s1s2Tb = std::make_shared<AttAxis>();
  s1s2Tb->name = "s1s2Tb";
  s1s2Tb->axis_pos = AxisPosition::INNER;
  s1s2Tb->bind_multicore = false;
  s1s2Tb->is_last = false;
  s1s2Tb->is_node_innerest_dim = true;
  s1s2Tb->size = sym_s1s2Tb;
  s1s2Tb->orig_axis.push_back(s1.get());
  s1s2Tb->orig_axis.push_back(s2.get());
  s1s2Tb->from_axis = {s1.get()};
  model_info.arg_list.emplace_back(s1);
  model_info.arg_list.emplace_back(s2);
  model_info.arg_list.emplace_back(s2t);
  model_info.arg_list.emplace_back(s1s2Tb);
}

void FillCeilingMeta(ModelInfo &model_info, const Expr &expr_s1, const Expr &expr_s2, const Expr &expr_s2t,
                     const Expr &expr_s1s2Tb) {
  Expr core_num = ge::sym::Ceiling((expr_s1 * ge::sym::Ceiling(expr_s2 / NonZeroExpr(expr_s2t))) /
                                   NonZeroExpr(expr_s1s2Tb));
  model_info.hardware_cons[HardwareDef::UB] = expr_s1 * CreateExpr(10);
  model_info.hardware_cons[HardwareDef::CORENUM] = core_num;
  model_info.output_size = 1;
  model_info.tiling_case_id = 0;
}

void AppendL2MatmulMAxes(ModelInfo &model_info, Expr &expr_m, Expr &expr_tilem, Expr &expr_basem) {
  expr_m = CreateExpr("m_size");
  expr_tilem = CreateExpr("tilem_size");
  expr_basem = CreateExpr("basem_size");
  SymVarInfoPtr sym_m = std::make_shared<SymVarInfo>(expr_m);
  SymVarInfoPtr sym_tilem = std::make_shared<SymVarInfo>(expr_tilem);
  SymVarInfoPtr sym_basem = std::make_shared<SymVarInfo>(expr_basem);
  sym_tilem->align = ge::Symbol(16);
  sym_tilem->related_scope = {HardwareDef::L2};
  sym_basem->align = ge::Symbol(16);
  sym_basem->related_scope = {HardwareDef::L0A, HardwareDef::L0C, HardwareDef::L1};
  AttAxisPtr m = CreateOriginAxis("m", sym_m);
  AttAxisPtr tilem = CreateInnerAxis("tilem", sym_tilem, m.get(), m.get(), false, false, true);
  AttAxisPtr basem = CreateInnerAxis("basem", sym_basem, m.get(), tilem.get(), false, true, false);
  model_info.arg_list.emplace_back(m);
  model_info.arg_list.emplace_back(tilem);
  model_info.arg_list.emplace_back(basem);
}

void AppendL2MatmulNAxes(ModelInfo &model_info, Expr &expr_n, Expr &expr_tilen, Expr &expr_basen) {
  expr_n = CreateExpr("n_size");
  expr_tilen = CreateExpr("tilen_size");
  expr_basen = CreateExpr("basen_size");
  SymVarInfoPtr sym_n = std::make_shared<SymVarInfo>(expr_n);
  SymVarInfoPtr sym_tilen = std::make_shared<SymVarInfo>(expr_tilen);
  SymVarInfoPtr sym_basen = std::make_shared<SymVarInfo>(expr_basen);
  sym_tilen->align = ge::Symbol(16);
  sym_tilen->related_scope = {HardwareDef::L2};
  sym_basen->align = ge::Symbol(16);
  sym_basen->related_scope = {HardwareDef::L0B, HardwareDef::L0C, HardwareDef::L1};
  AttAxisPtr n = CreateOriginAxis("n", sym_n);
  AttAxisPtr tilen = CreateInnerAxis("tilen", sym_tilen, n.get(), n.get(), false, false, true);
  AttAxisPtr basen = CreateInnerAxis("basen", sym_basen, n.get(), tilen.get(), false, true, true);
  model_info.arg_list.emplace_back(n);
  model_info.arg_list.emplace_back(tilen);
  model_info.arg_list.emplace_back(basen);
}

void AppendL2MatmulKAxes(ModelInfo &model_info, Expr &expr_k, Expr &expr_stepka, Expr &expr_stepkb, Expr &expr_basek) {
  expr_k = CreateExpr("k_size");
  expr_stepka = CreateExpr("stepka_size");
  expr_stepkb = CreateExpr("stepkb_size");
  expr_basek = CreateExpr("basek_size");
  SymVarInfoPtr sym_k = std::make_shared<SymVarInfo>(expr_k);
  SymVarInfoPtr sym_stepka = std::make_shared<SymVarInfo>(expr_stepka);
  SymVarInfoPtr sym_stepkb = std::make_shared<SymVarInfo>(expr_stepkb);
  SymVarInfoPtr sym_basek = std::make_shared<SymVarInfo>(expr_basek);
  sym_stepka->align = ge::Symbol(256);
  sym_stepka->related_scope = {HardwareDef::L1};
  sym_stepkb->align = ge::Symbol(16);
  sym_stepkb->related_scope = {HardwareDef::L1};
  sym_basek->align = ge::Symbol(16);
  sym_basek->related_scope = {HardwareDef::L0A, HardwareDef::L0B};
  AttAxisPtr k = CreateOriginAxis("k", sym_k);
  AttAxisPtr stepka = CreateInnerAxis("stepka", sym_stepka, k.get(), k.get(), false, false, true);
  AttAxisPtr stepkb = CreateInnerAxis("stepkb", sym_stepkb, k.get(), stepka.get(), false, false, true);
  AttAxisPtr basek = CreateInnerAxis("basek", sym_basek, k.get(), stepkb.get(), false, true, false);
  model_info.arg_list.emplace_back(k);
  model_info.arg_list.emplace_back(stepka);
  model_info.arg_list.emplace_back(stepkb);
  model_info.arg_list.emplace_back(basek);
}

void FillL2MatmulMeta(ModelInfo &model_info, const Expr &expr_corenum, const Expr &expr_m, const Expr &expr_tilem,
                      const Expr &expr_basem, const Expr &expr_n, const Expr &expr_tilen, const Expr &expr_basen,
                      const Expr &expr_k, const Expr &expr_stepka, const Expr &expr_stepkb, const Expr &expr_basek) {
  model_info.hardware_cons[HardwareDef::L0A] = expr_basem * expr_basek * CreateExpr(4);
  model_info.hardware_cons[HardwareDef::L0B] = expr_basek * expr_basen * CreateExpr(4);
  model_info.hardware_cons[HardwareDef::L0C] = expr_basem * expr_basen * CreateExpr(4);
  model_info.hardware_cons[HardwareDef::L1] = (expr_stepka * expr_basem * CreateExpr(4)) +
                                              (expr_stepkb * expr_basen * CreateExpr(4));
  model_info.hardware_cons[HardwareDef::L2] = (expr_tilen * expr_tilem * CreateExpr(2)) +
                                              ((expr_tilen + expr_tilem) * expr_k * CreateExpr(2));
  model_info.hardware_cons[HardwareDef::UB] = CreateExpr(0L);
  Expr tile_cnt = ((expr_n / NonZeroExpr(expr_tilen)) * (expr_m / NonZeroExpr(expr_tilem)));
  Expr base_cnt = ge::sym::Max(ge::sym::kSymbolOne,
                               (((expr_tilem * expr_tilen) /
                                 NonZeroExpr(expr_basem * expr_basen)) /
                                NonZeroExpr(CreateExpr("block_dim"))));
  Expr al1_cnt = (expr_k / NonZeroExpr(expr_stepka));
  Expr bl1_cnt = (expr_stepka / NonZeroExpr(expr_stepkb));
  Expr l0_cnt = (expr_stepkb / NonZeroExpr(expr_basek));
  Expr l1_cnt = (al1_cnt * bl1_cnt);
  Expr base_fixpipe_cost = ((expr_basem * expr_basen * CreateExpr(4)) / CreateExpr(32));
  Expr al1_mte2 = (((expr_basem * expr_stepka * CreateExpr(2)) /
                    (CreateExpr(32) / ge::sym::Max(ge::sym::kSymbolOne,
                                                   (CreateExpr(256) / NonZeroExpr(expr_stepka))))) +
                   CreateExpr(210));
  Expr bl1_mte2 = (((expr_basen * expr_stepkb * CreateExpr(2)) /
                    (CreateExpr(32) / ge::sym::Max(ge::sym::kSymbolOne,
                                                   (CreateExpr(256) / NonZeroExpr(expr_basen))))) +
                   CreateExpr(210));
  model_info.objects[PipeType::AIC_MAC] =
      (((tile_cnt * base_cnt * l1_cnt * l0_cnt)) * (expr_basem * expr_basen * expr_k) /
       (CreateExpr(16) * CreateExpr(256)));
  model_info.objects[PipeType::AIC_MTE2] =
      (tile_cnt * base_cnt * al1_cnt * (al1_mte2 + (bl1_cnt * bl1_mte2)));
  model_info.objects[PipeType::AIC_FIXPIPE] = (tile_cnt * base_cnt * base_fixpipe_cost);
  model_info.tiling_case_id = 1;
  model_info.eq_exprs[kFatherToChildNoTail].push_back(std::pair(expr_stepka, expr_stepkb));
  model_info.eq_exprs[kFatherToChildNoTail].push_back(std::pair(expr_tilen, expr_basen));
  model_info.eq_exprs[kFatherToChildNoTail].push_back(std::pair(expr_tilem, expr_basem));
  model_info.eq_exprs[kFatherToChildNoTail].push_back(std::pair(expr_stepkb, expr_basek));
  model_info.leq_exprs[kFatherToChildLarger].push_back((expr_tilem - expr_m));
  model_info.leq_exprs[kFatherToChildLarger].push_back((expr_tilen - expr_n));
  model_info.leq_exprs[kFatherToChildLarger].push_back((expr_stepka - expr_k));
  model_info.container_exprs["Q1"] = (expr_m + expr_n);
  model_info.tensor_exprs["MATMUL_OUTPUT1"] = (expr_m + expr_n);
  model_info.output_size = 1;
}
}  // namespace

namespace att {
ModelInfo CreateModelInfo(const ge::ExprType expr_type) {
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
  AppendMAxes(model_info, default_expr, is_const, expr_m, expr_tilem, expr_stepm, expr_basem);
  AppendNAxes(model_info, expr_n, expr_tilen, expr_stepn, expr_basen);
  Expr expr_k = AppendKAxis(model_info);
  FillCreateModelInfoMeta(model_info, expr_m, expr_tilem, expr_stepm, expr_basem, expr_n, expr_tilen, expr_stepn,
                          expr_basen, expr_k);
  return model_info;
}

ModelInfo GetMatmulL2TileInfo() {
  ModelInfo model_info;
  Expr expr_corenum = CreateExpr("block_dim");
  SymVarInfoPtr sym_corenum = std::make_shared<SymVarInfo>(expr_corenum);
  model_info.arg_list.emplace_back(CreateOriginAxis("corenum", sym_corenum));
  Expr expr_m;
  Expr expr_tilem;
  Expr expr_basem;
  Expr expr_n;
  Expr expr_tilen;
  Expr expr_basen;
  Expr expr_k;
  Expr expr_stepka;
  Expr expr_stepkb;
  Expr expr_basek;
  AppendL2MatmulMAxes(model_info, expr_m, expr_tilem, expr_basem);
  AppendL2MatmulNAxes(model_info, expr_n, expr_tilen, expr_basen);
  AppendL2MatmulKAxes(model_info, expr_k, expr_stepka, expr_stepkb, expr_basek);
  FillL2MatmulMeta(model_info, expr_corenum, expr_m, expr_tilem, expr_basem, expr_n, expr_tilen, expr_basen, expr_k,
                   expr_stepka, expr_stepkb, expr_basek);
  return model_info;
}

ModelInfo CreateCeilingModel() {
  ModelInfo model_info;
  Expr expr_s1;
  Expr expr_s2;
  Expr expr_s2t;
  Expr expr_s1s2Tb;
  AppendCeilingAxes(model_info, expr_s1, expr_s2, expr_s2t, expr_s1s2Tb);
  FillCeilingMeta(model_info, expr_s1, expr_s2, expr_s2t, expr_s1s2Tb);
  return model_info;
}
}  // namespace att
