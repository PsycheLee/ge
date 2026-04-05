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
#include "stub_matmul_modelinfo.h"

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

void AppendCoreAxis(ModelInfo &model_info, Expr &expr_corenum) {
  expr_corenum = CreateExpr("block_dim");
  SymVarInfoPtr sym_corenum = std::make_shared<SymVarInfo>(expr_corenum);
  model_info.arg_list.emplace_back(CreateOriginAxis("corenum", sym_corenum));
}

void AppendMatmulMAxes(Expr &expr_m, Expr &expr_tilem, Expr &expr_basem, AttAxisPtr &m, AttAxisPtr &tilem,
                       AttAxisPtr &basem) {
  expr_m = CreateExpr("m_size");
  expr_tilem = CreateExpr("tilem_size");
  expr_basem = CreateExpr("basem_size");
  SymVarInfoPtr sym_m = std::make_shared<SymVarInfo>(expr_m);
  SymVarInfoPtr sym_tilem = std::make_shared<SymVarInfo>(expr_tilem);
  sym_tilem->align = ge::Symbol(16);
  sym_tilem->related_scope = {HardwareDef::L2};
  SymVarInfoPtr sym_basem = std::make_shared<SymVarInfo>(expr_basem);
  sym_basem->align = ge::Symbol(16);
  sym_basem->related_scope = {HardwareDef::L0A, HardwareDef::L0C, HardwareDef::L1};
  m = CreateOriginAxis("m", sym_m);
  tilem = CreateInnerAxis("tilem", sym_tilem, m.get(), m.get(), false, true);
  basem = CreateInnerAxis("basem", sym_basem, m.get(), tilem.get(), true, false);
}

void AppendMatmulNAxes(Expr &expr_n, Expr &expr_tilen, Expr &expr_basen, AttAxisPtr &n, AttAxisPtr &tilen,
                       AttAxisPtr &basen) {
  expr_n = CreateExpr("n_size");
  expr_tilen = CreateExpr("tilen_size");
  expr_basen = CreateExpr("basen_size");
  SymVarInfoPtr sym_n = std::make_shared<SymVarInfo>(expr_n);
  SymVarInfoPtr sym_tilen = std::make_shared<SymVarInfo>(expr_tilen);
  sym_tilen->align = ge::Symbol(16);
  sym_tilen->related_scope = {HardwareDef::L2};
  SymVarInfoPtr sym_basen = std::make_shared<SymVarInfo>(expr_basen);
  sym_basen->align = ge::Symbol(16);
  sym_basen->related_scope = {HardwareDef::L0B, HardwareDef::L0C, HardwareDef::L1};
  n = CreateOriginAxis("n", sym_n);
  tilen = CreateInnerAxis("tilen", sym_tilen, n.get(), n.get(), false, true);
  basen = CreateInnerAxis("basen", sym_basen, n.get(), tilen.get(), true, true);
}

void AppendMatmulKAxes(Expr &expr_k, Expr &expr_stepka, Expr &expr_stepkb, Expr &expr_basek, AttAxisPtr &k,
                       AttAxisPtr &stepka, AttAxisPtr &stepkb, AttAxisPtr &basek) {
  expr_k = CreateExpr("k_size");
  expr_stepka = CreateExpr("stepka_size");
  expr_stepkb = CreateExpr("stepkb_size");
  expr_basek = CreateExpr("basek_size");
  SymVarInfoPtr sym_k = std::make_shared<SymVarInfo>(expr_k);
  SymVarInfoPtr sym_stepka = std::make_shared<SymVarInfo>(expr_stepka);
  sym_stepka->align = ge::Symbol(256);
  sym_stepka->related_scope = {HardwareDef::L1};
  SymVarInfoPtr sym_stepkb = std::make_shared<SymVarInfo>(expr_stepkb);
  sym_stepkb->align = ge::Symbol(16);
  sym_stepkb->related_scope = {HardwareDef::L1};
  SymVarInfoPtr sym_basek = std::make_shared<SymVarInfo>(expr_basek);
  sym_basek->align = ge::Symbol(16);
  sym_basek->related_scope = {HardwareDef::L0A, HardwareDef::L0B};
  k = CreateOriginAxis("k", sym_k);
  stepka = CreateInnerAxis("stepka", sym_stepka, k.get(), k.get(), false, true);
  stepkb = CreateInnerAxis("stepkb", sym_stepkb, k.get(), stepka.get(), false, true);
  basek = CreateInnerAxis("basek", sym_basek, k.get(), stepkb.get(), true, false);
}

void FillHardwareConstraints(ModelInfo &model_info, const Expr &expr_basem, const Expr &expr_basek,
                             const Expr &expr_basen, const Expr &expr_stepka, const Expr &expr_stepkb,
                             const Expr &expr_tilen, const Expr &expr_tilem, const Expr &expr_k) {
  model_info.hardware_cons[HardwareDef::L0A] = expr_basem * expr_basek * CreateExpr(4);
  model_info.hardware_cons[HardwareDef::L0B] = expr_basek * expr_basen * CreateExpr(4);
  model_info.hardware_cons[HardwareDef::L0C] = expr_basem * expr_basen * CreateExpr(4);
  model_info.hardware_cons[HardwareDef::L1] = (expr_stepka * expr_basem * CreateExpr(4)) +
                                              (expr_stepkb * expr_basen * CreateExpr(4));
  model_info.hardware_cons[HardwareDef::L2] = (expr_tilen * expr_tilem * CreateExpr(2)) +
                                              ((expr_tilen + expr_tilem) * expr_k * CreateExpr(2));
  model_info.hardware_cons[HardwareDef::UB] = CreateExpr(0L);
}

void FillObjects(ModelInfo &model_info, const Expr &expr_n, const Expr &expr_tilen, const Expr &expr_m,
                 const Expr &expr_tilem, const Expr &expr_basem, const Expr &expr_basen, const Expr &expr_corenum,
                 const Expr &expr_k, const Expr &expr_stepka, const Expr &expr_stepkb, const Expr &expr_basek) {
  Expr tile_cnt = (expr_n / NonZeroExpr(expr_tilen)) * (expr_m / NonZeroExpr(expr_tilem));
  Expr base_cnt = ge::sym::Max(ge::sym::kSymbolOne,
                               (((expr_tilem / NonZeroExpr(expr_basem)) * (expr_tilen / NonZeroExpr(expr_basen))) /
                                NonZeroExpr(expr_corenum)));
  Expr al1_cnt = expr_k / NonZeroExpr(expr_stepka);
  Expr bl1_cnt = expr_stepka / NonZeroExpr(expr_stepkb);
  Expr l1_cnt = al1_cnt * bl1_cnt;
  Expr l0_cnt = expr_stepkb / NonZeroExpr(expr_basek);
  Expr l0_mte1 = (((expr_basem * expr_basek) * CreateExpr(2)) / CreateExpr(512)) + CreateExpr(26) +
                 (((expr_basek * expr_basen) * CreateExpr(2)) / CreateExpr(256)) + CreateExpr(26);
  Expr mte1 = (tile_cnt * base_cnt * l1_cnt * l0_cnt) * l0_mte1;
  Expr l0_mac = ge::sym::Ceiling(expr_basem / CreateExpr(16)) * ge::sym::Ceiling(expr_basek / CreateExpr(16)) *
                ge::sym::Ceiling(expr_basen / CreateExpr(16));
  Expr mac = (tile_cnt * base_cnt * l1_cnt * l0_cnt) * l0_mac;
  Expr al1_mte2 = (((expr_basem * expr_stepka) * CreateExpr(2)) /
                   (CreateExpr(32) /
                    ge::sym::Max(ge::sym::kSymbolOne, (CreateExpr(256) / NonZeroExpr(expr_stepka))))) +
                  CreateExpr(210);
  Expr bl1_mte2 = (((expr_stepkb * expr_basen) * CreateExpr(2)) /
                   (CreateExpr(32) /
                    ge::sym::Max(ge::sym::kSymbolOne, (CreateExpr(256) / NonZeroExpr(expr_basen))))) +
                  CreateExpr(210);
  model_info.objects[PipeType::AIC_MAC] = mac;
  model_info.objects[PipeType::AIC_MTE1] = mte1;
  model_info.objects[PipeType::AIC_MTE2] = tile_cnt * base_cnt * al1_cnt * (al1_mte2 + (bl1_cnt * bl1_mte2));
  model_info.objects[PipeType::AIC_FIXPIPE] = (tile_cnt * base_cnt) * (((expr_basem * expr_basen) * CreateExpr(4)) / CreateExpr(32));
}

void FillRelations(ModelInfo &model_info, const Expr &expr_stepka, const Expr &expr_stepkb, const Expr &expr_basek,
                   const Expr &expr_tilen, const Expr &expr_basen, const Expr &expr_tilem, const Expr &expr_basem,
                   const Expr &expr_m, const Expr &expr_n, const Expr &expr_k) {
  model_info.tiling_case_id = 1;
  model_info.eq_exprs[kFatherToChildNoTail].push_back(std::pair(expr_stepka, expr_stepkb));
  model_info.eq_exprs[kFatherToChildNoTail].push_back(std::pair(expr_stepkb, expr_basek));
  model_info.eq_exprs[kFatherToChildNoTail].push_back(std::pair(expr_tilen, expr_basen));
  model_info.eq_exprs[kFatherToChildNoTail].push_back(std::pair(expr_tilem, expr_basem));
  model_info.leq_exprs[kFatherToChildLarger].push_back((expr_tilem - expr_m));
  model_info.leq_exprs[kFatherToChildLarger].push_back((expr_tilen - expr_n));
  model_info.leq_exprs[kFatherToChildLarger].push_back((expr_stepka - expr_k));
  model_info.container_exprs["Q1"] = (expr_m + expr_n);
  model_info.tensor_exprs["MATMUL_OUTPUT1"] = (expr_m + expr_n);
  model_info.output_size = 1;
}
}  // namespace

namespace att {
ModelInfo GenMatmulModelInfo() {
  ModelInfo model_info;
  Expr expr_corenum;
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
  AttAxisPtr m;
  AttAxisPtr tilem;
  AttAxisPtr basem;
  AttAxisPtr n;
  AttAxisPtr tilen;
  AttAxisPtr basen;
  AttAxisPtr k;
  AttAxisPtr stepka;
  AttAxisPtr stepkb;
  AttAxisPtr basek;
  AppendCoreAxis(model_info, expr_corenum);
  AppendMatmulMAxes(expr_m, expr_tilem, expr_basem, m, tilem, basem);
  AppendMatmulNAxes(expr_n, expr_tilen, expr_basen, n, tilen, basen);
  AppendMatmulKAxes(expr_k, expr_stepka, expr_stepkb, expr_basek, k, stepka, stepkb, basek);
  model_info.arg_list.emplace_back(m);
  model_info.arg_list.emplace_back(tilen);
  model_info.arg_list.emplace_back(tilem);
  model_info.arg_list.emplace_back(stepka);
  model_info.arg_list.emplace_back(stepkb);
  model_info.arg_list.emplace_back(basek);
  model_info.arg_list.emplace_back(basen);
  model_info.arg_list.emplace_back(basem);
  model_info.arg_list.emplace_back(n);
  model_info.arg_list.emplace_back(k);
  FillHardwareConstraints(model_info, expr_basem, expr_basek, expr_basen, expr_stepka, expr_stepkb, expr_tilen,
                          expr_tilem, expr_k);
  FillObjects(model_info, expr_n, expr_tilen, expr_m, expr_tilem, expr_basem, expr_basen, expr_corenum, expr_k,
              expr_stepka, expr_stepkb, expr_basek);
  FillRelations(model_info, expr_stepka, expr_stepkb, expr_basek, expr_tilen, expr_basen, expr_tilem, expr_basem,
                expr_m, expr_n, expr_k);
  return model_info;
}
}  // namespace att
