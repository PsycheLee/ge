/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ATT_TILING_CODE_GEN_IMPL_H_
#define ATT_TILING_CODE_GEN_IMPL_H_

#include <string>
#include <set>
#include <memory>
#include "code_printer.h"
#include "error_code.h"
#include "base/model_info.h"
#include "generator_config.h"
#include "tiling_data_gen/tiling_data_generator.h"
#include "extra_info_gen/extra_info_generator.h"
#include "util/duration.h"
#include "gen_model_info/api_tiling_gen/gen_api_tiling.h"

namespace att {
class TilingCodeGenImpl {
 public:
  TilingCodeGenImpl(const std::string &op_name, const TilingCodeGenConfig &config,
                    const TilingModelInfo &tiling_model_info,
                    const ScoreFuncs &score_funcs,
                    const bool is_uniq_group);
  virtual ~TilingCodeGenImpl() = default;
  
  Status GenTilingHead(std::map<std::string, std::string> &tiling_res);
  Status GenTilingTail(std::map<std::string, std::string> &tiling_res);
  Status GenTiling(std::map<std::string, std::string> &tiling_res);

 protected:
  // 用于判断求解器是否有效
  Status CheckImplPtr(const std::string &indent);
  // 用于构造一个用于复制的结构体
  Status GenStructCopyDef();

  // 用于生成duration相关的代码段
  Status GenDurationBeginCode(const TilingFuncDurationType type, const std::string &indent);
  Status GenDurationEndCode(const TilingFuncDurationType type, const std::string &indent);

  // schedule group相关
  Status ObtainInnerParams(std::map<std::string, std::set<std::string>> &hardware_map, 
    std::map<size_t, std::map<size_t, std::pair<std::string, std::string>>> &namespace_map);
  Status GenSetSummary(const std::map<size_t, std::map<size_t, std::pair<std::string, std::string>>> &namespace_map);
  // 生成sche group的tiling函数初始化部分
  Status GenGetTilingForAllInitLines();
  Status GenGetResultSummary(
      const std::map<size_t, std::map<size_t, std::pair<std::string, std::string>>> &namespace_map);
  // 生成sche group的tiling函数，不支持工具场景
  Status GenGetTilingForAll();
  void GenGetScoreFuncs(const std::map<size_t, std::map<size_t, std::pair<std::string, std::string>>> &namespace_map);
  void GenGetScoreFuncsCalling(
      const std::map<size_t, std::map<size_t, std::pair<std::string, std::string>>> &namespace_map);
  void GenGetScheduleResult(const size_t impl_graph_id,
                            const std::map<size_t, std::pair<std::string, std::string>> &graph_info,
                            const std::map<std::string, std::set<std::string>> &hardware_map);
  void GenGetMaxScoreIndex(
      const std::map<size_t, std::map<size_t, std::pair<std::string, std::string>>> &namespace_map);
  void GenScheduleResultGetTilingCalling(const std::string &index, const std::string &ident = "");
  void GenGetAllSchedulesResults(
      const std::map<size_t, std::map<size_t, std::pair<std::string, std::string>>> &namespace_map);
  // 生成TilingCaseNum获取接口函数
  Status GenGetTilingOptionRange();
  // 生成GetTiling的PGO接口函数
  Status GenGetTilingWithOption();
  Status GenGetTilingWithCaseId();

  // 构造公用的check函数
  Status GenPublicCheck();
  // 对tiling context作校验
  Status GenCheckInputVars();
  // 由tiling context生成tiling data信息
  Status GenGetShapeAttrsInfo(const ModelInfo &model_info);
  // 生成输入判断合法性的逻辑
  Status GenCheckIsCapable(const ModelInfo &model_info);
  // 生成硬件信息的日志语句
  Status GenHardwareSummary(const ModelInfo &model_info);
  // 生成硬件信息的判断语句
  Status GenHardwareJudge(const ModelInfo &model_info);
  // 生成输入信息的日志语句
  Status GenInputSummary(const ModelInfo &model_info);
  // 生成目标函数
  Status GenGetObj(const ModelInfo &model_info);
  // 生成求解器的基类
  virtual Status GenSolverBaseClass() = 0;
  // 生成由solver_pass_gen构造的求解器子类
  virtual Status GenSolverTiling(const ModelInfo &model_info) = 0;
  // 调用求解器的函数
  virtual Status GenDoTiling(const ModelInfo &model_info) = 0;
  // 更新最优模板
  virtual Status GenUpdateBetterTiling();
  // 根据目标表达式和ub占用率选择更好的模板
  virtual Status GenSelectBetterTilingBasedOnObjAndUbRatio();
  // 寻找最优模板
  virtual Status GenFindPerfBetterTilingbyCaseId();
  // 多模板情况下算法的模板选择逻辑
  virtual Status GenGetTilingKey();
  // 保存模板数
  Status GenSaveCaseNumInfo(uint32_t case_num);
  // 根据caseid生成选择逻辑
  virtual Status GenGetTilingbyCaseId();
  //该函数用于构造tiling data的set与get内容
  virtual Status GenExtraParamCode(const ModelInfo &model_info, std::string &pass_code);
  virtual Status GenGetSetTilingImpl(const ModelInfo &model_info);
  // 在tiling data头文件中生成外部函数的定义
  virtual Status GenExternFuncDef();
  // 生成宏函数与include信息
  virtual Status GenMacroInclude();
  // 生成工具函数
  virtual Status GenToolFuncs();
  // 生成tilingimpl的基类public函数
  virtual Status GenTilingImplPublicFunc();
  // 生成求解器子类
  virtual Status GenTilingCaseImpl(const ModelInfo &model_info);
  // 生成预处理函数
  virtual Status GenPreTiling(const ModelInfo &model_info);
  // 生成高阶api的tiling
  virtual Status GenDoApiTiling(const ModelInfo &model_info);
  // 提供tiling data的额外性能评估函数
  virtual Status GenExtraEvalFunc(const ModelInfo &model_info);
  // 生成基于基本tiling参数计算其他参数的逻辑，如外轴大小等
  virtual Status GenExtraTilingData(const ModelInfo &model_info);
  // 生成tiling评估打印
  virtual Status GenExtraSummaryInfo(const ArgsManager &args_manager);
  // 生成不同pipe的obj
  virtual Status GenPipeTypeObj(const ModelInfo &model_info);
  //该函数用于生成extra tiling的相关参数
  virtual Status GenOptionParamCode(const ModelInfo &model_info);
  virtual Status GenExtraTilingFuncImpl(const ModelInfo &model_info);
  virtual Status GenExtraTilingFuncInvoke(const ModelInfo &model_info);

  ge::CodePrinter tiling_data_;
  ge::CodePrinter tiling_func_;
  std::string op_name_;
  TilingCodeGenConfig config_;
  ExtraInfoConfig extra_info_config_;
  TilingDataGenerator tiling_data_manager_;
  ExtraInfoGenerator extra_info_generator_;
  const TilingModelInfo &tiling_model_info_;
  bool is_uniq_group_{true}; // 表示是否是唯一的ScheduleGroup，大部分场景不会切分成多个ScheduleGroup，所以默认为true
  bool hardware_has_ub_{false}; // 表示model_info的hardware_cons中是否包含UB，如果包含的话在选择模板时同时考虑目标表达式和UB占用率
  // schedule result打分函数, 当前支持ScheduleResult的选择，考虑未来支持其他级别的打分选择
  std::map<kModelInfoLevel, std::map<size_t, std::string>> score_funcs_;
 private:
  // 用于获取不同硬件信息的获取代码
  Status GetRelatedHardware(std::map<std::string, std::string> &hardware_info);

  // 用于生成duration相关的代码段
  Status GenDurationCommonCode();
  Status GenDurationPrintCode(const std::string &indent);
  Status GenDurationClearCode(const std::string &indent);
  
  // -----------------------以下函数生成tilingdata------------------------
  Status GenProtectedVars();
  Status GenBaseTilingData(std::map<std::string, std::string> &type_name_to_definition);
  Status GenHeaderCodesHead();
  Status GenHeaderCodesTail();
  Status GenHeaderCodesBody();
  Status GenHeaderCodesSummaryBody();
  Status GenHeaderInclude();
  Status GenHeaderVarsDef();
  Status GenScheduleGroupTilingHead();
  Status GenScheduleGroupTilingTail();

  // -----------------------以下函数生成tilingimpl的基类------------------------
  Status GenGetTiling();
  Status GenTilingImplBaseClass();

  //  -----------------------以下函数生成固定的check函数------------------------
  Status UpdateAttInfo(std::map<uint32_t, std::string> &dtype_map);
  Status GenCheckNumFunc();
  Status GenCheckDtypeFunc();
  Status GenCheckFormatFunc();
  Status GenCheckShapeDimFunc();
  Status GenCheckAttr();
  Status GenCheckParams(const ModelInfo &model_info);
  
  // 生成公共框架代码，不同类型的求解器可以自行构建基类及求解器信息
  Status GenCommonFrameWork();
  // 生成公共框架结构体定义，不同类型求解均需要使用
  Status GenCommonStruct();
  Status GenUsedTilingOption();
  // 由tilingcontext获取硬件参数
  Status GenGetPlatformInfo();

  // 生成硬件只占用的评估函数
  Status GenHardwareCons(const ModelInfo &model_info);
  // 生成workspace的大小回填
  Status GenGetWorkspaceSize(const ModelInfo &model_info);
  // 生成性能评估函数
  Status GenEvalFunc(const ModelInfo &model_info);
  // 生成TilingSummary函数
  Status GenTilingSummary(const ModelInfo &model_info);
  // 生成后处理函数
  Status GenPostTiling(const ModelInfo &model_info);

  // 由tilingkey获取对应的tilingimpl的指针
  Status GenImplPtr();
  // 由tilingkey获取对应的性能公式
  Status GenGetPerf();
  // 由tilingkey获取对应的日志信息
  Status GenGetSummary();

  // -----------------------生成固定的入口函数---------------------------
  Status GenGetTilingImpl();
  Status GenCtxGetTilingImpl();
  Status GenPostTilingImpl();
  Status GenParseInfo();
  Status GenTilingFuncCallEntrance();
  Status GenGeneralTiling(const ModelInfo &model_info);

  Status GenOpLog(const std::string &indent, const std::string &log);
  Status GenOpLog(const std::string &indent, const std::string &uniq_log, const std::string &sched_log);
};

using TilingCodeGenImplPtr = std::shared_ptr<TilingCodeGenImpl>;
} // namespace att
#endif
