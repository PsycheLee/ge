#include "e2e_load_abs_store.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "ascgraph_info_complete.h"
#include "ascir_utils.h"
#define private public
#include "optimize.h"
#undef private
#include "codegen.h"
#include "e2e_common.h"
#include "platform_context.h"

using namespace ascir;

class E2E_LoadAbsStore : public ::testing::Test {
 protected:
  optimize::Optimizer optimizer;
  codegen::Codegen codegen;

  E2E_LoadAbsStore() : optimizer(optimize::OptimizerOptions{}), codegen(codegen::CodegenOptions{.tiling_lib_path="asdf",.tiling_lib_codegen_symbol="as"}) {}

  void SetUp() override {
    ge::PlatformContext::GetInstance().Reset();
  }
};

std::string RemoveAutoFuseTilingHeadGuards(const std::string &input) {
  std::istringstream iss(input);
  std::ostringstream oss;
  std::string line;
  const std::string guard_token = "__AUTOFUSE_TILING_FUNC_COMMON_H__";

  while (std::getline(iss, line)) {
    // 如果当前行不包含 guard_token，则保留
    if (line.find(guard_token) == std::string::npos) {
      oss << line << "\n";
    }
  }

  return oss.str();
}

void CombineTilings(const std::map<std::string, std::string> &tilings, std::string &result) {
  const std::string tiling_head = "TilingHead";  // TilingHead作为开头拼接其他文件
  const std::string tiling_data = "TilingData";  // 要排除的 TilingData 子串
  result += RemoveAutoFuseTilingHeadGuards(tilings.at(tiling_head));  // 删除头文件的宏保护，cpp文件不需要
  const std::string include_str = "#include \"autofuse_tiling_func_common.h\"";

  // 遍历所有非 TilingHead 和 TilingData 的条目，去掉第一行后拼接
  for (const auto &[key, value] : tilings) {
    if (key == tiling_head || key.find(tiling_data) != std::string::npos) {
      continue;
    }

    // 查找并跳过第一行头文件行
    size_t include_pos = value.find(include_str);
    if (include_pos != std::string::npos) {
      // 找到 include 行，跳过它，并去掉后面的换行符
      size_t content_start = include_pos + include_str.length();
      while (content_start < value.size() && (value[content_start] == '\n' || value[content_start] == '\r')) {
        content_start++;
      }
      result += value.substr(content_start);
    } else {
      // 如果没有 include 行，直接拼接整个内容
      result += value;
    }

    if (!result.empty() && result.back() != '\n') {
      result += '\n';
    }
  }
}

TEST_F(E2E_LoadAbsStore, ConstructGraphWithAscir) {
  ge::AscGraph test_graph("test_load_abs_store");
  LoadAbsStore_BeforeAutofuse(test_graph);
  GTEST_SKIP() << "Compare expect graph ir info here";
}

TEST_F(E2E_LoadAbsStore, GetApiInfo) {
  ge::AscGraph expect_graph("test_graph");
  LoadAbsStore_BeforeAutofuse(expect_graph);

  ge::AscGraph expect_optimize_graph("expect_optimize_graph");
  expect_optimize_graph.CopyFrom(expect_graph);
  LoadAbsStore_AfterGetApiInfo(expect_optimize_graph);

  ge::AscGraph test_graph("test_graph");
  LoadAbsStore_BeforeAutofuse(test_graph);

  ge::AscGraph test_optimize_graph("test_optimize_graph");
  test_optimize_graph.CopyFrom(test_graph);
  optimize::AscGraphInfoComplete::CompleteApiInfo(test_optimize_graph);

  EXPECT_EQ(utils::DebugHintGraphStr(test_graph), utils::DebugHintGraphStr(expect_graph));
}

TEST_F(E2E_LoadAbsStore, Codegen_TilingData)
{
  ge::AscGraph test_graph("test_graph");
  LoadAbsStore_BeforeAutofuse(test_graph);
  LoadAbsStore_AfterInferOutput(test_graph);

  std::vector<ge::AscGraph> test_impl_graphs = {ge::AscGraph("test_impl_graph")};
  test_impl_graphs[0].CopyFrom(test_graph);
  LoadAbsStore_AfterGetApiInfo(test_impl_graphs[0]);
  LoadAbsStore_AfterScheduler(test_impl_graphs[0]);
  LoadAbsStore_AfterQueBufAlloc(test_impl_graphs[0]);

  FusedScheduledResult fused_schedule_result;
  auto tiling_data_code = codegen.GenerateTilingData(fused_schedule_result);
  std::cout << tiling_data_code << std::endl;
  const std::string test_res = R"rawliteral(#ifndef __Autofuse_Tiling_Data_H__
#define __Autofuse_Tiling_Data_H__
#include <stdint.h>
#include "kernel_tiling/kernel_tiling.h"
#define BEGIN_TILING_DATA_DEF_T(name) struct name {
#define TILING_DATA_FIELD_DEF_T(type, name) \
  type name; \
  inline void set_##name(type value) { name = value; } \
  inline type get_##name() { return name; } \
  inline type* get_addr_##name() {return &name;}
#define END_TILING_DATA_DEF_T };
#define TILING_DATA_FIELD_DEF_T_STRUCT(struct_type, filed_name) \
  struct_type filed_name;

BEGIN_TILING_DATA_DEF_T(AutofuseTilingData)
  TILING_DATA_FIELD_DEF_T(uint32_t, block_dim);
  TILING_DATA_FIELD_DEF_T(uint32_t, corenum);
  TILING_DATA_FIELD_DEF_T(uint32_t, ub_size);
  TILING_DATA_FIELD_DEF_T(uint32_t, hbm_size);

END_TILING_DATA_DEF_T;

struct AutofuseTilingDataPerf {
  AutofuseTilingData tiling_data;
  double best_perf;
};
#endif
)rawliteral";
  EXPECT_EQ(tiling_data_code, test_res);
}

TEST_F(E2E_LoadAbsStore, Codegen_Tiling_With_Lambda)
{
  ge::AscGraph test_graph("test_graph");
  LoadAbsStore_BeforeAutofuse(test_graph);
  LoadAbsStore_AfterInferOutput(test_graph);

  std::vector<ge::AscGraph> test_impl_graphs = {ge::AscGraph("test_impl_graph")};
  test_impl_graphs[0].CopyFrom(test_graph);
  LoadAbsStore_AfterGetApiInfo(test_impl_graphs[0]);
  LoadAbsStore_AfterScheduler(test_impl_graphs[0]);
  LoadAbsStore_AfterQueBufAlloc(test_impl_graphs[0]);

  std::string s0_source = R"([&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(0);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";
  std::string s1_source = R"([&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(1);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";
  std::string s2_source = R"([&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(2);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";

  std::map<std::string, std::string> shape_info = {{"s0", s0_source},
                                                   {"s1", s1_source},
                                                   {"s2", s2_source}};
  FusedScheduledResult fused_schedule_result;
  fused_schedule_result.fused_graph_name = ge::AscendString(test_graph.GetName().c_str());
  std::vector<ScheduledResult> schedule_results;
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  auto tiling_codes = codegen.GenerateTiling(fused_schedule_result, shape_info, "0");
  for (const auto&[key,value] : tiling_codes) {
    std::cout << key <<std::endl;
    std::cout << value <<std::endl;
  }
  std::string tiling_code;
  CombineTilings(tiling_codes, tiling_code);
  std::string expect_code = R"rawliteral(#include <stdexcept>
#include <sstream>
#include <cmath>
#include "autofuse_tiling_data.h"
#ifndef __CCE_KT_TEST__
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/kernel_context.h"
#include "exe_graph/runtime/continuous_vector.h"
#include "platform/platform_infos_def.h"
#include "platform_ascendc.h"
#endif

#include <cfloat>
#include <vector>

typedef long int (*ProfilingCallback)(void* stream, uint32_t workspaceSize, AutofuseTilingData* tiling_data, double* cost_time);
static ProfilingCallback g_prof_callback = nullptr;
typedef long int (*ProfilingBatchCallback)(void* stream, uint32_t workspaceSize, std::vector<AutofuseTilingDataPerf> *profiles);
static ProfilingBatchCallback g_prof_batch_callback = nullptr;

static bool g_enable_auto_tune = false;
static double g_ub_threshold = 0.2;
static double g_corenum_threshold = 0.4;

#include <cfloat>

#include <iostream>
#include <fstream>
#include <cinttypes>
#include <sys/syscall.h>
#include <unistd.h>
#include "toolchain/slog.h"
#define OP_LOGD(name, fmt, ...)
#define OP_LOGI(name, fmt, ...)
#define GE_MODULE_NAME static_cast<int32_t>(45)
inline uint64_t GetTid() {
     return static_cast<uint64_t>(syscall(__NR_gettid));
}
#define GELOGE(ERROR_CODE, fmt, ...)
#define OP_LOGE(name, fmt, ...)
#define OP_NAME "asc0000_autofused_abs"
#define Max(a, b) ((double)(a) > (double)(b) ? (a) : (b))
#define Min(a, b) ((double)(a) < (double)(b) ? (a) : (b))
#define Log(a) (log((double)(a)))
#define Pow(a, b) pow(a, b)
#define Rational(a, b) ((double)(a) / (double)(b))

namespace optiling {
extern "C" bool GetTiling(AutofuseTilingData& tiling_data, int32_t tilingCaseId=-1) {
  return true;
}
inline bool IsEqual(double a, double b) {return true;}
bool PGOSearchTilingKey(std::vector<AutofuseTilingDataPerf>& tiling_data_list, AutofuseTilingData &tiling_data, int32_t tilingCaseId, AutofuseTilingData* autofuseTilingData, void* stream, uint32_t workspaceSize, double& out_best_perf) {return true;} 
bool PGOByCoreNumSearchTilingKey(std::vector<AutofuseTilingData>& tiling_data_list, AutofuseTilingData* tiling_data, uint32_t max_block_dim=48) {return true;}
}

#ifndef __CCE_KT_TEST__
#include "exe_graph/runtime/tiling_context.h"
#endif
extern "C" size_t GetTilingDataSize()
{
  return sizeof(AutofuseTilingData);
}

uint32_t GetWorkspaceSize(const AutofuseTilingData &t) {
  using namespace optiling;
  uint32_t ws_size = 0;

  ws_size = (ws_size + 512 - 1) / 512 * 512;
  return ws_size;
}

struct ResLimit {
  uint32_t valid_num = 0;
  uint32_t aiv_num = 0;
  uint32_t aic_num = 0;
  uint32_t ub_size = 0;
  uint32_t resv[10];
};
constexpr ResLimit g_no_limit_res = {1, 48, 0, 192 * 1024, {}};
extern "C" int64_t AutofuseTiling(AutofuseTilingData* tiling, uint32_t* workspaceSize, uint32_t *blockDim, uint32_t aiv_num, uint32_t ub_size)
{
  tiling->set_block_dim(aiv_num);
  tiling->set_ub_size(ub_size);
  if (!optiling::GetTiling(*tiling, -1)) {
      return -1;
  }
  *blockDim = tiling->get_block_dim();
  *workspaceSize = GetWorkspaceSize(*tiling);
  *workspaceSize += 16 * 1024 * 1024;

  return 0;
}
bool PGOGetTilingKey(char* config_file, AutofuseTilingData &tiling_data) {
  static int best_config = 0;
  static AutofuseTilingData best_tiling;
  if (best_config == 0) {
    std::ifstream inFile(config_file);
    if (!inFile.is_open()) {
      OP_LOGD(OP_NAME, "failed to open or not exist: %s.", config_file);
      return false;
    }
    OP_LOGD(OP_NAME, "[Start to use tiling result]: %s.", config_file);
    std::string line;
    // first line: 0:read everytime; 1:read first time
    std::getline(inFile, line);
    std::istringstream iss0(line);
    int flag = -1;
    iss0 >> flag;
    best_config = flag;
    OP_LOGD(OP_NAME, "best_config %d.", flag);
    // second line: byte_size value;
    std::getline(inFile, line);
    if (line.find('#') != std::string::npos) {
        line = line.substr(0, line.find('#'));
    }
    std::istringstream iss1(line);
    std::string byte_size, value;
    char* ptr = (char*)&tiling_data;
    while (std::getline(iss1, byte_size, ' ') && std::getline(iss1, value, ';')) {
      int size = std::stoi(byte_size);
      uint64_t number = std::stoull(value);
      if (size == 4) {
        (*(int*)ptr) = (int)number;
      } else if (size == 8) {
        (*(uint64_t*)ptr) = number;
      } else if (size == 2) {
        (*(short*)ptr) = (short)number;
      } else if (size == 1) {
        (*(char*)ptr) = (char)number;
      }
      ptr += size;
    }
    inFile.close();
    if (best_config == 1) {
      best_tiling = tiling_data;
    }
  } else {
    tiling_data = best_tiling;
  }
  return true;
}

extern "C" int64_t PgoAutofuseTiling(char* config_file, AutofuseTilingData* tiling, uint32_t* workspaceSize, uint32_t *blockDim, ResLimit *res_limit = nullptr)
{
 const ResLimit *limit = (res_limit == nullptr) ? &g_no_limit_res : res_limit;
  tiling->set_block_dim(limit->aiv_num);
  tiling->set_ub_size(limit->ub_size - 256);
  if (!PGOGetTilingKey(config_file, *tiling)) {
    if (!optiling::GetTiling(*tiling, -1)) {
      return -1;
    }
  }
  *blockDim = tiling->get_block_dim();
  using namespace optiling;
  *workspaceSize = GetWorkspaceSize(*tiling);
  *workspaceSize += 16 * 1024 * 1024;

  return 0;
}
void SavePGOSearchTilingData(char* search_file, std::vector<AutofuseTilingDataPerf>& tiling_data_list, std::ios::openmode mode = std::ios::out) {
  OP_LOGI(OP_NAME, "SavePGOSearchTilingData to file:%s.", search_file);
  std::ofstream out_file(search_file, mode);
  if (!out_file.is_open()) {
    OP_LOGE(OP_NAME, "Failed to open file:%s.", search_file);
    return;
  }
  for (auto item = tiling_data_list.rbegin(); item != tiling_data_list.rend(); ++item) {
    auto it = &item->tiling_data;
    out_file << sizeof(it->block_dim) << " " << it->block_dim << ";";
    out_file << sizeof(it->corenum) << " " << it->corenum << ";";
    out_file << sizeof(it->ub_size) << " " << it->ub_size << ";";
    out_file << sizeof(it->hbm_size) << " " << it->hbm_size << ";";
    out_file << sizeof(it->graph0_tiling_key) << " " << it->graph0_tiling_key << ";";
    out_file << " # " << item->best_perf;
    out_file << std::endl;
  }
  out_file.close();

  return;
}
void SavePGOConfigTilingData(char* file, std::vector<AutofuseTilingDataPerf>& tiling_data_list, double best_perf, std::ios::openmode mode = std::ios::out) {
  OP_LOGI(OP_NAME, "SavePGOConfigTilingData to file:%s.", file);
  std::ofstream out_file(file, mode);
  if (!out_file.is_open()) {
    OP_LOGE(OP_NAME, "Failed to open file:%s.", file);
    return;
  }
  for (auto item : tiling_data_list) {
      if (item.best_perf < best_perf) { 
        best_perf = item.best_perf;
      }
  }
  out_file << "1" << std::endl;
  for (auto item = tiling_data_list.rbegin(); item != tiling_data_list.rend(); ++item) {
     auto it = &item->tiling_data;
     if (optiling::IsEqual(item->best_perf, best_perf)) { 
    out_file << sizeof(it->block_dim) << " " << it->block_dim << ";";
    out_file << sizeof(it->corenum) << " " << it->corenum << ";";
    out_file << sizeof(it->ub_size) << " " << it->ub_size << ";";
    out_file << sizeof(it->hbm_size) << " " << it->hbm_size << ";";
    out_file << sizeof(it->graph0_tiling_key) << " " << it->graph0_tiling_key << ";";
    out_file << " # " << best_perf;
    out_file << std::endl;
    break;
    }
  }
  out_file.close();

  return;
}
extern "C" int64_t PgoTilingSearchByCoreNum(char* search_file, char* config_file, AutofuseTilingData* tiling, uint32_t* workspaceSize, uint32_t *blockDim, ResLimit *res_limit = nullptr, void* stream=nullptr, ProfilingCallback prof_callback=nullptr, ProfilingBatchCallback prof_batch_callback=nullptr)
{
    g_prof_callback = prof_callback;
    const ResLimit *limit = (res_limit == nullptr) ? &g_no_limit_res : res_limit;
  double best_perf = DBL_MAX;
  uint32_t max_block_dim = limit->aiv_num;
  const char* var = std::getenv("EXPERIMENTAL_AUTOFUSE_PGO_MAX_CORENUM");
  if (var != nullptr) {
    auto max_core_num = std::stoi(var);
    tiling->set_block_dim(max_core_num);
    max_block_dim = max_core_num;
  }
    using namespace optiling;
    std::vector<AutofuseTilingData> tiling_data_list;
    std::vector<AutofuseTilingDataPerf> tiling_data_perf_list;
    double axeorder_cost = DBL_MAX;
  AutofuseTiling(tiling, workspaceSize, blockDim, limit->aiv_num, limit->ub_size - 256);
      g_prof_callback(stream, *workspaceSize, tiling, &axeorder_cost);
      AutofuseTilingDataPerf tiling_data_axereorder_perf;
      tiling_data_axereorder_perf.tiling_data = *tiling;
      tiling_data_axereorder_perf.best_perf = axeorder_cost;
      tiling_data_perf_list.push_back(tiling_data_axereorder_perf);
  g_enable_auto_tune = true;
  g_ub_threshold = 0;
  g_corenum_threshold = 1.0;
    if (!optiling::PGOByCoreNumSearchTilingKey(tiling_data_list, tiling, max_block_dim)) {
        return -1;
    }
    double out_cost = DBL_MAX;
    for (auto tiling_data_item :tiling_data_list ) { 
        *workspaceSize = GetWorkspaceSize(tiling_data_item);
        *workspaceSize += 16 * 1024 * 1024;
        g_prof_callback(stream, *workspaceSize, &tiling_data_item, &out_cost);
        AutofuseTilingDataPerf tiling_data_perf;
        tiling_data_perf.tiling_data = tiling_data_item;
        tiling_data_perf.best_perf = out_cost;
        tiling_data_perf_list.push_back(tiling_data_perf);
    }
    best_perf = DBL_MAX;
    SavePGOSearchTilingData(search_file, tiling_data_perf_list);
    SavePGOConfigTilingData(config_file, tiling_data_perf_list, best_perf);
    return 0;
}
extern "C" int64_t PgoTilingSearchPGO(char* search_file, char* config_file, AutofuseTilingData* tiling, uint32_t* workspaceSize, uint32_t *blockDim, ResLimit *res_limit = nullptr, void* stream=nullptr, ProfilingCallback prof_callback=nullptr, ProfilingBatchCallback prof_batch_callback=nullptr)
{
 const ResLimit *limit = (res_limit == nullptr) ? &g_no_limit_res : res_limit;
  std::vector<AutofuseTilingDataPerf> tiling_data_list;
  tiling->set_block_dim(limit->aiv_num);
  double best_perf = DBL_MAX;
  uint32_t max_block_dim = limit->aiv_num;
  const char* var = std::getenv("EXPERIMENTAL_AUTOFUSE_PGO_MAX_CORENUM");
  if (var != nullptr) {
    auto max_core_num = std::stoi(var);
    tiling->set_block_dim(max_core_num);
    max_block_dim = max_core_num;
  }
  AutofuseTiling(tiling, workspaceSize, blockDim, limit->aiv_num, limit->ub_size - 256);
  g_prof_callback = prof_callback;
  g_prof_batch_callback = prof_batch_callback;
  g_prof_callback(stream, *workspaceSize, tiling, &best_perf);
  if (optiling::IsEqual(best_perf, DBL_MAX)) {
      std::cerr << "axesreorder solution get perf failed " << best_perf << std::endl;
      return -1;
  }
  AutofuseTilingDataPerf tiling_perf;
  tiling_perf.tiling_data = *tiling;
  tiling_perf.best_perf = best_perf;
  tiling_data_list.push_back(tiling_perf);
  std::cerr << "axesreorder solution base perf is " << best_perf << std::endl;
  if (!optiling::PGOSearchTilingKey(tiling_data_list, *tiling, -1, tiling, stream, *workspaceSize, best_perf)) {
      return -1;
  }
  if (optiling::IsEqual(best_perf, DBL_MAX)) {
      std::cerr << "pgo solution get perf failed " << best_perf << std::endl;
      return -1;
  }
  SavePGOSearchTilingData(search_file, tiling_data_list);
  SavePGOConfigTilingData(config_file, tiling_data_list, best_perf);
  std::cerr << "pgo solution best perf is " << best_perf << std::endl;

  return 0;
}
extern "C" int64_t PgoTilingSearch(char* search_file, char* config_file, AutofuseTilingData* tiling, uint32_t* workspaceSize, uint32_t *blockDim, ResLimit *res_limit = nullptr, void* stream=nullptr, ProfilingCallback prof_callback=nullptr, ProfilingBatchCallback prof_batch_callback=nullptr)
{
  int32_t pgo_type;
  const char* var = std::getenv("EXPERIMENTAL_AUTOFUSE_PGO_BY_CORENUM");
  if (var != nullptr) {
    pgo_type = std::stoi(var);
  } else {
    pgo_type = 0;
  }
  g_prof_callback = prof_callback;
  g_prof_batch_callback = prof_batch_callback;
  if (pgo_type == 0) {
    PgoTilingSearchPGO(search_file, config_file,  tiling, workspaceSize, blockDim, res_limit, stream, g_prof_callback, g_prof_batch_callback);
  } else if (pgo_type == 1) {
    PgoTilingSearchByCoreNum(search_file, config_file,  tiling, workspaceSize, blockDim, res_limit, stream, g_prof_callback, g_prof_batch_callback);
  }
  return 0;
}

#ifndef __CCE_KT_TEST__

namespace gert {
  class TilingSymbolEvalContext : public TilingContext {
    public:
      const gert::Tensor *GetGraphInputTensor(size_t data_index) const {
        auto *tensor = GetInputPointer<gert::Tensor>(data_index + 1);
        if (tensor == nullptr) {
          return nullptr;
        }
        return tensor;
      }
  };

  class SymbolTilingParseContext : public KernelContext {
    public:
      fe::PlatFormInfos *GetPlatFormInfos() const {
        auto platform = GetInputValue<fe::PlatFormInfos *>(0);
        if (platform == nullptr) {
          return nullptr;
        }
        return platform;
      }
  };
}
struct AfTilingParseData{
 uint32_t aiv_num;
 uint64_t ub_size;
};
extern "C" ge::graphStatus TilingParse(gert::SymbolTilingParseContext *context) {
 auto platform = context->GetPlatFormInfos();
 if (platform == nullptr) {
 return ge::GRAPH_FAILED;
 }
 auto ascendc_platform = platform_ascendc::PlatformAscendC(platform);
 uint32_t platform_core_num = ascendc_platform.GetCoreNumAiv();
 uint32_t aiv_num = 0;
 uint64_t ub_size = (184 * 1024);
 aiv_num = platform_core_num;
 ascendc_platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
 auto extend_context = reinterpret_cast<gert::KernelContext *>(context);
 auto tiling_parse_data_av = extend_context->GetOutput(0);
 if (tiling_parse_data_av == nullptr) {
 return ge::GRAPH_FAILED;
 }
 auto tiling_parse_data_ptr = new (std::nothrow) uint8_t[sizeof(AfTilingParseData)];
 if (tiling_parse_data_ptr == nullptr) {
 return ge::GRAPH_FAILED;
 }
 tiling_parse_data_av->SetWithDefaultDeleter<uint8_t[]>(tiling_parse_data_ptr);
 auto tiling_parse_data = extend_context->GetOutputPointer<AfTilingParseData *>(0);
 (*tiling_parse_data)->aiv_num = aiv_num;
 (*tiling_parse_data)->ub_size = ub_size;
 return ge::GRAPH_SUCCESS;
}

extern "C" ge::graphStatus TilingFunc(gert::TilingSymbolEvalContext *context)
{
  auto extend_context = reinterpret_cast<const gert::KernelContext *>(context);
  auto input_data_num =  extend_context->GetInputValue<size_t>(0U);
  auto parse = extend_context->GetInputValue<AfTilingParseData*>(input_data_num + 1);
  auto tiling_data =  context->GetTilingData<AutofuseTilingData>();
  uint32_t workspace_size;
  uint32_t block_dim;
  auto ret = AutofuseTiling(tiling_data, &workspace_size, &block_dim, parse->aiv_num, (uint32_t)parse->ub_size);
  context->SetBlockDim(block_dim);
  *context->GetWorkspaceSizes(1) = workspace_size;
  return ret;
}

extern "C" ge::graphStatus GetSymbolTilingCacheKey(gert::TilingSymbolEvalContext *context)
{
  auto kernel_context = reinterpret_cast<gert::KernelContext *>(context);
  auto symbol_src_vec = kernel_context->GetOutputPointer<gert::TypedContinuousVector<int64_t>>(0U);
  if (symbol_src_vec == nullptr) {
    return ge::GRAPH_FAILED;
  }

  symbol_src_vec->SetSize(0);
  return ge::GRAPH_SUCCESS;
}
extern "C" bool AutofuseIsStaticShape() {
  return true;
}
extern "C" ge::graphStatus DfxInputSymbolInfo(gert::TilingSymbolEvalContext *context, char *out_symbol_info, size_t size)
{
  if (out_symbol_info == nullptr || size == 0) {
    return ge::GRAPH_SUCCESS;
  }
  std::string symbol_info;

  if (symbol_info.empty()) {
    out_symbol_info[0] = '\0';
    return ge::GRAPH_SUCCESS;
  }
  symbol_info += ".";
  if (strncpy_s(out_symbol_info, size, symbol_info.c_str(), std::min(symbol_info.size(), size - 1)) != 0) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}
#endif

std::string tiling_data_const_gen_result;
AutofuseTilingData TilingDataValue;

void replaceSubstring(std::string& ori_str, const std::string& old_sub_str, const std::string& new_sub_str) {
  size_t pos = ori_str.find(old_sub_str);
  if (pos != std::string::npos) {
    ori_str.replace(pos, old_sub_str.length(), new_sub_str);
  }
}

std::string GenTilingDataFieldConstDefFunc(const std::string &f_name, uint32_t value) {
  std::stringstream ss_mid;
  ss_mid << "const uint32_t ";
  ss_mid << f_name << " = " << std::to_string(value) << ";" << std::endl;
  return ss_mid.str();
}

std::string GenTilingDataFieldConstValueFunc(uint32_t value) {
  std::stringstream ss_mid;
  ss_mid << std::to_string(value) << std::endl;
  return ss_mid.str();
}


extern "C" const char* GenConstTilingData(char* config_file, int aiv_num, int ub_size) {
  uint32_t workspace_size;
  uint32_t block_dim;
  ResLimit limit;
  limit.aiv_num = aiv_num;
  limit.ub_size = ub_size;
  (void)PgoAutofuseTiling(config_file, &TilingDataValue, &workspace_size, &block_dim, &limit);
  std::string GenTilingDataValue_block_dim_field_DeclareFunc_def = GenTilingDataFieldConstDefFunc("block_dim", TilingDataValue.block_dim);
  std::string GenTilingDataValue_corenum_field_DeclareFunc_def = GenTilingDataFieldConstDefFunc("corenum", TilingDataValue.corenum);
  std::string GenTilingDataValue_ub_size_field_DeclareFunc_def = GenTilingDataFieldConstDefFunc("ub_size", TilingDataValue.ub_size);
  std::string GenTilingDataValue_hbm_size_field_DeclareFunc_def = GenTilingDataFieldConstDefFunc("hbm_size", TilingDataValue.hbm_size);
  std::string GenTilingDataValue_graph0_tiling_key_field_DeclareFunc_def = GenTilingDataFieldConstDefFunc("graph0_tiling_key", TilingDataValue.graph0_tiling_key);

  tiling_data_const_gen_result = R"(#ifndef __Autofuse_Tiling_Data_H__
#define __Autofuse_Tiling_Data_H__
#include <stdint.h>
#include "kernel_tiling/kernel_tiling.h"
#define BEGIN_TILING_DATA_DEF_T(name) struct name {
#define TILING_DATA_FIELD_DEF_T(type, name) \
  type name; \
  inline void set_##name(type value) { name = value; } \
  inline type get_##name() { return name; } \
  inline type* get_addr_##name() {return &name;}
#define END_TILING_DATA_DEF_T };
#define TILING_DATA_FIELD_DEF_T_STRUCT(struct_type, filed_name) \
  struct_type filed_name;

BEGIN_TILING_DATA_DEF_T(AutofuseTilingData)
  GenTilingDataValue_block_dim_field_DeclareFunc_def
  GenTilingDataValue_corenum_field_DeclareFunc_def
  GenTilingDataValue_ub_size_field_DeclareFunc_def
  GenTilingDataValue_hbm_size_field_DeclareFunc_def
  GenTilingDataValue_graph0_tiling_key_field_DeclareFunc_def
END_TILING_DATA_DEF_T;

struct AutofuseTilingDataPerf {
  AutofuseTilingData tiling_data;
  double best_perf;
};
#endif
)";
  replaceSubstring(tiling_data_const_gen_result, "GenTilingDataValue_block_dim_field_DeclareFunc_def",GenTilingDataValue_block_dim_field_DeclareFunc_def);
  replaceSubstring(tiling_data_const_gen_result, "GenTilingDataValue_corenum_field_DeclareFunc_def",GenTilingDataValue_corenum_field_DeclareFunc_def);
  replaceSubstring(tiling_data_const_gen_result, "GenTilingDataValue_ub_size_field_DeclareFunc_def",GenTilingDataValue_ub_size_field_DeclareFunc_def);
  replaceSubstring(tiling_data_const_gen_result, "GenTilingDataValue_hbm_size_field_DeclareFunc_def",GenTilingDataValue_hbm_size_field_DeclareFunc_def);
  replaceSubstring(tiling_data_const_gen_result, "GenTilingDataValue_graph0_tiling_key_field_DeclareFunc_def",GenTilingDataValue_graph0_tiling_key_field_DeclareFunc_def);

  return tiling_data_const_gen_result.c_str();
}


)rawliteral";
 EXPECT_EQ(tiling_code, expect_code);
}

TEST_F(E2E_LoadAbsStore, Codegen_Tiling_With_Set_Vector_Core_Num)
{
  ge::AscGraph test_graph("test_graph");
  LoadAbsStore_BeforeAutofuse(test_graph);
  LoadAbsStore_AfterInferOutput(test_graph);

  std::vector<ge::AscGraph> test_impl_graphs = {ge::AscGraph("test_impl_graph")};
  test_impl_graphs[0].CopyFrom(test_graph);
  LoadAbsStore_AfterGetApiInfo(test_impl_graphs[0]);
  LoadAbsStore_AfterScheduler(test_impl_graphs[0]);
  LoadAbsStore_AfterQueBufAlloc(test_impl_graphs[0]);

  std::string s0_source = R"([&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(0);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";
  std::string s1_source = R"([&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(1);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";
  std::string s2_source = R"([&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(2);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";

  std::map<std::string, std::string> shape_info = {{"s0", s0_source},
                                                   {"s1", s1_source},
                                                   {"s2", s2_source}};
  FusedScheduledResult fused_schedule_result;
  fused_schedule_result.fused_graph_name = ge::AscendString(test_graph.GetName().c_str());
  std::vector<ScheduledResult> schedule_results;
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  auto tiling_codes = codegen.GenerateTiling(fused_schedule_result, shape_info, "20");
}
