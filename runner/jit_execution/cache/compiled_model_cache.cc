/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <checker.h>
#include <chrono>
#include "compiled_model_cache.h"
#include "compiler/graph/manager/util/graph_rebuild_state_ctrl.h"
#include "compiler/pne/partition/shard_graph_generator.h"
#include "compiler/pne/model/flow_model_cache.h"
#include "external/graph/graph.h"
#include "graph/ge_local_context.h"
#include "graph/utils/graph_utils_ex.h"
#include "inc/framework/pne/flow_model_helper.h"
#include "mmpa/mmpa_api.h"

using namespace ge;
namespace ge {
namespace {
constexpr const char *kCompiledModelCacheDirName = "jit";
constexpr const char *kSlicingHierarchySubDirName = "slicing_hierarchy";
constexpr const char *kSlicingResultJsonFileName = "slicing_result.json";
constexpr const char *kGEPListJsonFileName = "gep_list.json";
constexpr const char *kSliceGraphPbFileName = "slice_graph.pb";
constexpr const char *kRemGraphPbFileName = "rem_graph.pb";

constexpr const char *kSliceGraphInfoSliceGraphIDKeyName = "slice_graph_id";
constexpr const char *kSliceGraphInfoMaxCntKeyName = "max_cnt";
constexpr const char *kSlicingResultUserGraphKeyKeyName = "user_graph_key";
constexpr const char *kSlicingResultUserGraphIDKeyName = "user_graph_id";
constexpr const char *kSlicingResultSliceGraphListKeyName = "slice_graph_list";
constexpr const char *kGuardedExecutionPointInfoKeyName = "gep_graph_key";
constexpr const char *kGuardedExecutionPointListKeyName = "gep_list";
}
using Json = nlohmann::json;

bool CheckFileExist(const std::string &file_path) {
  return mmAccess(file_path.c_str()) == EN_OK;
}

Status GenDirectory(const std::string &dir_path) {
  static std::mutex mu;
  const std::lock_guard<std::mutex> lock(mu);
  if (CheckFileExist(dir_path)) {
    GELOGD("The dir[%s] already exists, not need create.", dir_path.c_str());
    return SUCCESS;
  }
  // 700
  const auto mkdir_mode = static_cast<mmMode_t>(static_cast<uint32_t>(M_IRUSR) | static_cast<uint32_t>(M_IWUSR) |
                                                static_cast<uint32_t>(M_IXUSR));
  GE_CHK_BOOL_RET_STATUS(mmMkdir(dir_path.c_str(), mkdir_mode) == 0, FAILED, "Failed to mkdir[%s]", dir_path.c_str());
  return SUCCESS;
}

void RemoveFile(const std::string &file_path) {
  if (CheckFileExist(file_path)) {
    system(("rm -rf" + file_path).c_str());
  }
}

void from_json(const nlohmann::json &json_obj, SliceGraphInfo &info) {
  auto iter = json_obj.find(kSliceGraphInfoSliceGraphIDKeyName);
  if (iter != json_obj.end()) {
    info.slice_graph_id = iter.value().get<int64_t>();
  }
  // iter = json_obj.find(kSliceGraphInfoMaxCntKeyName);
  // if (iter != json_obj.end()) {
  //   info.slice_graph_id = iter.value().get<std::uint32_t>();
  // }
}

void from_json(const nlohmann::json &json_obj, SlicingResult &result) {
  auto iter = json_obj.find(kSlicingResultUserGraphKeyKeyName);
  if (iter != json_obj.end()) {
    result.user_graph_key = iter.value().get<std::string>();
  }
  iter = json_obj.find(kSlicingResultUserGraphIDKeyName);
  if (iter != json_obj.end()) {
    result.user_graph_id = iter.value().get<std::uint32_t>();
  }
  iter = json_obj.find(kSlicingResultSliceGraphListKeyName);
  if (iter != json_obj.end()) {
    result.slice_graph_infos = iter.value().get<std::vector<SliceGraphInfo>>();
  }
}

void from_json(const nlohmann::json &json_obj, GuardedExecutionPointInfo &info) {
  auto iter = json_obj.find(kGuardedExecutionPointInfoKeyName);
  if (iter != json_obj.end()) {
    info.gep_graph_key = iter.value().get<std::string>();
  }
}

void from_json(const nlohmann::json &json_obj, GuardedExecutionPointInfoList &list) {
  auto iter = json_obj.find(kGuardedExecutionPointListKeyName);
  if (iter != json_obj.end()) {
    list.gep_list = iter.value().get<std::vector<GuardedExecutionPointInfo>>();
  }
}

void to_json(nlohmann::json &json_obj, const SliceGraphInfo &info) {
  json_obj = Json();
  json_obj[kSliceGraphInfoSliceGraphIDKeyName] = info.slice_graph_id;
  // json_obj[kSliceGraphInfoMaxCntKeyName] = info.max_cnt;
}

void to_json(nlohmann::json &json_obj, const SlicingResult &result) {
  json_obj = Json();
  json_obj[kSlicingResultUserGraphKeyKeyName] = result.user_graph_key;
  json_obj[kSlicingResultUserGraphIDKeyName] = result.user_graph_id;
  json_obj[kSlicingResultSliceGraphListKeyName] = result.slice_graph_infos;
}

void to_json(nlohmann::json &json_obj, const GuardedExecutionPointInfo &info) {
  json_obj = Json();
  json_obj[kGuardedExecutionPointInfoKeyName] = info.gep_graph_key;
}

void to_json(nlohmann::json &json_obj, const GuardedExecutionPointInfoList &list) {
  json_obj = Json();
  json_obj[kGuardedExecutionPointListKeyName] = list.gep_list;
}

Status ReadJsonFile(const std::string &file_path, nlohmann::json &json_obj) {
  std::ifstream file_stream(file_path);
  GE_CHK_BOOL_RET_STATUS(file_stream.is_open(), FAILED, "Failed to open json file[%s]", file_path.c_str());
  try {
    file_stream >> json_obj; // file read
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "Failed to read json file[%s], err msg: %s", file_path.c_str(), e.what());
    return FAILED;
  }
  // check whether write file error.
  GE_CHK_BOOL_RET_STATUS(file_stream.good(), FAILED, "Failed to read json file[%s], error msg = %s", file_path.c_str(),
                         strerror(errno));
  GELOGD("Read json file[%s] success, content is:%s", file_path.c_str(), json_obj.dump().c_str());
  return SUCCESS;
}

Status WriteJsonFile(const std::string &file_path, const nlohmann::json &json_obj) {
  std::ofstream out_stream(file_path);
  GE_CHK_BOOL_RET_STATUS(out_stream.is_open(), FAILED, "Failed to open json file:%s", file_path.c_str());
  try {
    out_stream << json_obj;
  } catch (const std::exception &e) {
    GELOGE(FAILED, "Failed to write json file:%s, err msg: %s", file_path.c_str(), e.what());
    return FAILED;
  }
  GE_CHK_BOOL_RET_STATUS(out_stream.good(), FAILED, "Failed to write json file[%s], error msg = %s", file_path.c_str(),
                         strerror(errno));
  return SUCCESS;
}

Status ReadSlicingResultFromFile(const std::string &slicing_result_file, SlicingResult &slicing_result) {
  nlohmann::json slicing_result_json_obj;
  GE_CHK_STATUS_RET(ReadJsonFile(slicing_result_file, slicing_result_json_obj),
    "Failed to read json file file[%s].", slicing_result_file.c_str());
  try {
    from_json(slicing_result_json_obj, slicing_result); // deserialize
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "Failed to read slice result file[%s], err msg: %s", slicing_result_file.c_str(), e.what());
    return FAILED;
  }
  if (slicing_result.slice_graph_infos.empty()) {
    GELOGE(FAILED, "The slicing result is empty.");
    return FAILED;
  }
  return SUCCESS;
}

Status SaveSlicingResultToFile(const std::string &slicing_result_file, const SlicingResult &slicing_result) {
  if (CheckFileExist(slicing_result_file)) {
    RemoveFile(slicing_result_file);
  }
  nlohmann::json json_obj;
  try {
    to_json(json_obj, slicing_result);
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "Failed to create json file: %s", e.what());
    return FAILED;
  }
  GE_CHK_STATUS_RET(WriteJsonFile(slicing_result_file, json_obj),
		  "Failed to write json file[%s].", slicing_result_file.c_str());
  return SUCCESS;
}

Status ReadGEPListFromFile(const std::string &gep_list_file, GuardedExecutionPointInfoList &gep_info_list) {
  nlohmann::json json_obj;
  GE_CHK_STATUS_RET(ReadJsonFile(gep_list_file, json_obj), "Failed to read gep_list file[%s]", gep_list_file.c_str());
  try {
    from_json(json_obj, gep_info_list);
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "Failed to read gep_list file[%s], err msg: %s", gep_list_file.c_str());
    return FAILED;
  }
  if (gep_info_list.gep_list.empty()) {
    GELOGE(FAILED, "The gep_list is empty");
    return FAILED;
  }
  return SUCCESS;
}

Status SaveGEPListToFile(const std::string &gep_list_file, const GuardedExecutionPointInfoList &gep_info_list) {
  nlohmann::json json_obj;
  try {
    to_json(json_obj, gep_info_list); // transfer gep_info_list to JSON object
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "Failed to create gep_list.json file: %s", e.what());
    return FAILED;
  }
  if (CheckFileExist(gep_list_file)) { // remove the existing gep_list.json file
    RemoveFile(gep_list_file);
    GELOGI("Removed the old gep_list.json file in: %s.", gep_list_file.c_str());
  }
  GE_CHK_STATUS_RET(WriteJsonFile(gep_list_file, json_obj),
		  "Failed to write json file[%s].", gep_list_file.c_str()); // write new file
  GELOGI("Write new gep_list.json file in: %s.", gep_list_file.c_str());
  return SUCCESS;
}
}

std::string GetCurTimeInNs() {
  const auto cur_time = std::chrono::system_clock::now();
  const auto cur_time_ns = std::chrono::time_point_cast<std::chrono::nanoseconds>(cur_time);
  const auto value_ns = cur_time_ns.time_since_epoch().count();
  return std::to_string(value_ns);
}

CompiledModelCache::CompiledModelCache(uint32_t user_graph_id, CompileContext &context,
      InnerSession &inner_session) : user_graph_id_(user_graph_id), compile_context_(context),
      inner_session_(inner_session) {
  user_graph_key_ = FlowModelCache::GetGraphKeyFromContext();
  if (user_graph_key_.empty()) { // if user does not set user_graph_key in the option, cmc will not generate cache_dir
    GELOGI("The user_graph_key is not set in the options, cmc will not restore or save cache");
  }

  const std::string root_dir_origin = FlowModelCache::GetCacheDirFromContext();
  if (root_dir_origin.empty()) { // if user does not set cache_dir in the option, cmc will not generate cache_dir
    GELOGI("The cache_dir is not set in the options, cmc will not restore or save cache");
  } else {
    root_dir_ = root_dir_origin + "/" + kCompiledModelCacheDirName + "/";
    GenDirectory(root_dir_); // create the cache_dir
  }

  GELOGI("Init complied model cache success, user_graph_id[%u].", user_graph_id_);
}

Status CompiledModelCache::AddGuardedExecutionPointGraphKey(const GuardedExecutionPoint *gep) {
  if (user_graph_key_.empty() || root_dir_.empty()) {
    GELOGD("user_graph_key_ = %s and root_dir_ = %s, will not invoke AddGuardedExecutionPointGraphKey.",
      user_graph_key_.c_str(), root_dir_.c_str());
    return SUCCESS;
  }

  const std::lock_guard<std::mutex> lock(cmc_mutex_);
  GE_ASSERT_NOTNULL(gep);
  if (gep_to_gep_graph_key_.find(gep) != gep_to_gep_graph_key_.end()) {
    GELOGE(FAILED, "The GEP has been added to CompiledModelCache.");
    return FAILED;
  }
  const std::string cur_timestamp = GetCurTimeInNs();
  std::string gep_graph_key = user_graph_key_ + "_" +
    std::to_string(gep->GetOwnerEp()->GetId()) + "_" + cur_timestamp;
  GELOGI("Generate new gep_graph_key: %s", gep_graph_key.c_str());
  gep_to_gep_graph_key_.emplace(std::make_pair(gep, gep_graph_key)); // update gep_to_gep_graph_key_

  const ExecutionPoint *ep = gep->GetOwnerEp();
  updated_eps.insert(ep); // update updated_eps
  return SUCCESS;
}

Status CompiledModelCache::EmplaceGuardedExecutionPointOption(const GuardedExecutionPoint *gep,
                                                              std::map<std::string, std::string> &options) {
  if (user_graph_key_.empty() || root_dir_.empty()) {
    GELOGD("user_graph_key_ = %s and root_dir_ = %s, will not invoke EmplaceGuardedExecutionPointOption.",
      user_graph_key_.c_str(), root_dir_.c_str());
    return SUCCESS;
  }
  GE_ASSERT_NOTNULL(gep);
  if (options.find(OPTION_GRAPH_KEY) != options.end()) {
    GELOGE(FAILED, "Current options already have the graphKey option.");
    return FAILED;
  }
  if (options.find(OPTION_GRAPH_COMPILER_CACHE_DIR) != options.end()) {
    GELOGE(FAILED, "Current options already have the cache_dir option.");
    return FAILED;
  }
  std::string gep_graph_key;
  GE_CHK_STATUS_RET(GetGuardedExecutionPointGraphKey(gep, gep_graph_key),
		  "Failed to get gep graph key[%s].", gep_graph_key.c_str());
  options.emplace(std::make_pair(OPTION_GRAPH_KEY, gep_graph_key)); // add gep_graph_key to option
  options.emplace(std::make_pair(OPTION_GRAPH_COMPILER_CACHE_DIR, root_dir_)); // add cache_dir to option
  return SUCCESS;
}

Status CompiledModelCache::HasGuardedExecutionPointRegistered(const GuardedExecutionPoint *gep, bool &has_registered) {
  GE_ASSERT_NOTNULL(gep);
  const std::lock_guard<std::mutex> lock(cmc_mutex_);
  const auto gep_iter = gep_to_gep_graph_key_.find(gep);
  if (gep_iter == gep_to_gep_graph_key_.end()) {
    has_registered = false;
    GELOGD("The GEP has not been registered in CMC. Should invoke AddGuardedExecutionPointGraphKey to add it");
    return SUCCESS;
  }
  has_registered = true;
  return SUCCESS;
}

/* todo: currently only delete the graph slicing results of this user_graph. The om files are not deleted */
Status CompiledModelCache::ClearCache() const {
  const std::string user_graph_root_dir = root_dir_ + kSlicingHierarchySubDirName + "/" + user_graph_key_ + "/";
  RemoveFile(user_graph_root_dir);
  return SUCCESS;
}

Status CompiledModelCache::GetGuardedExecutionPointGraphKey(const GuardedExecutionPoint *gep,
                                                            std::string &gep_graph_key) {
  const std::lock_guard<std::mutex> lock(cmc_mutex_);
  GE_ASSERT_NOTNULL(gep);
  const auto gep_iter = gep_to_gep_graph_key_.find(gep);
  if (gep_iter == gep_to_gep_graph_key_.end()) {
    GELOGE(FAILED, "Get GEP graph key failed. Cannot find the GEP in the CompiledModelCache.");
    return FAILED;
  }
  gep_graph_key = gep_iter->second;
  return SUCCESS;
}

Status CompiledModelCache::CreateKeyOptionForGep(const GuardedExecutionPoint *gep, std::map<std::string, std::string> &options) {
  bool has_gep_registered;
  GE_CHK_STATUS_RET(HasGuardedExecutionPointRegistered(gep, has_gep_registered));
  if (!has_gep_registered) { // add the new gep to cmc
    GE_CHK_STATUS_RET(AddGuardedExecutionPointGraphKey(gep));
  }
  GE_ASSERT_SUCCESS(EmplaceGuardedExecutionPointOption(gep, options));
  return SUCCESS;
}

Status CompiledModelCache::RestoreCache(ExecutionOrder &order) {
  if (user_graph_key_.empty() || root_dir_.empty()) {
    GELOGI("user_graph_key_ = %s and root_dir_ = %s, either is not valid. Will skip RestoreCache.",
      user_graph_key_.c_str(), root_dir_.c_str());
    return SUCCESS; // user may not set user_graph_key_ or cache_dir, then skip restoration
  }

  // user_graph_root_dir example: ./cache_dir/jit/slicing_hierarchy/userGraphKey0/
  const std::string user_graph_root_dir = root_dir_ + kSlicingHierarchySubDirName + "/" + user_graph_key_ + "/";
  if (!CheckFileExist(user_graph_root_dir)) {
    GELOGI("Cannot find the caching directory of the user graph key: %s [path: %s]. Will skip RestoreCache.",
      user_graph_key_.c_str(), user_graph_root_dir.c_str());
    // do not have previous cache result of this user_graph. Maybe see the graph the first time
    // or previous caching result has been deleted (because they are invalid). Then skip restoration
    return SUCCESS;
  }

  // In subsequent codes, if it returns FAILED, it means the cache results are not valid.

  // slicing_result_file_path example: ./cache_dir/jit/slicing_hierarchy/userGraphKey0/slicing_result.json
  const std::string slicing_result_file_path = user_graph_root_dir + kSlicingResultJsonFileName;
  if (!CheckFileExist(slicing_result_file_path)) {
    GELOGE(FAILED, "Cannot find the slicing result file of the user graph key: %s.",
      user_graph_key_.c_str());
    return FAILED;
  }

  /* deserialize slicing_result.json */
  SlicingResult result;
  GE_CHK_STATUS_RET(ReadSlicingResultFromFile(slicing_result_file_path, result),
		  "Failed to read slicing result json file[%s].", slicing_result_file_path.c_str());

  /* restore the execution points and add them to the EO */
  for (SliceGraphInfo &info : result.slice_graph_infos) {
    std::unique_ptr<ExecutionPoint> exec_point_ptr;
    GE_CHK_STATUS_RET(RestoreExecutionPoint(user_graph_root_dir, info, exec_point_ptr),
		    "Failed to resotre ep.");
    GELOGD("Slice graph %lld restoration success.", exec_point_ptr->GetId());
    order.slice_graphs_.emplace_back(std::move(exec_point_ptr));
  }
  GELOGI("Compiled model cache restoration success, user_graph_id[%u].", user_graph_id_);
  return SUCCESS;
}

Status CompiledModelCache::RestoreExecutionPoint(const std::string &root_dir, const SliceGraphInfo &slice_graph_info,
                                                  std::unique_ptr<ExecutionPoint> &exec_point_ptr) {
  // slice_graph_sub_dir example: ./cache_dir/jit/slicing_hierarchy/userGraphKey0/1/
  const std::string slice_graph_sub_dir = root_dir + std::to_string(slice_graph_info.slice_graph_id) + "/";
  if (!CheckFileExist(slice_graph_sub_dir)) {
    GELOGE(FAILED, "Cannot find the caching directory of the slice graph ID: %lld, the path is: %s",
    slice_graph_info.slice_graph_id, slice_graph_sub_dir.c_str());
    return FAILED;
  }
  // gep_list_file_path example: ./cache_dir/jit/slicing_hierarchy/userGraphKey0/1/gep_list.json
  const std::string gep_list_file_path = slice_graph_sub_dir + kGEPListJsonFileName;
  if (!CheckFileExist(gep_list_file_path)) {
    GELOGE(FAILED, "Cannot find the gep list file, the path is: %s", gep_list_file_path.c_str());
    return FAILED;
  }

  /* read and deserialize gep_list.json */
  GuardedExecutionPointInfoList gep_info_list;
  GE_CHK_STATUS_RET(ReadGEPListFromFile(gep_list_file_path, gep_info_list),
		  "Failed to read gep list file[%s].", gep_list_file_path.c_str());
  
  // restore the slice garph and remaining graph from slice_graph_sub_dir
  // slice_graph_file example:  ./cache_dir/jit/slicing_hierarchy/userGraphKey0/1/slice_graph.pb
  // rem_graph_file example:  ./cache_dir/jit/slicing_hierarchy/userGraphKey0/1/rem_graph.pb
  Graph slice_graph_tmp, remaining_graph_tmp;
  ComputeGraphPtr slice_graph = nullptr;
  ComputeGraphPtr remaining_graph = nullptr;
  const std::string slice_graph_file = slice_graph_sub_dir + kSliceGraphPbFileName;
  const std::string rem_graph_file = slice_graph_sub_dir + kRemGraphPbFileName;
  if (!CheckFileExist(slice_graph_file)) {
    GELOGE(FAILED, "The slice graph file[%s] does not exist.", slice_graph_file.c_str());
    return FAILED;
  }
  GE_CHK_GRAPH_STATUS_RET(slice_graph_tmp.LoadFromFile(slice_graph_file.c_str())); // load .pb file and generate Graph
  GELOGD("Loading slice_graph.pb success.");
  slice_graph = GraphUtilsEx::GetComputeGraph(slice_graph_tmp); // generate the compute_graph

  /* Graph sedes does not save output size, need to compute again
   * todo: do we need to restore more attrs?
   */
  auto netout_node = slice_graph->GetOrUpdateNetOutputNode();
  GE_ASSERT_NOTNULL(netout_node);
  slice_graph->SetOutputSize(netout_node->GetInDataNodesSize());

  if (CheckFileExist(rem_graph_file)) {
    GE_CHK_GRAPH_STATUS_RET(remaining_graph_tmp.LoadFromFile(rem_graph_file.c_str())); // load .pb file and generate Graph
    GELOGD("Loading rem_graph.pb success.");
    remaining_graph = GraphUtilsEx::GetComputeGraph(remaining_graph_tmp); // generate the compute_graph
  } else {
    GELOGD("The remaining graph file[%s] does not exist.", rem_graph_file.c_str());
  }
  /* construct the ExecutionPoint, EP */
  exec_point_ptr = MakeUnique<ExecutionPoint>(slice_graph_info.slice_graph_id, slice_graph, remaining_graph);
  if (exec_point_ptr == nullptr) {
    GELOGE(FAILED, "Failed to create execution point.");
    return FAILED;
  }

  // restore the GEPs in this EP
  for (const GuardedExecutionPointInfo &info: gep_info_list.gep_list) {
    GE_CHK_STATUS_RET(RestoreGuardedExecutionPoint(info, *exec_point_ptr),
		    "Failed to restore gep.");
  }
  return SUCCESS;
}

Status CompiledModelCache::RestoreGuardedExecutionPoint(const GuardedExecutionPointInfo &info,
                                                        ExecutionPoint &exec_point) {
  GuardedExecutionPoint *gep = new GuardedExecutionPoint(&exec_point); // generate a new GEP object
  GE_ASSERT_NOTNULL(gep);

  /* Reconstruct the gep_to_gep_graph_key_ mapping */
  if (gep_to_gep_graph_key_.find(gep) != gep_to_gep_graph_key_.end()) {
    GELOGE(FAILED, "Failed to restore gep_to_gep_graph_key, the gep has existed.");
    return FAILED;
  }
  gep_to_gep_graph_key_.emplace(gep, info.gep_graph_key);

  /* update the gep_graph_key to the context for the upcoming TryLoadFlowModelFromCache */
  auto cur_graph_options = GetThreadLocalContext().GetAllGraphOptions();
  /**
   * when save cache, call EmplaceGuardedExecutionPointOption before jit executor CompileAndLoad and slice_graph add
   * & flow_model_cache init, at the same, restore cache also need update the graph option before using flow_model_cache.
   **/
  cur_graph_options.erase(OPTION_GRAPH_KEY);
  cur_graph_options.emplace(OPTION_GRAPH_KEY, info.gep_graph_key);
  // update cache_dir to option
  cur_graph_options.erase(OPTION_GRAPH_COMPILER_CACHE_DIR);
  cur_graph_options.emplace(std::make_pair(OPTION_GRAPH_COMPILER_CACHE_DIR, root_dir_));
  GetThreadLocalContext().SetGraphOption(cur_graph_options);

  /*
   * 2025.5.28
   * todo: compiled_设成false，在jit_executor中对该gep执行AddGraph和CompileGraph操作，注册graphNode以及从om中读取FlowModel。
   * 优点：
   *    1）实现简单，借用已有CompileGraph流程，无需考虑CompileGraph中对graphNode等对象一系列的状态设置；
   *    2）借用CompileGraph内部的FlowModelCache读取流程，在正确设置options后可以读取对应的FlowModel，跳过编译。
   * 缺点：
   *    1）在om文件会被加载两次（第一次在cmc中仅读取guard函数，第二次在CompileGraph中读取FlowModel；（可能的改进方式：将guard函数
   *    二进制字符串单独存储）；
   *    2）编译缓存为在小图执行时按需从磁盘加载，而不是在初始化RestoreCache时一把从磁盘中读取。
   * 后续可进一步讨论改进方案。
   */
  /* load the flow_model from the .om file, and restore the Guard func stored in the .om file */
  gep->compiled_ = false;
  ComputeGraphPtr compiled_graph_cached;
  GE_CHK_STATUS_RET(FlowModelBuilder::TryLoadCompiledGraphFromCache(exec_point.GetSlicedGraph(), compiled_graph_cached),
		  "Failed to load compiled graph from cache.");
  gep->compiled_graph_ = compiled_graph_cached; // set compiled_graph_ in the gep

  /*
   * 2025.5.28
   * todo: 上一个GE进程中，AddGraph会将图的ATTR_NAME_GRAPH_HAS_BEEN_ADDED属性设为true。结束前，没有地方将ComputeGraph的
   * ATTR_NAME_GRAPH_HAS_BEEN_ADDED属性设为false（考虑可能是bug），导致新GE进程起来并加载该图后ATTR_NAME_GRAPH_HAS_BEEN_ADDED
   * 属性依旧是true，在GraphManager::CheckGraphAdded函数中会出错，报告该图已加载。因此此处需将图的该属性刷成false
   */
  (void)AttrUtils::SetBool(*gep->compiled_graph_, ATTR_NAME_GRAPH_HAS_BEEN_ADDED, false);

  // load guard check func
  GE_CHK_STATUS_RET(gep->matcher_.LoadGuardCheckFunc(compiled_graph_cached),
		  "Failed to load guard function.");

  // uint32_t instance_id = compile_context_.GenNewGraphId();
  // GE_ASSERT_TRUE(gep->SetCompiled(instance_id, compiled_graph_cached));

  exec_point.models_.GetCache().emplace_back(gep);
  GELOGD("Restoring GEP success, gep_graph_key = %s", info.gep_graph_key.c_str());
  return SUCCESS;
}

Status CompiledModelCache::SaveCache(const ExecutionOrder &order) {
  if (user_graph_key_.empty() || root_dir_.empty()) {
    GELOGI("user_graph_key_ = %s and root_dir_ = %s, cmc will not save caches.",
      user_graph_key_.c_str(), root_dir_.c_str());
    return SUCCESS;
  }
  // construct user_graph_root_dir example: ./cache_dir/jit/slicing_hierarchy/userGraphKey0/
  const std::string user_graph_root_dir = root_dir_ + kSlicingHierarchySubDirName + "/" + user_graph_key_ + "/";
  GE_ASSERT_TRUE(GenDirectory(user_graph_root_dir) == 0, "Failed to create directory[%s].", user_graph_root_dir.c_str());
  GELOGI("Generated directory: %s.", user_graph_root_dir.c_str());

  /* construct slicing_result.json */
  const std::string slicing_result_file = user_graph_root_dir + kSlicingResultJsonFileName;
  SlicingResult slicing_result;
  slicing_result.user_graph_id = user_graph_id_;
  slicing_result.user_graph_key = user_graph_key_;

  /* iterate all the slice graphs */
  for (auto &epPtr : order.slice_graphs_) {
    SliceGraphInfo slice_graph_info = {epPtr->GetId(), 0};
    slicing_result.slice_graph_infos.push_back(slice_graph_info); // update slicing_result
    GE_CHK_STATUS_RET(SaveExecutionPoint(*epPtr),
		    "Failed to save ep."); // save slice_graph and rem_graph to .pb files

    if (updated_eps.count(epPtr.get()) > 0) { // the ep has newly generated geps
      auto &geps = epPtr->models_.GetCache();
      if (geps.empty()) {
        GELOGE(FAILED, "EP with slice_id %lld has newly generated GEPs, but the guard cache is empty.",
          epPtr->GetId());
        return FAILED;
      }
      GELOGI("Update slice graph with id %lld", epPtr->GetId());
      GE_CHK_STATUS_RET(SaveGuardExecutionPoint(*epPtr, geps),
		      "Failed to save gep.");
    } else {
      GELOGI("Slice graph with id %lld does not change, skip it.", epPtr->GetId());
    }
  }
  GE_CHK_STATUS_RET(SaveSlicingResultToFile(slicing_result_file, slicing_result),
		  "Failed to save slicing result file[%s].", slicing_result_file.c_str());
  GELOGI("Compiled model cache store success.");
  return SUCCESS;
}

Status CompiledModelCache::SaveExecutionPoint(const ExecutionPoint &exec_point) {
  // construct slice_graph_id_x dir
  // slice_graph_dir example: ./root_dir/jit/slicing_hierarchy/userGraphKey0/1/
  const std::string sid = std::to_string(exec_point.GetId());
  const std::string slice_graph_dir = root_dir_ + kSlicingHierarchySubDirName + "/" +
                                          user_graph_key_ + "/" + sid + "/";
  GE_ASSERT_TRUE(GenDirectory(slice_graph_dir) == 0, "Failed to create directory[%s].", slice_graph_dir.c_str());
  GELOGI("Generated directory: %s.", slice_graph_dir.c_str());

  // save slice_graph.pb
  ComputeGraphPtr slice_graph_ptr = exec_point.GetSlicedGraph();
  if (slice_graph_ptr != nullptr) {
    const std::string slice_graph_file = slice_graph_dir + kSliceGraphPbFileName;
    const Graph slice_graph = GraphUtilsEx::CreateGraphFromComputeGraph(slice_graph_ptr);
    if (!CheckFileExist(slice_graph_file)) {
      GE_CHK_STATUS_RET(slice_graph.SaveToFile(slice_graph_file.c_str()),
                      "Save slice graphs to pb failed, file_path:%s", slice_graph_file.c_str());
      GELOGI("Saved slice_graph.pb to dir: %s", slice_graph_file.c_str());
    } else {
      GELOGI("slice_graph.pb already exists in %s, skip file generation.", slice_graph_file.c_str());
    }
  } else {
    GELOGE(FAILED, "The slice graph is nullptr.");
    return FAILED;
  }

  // save rem_graph.pb
  ComputeGraphPtr rem_graph_ptr = exec_point.GetRemainingGraph();
  if (rem_graph_ptr != nullptr) {
    const std::string rem_graph_file = slice_graph_dir + kRemGraphPbFileName;
    const Graph rem_graph = GraphUtilsEx::CreateGraphFromComputeGraph(rem_graph_ptr);
    if (!CheckFileExist(rem_graph_file)) {
      GE_CHK_STATUS_RET(rem_graph.SaveToFile(rem_graph_file.c_str()),
                      "Save remaining graphs to pb failed, file_path:%s", rem_graph_file.c_str());
      GELOGI("Saved rem_graph.pb to dir: %s", rem_graph_file.c_str());
    } else {
      GELOGI("rem_graph.pb already exists in %s, skip file generation.", rem_graph_file.c_str());
    }
  } else {
    GELOGD("The remaining graph is nullptr.");
  }

  return SUCCESS;
}

Status CompiledModelCache::SaveGuardExecutionPoint(const ExecutionPoint &exec_point,
  const std::vector<std::unique_ptr<GuardedExecutionPoint>> &geps) {
  GuardedExecutionPointInfoList gep_info_list;
  for (auto &gep : geps) { // iterate geps and construct gep_info_list
    auto it = gep_to_gep_graph_key_.find(gep.get());
    if (it == gep_to_gep_graph_key_.end()) {
      GELOGE(FAILED, "Failed to get gep_graph_key.");
      return FAILED;
    }
    const std::string gep_graph_key = it->second;
    GuardedExecutionPointInfo gep_info = {gep_graph_key}; // construct gep_info
    gep_info_list.gep_list.emplace_back(gep_info);
  }

  // save gep_info_list to the gep_list.json file of this ep
  const std::string sid = std::to_string(exec_point.GetId());
  const std::string slice_graph_sub_dir = root_dir_ + kSlicingHierarchySubDirName + "/" +
                                          user_graph_key_ + "/" + sid + "/";
  GE_ASSERT_TRUE(GenDirectory(slice_graph_sub_dir) == 0, "Failed to create directory[%s].", slice_graph_sub_dir.c_str());
  GELOGI("Generated directory: %s.", slice_graph_sub_dir.c_str());

  const std::string gep_list_file = slice_graph_sub_dir + kGEPListJsonFileName;
  GE_CHK_STATUS_RET(SaveGEPListToFile(gep_list_file, gep_info_list),
		  "Failed to save gep list file[%s].", gep_list_file.c_str());
  GELOGI("Saved gep_list.json file for slice graph id %lld.", exec_point.GetId());

  return SUCCESS;
}
