#include <chrono>
#include <ge_api.h>
#include <sstream>
#include "tensorflow_parser.h"
#include "acl.h"

#define FAILED -1
#define SUCCESS 0

uint32_t GetDataTypeSize(ge::DataType dt) {
  static const std::unordered_map<ge::DataType, uint32_t> type_size_map = {
      {ge::DT_FLOAT, 4},
      {ge::DT_FLOAT16, 2},
      {ge::DT_INT16, 2},
      {ge::DT_INT32, 4},
      {ge::DT_UINT32, 4},
      {ge::DT_INT64, 8},
      {ge::DT_UINT64, 8},
      {ge::DT_INT8, 1}
  };

  auto it = type_size_map.find(dt);
  if (it != type_size_map.end()) {
    return it->second;
  }
  return 1; // 默认值
}

int32_t GenOnesData(ge::Tensor &input_tensor, int value = 0) {
  uint32_t elem_count = input_tensor.GetTensorDesc().GetShape().GetShapeSize();
  uint32_t elem_size = GetDataTypeSize(input_tensor.GetDataType());
  // 检查乘法是否会导致32位整数溢出
  if (elem_count > (std::numeric_limits<uint32_t>::max() / elem_size)) {
    std::cerr << "Multiplication overflow: datalen exceeds uint32_t limits" << std::endl;
  }

  uint32_t data_len = elem_count * elem_size;

  void *host_buf = nullptr;
  aclError ret = aclrtMallocHost(&host_buf, data_len);
  if (ret != ACL_ERROR_NONE || host_buf == nullptr) {
    std::cerr << "aclrtMallocHost failed, ret=" << ret << std::endl;
    return FAILED;
  }
  ret = aclrtMemset(host_buf, data_len, value, data_len);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "aclrtMemset host failed, ret=" << ret << std::endl;
    aclrtFreeHost(host_buf);
    return FAILED;
  }

  void *device_buf = nullptr;
  ret = aclrtMalloc(&device_buf, data_len, ACL_MEM_MALLOC_NORMAL_ONLY);
  if (ret != ACL_ERROR_NONE || device_buf == nullptr) {
    std::cerr << "aclrtMalloc failed, ret=" << ret << std::endl;
    aclrtFreeHost(host_buf);
    return FAILED;
  }

  ret = aclrtMemcpy(device_buf, data_len, host_buf, data_len, ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "aclrtMemcpy H2D failed, ret=" << ret << std::endl;
    aclrtFree(device_buf);
    aclrtFreeHost(host_buf);
    return FAILED;
  }
  aclrtFreeHost(host_buf);
  std::function<void(uint8_t *)> deleter_func = [](uint8_t *data) {
    aclrtFree(data);
  };
  input_tensor.SetData((uint8_t *)device_buf, data_len, deleter_func);
  return SUCCESS;
}

int32_t FreeResource(aclrtStream stream) {
  if (stream != nullptr) {
    aclrtDestroyStream(stream);
  }
  aclrtResetDevice(0);
  ge::GEFinalize();
  aclFinalize();
  return SUCCESS;
}

int main() {
  // 模型路径 - 推荐网络模型
  std::string tfPath = "../data/ID2480_DLRM.pb";

  int32_t batch_size = 65536;
  std::stringstream ss;
  for (int i = 0; i < 26; ++i) {
    ss << "categorical_features_" << i << ":" << batch_size << ",1;";
  }
  ss << "numerical_features:" << batch_size << ",13";

  // 设置解析参数
  std::map<ge::AscendString, ge::AscendString> parser_params = {
      {ge::AscendString(ge::ir_option::INPUT_FP16_NODES), ge::AscendString("numerical_features")},
      {ge::AscendString(ge::ir_option::OUT_NODES), ge::AscendString("Identity:0")},
      {ge::AscendString(ge::ir_option::INPUT_SHAPE), ge::AscendString(ss.str().c_str())}
  };

  // 初始化ACL环境
  aclError aclRet = aclInit(nullptr);
  if (aclRet != ACL_ERROR_NONE) {
    std::cerr << "Failed to init ACL, error=" << aclRet << std::endl;
    return FAILED;
  }

  // 解析pb文件为GE Graph
  ge::Graph graph;
  auto tfStatus = aclgrphParseTensorFlow(tfPath.c_str(), parser_params, graph);
  if (tfStatus != ge::GRAPH_SUCCESS) {
    std::cerr << "Failed to parse TensorFlow model, status=" << tfStatus << std::endl;
    FreeResource(nullptr);
    return FAILED;
  }
  std::cout << "Recommend model parsed successfully into GE Graph!" << std::endl;

  // GE配置
  std::map<ge::AscendString, ge::AscendString> session_options = {
      {ge::AscendString("ge.exec.precision_mode"), ge::AscendString("allow_fp32_to_fp16")}
  };
  std::map<ge::AscendString, ge::AscendString> global_options = {
      {ge::AscendString("ge.socVersion"), ge::AscendString("Ascend910B")},
      {ge::AscendString("ge.exec.device_id"), ge::AscendString("0")},
      {ge::AscendString("ge.graphRunMode"), ge::AscendString("0")}
  };
  ge::Status ret = ge::GEInitialize(global_options);
  if (ret != SUCCESS) {
    std::cerr << "Failed to initialize graph, status=" << ret << std::endl;
    FreeResource(nullptr);
    return FAILED;
  }
  std::cout << "GE initialize using global options successfully!" << std::endl;

  auto session = std::make_unique<ge::Session>(session_options);
  uint32_t graph_id = 1001;
  auto addStatus = session->AddGraph(graph_id, std::ref(graph));
  if (addStatus != ge::GRAPH_SUCCESS) {
    std::cerr << "add graph failed, status=" << addStatus << std::endl;
    session->RemoveGraph(graph_id);
    FreeResource(nullptr);
    return FAILED;
  }
  std::cout << "add graph successfully!" << std::endl;

  // 构造输入张量 (模拟推荐网络输入)
  struct InputSpec {
    std::string name;
    ge::DataType dtype;
    std::vector<int64_t> shape;
  };

  std::vector<InputSpec> specs = {

      {"categorical_feature_17", ge::DT_INT16, {batch_size, 1}},
      {"categorical_feature_2", ge::DT_INT32, {batch_size, 1}},
      {"categorical_feature_6", ge::DT_INT32, {batch_size, 1}},
      {"categorical_feature_0", ge::DT_INT32, {batch_size, 1}},
      {"categorical_feature_19", ge::DT_INT8, {batch_size, 1}},
      {"categorical_feature_22", ge::DT_INT8, {batch_size, 1}},
      {"categorical_feature_24", ge::DT_INT8, {batch_size, 1}},
      {"categorical_feature_25", ge::DT_INT8, {batch_size, 1}},
      {"categorical_feature_5", ge::DT_INT32, {batch_size, 1}},
      {"categorical_feature_12", ge::DT_INT16, {batch_size, 1}},
      {"categorical_feature_1", ge::DT_INT32, {batch_size, 1}},
      {"categorical_feature_18", ge::DT_INT8, {batch_size, 1}},
      {"categorical_feature_7", ge::DT_INT32, {batch_size, 1}},
      {"categorical_feature_10", ge::DT_INT16, {batch_size, 1}},
      {"categorical_feature_20", ge::DT_INT8, {batch_size, 1}},
      {"categorical_feature_23", ge::DT_INT8, {batch_size, 1}},
      {"categorical_feature_3", ge::DT_INT32, {batch_size, 1}},
      {"categorical_feature_14", ge::DT_INT16, {batch_size, 1}},
      {"categorical_feature_16", ge::DT_INT16, {batch_size, 1}},
      {"categorical_feature_21", ge::DT_INT8, {batch_size, 1}},
      {"categorical_feature_8", ge::DT_INT16, {batch_size, 1}},
      {"numerical_features", ge::DT_INT16, {batch_size, 13}},
      {"categorical_feature_11", ge::DT_INT16, {batch_size, 1}},
      {"categorical_feature_13", ge::DT_INT16, {batch_size, 1}},
      {"categorical_feature_15", ge::DT_INT16, {batch_size, 1}},
      {"categorical_feature_4", ge::DT_INT32, {batch_size, 1}},
      {"categorical_feature_9", ge::DT_INT16, {batch_size, 1}}
  };

  std::vector<ge::Tensor> inputs;
  inputs.reserve(specs.size());
  std::vector<ge::Tensor> outputs;
  outputs.resize(1);
  for (const auto &s : specs) {
    ge::TensorDesc tdesc(ge::Shape(s.shape), ge::FORMAT_ND, s.dtype);
    ge::Tensor tensor(tdesc);
    int32_t genRet = GenOnesData(tensor);
    if (genRet != SUCCESS) {
      std::cerr << "GenOnesData failed, status=" << genRet << std::endl;
      return FAILED;
    }
    inputs.emplace_back(std::move(tensor));
  }
  ge::TensorDesc tdesc(ge::Shape({batch_size, 1}), ge::FORMAT_ND, ge::DT_FLOAT);
  ge::Tensor tensor(tdesc);
  int32_t genRet = GenOnesData(tensor);
  if (genRet != SUCCESS) {
    std::cerr << "GenOnesData failed, status=" << genRet << std::endl;
    return FAILED;
  }
  outputs[0] = std::move(tensor);

  std::cout << "mock tensor data successfully!" << std::endl;

  aclRet = aclrtSetDevice(0);
  if (aclRet != ACL_ERROR_NONE) {
    std::cerr << "Failed to set device, error=" << aclRet << std::endl;
    session->RemoveGraph(graph_id);
    FreeResource(nullptr);
    return FAILED;
  }

  // 创建ACL Stream
  aclrtStream stream = nullptr;
  aclRet = aclrtCreateStream(&stream);
  if (aclRet != ACL_ERROR_NONE) {
    std::cerr << "Failed to create ACL stream, error=" << aclRet << std::endl;
    session->RemoveGraph(graph_id);
    FreeResource(nullptr);
    return FAILED;
  }

  // 吞吐量测试 - 固定时间窗口内执行尽可能多的推理
  const int WARMUP_RUNS = 10;
  const int TEST_DURATION_MS = 600000; // 10min测试窗口
  int total_runs = 0;

  // 预热阶段
  for (int i = 0; i < WARMUP_RUNS; i++) {
    auto runStatus = session->RunGraphWithStreamAsync(graph_id, stream, inputs, outputs);
    if (runStatus != ge::GRAPH_SUCCESS) {
      std::cerr << "Warmup ExecuteGraphWithStreamAsync failed, status=" << runStatus << std::endl;
      session->RemoveGraph(graph_id);
      FreeResource(stream);
      return FAILED;
    }
    aclRet = aclrtSynchronizeStream(stream);
    if (aclRet != ACL_ERROR_NONE) {
      std::cerr << "Failed to synchronize stream during warmup, error=" << aclRet << std::endl;
      session->RemoveGraph(graph_id);
      FreeResource(stream);
      return FAILED;
    }
  }

  // 吞吐量测试阶段
  auto start_time = std::chrono::high_resolution_clock::now();
  auto end_time = start_time + std::chrono::milliseconds(TEST_DURATION_MS);

  while (std::chrono::high_resolution_clock::now() < end_time) {
    auto runStatus = session->RunGraphWithStreamAsync(graph_id, stream, inputs, outputs);
    if (runStatus != ge::GRAPH_SUCCESS) {
      std::cerr << "ExecuteGraphWithStreamAsync failed, status=" << runStatus << std::endl;
      session->RemoveGraph(graph_id);
      FreeResource(stream);
      return FAILED;
    }

    aclRet = aclrtSynchronizeStream(stream);
    if (aclRet != ACL_ERROR_NONE) {
      std::cerr << "Failed to synchronize stream, error=" << aclRet << std::endl;
      session->RemoveGraph(graph_id);
      FreeResource(stream);
      return FAILED;
    }
    total_runs++;
  }

  auto actual_end_time = std::chrono::high_resolution_clock::now();
  double actual_duration_ms = std::chrono::duration<double, std::milli>(actual_end_time - start_time).count();

  // 计算吞吐量指标
  double throughput_fps = (total_runs * 1000.0) / actual_duration_ms;
  double avg_latency_ms = actual_duration_ms / total_runs;

  // 记录吞吐量性能统计
  std::cout << "=== Throughput Performance Statistics ===" << std::endl;
  std::cout << "Test duration: " << actual_duration_ms << " ms" << std::endl;
  std::cout << "Total inferences: " << total_runs << std::endl;
  std::cout << "Throughput: " << throughput_fps << " FPS" << std::endl;
  std::cout << "Average latency: " << avg_latency_ms << " ms" << std::endl;
  std::cout << "QPS (Queries Per Second): " << throughput_fps << std::endl;

  // 释放资源
  session->RemoveGraph(graph_id);
  FreeResource(stream);
  std::cout << "Recommendation inference throughput test completed successfully!" << std::endl;
  return 0;
}