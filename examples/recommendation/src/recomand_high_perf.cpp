#include <ge_api.h>
#include <sstream>
#include <thread>
#include "tensorflow_parser.h"
#include "acl.h"

#define FAILED -1
#define SUCCESS 0

// 7. 构造输入张量 (模拟推荐网络输入)
struct InputSpec {
  std::string name;
  ge::DataType dtype;
  std::vector<int64_t> shape;
};

int32_t batch_size = 65536;

uint32_t GetDataTypeSize(ge::DataType dt) {
  uint32_t dilation = 1;
  if (dt == ge::DT_FLOAT) dilation = 4;
  else if (dt == ge::DT_FLOAT16) dilation = 2;
  else if (dt == ge::DT_INT16) dilation = 2;
  else if (dt == ge::DT_INT32) dilation = 4;
  else if (dt == ge::DT_UINT32) dilation = 4;
  else if (dt == ge::DT_INT64) dilation = 8;
  else if (dt == ge::DT_UINT64) dilation = 8;
  else if (dt == ge::DT_INT8) dilation = 1;
  return dilation;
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

void run_inference(ge::Session *session, uint32_t graph_id, std::atomic<int> &complete_counter,
                   std::atomic<bool> &stop_flag, ge::Graph &graph) {
  auto addStatus = session->AddGraph(graph_id, std::ref(graph));
  if (addStatus != ge::GRAPH_SUCCESS) {
    std::cerr << "add graph failed, status=" << addStatus << std::endl;
    return;
  }
  std::cout << "add graph successfully!" << std::endl;

  aclError aclRet = aclrtSetDevice(0);
  if (aclRet != ACL_ERROR_NONE) {
    std::cerr << "Failed to set device, error=" << aclRet << std::endl;
    return;
  }

  std::vector<InputSpec> specs = {
      {"categorical_features_17", ge::DT_INT16, {batch_size, 1}},
      {"categorical_features_2", ge::DT_INT32, {batch_size, 1}},
      {"categorical_features_6", ge::DT_INT32, {batch_size, 1}},
      {"categorical_features_0", ge::DT_INT32, {batch_size, 1}},
      {"categorical_features_19", ge::DT_INT8, {batch_size, 1}},
      {"categorical_features_22", ge::DT_INT8, {batch_size, 1}},
      {"categorical_features_24", ge::DT_INT8, {batch_size, 1}},
      {"categorical_features_25", ge::DT_INT8, {batch_size, 1}},
      {"categorical_features_5", ge::DT_INT32, {batch_size, 1}},
      {"categorical_features_12", ge::DT_INT16, {batch_size, 1}},
      {"categorical_features_1", ge::DT_INT32, {batch_size, 1}},
      {"categorical_features_18", ge::DT_INT8, {batch_size, 1}},
      {"categorical_features_7", ge::DT_INT32, {batch_size, 1}},
      {"categorical_features_10", ge::DT_INT16, {batch_size, 1}},
      {"categorical_features_20", ge::DT_INT8, {batch_size, 1}},
      {"categorical_features_23", ge::DT_INT8, {batch_size, 1}},
      {"categorical_features_3", ge::DT_INT32, {batch_size, 1}},
      {"categorical_features_14", ge::DT_INT16, {batch_size, 1}},
      {"categorical_features_16", ge::DT_INT16, {batch_size, 1}},
      {"categorical_features_21", ge::DT_INT8, {batch_size, 1}},
      {"categorical_features_8", ge::DT_INT16, {batch_size, 1}},
      {"numerical_features", ge::DT_INT16, {batch_size, 13}},
      {"categorical_features_11", ge::DT_INT16, {batch_size, 1}},
      {"categorical_features_13", ge::DT_INT16, {batch_size, 1}},
      {"categorical_features_15", ge::DT_INT16, {batch_size, 1}},
      {"categorical_features_4", ge::DT_INT32, {batch_size, 1}},
      {"categorical_features_9", ge::DT_INT16, {batch_size, 1}},
  };

  std::vector<ge::Tensor> exec_inputs;
  exec_inputs.reserve(specs.size());
  std::vector<ge::Tensor> exec_outputs;
  for (auto &s : specs) {
    ge::TensorDesc tdesc(ge::Shape(s.shape), ge::FORMAT_ND, s.dtype);
    ge::Tensor tensor(tdesc);
    int32_t genRet = GenOnesData(tensor);
    if (genRet != SUCCESS) {
      std::cerr << "GenOnesData failed, status=" << genRet << std::endl;
      return;
    }
    exec_inputs.emplace_back(std::move(tensor));
  }
  exec_outputs.resize(1);
  ge::TensorDesc tdesc(ge::Shape({batch_size, 1}), ge::FORMAT_ND, ge::DT_FLOAT);
  ge::Tensor tensor(tdesc);
  int32_t genRet = GenOnesData(tensor);
  if (genRet != SUCCESS) {
    std::cerr << "GenOnesData failed, status=" << genRet << std::endl;
    return;
  }
  exec_outputs[0] = std::move(tensor);
  std::cerr << "mock tensor data successful" << std::endl;

  // 创建ACL Stream
  aclrtStream stream = nullptr;
  aclRet = aclrtCreateStream(&stream);
  if (aclRet != ACL_ERROR_NONE) {
    std::cerr << "Failed to set device, error=" << aclRet << std::endl;
    return;
  }

  while (!stop_flag.load(std::memory_order_relaxed)) {
    auto runStatus = session->RunGraphWithStreamAsync(graph_id, stream, exec_inputs, exec_outputs);
    if (runStatus != ge::GRAPH_SUCCESS) {
      std::cerr << "RunGraphWithStreamAsync failed, status=" << runStatus << std::endl;
      break;
    }

    aclRet = aclrtSynchronizeStream(stream);
    if (aclRet == ACL_ERROR_NONE) {
      complete_counter.load(std::memory_order_relaxed);
      complete_counter.fetch_add(1, std::memory_order_relaxed);
    } else {
      std::cerr << "Failed to synchronize stream, error=" << aclRet << std::endl;
      break;
    }
  }
  session->RemoveGraph(graph_id);
  aclrtDestroyStream(stream);
  std::cout << "Thread inference run end!" << std::endl;
}


int main() {
  // 1. 模型路径 - 推荐网络模型
  std::string tfPath = "../data/ID2480_DLRM.pb";

  // ID2480_DLRM的输入参数为categorical_features0..25,shape：(65536,1)
  // numerical_features,shape(65536,13)
  std::stringstream ss;
  for (int i = 0; i < 26; ++i) {
    ss << "categorical_features_" << i << ":" << batch_size << ",1;";
  }
  ss << "numerical_features:" << batch_size << ",13";

  aclError aclRet = aclInit(nullptr);
  if (aclRet != ACL_ERROR_NONE) {
    std::cerr << "Failed to init ACL, error=" << aclRet << std::endl;
    return FAILED;
  }

  // 2. 设置解析参数 - 针对推荐网络特点
  std::map<ge::AscendString, ge::AscendString> parser_params = {
      {ge::AscendString(ge::ir_option::INPUT_FP16_NODES), ge::AscendString("numerical_features")},
      {ge::AscendString(ge::ir_option::OUT_NODES), ge::AscendString("Identity:0")},
      {ge::AscendString(ge::ir_option::INPUT_SHAPE), ge::AscendString(ss.str().c_str())}
  };

  // 4. 编译Graph
  std::map<ge::AscendString, ge::AscendString> session_options = {
      {ge::AscendString("ge.exec.precision_mode"), ge::AscendString("allow_fp32_to_fp16")},
      // 批量H2D
      {ge::AscendString("ge.inputBatchCpy"), ge::AscendString("1")},
      // 控核
      {ge::AscendString("ge.aicoreNum"), ge::AscendString("24|0")}
  };
  std::map<ge::AscendString, ge::AscendString> global_options = {
      {ge::AscendString("ge.socVersion"), ge::AscendString("Ascend910B")},
      {ge::AscendString("ge.exec.device_id"), ge::AscendString("0")},
      {ge::AscendString("ge.graphRunMode"), ge::AscendString("0")}
  };
  ge::Status ret = ge::GEInitialize(global_options);
  if (ret != SUCCESS) {
    std::cerr << "Failed to initialize graph, status=" << ret << std::endl;
    aclFinalize();
    return FAILED;
  }
  std::cout << "GE  Initialize using global options successfully!" << std::endl;

  auto session = std::make_shared<ge::Session>(session_options);

  // 多实例
  const int num_threads = 8;

  // 吞吐量测试阶段
  const int TEST_DURATION_MS = 600000; // 10min测试窗口
  auto start_time = std::chrono::high_resolution_clock::now();
  auto end_time = start_time + std::chrono::milliseconds(TEST_DURATION_MS);

  std::atomic<int> completed_counter{0};
  std::atomic<bool> stop_flag{0};

  std::vector<std::thread> workers;
  workers.reserve(num_threads);

  std::vector<std::unique_ptr<ge::Graph>> graphs;
  for (int i = 0; i < num_threads; ++i) {
    auto graph = std::make_unique<ge::Graph>();
    auto tfStatus = aclgrphParseTensorFlow(tfPath.c_str(), parser_params, *graph);
    if (tfStatus != ge::GRAPH_SUCCESS) {
      std::cerr << "Failed to parse TF graph, status=" << tfStatus << std::endl;
      ge::GEFinalize();
      aclFinalize();
      return FAILED;
    }
    std::cout << "Graph Parsed successfully!" << std::endl;
    graphs.push_back(std::move(graph));
  }

  for (int i = 0; i < num_threads; ++i) {
    workers.emplace_back(run_inference, session.get(), i,
                         std::ref(completed_counter), std::ref(stop_flag), std::ref(*graphs[i]));
  }

  std::this_thread::sleep_until(end_time);
  stop_flag.store(true, std::memory_order_relaxed);

  for (auto &t : workers) t.join();

  auto actual_end_time = std::chrono::high_resolution_clock::now();
  double actual_duration_ms = std::chrono::duration<double, std::milli>(actual_end_time - start_time).count();
  int total_completions = completed_counter.load(std::memory_order_relaxed);

  // 11. 计算吞吐量指标
  double throughput_fps = (total_completions * 1000.0) / actual_duration_ms;
  double avg_latency_ms = actual_duration_ms / std::max(1, total_completions);

  // 12. 打印吞吐量性能统计
  std::cout << "=== Throughput Performance Statistics ===" << std::endl;
  std::cout << "Test duration: " << actual_duration_ms << " ms" << std::endl;
  std::cout << "Total inferences: " << total_completions << std::endl;
  std::cout << "Throughput: " << throughput_fps << " FPS" << std::endl;
  std::cout << "Average latency: " << avg_latency_ms << " ms" << std::endl;

  // 13. 释放资源
  aclrtResetDevice(0);
  ge::GEFinalize();
  aclFinalize();
  std::cout << "Recommendation inference throughput test completed successfully!" << std::endl;
  return 0;
}