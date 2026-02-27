

#include "random_input_data_generator.h"
#include "model_inference.h"
#include <complex>

namespace gerec {
uint32_t GetDataTypeSize(ge::DataType dt) {
  static const std::unordered_map<ge::DataType, uint32_t> type_size_map = {
      {ge::DT_FLOAT, 4}, {ge::DT_FLOAT16, 2}, {ge::DT_INT8, 1},
      {ge::DT_INT16, 2}, {ge::DT_INT32, 4}, {ge::DT_INT64, 8},
      {ge::DT_UINT32, 4}, {ge::DT_UINT64, 8}
  };
  auto it = type_size_map.find(dt);
  return (it != type_size_map.end()) ? it->second : 1;
}

ge::Status AllocateBufferForHostTensor(gert::Tensor &tensor) {
  const uint32_t elem_count = tensor.GetShapeSize();
  const uint32_t elem_size = GetDataTypeSize(tensor.GetDataType());
  if (elem_count > (std::numeric_limits<uint32_t>::max() / elem_size)) {
    std::cerr << "Multiplication overflow: datalen exceeds uint32_t limits" << std::endl;
    return ge::FAILED;
  }
  const uint32_t data_len = elem_count * elem_size;
  void *host_buf = nullptr;
  aclError ret = aclrtMallocHost(&host_buf, data_len);
  if (ret != ACL_ERROR_NONE || host_buf == nullptr) {
    std::cerr << "aclrtMallocHost failed, ret=" << ret << std::endl;
    return ge::FAILED;
  }
  gert::TensorData td(host_buf, nullptr, data_len, gert::kOnHost);
  tensor.SetData(std::move(td));
  return ge::SUCCESS;
}
    
ge::Status GenRandomDataForHostTensor(gert::Tensor &tensor) {
  void *host_buf = tensor.GetAddr();
  const uint32_t elem_count = tensor.GetShapeSize();
  static thread_local std::mt19937 rng(std::random_device{}());
  switch (tensor.GetDataType()) {
    case ge::DT_INT8: {
      auto *ptr = reinterpret_cast<int8_t *>(host_buf);
      std::uniform_int_distribution<int> dist(0, 127);
      for (uint32_t i = 0; i < elem_count; ++i) ptr[i] = static_cast<int8_t>(dist(rng));
      break;
    }
    case ge::DT_INT16: {
      auto *ptr = reinterpret_cast<int16_t *>(host_buf);
      std::uniform_int_distribution<int> dist(0, 32767);
      for (uint32_t i = 0; i < elem_count; ++i) ptr[i] = static_cast<int16_t>(dist(rng));
      break;
    }
    case ge::DT_INT32: {
      auto *ptr = reinterpret_cast<int32_t *>(host_buf);
      std::uniform_int_distribution<int32_t> dist(0, 1000);
      for (uint32_t i = 0; i < elem_count; ++i) ptr[i] = dist(rng);
      break;
    }
    case ge::DT_INT64: {
      auto *ptr = reinterpret_cast<int64_t *>(host_buf);
      std::uniform_int_distribution<int64_t> dist(0, 1000000);
      for (uint32_t i = 0; i < elem_count; ++i) ptr[i] = dist(rng);
      break;
    }
    case ge::DT_FLOAT: {
      auto *ptr = reinterpret_cast<float *>(host_buf);
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      for (uint32_t i = 0; i < elem_count; ++i) ptr[i] = dist(rng);
      break;
    }
    default:
      std::cerr << "Unsupported dtype in GenRandomDataForHostTensor: " << tensor.GetDataType() << std::endl;
      return ge::FAILED;
  }
  return ge::SUCCESS;
}

ge::Status PrepareHostData(const ModelConfig &cfg, std::shared_ptr<std::vector<gert::Tensor>> &all_inputs,
    std::shared_ptr<std::vector<gert::Tensor>> &all_outputs) {
  auto all_inputs = std::make_shared<std::vector<gert::Tensor>>();
  auto all_inputs = std::make_shared<std::vector<gert::Tensor>>();
  for (const TensorSpec &spec : cfg.input_specs) {
    auto tensor = gert::Tensor(spec.shape, spec.format, spec.dtype);
    if (AllocateBufferForHostTensor(tensor) != ge::SUCCESS) return ge::FAILED;
    if (GenRandomDataForHostTensor(tensor) != ge::SUCCESS) return ge::FAILED;
    all_inputs->push_back(std::move(tensor));
  }

  for (const auto &spec : cfg.output_specs) {
    auto tensor = gert::Tensor(spec.shape, spec.format, spec.dtype);
    if (AllocateBufferForHostTensor(tensor) != ge::SUCCESS) return ge::FAILED;
    all_inputs->push_back(std::move(tensor));
  }
  return ge::SUCCESS;
}
}