#ifndef STUB_NODE_H_
#define STUB_NODE_H_
#include "graph/node.h"
#include "graph/compute_graph.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/graph_utils.h"
#include "platform/platform_infos_def.h"
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/tiling_context_builder.h"
#include "exe_graph/runtime/device_tiling_context_builder.h"

struct InOutput {
  ge::GeShape shape;
  ge::Format format;
  ge::DataType dtype;
  InOutput(ge::GeShape ge_shape, ge::Format ge_format, ge::DataType ge_datatype)
      : shape(ge_shape), format(ge_format), dtype(ge_datatype) {}
};

struct TilingContextBuilderDataHolder {
  std::unique_ptr<gert::TilingContextBuilder> tiling_ctx_builder;
  std::vector<InOutput> inputs;
  std::vector<InOutput> outputs;
  std::unique_ptr<uint8_t[]> tiling_data;
  std::unique_ptr<uint8_t[]> workspace_size;
  std::unique_ptr<uint8_t[]> compile_info;
  std::unique_ptr<fe::PlatFormInfos> platform_info;
  TilingContextBuilderDataHolder &AddInput(const InOutput &input);
  TilingContextBuilderDataHolder &AddOutput(const InOutput &output);
  TilingContextBuilderDataHolder &SetTilingData(const size_t size);
  TilingContextBuilderDataHolder &SetWorkSpace(const size_t size);
  TilingContextBuilderDataHolder &SetCompileInfo(const size_t size);
  TilingContextBuilderDataHolder &SetPlatformInfo();
  void Build();
};

class ComputeNodeFaker {
 public:
  ComputeNodeFaker() : graph_(std::make_shared<ge::ComputeGraph>("TempGraph")) {}
  ComputeNodeFaker &IoNum(size_t input_num, size_t output_num, ge::DataType data_type = ge::DT_FLOAT);
  ComputeNodeFaker &InputNames(std::vector<std::string> names);
  ComputeNodeFaker &OutputNames(std::vector<std::string> names);
  ComputeNodeFaker &NameAndType(std::string name, std::string type);
  template <typename T>
  ComputeNodeFaker &Attr(const char *key, const T &value) {
    attr_keys_to_value_[key] = ge::AnyValue::CreateFrom<T>(value);
    return *this;
  }
  ge::NodePtr Build();

 private:
  ge::ComputeGraphPtr graph_;
  std::string name_;
  std::string type_;
  std::vector<ge::GeTensorDesc> inputs_desc_;
  std::vector<ge::GeTensorDesc> outputs_desc_;
  std::vector<std::string> input_names_;
  std::vector<std::string> output_names_;
  std::map<std::string, ge::AnyValue> attr_keys_to_value_;
};

void SetSpaceRegistry();
bool GetContext(const TilingContextBuilderDataHolder &holder, gert::KernelContextHolder &context_holder);
#endif
