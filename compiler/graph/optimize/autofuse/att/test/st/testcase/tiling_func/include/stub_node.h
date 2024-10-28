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

class Input {
 public:
  ge::GeShape shape;
  ge::Format format;
  ge::DataType dtype;
  Input(ge::GeShape input_shape, ge::Format input_format, ge::DataType input_datatype)
      : shape(input_shape), format(input_format), dtype(input_datatype) {}
};

class Output {
 public:
  ge::GeShape shape;
  ge::Format format;
  ge::DataType dtype;
  Output(ge::GeShape output_shape, ge::Format output_format, ge::DataType output_datatype)
      : shape(output_shape), format(output_format), dtype(output_datatype) {}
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

void SetSpaceRegistry(int64_t head_num_val);
bool GetContextHolder(gert::KernelContextHolder &context_holder, std::vector<ge::GeShape> input_shapes,
                      std::vector<ge::Format> input_formats, std::vector<ge::DataType> input_datatypes,
                      std::vector<ge::GeShape> output_shapes, std::vector<ge::Format> output_formats,
                      std::vector<ge::DataType> output_datatypes, uint8_t *tiling_data, uint8_t *workspace_size,
                      char *compileinfo, void *platinfo);
bool GetContext(gert::KernelContextHolder &context_holder, std::vector<Input> inputs, std::vector<Output> outputs,
                uint8_t *tiling_data, uint8_t *workspace_size, char *compileinfo, void *platinfo);
#endif
