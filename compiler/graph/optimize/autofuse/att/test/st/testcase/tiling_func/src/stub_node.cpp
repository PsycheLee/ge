#include "stub_node.h"
#include "graph/compute_graph.h"
ComputeNodeFaker &ComputeNodeFaker::IoNum(size_t input_num, size_t output_num, ge::DataType data_type) {
  inputs_desc_.resize(input_num, ge::GeTensorDesc(ge::GeShape({10, 10, 10, 10}), ge::FORMAT_ND, data_type));
  outputs_desc_.resize(output_num, ge::GeTensorDesc(ge::GeShape({10, 10, 10, 10}), ge::FORMAT_ND, data_type));
  return *this;
}
ge::NodePtr ComputeNodeFaker::Build() {
  auto op_desc = std::make_shared<ge::OpDesc>(name_, type_);
  for (size_t i = 0U; i < inputs_desc_.size(); ++i) {
    auto &input_desc = inputs_desc_[i];
    if (i < input_names_.size()) {
      op_desc->AddInputDesc(input_names_[i], input_desc);
      op_desc->AppendIrInput(input_names_[i], ge::kIrInputRequired);
    } else {
      op_desc->AddInputDesc(input_desc);
    }
  }

  for (size_t i = 0U; i < outputs_desc_.size(); ++i) {
    auto &desc = outputs_desc_[i];
    if (i < output_names_.size()) {
      op_desc->AddOutputDesc(output_names_[i], desc);
      op_desc->AppendIrOutput(desc.GetName(), ge::kIrOutputRequired);
    } else {
      op_desc->AddOutputDesc(desc);
    }
  }
  return graph_->AddNode(op_desc);
}
ComputeNodeFaker &ComputeNodeFaker::NameAndType(std::string name, std::string type) {
  name_ = std::move(name);
  type_ = std::move(type);
  return *this;
}
ComputeNodeFaker &ComputeNodeFaker::InputNames(vector<std::string> names) {
  if (names.size() != inputs_desc_.size()) {
    throw std::invalid_argument("The size of names and input num not match");
  }
  input_names_ = std::move(names);
  return *this;
}
ComputeNodeFaker &ComputeNodeFaker::OutputNames(vector<std::string> names) {
  if (names.size() != outputs_desc_.size()) {
    throw std::invalid_argument("The size of names and output num not match");
  }
  output_names_ = std::move(names);
  return *this;
}

void SetSpaceRegistry() {
  auto space_registry = std::make_shared<gert::OpImplSpaceRegistry>();
  auto registry_holder = std::make_shared<gert::OpImplRegistryHolder>();
  gert::OpImplKernelRegistry::OpImplFunctions funcs;
  funcs.max_tiling_data_size = 100;
  funcs.host_inputs = 1;
  funcs.tiling_dependency = 1;
  funcs.tiling_dependency_placements = 1;
  funcs.unique_private_attrs.insert("test");
  ge::AscendString additional_output("additional_output");
  funcs.private_attrs.emplace_back("test", ge::AnyValue::CreateFrom<int64_t>(10));
  funcs.private_attrs.emplace_back(additional_output, ge::AnyValue::CreateFrom<bool>(true));
  registry_holder->AddTypesToImpl("Bar", funcs);
  space_registry->AddRegistry(registry_holder);
  gert::DefaultOpImplSpaceRegistry::GetInstance().SetDefaultSpaceRegistry(space_registry);
}

bool GetContextHolder(gert::KernelContextHolder &context_holder, std::vector<ge::GeShape> input_shapes,
                      std::vector<ge::Format> input_formats, std::vector<ge::DataType> input_datatypes,
                      std::vector<ge::GeShape> output_shapes, std::vector<ge::Format> output_formats,
                      std::vector<ge::DataType> output_datatypes, uint8_t *tiling_data, uint8_t *workspace_size,
                      char *compileinfo, void *platinfo) {
  SetSpaceRegistry();
  uint64_t input_num = input_shapes.size();
  uint64_t output_num = output_shapes.size();
  if (input_num != input_formats.size() || input_num != input_datatypes.size()) {
    return false;
  }

  std::vector<std::string> names;
  for (uint16_t i = 0; i < input_num; ++i) {
    names.emplace_back("x_" + std::to_string(i));
  }

  std::vector<std::string> output_names;
  for (uint16_t i = 0; i < output_num; ++i) {
    output_names.emplace_back("xo_" + std::to_string(i));
  }

  auto builder = gert::TilingContextBuilder();
  auto foo_node =
      ComputeNodeFaker().NameAndType("foo", "Foo").IoNum(1, input_num).InputNames({"x"}).OutputNames(names).Build();
  auto bar_node = ComputeNodeFaker()
                      .NameAndType("bar", "Bar")
                      .IoNum(input_num, output_num)
                      .InputNames(names)
                      .OutputNames(output_names)
                      .Build();
  ge::OpDescPtr op_desc = bar_node->GetOpDesc();
  for (uint16_t i = 0; i < input_num; ++i) {
    ge::GraphUtils::AddEdge(foo_node->GetOutDataAnchor(i), bar_node->GetInDataAnchor(i));
    op_desc->MutableInputDesc(i)->SetDataType(input_datatypes[i]);
    op_desc->MutableInputDesc(i)->SetShape(input_shapes[i]);
    op_desc->MutableInputDesc(i)->SetOriginShape(input_shapes[i]);
    op_desc->MutableInputDesc(i)->SetFormat(input_formats[i]);
  }

  for (uint16_t i = 0; i < output_num; ++i) {
    op_desc->MutableOutputDesc(i)->SetDataType(output_datatypes[i]);
    op_desc->MutableOutputDesc(i)->SetShape(output_shapes[i]);
    op_desc->MutableOutputDesc(i)->SetOriginShape(output_shapes[i]);
    op_desc->MutableOutputDesc(i)->SetFormat(output_formats[i]);
  }
  auto op = ge::OpDescUtils::CreateOperatorFromNode(bar_node->shared_from_this());

  context_holder = builder.CompileInfo(compileinfo)
                       .PlatformInfo(platinfo)
                       .Workspace(reinterpret_cast<gert::ContinuousVector *>(workspace_size))
                       .TilingData(tiling_data)
                       .Build(op);
  return true;
}

bool GetContext(gert::KernelContextHolder &context_holder, std::vector<Input> inputs, std::vector<Output> outputs,
                uint8_t *tiling_data, uint8_t *workspace_size, char *compileinfo, void *platinfo) {
  std::vector<ge::GeShape> input_shapes;
  std::vector<ge::Format> input_formats;
  std::vector<ge::DataType> input_datatypes;
  for (const auto &input : inputs) {
    input_shapes.emplace_back(input.shape);
    input_formats.emplace_back(input.format);
    input_datatypes.emplace_back(input.dtype);
  }
  std::vector<ge::GeShape> output_shapes;
  std::vector<ge::Format> output_formats;
  std::vector<ge::DataType> output_datatypes;
  for (const auto &output : outputs) {
    output_shapes.emplace_back(output.shape);
    output_formats.emplace_back(output.format);
    output_datatypes.emplace_back(output.dtype);
  }
  return GetContextHolder(context_holder, input_shapes, input_formats, input_datatypes, output_shapes, output_formats,
                          output_datatypes, tiling_data, workspace_size, compileinfo, platinfo);
}