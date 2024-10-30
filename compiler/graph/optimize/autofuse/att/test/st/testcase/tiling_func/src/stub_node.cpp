#include "stub_node.h"
#include <memory>
#include <vector>
#include <string>
#include "graph/compute_graph.h"

TilingContextBuilderDataHolder &TilingContextBuilderDataHolder::AddInput(const InOutput &input) {
  this->inputs.emplace_back(input);
  return *this;
}

TilingContextBuilderDataHolder &TilingContextBuilderDataHolder::AddOutput(const InOutput &output) {
  this->outputs.emplace_back(output);
  return *this;
}

TilingContextBuilderDataHolder &TilingContextBuilderDataHolder::SetTilingData(const size_t size) {
  this->tiling_data = std::move(gert::TilingData::CreateCap(size));
  return *this;
}

TilingContextBuilderDataHolder &TilingContextBuilderDataHolder::SetWorkSpace(const size_t size) {
  this->workspace_size = std::move(gert::ContinuousVector::Create<size_t>(size));
  return *this;
}

TilingContextBuilderDataHolder &TilingContextBuilderDataHolder::SetCompileInfo(const size_t size) {
  this->compile_info.reset(new uint8_t[size]{0});
  return *this;
}

TilingContextBuilderDataHolder &TilingContextBuilderDataHolder::SetPlatformInfo() {
  this->platform_info.reset(new fe::PlatFormInfos());
  return *this;
}

void TilingContextBuilderDataHolder::Build() {
  this->tiling_ctx_builder = std::move(std::make_unique<gert::TilingContextBuilder>());
}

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

bool GetContext(const TilingContextBuilderDataHolder &holder, gert::KernelContextHolder &context_holder) {
  uint64_t input_num = holder.inputs.size();
  uint64_t output_num = holder.outputs.size();
  std::vector<std::string> names;
  for (uint64_t i = 0UL; i < input_num; ++i) {
    names.emplace_back("x_" + std::to_string(i));
  }
  std::vector<std::string> output_names;
  for (uint64_t i = 0UL; i < output_num; ++i) {
    output_names.emplace_back("y_" + std::to_string(i));
  }
  auto foo_node =
      ComputeNodeFaker().NameAndType("foo", "Foo").IoNum(1, input_num).InputNames({"x"}).OutputNames(names).Build();
  auto bar_node = ComputeNodeFaker()
      .NameAndType("bar", "Bar")
      .IoNum(input_num, output_num)
      .InputNames(names)
      .OutputNames(output_names)
      .Build();
  ge::OpDescPtr op_desc = bar_node->GetOpDesc();
  for (uint64_t i = 0UL; i < input_num; ++i) {
    ge::GraphUtils::AddEdge(foo_node->GetOutDataAnchor(i), bar_node->GetInDataAnchor(i));
    op_desc->MutableInputDesc(i)->SetDataType(holder.inputs[i].dtype);
    op_desc->MutableInputDesc(i)->SetShape(holder.inputs[i].shape);
    op_desc->MutableInputDesc(i)->SetOriginShape(holder.inputs[i].shape);
    op_desc->MutableInputDesc(i)->SetFormat(holder.inputs[i].format);
  }
  for (uint64_t i = 0UL; i < output_num; ++i) {
    op_desc->MutableOutputDesc(i)->SetDataType(holder.outputs[i].dtype);
    op_desc->MutableOutputDesc(i)->SetShape(holder.outputs[i].shape);
    op_desc->MutableOutputDesc(i)->SetOriginShape(holder.outputs[i].shape);
    op_desc->MutableOutputDesc(i)->SetFormat(holder.outputs[i].format);
  }
  auto op = ge::OpDescUtils::CreateOperatorFromNode(bar_node->shared_from_this());
  context_holder = holder.tiling_ctx_builder->CompileInfo(holder.compile_info.get())
                       .PlatformInfo(holder.platform_info.get())
                       .Workspace(reinterpret_cast<gert::ContinuousVector *>(holder.workspace_size.get()))
                       .TilingData(holder.tiling_data.get())
                       .Build(op);
  return true;
}