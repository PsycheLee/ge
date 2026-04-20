/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifdef ASCEND_CI_LIMITED_PY37
#undef PyCFunction_NewEx
#endif

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "Python.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "ge/fusion/match_result.h"
#include "ge/fusion/pattern.h"
#include "ge/fusion/pattern_matcher_config.h"
#include "graph/ascend_string.h"
#include "graph/gnode.h"
#include "register/register_custom_pass.h"

#undef PYBIND11_CHECK_PYTHON_VERSION
#define PYBIND11_CHECK_PYTHON_VERSION

namespace ge {
namespace {
namespace py = pybind11;
using ::ge::fusion::MatchResult;
using ::ge::fusion::NodeIo;
using ::ge::fusion::Pattern;
using ::ge::fusion::PatternMatcherConfig;
using ::ge::fusion::PatternMatcherConfigBuilder;

std::string AscendStringToString(const AscendString &ascend_str) {
  return std::string(ascend_str.GetString());
}

AscendString StringToAscendString(const std::string &str) {
  return AscendString(str.c_str());
}

std::string GetOptionValueWrapper(CustomPassContext &context, const std::string &option_key) {
  AscendString option_value;
  const auto ret = context.GetOptionValue(StringToAscendString(option_key), option_value);
  if (ret != GRAPH_SUCCESS) {
    throw std::runtime_error("Failed to get option value for key: " + option_key);
  }
  return AscendStringToString(option_value);
}

uintptr_t ExtractPointerValue(const py::handle &handle_obj) {
  if (handle_obj.is_none()) {
    return 0U;
  }
  if (py::isinstance<py::int_>(handle_obj)) {
    return handle_obj.cast<uintptr_t>();
  }
  if (py::hasattr(handle_obj, "value")) {
    py::object value_obj = handle_obj.attr("value");
    if (!value_obj.is_none()) {
      return value_obj.cast<uintptr_t>();
    }
  }
  throw std::runtime_error("Unsupported pointer handle object");
}

py::object BuildPointerObject(uintptr_t pointer_value) {
  py::module_ ctypes_module = py::module_::import("ctypes");
  return ctypes_module.attr("c_void_p")(py::int_(pointer_value));
}

Graph *BorrowGraphFromPython(const py::handle &graph_obj) {
  if (!py::hasattr(graph_obj, "_handle")) {
    throw std::runtime_error("Graph object must carry _handle");
  }
  return reinterpret_cast<Graph *>(ExtractPointerValue(graph_obj.attr("_handle")));
}

GNode *BorrowNodeFromPython(const py::handle &node_obj) {
  if (!py::hasattr(node_obj, "_handle")) {
    throw std::runtime_error("Node object must carry _handle");
  }
  return reinterpret_cast<GNode *>(ExtractPointerValue(node_obj.attr("_handle")));
}

void InvalidatePythonGraph(py::object graph_obj) {
  if (py::hasattr(graph_obj, "_owns_handle")) {
    graph_obj.attr("_owns_handle") = py::bool_(false);
  }
  if (py::hasattr(graph_obj, "_handle")) {
    graph_obj.attr("_handle") = py::none();
  }
  if (py::hasattr(graph_obj, "_owner")) {
    graph_obj.attr("_owner") = py::none();
  }
}

py::object BuildPythonNode(const GNode &node) {
  auto *node_copy = new GNode(node);
  py::module_ graph_module = py::module_::import("ge.graph");
  py::object node_type = graph_module.attr("Node");
  return node_type.attr("_create_from")(BuildPointerObject(reinterpret_cast<uintptr_t>(node_copy)),
                                        py::bool_(true));
}

py::object BuildPythonNodeIo(const NodeIo &node_output) {
  py::module_ pattern_module = py::module_::import("ge.passes.pattern");
  py::object node_io_type = pattern_module.attr("NodeIo");
  return node_io_type(BuildPythonNode(node_output.node), py::int_(node_output.index));
}

NodeIo ParseNodeIo(const py::handle &source_obj, const py::object &index_obj) {
  py::object node_obj;
  int64_t output_index = 0;
  if (py::hasattr(source_obj, "node") && py::hasattr(source_obj, "index") && index_obj.is_none()) {
    node_obj = source_obj.attr("node");
    output_index = source_obj.attr("index").cast<int64_t>();
  } else {
    node_obj = py::reinterpret_borrow<py::object>(source_obj);
    output_index = index_obj.is_none() ? 0L : index_obj.cast<int64_t>();
  }
  auto *node_ptr = BorrowNodeFromPython(node_obj);
  if (node_ptr == nullptr) {
    throw std::runtime_error("Node handle is empty");
  }
  return NodeIo{*node_ptr, output_index};
}

class NativePattern {
 public:
  explicit NativePattern(py::object graph_obj) {
    auto *graph_ptr = BorrowGraphFromPython(graph_obj);
    if (graph_ptr == nullptr) {
      throw std::runtime_error("Pattern graph handle is empty");
    }
    try {
      pattern_ = std::make_unique<Pattern>(std::move(*graph_ptr));
    } catch (...) {
      delete graph_ptr;
      throw;
    }
    delete graph_ptr;
    InvalidatePythonGraph(std::move(graph_obj));
  }

  NativePattern &CaptureTensor(const py::object &source_obj, const py::object &index_obj) {
    EnsureValid();
    pattern_->CaptureTensor(ParseNodeIo(source_obj, index_obj));
    return *this;
  }

  py::list GetCapturedTensors() const {
    EnsureValid();
    std::vector<NodeIo> captured_tensors;
    const auto ret = pattern_->GetCapturedTensors(captured_tensors);
    if (ret != GRAPH_SUCCESS) {
      throw std::runtime_error("Failed to get captured tensors from Pattern");
    }
    py::list result;
    for (const auto &captured_tensor : captured_tensors) {
      result.append(BuildPythonNodeIo(captured_tensor));
    }
    return result;
  }

  uintptr_t Release() {
    EnsureValid();
    return reinterpret_cast<uintptr_t>(pattern_.release());
  }

  bool IsValid() const {
    return pattern_ != nullptr;
  }

 private:
  void EnsureValid() const {
    if (pattern_ == nullptr) {
      throw std::runtime_error("Pattern handle has been released");
    }
  }

  std::unique_ptr<Pattern> pattern_;
};

class BorrowedMatchResult {
 public:
  explicit BorrowedMatchResult(MatchResult *match_result) : match_result_(match_result) {}

  py::list GetMatchedNodes() const {
    EnsureValid();
    py::list result;
    for (const auto &matched_node : match_result_->GetMatchedNodes()) {
      result.append(BuildPythonNode(matched_node));
    }
    return result;
  }

  py::object GetCapturedTensor(size_t capture_index) const {
    EnsureValid();
    NodeIo node_output;
    const auto ret = match_result_->GetCapturedTensor(capture_index, node_output);
    if (ret != GRAPH_SUCCESS) {
      throw std::runtime_error("Failed to get captured tensor from MatchResult");
    }
    return BuildPythonNodeIo(node_output);
  }

  std::string GetPatternGraphName() const {
    EnsureValid();
    AscendString graph_name;
    if (match_result_->GetPatternGraph().GetName(graph_name) != GRAPH_SUCCESS) {
      throw std::runtime_error("Failed to get pattern graph name from MatchResult");
    }
    return AscendStringToString(graph_name);
  }

  std::string ToString() const {
    EnsureValid();
    return AscendStringToString(match_result_->ToAscendString());
  }

  void Invalidate() {
    valid_ = false;
    match_result_ = nullptr;
  }

 private:
  void EnsureValid() const {
    if ((!valid_) || (match_result_ == nullptr)) {
      throw std::runtime_error("MatchResult handle has expired");
    }
  }

  MatchResult *match_result_{nullptr};
  bool valid_{true};
};

class NativePatternMatcherConfig {
 public:
  explicit NativePatternMatcherConfig(std::shared_ptr<PatternMatcherConfig> config) : config_(std::move(config)) {}

  bool IsEnableConstValueMatch() const {
    return (config_ != nullptr) && config_->IsEnableConstValueMatch();
  }

  bool IsEnableIrAttrMatch() const {
    return (config_ != nullptr) && config_->IsEnableIrAttrMatch();
  }

 private:
  std::shared_ptr<PatternMatcherConfig> config_;
};

class NativePatternMatcherConfigBuilder {
 public:
  NativePatternMatcherConfigBuilder &EnableConstValueMatch() {
    builder_.EnableConstValueMatch();
    return *this;
  }

  NativePatternMatcherConfigBuilder &EnableIrAttrMatch() {
    builder_.EnableIrAttrMatch();
    return *this;
  }

  NativePatternMatcherConfig Build() const {
    auto config = builder_.Build();
    if (config == nullptr) {
      throw std::runtime_error("Failed to build PatternMatcherConfig");
    }
    return NativePatternMatcherConfig(std::shared_ptr<PatternMatcherConfig>(std::move(config)));
  }

 private:
  PatternMatcherConfigBuilder builder_;
};

BorrowedMatchResult BorrowMatchResult(uintptr_t match_result_handle) {
  if (match_result_handle == 0U) {
    throw std::runtime_error("MatchResult handle cannot be null");
  }
  return BorrowedMatchResult(reinterpret_cast<MatchResult *>(match_result_handle));
}

uintptr_t ReleaseGraph(py::object graph_obj) {
  auto *graph_ptr = BorrowGraphFromPython(graph_obj);
  if (graph_ptr == nullptr) {
    throw std::runtime_error("Graph handle is empty");
  }
  InvalidatePythonGraph(std::move(graph_obj));
  return reinterpret_cast<uintptr_t>(graph_ptr);
}
}

PYBIND11_MODULE(_ge_pass_native, m) {
  py::class_<CustomPassContext>(m, "PassContext")
      .def("get_pass_name", [](CustomPassContext &context) -> std::string {
        return AscendStringToString(context.GetPassName());
      }, py::return_value_policy::reference_internal)
      .def("get_error_message", [](CustomPassContext &context) -> std::string {
        return AscendStringToString(context.GetErrorMessage());
      }, py::return_value_policy::reference_internal)
      .def("set_error_message", [](CustomPassContext &context, const std::string &error_message) {
        context.SetErrorMessage(StringToAscendString(error_message));
      })
      .def("set_pass_name", [](CustomPassContext &context, const std::string &pass_name) {
        context.SetPassName(StringToAscendString(pass_name));
      })
      .def("get_option_value", &GetOptionValueWrapper);

  py::class_<NativePattern>(m, "Pattern")
      .def(py::init<py::object>(), py::arg("graph"))
      .def("capture_tensor", &NativePattern::CaptureTensor, py::return_value_policy::reference_internal,
           py::arg("source"), py::arg("index") = py::none())
      .def("get_captured_tensors", &NativePattern::GetCapturedTensors)
      .def("release", &NativePattern::Release)
      .def("is_valid", &NativePattern::IsValid);

  py::class_<BorrowedMatchResult>(m, "MatchResult")
      .def("get_matched_nodes", &BorrowedMatchResult::GetMatchedNodes)
      .def("get_captured_tensor", &BorrowedMatchResult::GetCapturedTensor, py::arg("capture_index"))
      .def("get_pattern_graph_name", &BorrowedMatchResult::GetPatternGraphName)
      .def("_invalidate", &BorrowedMatchResult::Invalidate)
      .def("__str__", &BorrowedMatchResult::ToString);

  py::class_<NativePatternMatcherConfig>(m, "PatternMatcherConfig")
      .def("is_enable_const_value_match", &NativePatternMatcherConfig::IsEnableConstValueMatch)
      .def("is_enable_ir_attr_match", &NativePatternMatcherConfig::IsEnableIrAttrMatch);

  py::class_<NativePatternMatcherConfigBuilder>(m, "PatternMatcherConfigBuilder")
      .def(py::init<>())
      .def("enable_const_value_match", &NativePatternMatcherConfigBuilder::EnableConstValueMatch,
           py::return_value_policy::reference_internal)
      .def("enable_ir_attr_match", &NativePatternMatcherConfigBuilder::EnableIrAttrMatch,
           py::return_value_policy::reference_internal)
      .def("build", &NativePatternMatcherConfigBuilder::Build);

  m.def("borrow_match_result", &BorrowMatchResult, py::arg("match_result_handle"));
  m.def("release_graph", &ReleaseGraph, py::arg("graph"));
}
}  // namespace ge
