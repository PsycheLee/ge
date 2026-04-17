/**
 * proto_graph_util.h — GE text-proto loader for UT
 *
 * Converts a GE DumpGraph text-proto file into a ge::Graph using the
 * following pipeline:
 *
 *   text file  ──(ascend_private::protobuf::TextFormat)──▶  ge::proto::ModelDef
 *              ──(SerializeToString)──▶  binary bytes
 *              ──(ge::Graph::LoadFromMem)──▶  ge::Graph
 *
 * ge_ir.pb.cc is compiled with -Dgoogle=ascend_private so that its static
 * descriptor-registration initialiser uses ascend_private::protobuf rather
 * than google::protobuf.  The same substitution is applied here via a local
 * #define so that ge_ir.pb.h and text_format.h resolve to the matching types.
 * libascend_protobuf.so (CANN) provides the TextFormat implementation.
 *
 * Build requirements (added in test/CMakeLists.txt):
 *   sources  : ge_ir.pb.cc  (compiled with -Dgoogle=ascend_private)
 *   includes : ${GE_OPEN_BUILD}/proto/ge/proto        (for ge_ir.pb.h)
 *              ${ASCEND_PROTOBUF_ROOT}/include         (google/protobuf/text_format.h)
 *   link     : ascend_protobuf                        (ascend_private::protobuf)
 */

#pragma once

// Map 'google' → 'ascend_private' so that ge_ir.pb.h and text_format.h
// declare their types/functions under the ascend_private::protobuf namespace,
// matching how ge_ir.pb.cc is compiled (set_source_files_properties
// COMPILE_DEFINITIONS "google=ascend_private").  We #undef the macro
// immediately after the affected headers so the rest of this translation unit
// is unaffected.
#define google ascend_private
#include "ge_ir.pb.h"
#include "google/protobuf/text_format.h"
#undef google

#include "graph/graph.h"

#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

namespace test_util {

/**
 * LoadGraphFromProtoFile
 *
 * Parses the GE text-proto at `path` into a ge::proto::ModelDef, serialises
 * it to binary protobuf bytes, and loads those bytes into a new ge::Graph via
 * Graph::LoadFromMem.  Throws std::runtime_error on any failure.
 */
inline ge::GraphPtr LoadGraphFromProtoFile(const std::string &path) {
  // 1. Read entire file into a string
  std::ifstream f(path);
  if (!f) throw std::runtime_error("LoadGraphFromProtoFile: cannot open " + path);
  std::ostringstream buf;
  buf << f.rdbuf();
  const std::string text = buf.str();

  // 2. Parse text proto → ge::proto::ModelDef
  ge::proto::ModelDef model;
  if (!ascend_private::protobuf::TextFormat::ParseFromString(text, &model)) {
    throw std::runtime_error("TextFormat::ParseFromString failed for " + path);
  }

  // 3. Serialise ModelDef → binary protobuf bytes
  std::string binary;
  if (!model.SerializeToString(&binary)) {
    throw std::runtime_error("SerializeToString failed for " + path);
  }

  // 4. Load binary bytes into ge::Graph via LoadFromMem
  //    (GE uses its own ascend_private::protobuf internally, but the wire
  //    format is identical to google::protobuf, so the bytes round-trip.)
  auto g = std::make_shared<ge::Graph>("loaded_graph");
  ge::graphStatus ret = g->LoadFromMem(
      reinterpret_cast<const uint8_t *>(binary.data()), binary.size());
  if (ret != 0) {
    throw std::runtime_error("Graph::LoadFromMem failed for " + path +
                             " (status=" + std::to_string(ret) + ")");
  }

  return g;
}

}  // namespace test_util
