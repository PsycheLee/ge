#include "tiling_key_stub.h"
#include "ascgen_log.h"
#include "common_utils.h"

namespace stub {
std::string Trim(const std::string &str) {
  size_t first = str.find_first_not_of(" \t\n\r\f\v");
  if (first == std::string::npos) return "";
  size_t last = str.find_last_not_of(" \t\n\r\f\v");
  return str.substr(first, last - first + 1);
}

uint32_t TilingKeyStub::GetTilingIndex(const std::string &graph_name) const {
  auto iter = hint_graph_to_index_.find(graph_name);
  if (iter != hint_graph_to_index_.end()) {
    return iter->second;
  }
  return 0U; // use default value
}

void TilingKeyStub::ParseConfig() {
  const char *file_name = std::getenv("AUTOFUSE_STUB_PATH");
  if (file_name == nullptr) {
    return;
  }
  std::string real_file;
  if (!ascgen_utils::GetRealPath(std::string(file_name), real_file)) {
    ERROR_PRINT("file_name:%s realpath failed", file_name);
    return;
  }
  std::ifstream file(real_file);
  std::string line;
  std::string graph_name;
  while (std::getline(file, line)) {
    line.erase(0, line.find_first_not_of(" \t\n\r\f\v"));
    line.erase(line.find_last_not_of(" \t\n\r\f\v") + 1);

    if (line.empty() || line[0] == ';' || line[0] == '#') {
      continue;
    }

    constexpr size_t del_size = 2UL;
    if (line[0] == '[' && line.back() == ']') {
      graph_name = Trim(line.substr(1UL, line.size() - del_size));
      continue;
    }

    std::istringstream iss(line);
    std::string key, value;
    constexpr int32_t graph_name_idx = 10;
    if (std::getline(iss, key, '=') && std::getline(iss, value)) {
      key = Trim(key);
      value = Trim(value);
      hint_graph_to_index_[graph_name] = static_cast<uint32_t>(std::strtol(value.c_str(), nullptr, graph_name_idx));
    }
  }
}
}  // namespace stub
