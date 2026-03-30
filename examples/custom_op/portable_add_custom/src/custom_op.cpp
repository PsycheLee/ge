/**
 * Portable custom op entry for portable_add_custom.
 * Task2: wired with a real registration class, kernel launch path to be completed in follow-up tasks.
 */

#if __has_include("graph/custom_op.h")
#include "graph/custom_op.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace ge;

class AddCustom : public PortableOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    (void)ctx;
    if (!kernel_deserialized_) {
      return GRAPH_FAILED;
    }

    std::error_code ec;
    if (!std::filesystem::exists(kKernelBinPath, ec) || ec) {
      return GRAPH_FAILED;
    }

    const auto size = std::filesystem::file_size(kKernelBinPath, ec);
    if (ec || size == 0) {
      return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
  }

  graphStatus Serialize(std::vector<uint8_t> &buffer) override {
    buffer.clear();

    std::ifstream kernel_file(kKernelBinPath, std::ios::binary | std::ios::ate);
    if (!kernel_file.is_open()) {
      return GRAPH_FAILED;
    }

    const auto file_size = kernel_file.tellg();
    if (file_size <= 0) {
      return GRAPH_FAILED;
    }

    buffer.resize(static_cast<size_t>(file_size));
    kernel_file.seekg(0, std::ios::beg);
    if (!kernel_file.read(reinterpret_cast<char *>(buffer.data()), static_cast<std::streamsize>(buffer.size()))) {
      buffer.clear();
      return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
  }

  graphStatus Deserialize(const std::vector<uint8_t> &buffer) override {
    if (buffer.empty()) {
      kernel_deserialized_ = false;
      return GRAPH_FAILED;
    }

    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(kKernelBinPath).parent_path(), ec);
    if (ec) {
      kernel_deserialized_ = false;
      return GRAPH_FAILED;
    }

    std::ofstream kernel_file(kKernelBinPath, std::ios::binary | std::ios::trunc);
    if (!kernel_file.is_open()) {
      kernel_deserialized_ = false;
      return GRAPH_FAILED;
    }

    kernel_file.write(reinterpret_cast<const char *>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
    if (!kernel_file.good()) {
      kernel_deserialized_ = false;
      return GRAPH_FAILED;
    }

    kernel_deserialized_ = true;
    return GRAPH_SUCCESS;
  }

 private:
  static constexpr const char *kKernelBinPath = "output/kernel/addcustom_kernel_bin.o";
  bool kernel_deserialized_ = false;
};

REG_AUTO_MAPPING_OP(AddCustom);
#else
extern "C" int portable_add_custom_placeholder_symbol() {
  return 0;
}
#endif
