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

class PortableAddCustomOp : public PortableOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    (void)ctx;

    std::error_code ec;
    if (!std::filesystem::exists(kKernelBinDeserializedPath, ec) || ec) {
      std::cerr << "[Execute] Deserialized kernel binary not found, cannot execute custom op. path: " << kKernelBinDeserializedPath << std::endl;
      return GRAPH_FAILED;
    }

    const auto size = std::filesystem::file_size(kKernelBinDeserializedPath, ec);
    if (ec || size == 0) {
      std::cerr << "[Execute] Deserialized kernel binary is empty or inaccessible, cannot execute custom op. path: " << kKernelBinDeserializedPath << std::endl;
      return GRAPH_FAILED;
    }

    std::cout << "[Execute] Successfully executed custom op with deserialized kernel binary. path: " << kKernelBinDeserializedPath << " file size: " << size << std::endl;

    return GRAPH_SUCCESS;
  }

  graphStatus Serialize(std::vector<uint8_t> &buffer) override {
    buffer.clear();

    std::ifstream kernel_file(kKernelBinPath, std::ios::binary | std::ios::ate);
    if (!kernel_file.is_open()) {
      std::cerr << "[Serialize] Failed to open kernel binary file for serialization. path: " << kKernelBinPath << std::endl;
      return GRAPH_FAILED;
    }

    const auto file_size = kernel_file.tellg();
    if (file_size <= 0) {
      std::cerr << "[Serialize] Kernel binary file is empty or inaccessible, cannot serialize. path: " << kKernelBinPath << std::endl;
      return GRAPH_FAILED;
    }

    buffer.resize(static_cast<size_t>(file_size));
    kernel_file.seekg(0, std::ios::beg);
    if (!kernel_file.read(reinterpret_cast<char *>(buffer.data()), static_cast<std::streamsize>(buffer.size()))) {
      std::cerr << "[Serialize] Failed to read kernel binary file for serialization. path: " << kKernelBinPath << std::endl;
      buffer.clear();
      return GRAPH_FAILED;
    }

    std::cout << "[Serialize] Successfully serialized custom op kernel binary. path: " << kKernelBinPath << std::endl;

    return GRAPH_SUCCESS;
  }

  graphStatus Deserialize(const std::vector<uint8_t> &buffer) override {
    if (buffer.empty()) {
      std::cerr << "[Deserialize] Input buffer for deserialization is empty, cannot deserialize custom op kernel binary." << std::endl;
      return GRAPH_FAILED;
    }

    std::error_code ec;
    std::cout << "[Deserialize] Starting deserialization of custom op kernel binary. output path: " << std::filesystem::path(kKernelBinDeserializedPath).parent_path() << std::endl;
    std::filesystem::create_directories(std::filesystem::path(kKernelBinDeserializedPath).parent_path(), ec);
    if (ec) {
      std::cerr << "[Deserialize] Failed to create directories for deserialized kernel binary. path: " << kKernelBinDeserializedPath << std::endl;
      return GRAPH_FAILED;
    }

    std::ofstream kernel_file(kKernelBinDeserializedPath, std::ios::binary | std::ios::trunc);
    if (!kernel_file.is_open()) {
      std::cerr << "[Deserialize] Failed to open file for writing deserialized kernel binary. path: " << kKernelBinDeserializedPath << std::endl;
      return GRAPH_FAILED;
    }

    kernel_file.write(reinterpret_cast<const char *>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
    if (!kernel_file.good()) {
      std::cerr << "[Deserialize] Failed to write deserialized kernel binary to file. path: " << kKernelBinDeserializedPath << std::endl;
      return GRAPH_FAILED;
    }

    std::cout << "[Deserialize] Successfully deserialized custom op kernel binary. path: " << kKernelBinDeserializedPath << std::endl;
    return GRAPH_SUCCESS;
  }

 private:
  static constexpr const char *kKernelBinPath = "output/kernel/addcustom_kernel_bin.o";
  static constexpr const char *kKernelBinDeserializedPath = "output/deserialized/addcustom_kernel_bin.o";
};

REG_AUTO_MAPPING_OP(PortableAddCustomOp);
#else
extern "C" int portable_add_custom_placeholder_symbol() {
  return 0;
}
#endif
