#include <fstream>

#include "codegen.h"
#include "e2e_constant_load_le_store.h"

int main() {
  ge::AscGraph test_graph("constant_load_le_store");
  std::vector<ge::AscGraph> test_impl_graphs;
  ConstantLoadLeStore_AfterAutofuse(test_graph, test_impl_graphs);

  auto codegen = codegen::Codegen(codegen::CodegenOptions{
      .tiling_lib_path = "./libtest_constant_load_le_store_codegen_tiling_gen.so", .tiling_lib_codegen_symbol = "CodegenTiling"});

  std::fstream kernel_file("constant_load_le_store_kernel.cpp", std::ios::out);
  std::fstream tiling_file("constant_load_le_store_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file("constant_load_le_store_tiling_data.h", std::ios::out);

  codegen::CodegenResult result;
  codegen.Generate(test_graph, test_impl_graphs, result);
  kernel_file << result.kernel;
  tiling_file << result.tiling;
  tiling_data_file << result.tiling_data;
}
