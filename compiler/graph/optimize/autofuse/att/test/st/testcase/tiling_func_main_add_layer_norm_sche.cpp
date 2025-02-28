/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

 #include <iostream>
 #include "op_log.h"
 #include "AddLayerNorm_tiling_data.h"
 using namespace optiling;
 
 void PrintResult(graph_normalTilingData& tilingData) {
   std::cout << "====================================================" << std::endl;
   auto tiling_key = tilingData.get_tiling_key();
   std::cout << "get_tiling_key"<< " = " << tiling_key << std::endl;
   if (tiling_key == 1101) {
     std::cout << "get_nbo_size"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_nbo_size() << std::endl;
     std::cout << "get_nio_size"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_nio_size() << std::endl;
     std::cout << "get_block_dim"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_block_dim() << std::endl;
     std::cout << "get_ub_size"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_ub_size() << std::endl;
     std::cout << "get_A"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_A() << std::endl;
     std::cout << "get_R"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_R() << std::endl;
     std::cout << "get_nio_tail_size"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_nio_tail_size() << std::endl;
     std::cout << "get_nio_loop_num"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_nio_loop_num() << std::endl;
     std::cout << "get_nbo_tail_block_nio_tail_size"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_nbo_tail_tile_nio_tail_size() << std::endl;
     std::cout << "get_nbo_tail_block_nio_loop_num"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_nbo_tail_tile_nio_loop_num() << std::endl;
     std::cout << "get_nbo_tail_size"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_nbo_tail_size() << std::endl;
     std::cout << "get_nbo_loop_num"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_nbo_loop_num() << std::endl;
 
     std::cout << "get_Q0"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_Q0() << std::endl;
     std::cout << "get_Q1"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_Q1() << std::endl;
     std::cout << "get_Q2"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_Q2() << std::endl;
     std::cout << "get_Q3"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_Q3() << std::endl;
     std::cout << "get_Q4"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_Q4() << std::endl;
     std::cout << "get_Q5"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_Q5() << std::endl;
     std::cout << "get_Q6"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_Q6() << std::endl;
     std::cout << "get_Q7"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_Q7() << std::endl;
     std::cout << "get_Q8"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_Q8() << std::endl;
     std::cout << "get_Q9"<< " = " << tilingData.schedule_result0_g0_tiling_data.get_Q9() << std::endl;
   } else if (tiling_key == 1111) {
     std::cout << "get_sbo_size"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_sbo_size() << std::endl;
     std::cout << "get_sio_size"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_sio_size() << std::endl;
     std::cout << "get_block_dim"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_block_dim() << std::endl;
     std::cout << "get_ub_size"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_ub_size() << std::endl;
     std::cout << "get_A"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_A() << std::endl;
     std::cout << "get_R"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_R() << std::endl;
     std::cout << "get_sbo_tail_size"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_sbo_tail_size() << std::endl;
     std::cout << "get_sbo_loop_num"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_sbo_loop_num() << std::endl;
     std::cout << "get_sio_tail_size"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_sio_tail_size() << std::endl;
     std::cout << "get_sio_loop_num"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_sio_loop_num() << std::endl;
 
     std::cout << "get_Q0"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_Q0() << std::endl;
     std::cout << "get_Q1"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_Q1() << std::endl;
     std::cout << "get_Q2"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_Q2() << std::endl;
     std::cout << "get_Q3"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_Q3() << std::endl;
     std::cout << "get_Q4"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_Q4() << std::endl;
     std::cout << "get_Q5"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_Q5() << std::endl;
     std::cout << "get_Q6"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_Q6() << std::endl;
     std::cout << "get_Q7"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_Q7() << std::endl;
     std::cout << "get_Q8"<< " = " << tilingData.schedule_result0_g1_tiling_data.get_Q8() << std::endl;
   } else if (tiling_key == 1151) {
     std::cout << "get_wbo_size"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_wbo_size() << std::endl;
     std::cout << "get_wio_size"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_wio_size() << std::endl;
     std::cout << "get_block_dim"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_block_dim() << std::endl;
     std::cout << "get_ub_size"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_ub_size() << std::endl;
     std::cout << "get_A"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_A() << std::endl;
     std::cout << "get_R"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_R() << std::endl;
     std::cout << "get_wbo_tail_size"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_wbo_tail_size() << std::endl;
     std::cout << "get_wbo_loop_num"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_wbo_loop_num() << std::endl;
     std::cout << "get_wio_tail_size"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_wio_tail_size() << std::endl;
     std::cout << "get_wio_loop_num"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_wio_loop_num() << std::endl;
 
     std::cout << "get_Q0"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_Q0() << std::endl;
     std::cout << "get_Q1"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_Q1() << std::endl;
     std::cout << "get_Q2"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_Q2() << std::endl;
     std::cout << "get_Q3"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_Q3() << std::endl;
     std::cout << "get_Q4"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_Q4() << std::endl;
     std::cout << "get_Q5"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_Q5() << std::endl;
     std::cout << "get_Q6"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_Q6() << std::endl;
     std::cout << "get_Q7"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_Q7() << std::endl;
     std::cout << "get_Q8"<< " = " << tilingData.schedule_result1_g0_tiling_data.get_Q8() << std::endl;
   }
 
   std::cout << "====================================================" << std::endl;
 }
 
 int main() {
   graph_normalTilingData tilingData;
   tilingData.set_block_dim(64);
   tilingData.set_ub_size(245760);
   auto &schedule0_g0_tiling_data = tilingData.schedule_result0_g0_tiling_data;
   auto &schedule0_g1_tiling_data = tilingData.schedule_result0_g1_tiling_data;
   auto &schedule1_g0_tiling_data = tilingData.schedule_result1_g0_tiling_data;
   schedule0_g0_tiling_data.set_A(1536);
   schedule0_g0_tiling_data.set_R(128);
   schedule0_g0_tiling_data.set_BL(8);
   schedule0_g1_tiling_data.set_A(1536);
   schedule0_g1_tiling_data.set_R(128);
   schedule1_g0_tiling_data.set_A(1536);
   schedule1_g0_tiling_data.set_R(128);
 
   if (GetTiling(tilingData)) {
     PrintResult(tilingData);
   } else {
     std::cout << "addlayernorm tiling func execute failed." << std::endl;
     return -1;
   }
 
   return 0;
 }