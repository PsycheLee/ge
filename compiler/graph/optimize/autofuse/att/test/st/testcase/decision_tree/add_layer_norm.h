#ifndef ADD_LAYER_NORM_H_
#define ADD_LAYER_NORM_H_
#include "gen_model_info.h"
#include "ascir_ops.h"
#include "graph/utils/graph_utils.h"

namespace ge {
using namespace ascir::cg;
using namespace att;
constexpr int64_t ID_NONE = -1;  // 取多少？
namespace dt {
/*
for aBO
  for aBIO
    for aBII
      for r
        load x1
        load x2
        load bias
        CalcMean
        CalcRstd
        Store X
        Store mean
        Load beta
        Load gamma
        CalcRstd
        Store rstd
        CalcY
        Store y
*/
void Add_Layer_Norm_Normal_BeforeAutofuseV2(AscGraph &graph, std::vector<std::vector<int64_t>> &ranges) {
  auto ONE = att::CreateExpr(1);
  auto ZERO = att::CreateExpr(0);
  // 定义轴的大小
  auto A = ge::expression::Expression::CreateExpression("A");
  auto R = ge::expression::Expression::CreateExpression("R");
  auto BL = ge::expression::Expression::CreateExpression(8, "BL");

  // 定义轴
  auto a = graph.CreateAxis("A", A, ranges[0][0], ranges[0][1]);
  auto r = graph.CreateAxis("R", R, ranges[1][0], ranges[1][1]);
  auto bl = graph.CreateAxis("BL", BL);

  LOOP(a) {
    LOOP(r) {
      LOOP(bl) {
        auto x1 = Data("x1", graph, ge::DT_FLOAT16, {a.id, r.id, bl.id}, {A, R, ONE}, {R, ONE, ZERO}, 0,
                       {{0, -2}, {-1}, {INT64_MAX}}, ge::FORMAT_ND);
        auto x2 = Data("x2", graph, ge::DT_FLOAT16, {a.id, r.id, bl.id}, {A, R, ONE}, {R, ONE, ZERO}, 1,
                       {{0, -2}, {-1}, {INT64_MAX}}, ge::FORMAT_ND);
        auto bias = Data("bias", graph, ge::DT_FLOAT16, {a.id, r.id, bl.id}, {A, R, ONE}, {R, ONE, ZERO}, 4,
                         {{0, -2}, {-1}, {INT64_MAX}}, ge::FORMAT_ND);
        auto one = TbufData("one", graph, ge::DT_FLOAT, {a.id, r.id, bl.id}, {ONE, ONE, BL}, {ZERO, ZERO, ONE});
        auto beta = Data("beta", graph, ge::DT_FLOAT16, {a.id, r.id, bl.id}, {ONE, R, ONE}, {ZERO, ONE, ZERO}, 3,
                         {{INT64_MAX}, {-1}, {INT64_MAX}}, ge::FORMAT_ND);
        auto gamma = Data("gamma", graph, ge::DT_FLOAT16, {a.id, r.id, bl.id}, {ONE, R, ONE}, {ZERO, ONE, ZERO}, 2,
                          {{INT64_MAX}, {-1}, {INT64_MAX}}, ge::FORMAT_ND);

        auto x1Local = Load("x1Local", x1);
        auto x2Local = Load("x2Local", x2);
        auto biasLocal = Load("biasLocal", bias);
        auto mean = CalcMean("mean", x1Local, x2Local, biasLocal);
        std::get<0U>(mean).dtype = ge::DT_FLOAT;  // mean
        *std::get<0U>(mean).axis = {a.id, r.id, bl.id};
        *std::get<0U>(mean).repeats = {A, ONE, ONE};
        *std::get<0U>(mean).strides = {ONE, ZERO, ZERO};
        std::get<1U>(mean).dtype = ge::DT_FLOAT16;  // x out
        *std::get<1U>(mean).axis = {a.id, r.id, bl.id};
        *std::get<1U>(mean).repeats = {A, R, ONE};
        *std::get<1U>(mean).strides = {R, ONE, ZERO};
        std::get<2U>(mean).dtype = ge::DT_FLOAT;  // x fp32
        *std::get<2U>(mean).axis = {a.id, r.id, bl.id};
        *std::get<2U>(mean).repeats = {A, R, ONE};
        *std::get<2U>(mean).strides = {R, ONE, ZERO};

        auto mean_out = Store("mean_out", std::get<0U>(mean));
        auto x_out = Store("x_out", std::get<1U>(mean));
        auto rstd = CalcRstd("rstd", std::get<2U>(mean), std::get<0U>(mean), one);
        // 这个可以进一步优化注册的推导函数，第一个输出的view信息与第一个输入的view信息一样，第二个输的出veiw信息与第二个输入的view信息一样，
        // 优化后预期就不需要手写这个了
        std::get<0U>(rstd).dtype = std::get<2U>(mean).dtype;  // x-mean
        *std::get<0U>(rstd).axis = *std::get<2U>(mean).axis;
        *std::get<0U>(rstd).repeats = *std::get<2U>(mean).repeats;
        *std::get<0U>(rstd).strides = *std::get<2U>(mean).strides;
        std::get<1U>(rstd).dtype = std::get<0U>(mean).dtype;  // x-mean
        *std::get<1U>(rstd).axis = *std::get<0U>(mean).axis;
        *std::get<1U>(rstd).repeats = *std::get<0U>(mean).repeats;
        *std::get<1U>(rstd).strides = *std::get<0U>(mean).strides;

        auto rstd_out = Store("rstd_out", std::get<1U>(rstd));
        auto betaLocal = Load("betaLocal", beta);
        auto gammaLocal = Load("gammaLocal", gamma);
        auto y = CalcY("y", std::get<0U>(rstd), betaLocal, gammaLocal, std::get<1U>(rstd));
        // 这个也可以进一步优化推导函数，使用第二个输入的dtype作为自己的输出type，优化后预期这行也不需要手写了
        y.dtype = betaLocal.dtype;
        auto y_out = Store("y_out", y);
        // 图的输出
        auto buf1 = Output("buf1", x_out);
        auto buf2 = Output("buf2", mean_out);
        auto buf3 = Output("buf3", rstd_out);
        auto buf = Output("buf", y_out);
      }
    }
  }
}

/*
for aBO
  for aBI
    for rO
      for rI
        load x1
        load x2
        load bias
        CalcMean
        Store X
        Load beta
        Load gamma
        CalcRstd
        Store mean
        Store rstd
        CalcY
        Store y
*/
void Add_Layer_Norm_Slice_BeforeAutofuseV2(AscGraph &graph, std::vector<std::vector<int64_t>> &ranges) {
  auto ONE = att::CreateExpr(1);
  auto ZERO = att::CreateExpr(0);
  // 定义轴的大小
  auto A = ge::expression::Expression::CreateExpression("A");
  auto R = ge::expression::Expression::CreateExpression("R");

  // 定义轴
  auto a = graph.CreateAxis("A", A, ranges[0][0], ranges[0][1]);
  auto r = graph.CreateAxis("R", R, ranges[1][0], ranges[1][1]);

  LOOP(a) {
    LOOP(r) {
      auto x1 = Data("x1", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 0, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto x2 = Data("x2", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 1, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto bias =
          Data("bias", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 4, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto beta =
          Data("beta", graph, ge::DT_FLOAT16, {a.id, r.id}, {ONE, R}, {ZERO, ONE}, 3, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto gamma =
          Data("gamma", graph, ge::DT_FLOAT16, {a.id, r.id}, {ONE, R}, {ZERO, ONE}, 2, {{0, -2}, {-1}}, ge::FORMAT_ND);

      auto x1Local = Load("x1Local", x1);
      auto x2Local = Load("x2Local", x2);
      auto biasLocal = Load("biasLocal", bias);
      auto mean = CalcMeanSlice("mean", x1Local, x2Local, biasLocal);
      std::get<0U>(mean).dtype = ge::DT_FLOAT;  // mean
      *std::get<0U>(mean).axis = {a.id, r.id};
      *std::get<0U>(mean).repeats = {A, ONE};
      *std::get<0U>(mean).strides = {ONE, ONE};  // 应该是{ONE, ZERO}更合理，但是当改成{ONE, ZERO}结果不一样
      std::get<1U>(mean).dtype = ge::DT_FLOAT16;  // x out
      *std::get<1U>(mean).axis = {a.id, r.id};
      *std::get<1U>(mean).repeats = {A, R};
      *std::get<1U>(mean).strides = {R, ONE};
      std::get<2U>(mean).dtype = ge::DT_FLOAT;  // x fp32
      *std::get<2U>(mean).axis = {a.id, r.id};
      *std::get<2U>(mean).repeats = {A, R};
      *std::get<2U>(mean).strides = {R, ONE};

      auto mean_out = Store("mean_out", std::get<0U>(mean));
      auto x_out = Store("x_out", std::get<1U>(mean));
      auto rstd = CalcRstdSlice("rstd", std::get<2U>(mean), std::get<0U>(mean));
      // 这个可以进一步优化注册的推导函数，第一个输出的view信息与第一个输入的view信息一样，第二个输的出veiw信息与第二个输入的view信息一样，
      // 优化后预期就不需要手写这个了
      std::get<0U>(rstd).dtype = std::get<2U>(mean).dtype;  // x-mean
      *std::get<0U>(rstd).axis = *std::get<2U>(mean).axis;
      *std::get<0U>(rstd).repeats = *std::get<2U>(mean).repeats;
      *std::get<0U>(rstd).strides = *std::get<2U>(mean).strides;
      std::get<1U>(rstd).dtype = std::get<0U>(mean).dtype;  // mean-mean
      *std::get<1U>(rstd).axis = *std::get<0U>(mean).axis;
      *std::get<1U>(rstd).repeats = *std::get<0U>(mean).repeats;
      *std::get<1U>(rstd).strides = *std::get<0U>(mean).strides;

      auto rstd_out = Store("rstd_out", std::get<1U>(rstd));
      auto betaLocal = Load("betaLocal", beta);
      auto gammaLocal = Load("gammaLocal", gamma);
      auto y = CalcY("y", std::get<0U>(rstd), betaLocal, gammaLocal, std::get<1U>(rstd));
      // 这个也可以进一步优化推导函数，使用第二个输入的dtype作为自己的输出type，优化后预期这行也不需要手写了
      y.dtype = betaLocal.dtype;
      auto y_out = Store("y_out", y);
      // 图的输出
      auto buf1 = Output("buf1", x_out);
      auto buf2 = Output("buf2", mean_out);
      auto buf3 = Output("buf3", rstd_out);
      auto buf = Output("buf", y_out);
    }
  }
}

void Add_Layer_Norm_Welford_BeforeAutofuseV2(AscGraph &graph, std::vector<std::vector<int64_t>> &ranges) {
  auto ONE = att::CreateExpr(1);
  auto ZERO = att::CreateExpr(0);
  // 定义轴的大小
  auto A = ge::expression::Expression::CreateExpression("A");
  auto R = ge::expression::Expression::CreateExpression("R");

  // 定义轴
  auto a = graph.CreateAxis("A", A, ranges[0][0], ranges[0][1]);
  auto r = graph.CreateAxis("R", R, ranges[1][0], ranges[1][1]);

  LOOP(a) {
    LOOP(r) {
      auto x1 = Data("x1", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 0, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto x2 = Data("x2", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 1, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto bias =
          Data("bias", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 4, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto beta =
          Data("beta", graph, ge::DT_FLOAT16, {a.id, r.id}, {ONE, R}, {ZERO, ONE}, 3, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto gamma =
          Data("gamma", graph, ge::DT_FLOAT16, {a.id, r.id}, {ONE, R}, {ZERO, ONE}, 2, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto x1Local = Load("x1Local", x1);
      auto x2Local = Load("x2Local", x2);
      auto biasLocal = Load("biasLocal", bias);
      auto part1 = VFWelfordPart1Update("part1", x1Local, x2Local, biasLocal);
      std::get<0U>(part1).dtype = ge::DT_FLOAT16;  // x out
      std::get<1U>(part1).dtype = ge::DT_FLOAT;    // x fp32
      std::get<2U>(part1).dtype = ge::DT_FLOAT;    // m
      std::get<3U>(part1).dtype = ge::DT_FLOAT;    // v

      auto x_out = Store("x_out", std::get<0U>(part1));
      auto x_fp32_out = Store("x_fp32_out", std::get<1U>(part1));

      auto part1Final = VFWelfordPart1Finalize("part1Final", std::get<2U>(part1), std::get<3U>(part1));
      *std::get<0U>(part1Final).axis = {a.id, r.id};
      *std::get<0U>(part1Final).repeats = {A, ONE};
      *std::get<0U>(part1Final).strides = {ONE, ONE};
      *std::get<1U>(part1Final).axis = {a.id, r.id};
      *std::get<1U>(part1Final).repeats = {A, ONE};
      *std::get<1U>(part1Final).strides = {ONE, ONE};

      auto mean_out = Store("mean_out", std::get<0U>(part1Final));
      auto rstd_out = Store("rstd_out", std::get<1U>(part1Final));

      auto x32 = Load("x32", x_fp32_out);
      auto betaLocal = Load("betaLocal", beta);
      auto gammaLocal = Load("gammaLocal", gamma);
      // 输出使用第二个输入的dtype，第一个输的入view信息
      auto y = VFCalcYWelford("y", x32, betaLocal, gammaLocal);
      auto y_out = Store("y_out", y);

      // 图的输出
      auto buf1 = Output("buf1", x_out);
      auto buf2 = Output("buf2", mean_out);
      auto buf3 = Output("buf3", rstd_out);
      auto buf = Output("buf", y_out);
    }
  }
}

template <int64_t TILING_ENUM>
struct MyAscirOpType {};
template <>
struct MyAscirOpType<0> {
  using Mean = ascir_op::CalcMean;
  using Rstd = ascir_op::CalcRstd;
};
template <>
struct MyAscirOpType<10> {
  using Mean = ascir_op::CalcMeanSlice;
  using Rstd = ascir_op::CalcRstdSlice;
};
template <int64_t TILING_ENUM>
using Mean = typename MyAscirOpType<TILING_ENUM>::Mean;
template <int64_t TILING_ENUM>
using Rstd = typename MyAscirOpType<TILING_ENUM>::Rstd;

template <int64_t TILING_ENUM>
void Add_Layer_Norm_AfterSchedulerV2(AscGraph &graph) {
  auto a = graph.FindAxis(0)->id;
  auto r = graph.FindAxis(1)->id;
  std::vector<std::pair<AxisPtr, AxisPtr>> split_axises;
  int64_t loop_axis{-1};
  std::vector<int64_t> vectorized_axis;
  std::vector<int64_t> vectorized_axis_fix;  // 需要二次修正的tensor的向量化轴
  if constexpr (TILING_ENUM == 0) {
    auto [aBO, aBI] = graph.BlockSplit(a, "nbo", "nbi");         // AB Ab
    auto [aBIO, aBII] = graph.TileSplit(aBI->id, "nio", "nii");  // AbT Abt
    split_axises.push_back({aBO, aBI});
    split_axises.push_back({aBIO, aBII});
    loop_axis = aBIO->id;
    vectorized_axis = {aBII->id, r};
    vectorized_axis_fix = {r};
  } else if constexpr (TILING_ENUM == 10) {
    auto [aBO, aBI] = graph.BlockSplit(a, "sbo", "sbi");
    auto [rO, rI] = graph.TileSplit(r, "sio", "sii");
    rI->align = 16;
    split_axises.push_back({aBO, aBI});
    split_axises.push_back({rO, rI});
    loop_axis = rO->id;
    vectorized_axis = {rI->id};
    vectorized_axis_fix = {rO->id, rI->id};
  } else if constexpr (TILING_ENUM == 50) {
    auto [aBO, aBI] = graph.BlockSplit(a, "wbo", "wbi");
    auto [rO, rI] = graph.TileSplit(r, "wio", "wii");
    split_axises.push_back({aBO, aBI});
    split_axises.push_back({rO, rI});
    loop_axis = rO->id;
    vectorized_axis = {rI->id};
  }
  for (auto node : graph.GetAllNodes()) {
    if (node->GetType() == "TbufData" || node->GetType() == "Output" || node->GetName() == "beta" ||
        node->GetName() == "gamma") {  // 看原始的切轴后的代码，不是所有的node都需要做更新,例如某些输入输出节点
      continue;
    }
    for (auto split_axis : split_axises) {
      graph.ApplySplit(node, split_axis.first->id, split_axis.second->id);
    }
    // node的loop轴和tensor的向量化轴设置
    node->attr.sched.loop_axis = loop_axis;
    for (auto output : node->outputs()) {
      output->vectorized_axis = vectorized_axis;
    }
  }

  if constexpr (TILING_ENUM == 0) {
    auto betaLocal = graph.FindNode("betaLocal");
    betaLocal->outputs[0].vectorized_axis =
        vectorized_axis_fix;  // 向量轴修正; 通过连边关系和算子的输入输出对应关系，理论上修正可以自动推导
    auto gammaLocal = graph.FindNode("gammaLocal");
    gammaLocal->outputs[0].vectorized_axis = vectorized_axis_fix;
  } else if constexpr (TILING_ENUM == 10) {  // 向量轴修正; 通过连边关系理论上修正可以自动推导
    auto mean = graph.FindNode("mean");
    mean->outputs[2].vectorized_axis = vectorized_axis_fix;
    auto rstd = graph.FindNode("rstd");
    rstd->outputs[0].vectorized_axis = vectorized_axis_fix;
    auto betaLocal = graph.FindNode("betaLocal");
    betaLocal->outputs[0].vectorized_axis = vectorized_axis_fix;
    auto gammaLocal = graph.FindNode("gammaLocal");
    gammaLocal->outputs[0].vectorized_axis = vectorized_axis_fix;
    auto y = graph.FindNode("y");
    y->outputs[0].vectorized_axis = vectorized_axis_fix;
  } else if constexpr (TILING_ENUM == 50) {  // 不需要修正
  }
}

template <int64_t TILING_ENUM>
void Add_Layer_Norm_AfterQueBufAllocV2(AscGraph &graph) {
  int tensorID = 0;
  int queID = 0;
  int bufID = 0;

  // 看起来data, load, store的行为是确定的，可以做个优化，放在cg接口里面设置
  for (auto node : graph.GetAllNodes()) {
    if (node->GetType() == "Data" || node->GetType() == "Store") {
      for (auto output : node->outputs()) {
        output->mem.hardware = ge::MemHardware::MEM_HARDWARE_GM;
        output->mem.position = ge::Position::POSITION_GM;
      }
    } else if (node->GetType() == "Load") {
      for (auto output : node->outputs()) {
        output->mem.tensor_id = tensorID++;
        output->mem.alloc_type = ge::AllocType::ALLOC_TYPE_QUEUE;
        output->mem.hardware = ge::MemHardware::MEM_HARDWARE_UB;
        output->mem.position = ge::Position::POSITION_VECIN;
        output->buf.id = ge::ID_NONE;
        //        output->que.id = queID++;
        output->que.depth = 1;
        output->que.buf_num = 1;
        output->opt.ref_tensor = ge::ID_NONE;
        output->opt.merge_scope = ge::ID_NONE;
      }
    } else if (node->GetType() == "TbufData") {
      for (auto output : node->outputs()) {
        output->mem.tensor_id = tensorID++;
        output->mem.alloc_type = ge::AllocType::ALLOC_TYPE_BUFFER;
        output->mem.hardware = ge::MemHardware::MEM_HARDWARE_UB;
        output->mem.position = ge::Position::POSITION_VECIN;
        output->buf.id = bufID++;  // tbuf使能，tqueue不使能
        output->que.id = ge::ID_NONE;
        output->que.depth = ge::ID_NONE;
        output->que.buf_num = ge::ID_NONE;
        output->opt.ref_tensor = ge::ID_NONE;
        output->opt.merge_scope = ge::ID_NONE;
      }
    } else {  // 当前比较粗暴，其他的非图输出节点统一刷一下
      if (node->GetType() == "Output") {
        continue;
      }
      for (auto output : node->outputs()) {
        output->mem.tensor_id = tensorID++;
        output->mem.alloc_type = ge::AllocType::ALLOC_TYPE_QUEUE;
        output->mem.hardware = ge::MemHardware::MEM_HARDWARE_UB;
        output->mem.position = ge::Position::POSITION_VECOUT;
        output->buf.id = ge::ID_NONE;
        //        output->que.id = queID++;
        output->que.depth = 1;
        output->que.buf_num = 1;
        output->opt.ref_tensor = ge::ID_NONE;
        output->opt.merge_scope = ge::ID_NONE;
      }
    }
  }

  // 这个实现了que id的编排复用，que的复用应该是个优化算法逻辑
  if constexpr (TILING_ENUM == 0) {
    int x1Que = queID++;
    int x2Que = queID++;
    int biasQue = queID++;
    int gammaQue = queID++;
    int betaQue = queID++;
    int meanQue = queID++;
    int rstdQue = queID++;
    int yQue = queID++;
    int xQue = queID++;
    int x32Queue = queID++;
    auto x1Local = graph.FindNode("x1Local");
    x1Local->outputs[0].que.id = x1Que;
    auto x2Local = graph.FindNode("x2Local");
    x2Local->outputs[0].que.id = x2Que;
    auto biasLocal = graph.FindNode("biasLocal");
    biasLocal->outputs[0].que.id = biasQue;
    auto mean = graph.FindNode("mean");
    mean->outputs[0].que.id = meanQue;
    mean->outputs[1].que.id = xQue;
    mean->outputs[2].que.id = x32Queue;
    auto rstd = graph.FindNode("rstd");
    rstd->outputs[0].que.id = yQue;
    rstd->outputs[1].que.id = rstdQue;
    auto betaLocal = graph.FindNode("betaLocal");
    betaLocal->outputs[0].que.id = betaQue;
    auto gammaLocal = graph.FindNode("gammaLocal");
    gammaLocal->outputs[0].que.id = gammaQue;
    auto y = graph.FindNode("y");
    y->outputs[0].que.id = yQue;
  } else if constexpr (TILING_ENUM == 10) {
    int x1Que = queID++;
    int x2Que = queID++;
    int biasQue = queID++;
    int xQue = queID++;
    int yQue = queID++;
    int betaQue = queID++;
    int gammaQue = queID++;
    int meanQue = queID++;
    int rstdQue = queID++;

    auto x1Local = graph.FindNode("x1Local");
    x1Local->outputs[0].que.id = x1Que;
    auto x2Local = graph.FindNode("x2Local");
    x2Local->outputs[0].que.id = x2Que;
    auto biasLocal = graph.FindNode("biasLocal");
    biasLocal->outputs[0].que.id = biasQue;
    auto mean = graph.FindNode("mean");
    mean->outputs[0].que.id = meanQue;
    mean->outputs[1].que.id = xQue;
    mean->outputs[2].que.id = yQue;
    auto rstd = graph.FindNode("rstd");
    rstd->outputs[0].que.id = yQue;
    rstd->outputs[1].que.id = rstdQue;
    auto betaLocal = graph.FindNode("betaLocal");
    betaLocal->outputs[0].que.id = betaQue;
    auto gammaLocal = graph.FindNode("gammaLocal");
    gammaLocal->outputs[0].que.id = gammaQue;
    auto y = graph.FindNode("y");
    y->outputs[0].que.id = yQue;
  } else if constexpr (TILING_ENUM == 50) {
    int x1Que = queID++;
    int x2Que = queID++;
    int biasQue = queID++;
    int xQue = queID++;
    int yQue = queID++;
    int x32Que = queID++;
    int vQue = queID++;
    int meanQue = queID++;
    int rstdQue = queID++;
    auto x1Local = graph.FindNode("x1Local");
    x1Local->outputs[0].que.id = x1Que;
    auto x2Local = graph.FindNode("x2Local");
    x2Local->outputs[0].que.id = x2Que;
    auto biasLocal = graph.FindNode("biasLocal");
    biasLocal->outputs[0].que.id = biasQue;
    auto part1 = graph.FindNode("part1");
    part1->outputs[0].que.id = xQue;
    part1->outputs[1].que.id = x32Que;
    part1->outputs[2].que.id = yQue;
    part1->outputs[3].que.id = vQue;
    auto part1Final = graph.FindNode("part1Final");
    part1Final->outputs[0].que.id = meanQue;
    part1Final->outputs[1].que.id = rstdQue;
    auto x32 = graph.FindNode("x32");
    x32->outputs[0].que.id = vQue;
    auto betaLocal = graph.FindNode("betaLocal");
    betaLocal->outputs[0U].que.id = x2Local->outputs[0U].que.id;
    auto gammaLocal = graph.FindNode("gammaLocal");
    gammaLocal->outputs[0].que.id = biasLocal->outputs[0].que.id;
    auto y = graph.FindNode("y");
    y->outputs[0].que.id = yQue;
  }
}


/*
for aBO
  for aBIO
    for aBII
      for r
        load x1
        load x2
        load bias
        CalcMean
        CalcRstd
        Store X
        Store mean
        Load beta
        Load gamma
        CalcRstd
        Store rstd
        CalcY
        Store y
*/
void Add_Layer_Norm_Normal_BeforeAutofuseNewCg(AscGraph &graph, bool bias_broad_cast = false) {
  auto ONE = CreateExpr(1);
  auto ZERO = CreateExpr(0);
  // 定义轴的大小
  auto A = ge::expression::Expression::CreateExpression("A");
  auto R = ge::expression::Expression::CreateExpression("R");
  auto BL = ge::expression::Expression::CreateExpression(8, "BL");
  // 定义轴
  auto a = graph.CreateAxis("A", A);
  auto r = graph.CreateAxis("R", R);
  auto bl = graph.CreateAxis("BL", BL);
  // 切分轴
  auto [aBO, aBI] = graph.BlockSplit(a.id, "nbo", "nbi");      // AB Ab
  auto [aBIO, aBII] = graph.TileSplit(aBI->id, "nio", "nii");  // AbT Abt
  aBI->align = 1;
  aBII->align = 1;
  // 是否需要输出x
  graph.CreateOptionalAtt("additional_output", 1, 1, 1);
  // 创建输入节点
  auto x1 = graph.CreateContiguousData("x1", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});
  auto x2 = graph.CreateContiguousData("x2", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});
  auto gamma = graph.CreateContiguousData("gamma", ge::DT_FLOAT16, {r});
  auto beta = graph.CreateContiguousData("beta", ge::DT_FLOAT16, {r});
  auto bias = bias_broad_cast ? graph.CreateContiguousData("bias", ge::DT_FLOAT16, {r})
                              : graph.CreateContiguousData("bias", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});
  auto one = TbufData("one", graph, ge::DT_FLOAT, {bl.id}, {BL}, {ONE});
  // 构建schedule图
  LOOP(*aBO) {
    LOOP(*aBIO) {
      auto x1Local = Load("x1Local", x1).TQue(Position::POSITION_VECIN, 1, 1);
      auto x2Local = Load("x2Local", x2).TQue(Position::POSITION_VECIN, 1, 1);
      auto biasLocal = Load("biasLocal", bias).TQue(Position::POSITION_VECIN, 1, 1);
      auto [mean, xOut, xFp32] = CalcMean("mean", x1Local, x2Local, biasLocal, r.id);
      mean.TQue(Position::POSITION_VECOUT, 1, 1);
      xOut.TQue(Position::POSITION_VECOUT, 1, 1);
      xFp32.TQue(Position::POSITION_VECOUT, 1, 1);
      auto mean_out = Store("mean_out", mean);
      auto x_out = Store("x_out", xOut);
      auto [xSubMean, rtsd] = CalcRstd("rstd", xFp32, mean, one);
      xSubMean.TQue(Position::POSITION_VECOUT, 1, 1);
      rtsd.TQue(Position::POSITION_VECOUT, 1, 1);
      auto rstd_out = Store("rstd_out", rtsd);
      auto betaLocal = Load("betaLocal", beta).TQue(Position::POSITION_VECIN, 1, 1);
      auto gammaLocal = Load("gammaLocal", gamma).TQue(Position::POSITION_VECIN, 1, 1);
      auto y = CalcY("y", xSubMean, betaLocal, gammaLocal, rtsd).Use(xSubMean);
      auto y_out = Store("y_out", y);
      // 图的输出
      auto buf1 = Output("buf1", x_out);
      auto buf2 = Output("buf2", mean_out);
      auto buf3 = Output("buf3", rstd_out);
      auto buf = Output("buf", y_out);
    }
  }
}

/*
for aBO
  for aBI
    for rO
      for rI
        load x1
        load x2
        load bias
        CalcMean
        Store X
        Load beta
        Load gamma
        CalcRstd
        Store mean
        Store rstd
        CalcY
        Store y
*/
void Add_Layer_Norm_Slice_BeforeAutofuseNewCg(AscGraph &graph, bool bias_broad_cast = false) {
  auto ONE = CreateExpr(1);
  auto ZERO = CreateExpr(0);
  // 定义轴的大小
  auto A = ge::expression::Expression::CreateExpression("A");
  auto R = ge::expression::Expression::CreateExpression("R");
  // 定义轴
  auto a = graph.CreateAxis("A", A);
  auto r = graph.CreateAxis("R", R);
  // 轴变化
  auto [aBO, aBI] = graph.BlockSplit(a.id, "sbo", "sbi");
  auto [rO, rI] = graph.TileSplit(r.id, "sio", "sii");
  aBI->align = 1;
  rI->align = 16;
  // 是否需要输出x
  graph.CreateOptionalAtt("additional_output", 1, 1, 1);
  auto x1 = graph.CreateContiguousData("x1", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});
  auto x2 = graph.CreateContiguousData("x2", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});
  auto gamma = graph.CreateContiguousData("gamma", ge::DT_FLOAT16, {r});
  auto beta = graph.CreateContiguousData("beta", ge::DT_FLOAT16, {r});
  auto bias = bias_broad_cast ? graph.CreateContiguousData("bias", ge::DT_FLOAT16, {r})
                              : graph.CreateContiguousData("bias", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});

  LOOP(*aBO) {
    LOOP(*aBI) {
      VectorizedOutTensor xFp32({rO->id, rI->id});
      VectorizedOutTensor xSubMean({rO->id, rI->id});
      VectorizedOutTensor betaLocal({rO->id, rI->id});
      VectorizedOutTensor gammaLocal({rO->id, rI->id});
      VectorizedOutTensor y({rO->id, rI->id});
      LOOP(*rO) {
        auto x1Local = Load("x1Local", x1).TQue(Position::POSITION_VECIN, 1, 1);
        auto x2Local = Load("x2Local", x2).TQue(Position::POSITION_VECIN, 1, 1);
        auto biasLocal = Load("biasLocal", bias).TQue(Position::POSITION_VECIN, 1, 1);
        auto [mean, xOut, xFp32_tmp] = CalcMeanSlice("mean", x1Local, x2Local, biasLocal, rI->id);
        xFp32 = std::move(xFp32_tmp);
        mean.TQue(Position::POSITION_VECOUT, 1, 1);
        xOut.TQue(Position::POSITION_VECOUT, 1, 1);
        static_cast<AscOpOutput>(xFp32).TQue(Position::POSITION_VECOUT, 1, 1);
        auto mean_out = Store("mean_out", mean);
        auto x_out = Store("x_out", xOut);
        auto [xSubMean_tmp, rtsd] = CalcRstdSlice("rstd", static_cast<AscOpOutput>(xFp32), mean);
        xSubMean = std::move(xSubMean_tmp);
        static_cast<AscOpOutput>(xSubMean).Use(static_cast<AscOpOutput>(xFp32));
        rtsd.TQue(Position::POSITION_VECOUT, 1, 1);
        auto rstd_out = Store("rstd_out", rtsd);
        betaLocal = static_cast<AscOpOutput &&>(Load("betaLocal", beta).TQue(Position::POSITION_VECIN, 1, 1));
        gammaLocal = static_cast<AscOpOutput &&>(Load("gammaLocal", gamma).TQue(Position::POSITION_VECIN, 1, 1));
        y = static_cast<AscOpOutput &&>(CalcY("y", static_cast<AscOpOutput>(xSubMean),
                                              static_cast<AscOpOutput>(betaLocal), static_cast<AscOpOutput>(gammaLocal),
                                              rtsd)
                                            .Use(static_cast<AscOpOutput>(xSubMean)));
        auto y_out = Store("y_out", static_cast<AscOpOutput>(y));
        // 图的输出
        auto buf1 = Output("buf1", x_out);
        auto buf2 = Output("buf2", mean_out);
        auto buf3 = Output("buf3", rstd_out);
        auto buf = Output("buf", y_out);
      }
    }
  }
}

/*
for aBO
  for aBI
    for rO
      for rI
        load x1
        load x2
        load bias
        CalcMean
        Store X
        Load beta
        Load gamma
        CalcRstd
        Store mean
        Store rstd
        CalcY
        Store y
*/
void Add_Layer_Norm_Welford_BeforeAutofuseNewCg(AscGraph &graph, bool bias_broad_cast = false) {
  auto ONE = CreateExpr(1);
  auto ZERO = CreateExpr(0);
  // 定义轴的大小
  auto A = ge::expression::Expression::CreateExpression("A");
  auto R = ge::expression::Expression::CreateExpression("R");
  // 定义轴
  auto a = graph.CreateAxis("A", A);
  auto r = graph.CreateAxis("R", R);
  // 轴变化
  auto [aBO, aBI] = graph.BlockSplit(a.id, "wbo", "wbi");
  auto [rO, rI] = graph.TileSplit(r.id, "wio", "wii");
  aBI->align = 1;
  rI->align = 1;
  // 是否需要输出x
  graph.CreateOptionalAtt("additional_output", 1, 1, 1);
  auto x1 = graph.CreateContiguousData("x1", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});
  auto x2 = graph.CreateContiguousData("x2", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});
  auto gamma = graph.CreateContiguousData("gamma", ge::DT_FLOAT16, {r});
  auto beta = graph.CreateContiguousData("beta", ge::DT_FLOAT16, {r});
  auto bias = bias_broad_cast ? graph.CreateContiguousData("bias", ge::DT_FLOAT16, {r})
                              : graph.CreateContiguousData("bias", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});

  LOOP(*aBO) {
    VectorizedOutTensor workspace({aBI->id, rO->id, rI->id});
    LOOP(*aBI) {
      LOOP(*rO) {
        auto x1Local = Load("x1Local", x1).TQue(Position::POSITION_VECIN, 1, 1);
        auto x2Local = Load("x2Local", x2).TQue(Position::POSITION_VECIN, 1, 1);
        auto biasLocal = Load("biasLocal", bias).TQue(Position::POSITION_VECIN, 1, 1);
        auto [xOut, xFp32, m, v] = VFWelfordPart1Update("part1", x1Local, x2Local, biasLocal);
        xOut.TQue(Position::POSITION_VECOUT, 1, 1);
        xFp32.TQue(Position::POSITION_VECOUT, 1, 1);
        m.TQue(Position::POSITION_VECOUT, 1, 1);
        v.TQue(Position::POSITION_VECOUT, 1, 1);
        auto x_out = Store("x_out", xOut);
        auto x_fp32 = WorkspaceWithInput("x_fp32_workspace", Store("x_fp32_out", xFp32));
        workspace = std::move(x_fp32);

        auto [mean, rtsd] = VFWelfordPart1Finalize("part1Final", m, v, rI->id, rI->id);
        mean.TQue(Position::POSITION_VECOUT, 1, 1);
        rtsd.TQue(Position::POSITION_VECOUT, 1, 1);
        auto mean_out = Store("mean_out", mean);
        auto rstd_out = Store("rstd_out", rtsd);
        auto x32 = Load("x32", static_cast<AscOpOutput>(workspace)).Use(v);
        auto betaLocal = Load("betaLocal", beta).Use(x2Local);
        auto gammaLocal = Load("gammaLocal", gamma).Use(biasLocal);
        auto y = VFCalcYWelford("y", x32, betaLocal, gammaLocal).Use(m);
        auto y_out = Store("y_out", y);
        // 图的输出
        auto buf1 = Output("buf1", x_out);
        auto buf2 = Output("buf2", mean_out);
        auto buf3 = Output("buf3", rstd_out);
        auto buf = Output("buf", y_out);
      }
    }
  }
}


}
}  // namespace ge

#endif
