#include "gen_model_info.h"
#include "ascir_ops.h"
#include "graph/utils/graph_utils.h"
#include "decision_tree/graphs/add_layer_norm/add_layer_norm.h"
namespace ge {
using namespace ascir::cg;
using namespace att;
namespace dt {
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