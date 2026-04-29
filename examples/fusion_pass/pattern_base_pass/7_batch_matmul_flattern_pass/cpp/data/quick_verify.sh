#!/bin/bash

export LD_LIBRARY_PATH=/mnt/workspace/gitCode/cann/ge/examples/fusion_pass/pattern_base_pass/7_batch_matmul_flattern_pass/cpp/build/es_output/lib64:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/home/developer/Ascend/cann-9.0.0/aarch64-linux/lib64:$LD_LIBRARY_PATH

# 默认参数
BATCH=${1:-32}
M=${2:-64}
K=${3:-512}
N=${4:-256}
TEST_ROUNDS=${5:-3}

echo "========================================"
echo "BatchMatMul融合Pass快速验证"
echo "========================================"
echo ""
echo "【测试配置】"
echo "  Shape: batch=$BATCH, m=$M, k=$K, n=$N"
echo "  batch×m=$((BATCH * M))"
echo "  测试轮数: $TEST_ROUNDS轮"
echo "  每轮执行: 预热50次 + 测试1000次"
echo ""
echo "【重要提示】"
echo "  ⚠️ 性能波动极大（30%~33%），无法保证收益"
echo "  ⚠️ 建议多次测试，观察波动范围"
echo "  ⚠️ 结果仅供参考，不可作为可靠依据"
echo ""

# 生成ONNX模型
echo "========================================"
echo "步骤1：生成ONNX模型"
echo "========================================"

python3 << PYTHON
from onnx import helper, TensorProto
import onnx

batch=$BATCH; m=$M; k=$K; n=$N
x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [batch, m, k])
w = helper.make_tensor_value_info('w', TensorProto.FLOAT, [k, n])
y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [batch, m, n])

matmul_node = helper.make_node('MatMul', inputs=['x', 'w'], outputs=['y'], name='batch_matmul')
graph = helper.make_graph([matmul_node], 'BatchMatMulModel', [x, w], [y])
model = helper.make_model(graph, producer_name='quick_verify')
model.opset_import[0].version = 11

onnx.checker.check_model(model)
onnx.save(model, 'model.onnx')
print(f"✓ ONNX模型已生成: x=[{batch},{m},{k}], w=[{k},{n}], y=[{batch},{m},{n}]")
print(f"  总计算量: {batch * m * k * n * 2 / 1e9:.2f} GFLOPs")
PYTHON

echo ""
echo "========================================"
echo "步骤2：编译OM模型"
echo "========================================"

rm -f *.om

echo "  禁用融合..."
export BATCH_MATMUL_FUSION_ENABLE=0
atc --model=model.onnx --framework=5 --output=model_no_fusion --soc_version=Ascend910B3 2>&1 | tail -1

echo "  启用融合..."
export BATCH_MATMUL_FUSION_ENABLE=1
atc --model=model.onnx --framework=5 --output=model_with_fusion --soc_version=Ascend910B3 2>&1 | tail -1

echo ""
echo "========================================"
echo "步骤3：运行性能测试（$TEST_ROUNDS轮）"
echo "========================================"
echo ""

results_file="/tmp/quick_verify_results.txt"
echo "" > $results_file

for round in $(seq 1 $TEST_ROUNDS); do
    echo "【第${round}轮测试】"
    
    rm -rf profiling_result
    msprof --output=profiling_result ./benchmark_model > /dev/null 2>&1
    
    csv_file=$(find profiling_result -name "op_summary_*.csv" | head -1)
    
    if [ -f "$csv_file" ]; then
        batch_matmul=$(awk -F',' 'NR>1 && $2=="1" && $6=="BatchMatMulV2" {sum+=$10} END {print sum}' "$csv_file")
        matmul=$(awk -F',' 'NR>1 && $2=="2" && $6=="MatMul" {sum+=$10} END {print sum}' "$csv_file")
        
        if [ -n "$batch_matmul" ] && [ -n "$matmul" ]; then
            python3 << PYTHON
bm=$batch_matmul; m=$matmul; round=$round
speedup = (bm - m) / bm * 100
print(f"  ✓ BatchMatMulV2={bm:.2f}us")
print(f"  ✓ MatMul={m:.2f}us")
print(f"  ✓ 性能差异={speedup:+.2f}%")

with open('/tmp/quick_verify_results.txt', 'a') as f:
    f.write(f"{round}:{bm:.2f}:{m:.2f}:{speedup:.2f}\n")
PYTHON
        else
            echo "  ✗ 数据解析失败"
        fi
    else
        echo "  ✗ profiling数据未生成"
    fi
    
    rm -rf profiling_result
    echo ""
done

echo "========================================"
echo "步骤4：性能对比总结"
echo "========================================"
echo ""

if [ -f "$results_file" ]; then
    python3 << PYTHON
import numpy as np

# 读取结果
results = []
with open('/tmp/quick_verify_results.txt', 'r') as f:
    for line in f:
        parts = line.strip().split(':')
        if len(parts) >= 4:
            results.append({
                'round': int(parts[0]),
                'bm': float(parts[1]),
                'matmul': float(parts[2]),
                'speedup': float(parts[3])
            })

if len(results) > 0:
    print("【完整对比表】")
    print()
    print("| 轮次 | BatchMatMulV2 | MatMul | 性能差异 |")
    print("|------|---------------|--------|---------|")
    
    for r in results:
        print(f"| 第{r['round']}轮 | {r['bm']:.2f}us | {r['matmul']:.2f}us | **{r['speedup']:+.2f}%** |")
    
    print()
    
    # 统计分析
    speedups = [r['speedup'] for r in results]
    avg = np.mean(speedups)
    std = np.std(speedups)
    min_s = np.min(speedups)
    max_s = np.max(speedups)
    range_s = max_s - min_s
    
    print("【统计分析】")
    print(f"  平均性能差异: {avg:+.2f}%")
    print(f"  标准差: {std:.2f}%")
    print(f"  波动范围: {min_s:+.2f}% ~ {max_s:+.2f}%（相差{range_s:.2f}%）")
    print()
    
    # 趋势判断
    all_positive = all([s > 0 for s in speedups])
    all_negative = all([s < 0 for s in speedups])
    
    if all_positive:
        print("  趋势: 一致（全正收益）✓")
        print("  建议: 可考虑启用Pass")
    elif all_negative:
        print("  趨势: 一致（全负收益）✓")
        print("  建议: 不推荐启用Pass")
    else:
        positive_count = sum([1 for s in speedups if s > 0])
        negative_count = sum([1 for s in speedups if s < 0])
        print(f"  趋势: 不一致（{positive_count}轮正收益，{negative_count}轮负收益）✗")
        print(f"  建议: 波动极大，不推荐启用Pass")
    
    print()
    
    # 波动警告
    if range_s > 20:
        print("  ⚠️⚠️⚠️⚠️⚠️⚠️⚠️⚠️⚠️ **波动极大（>20%）**")
        print("  ⚠️ 性能结果不可靠，仅供参考")
        print("  ⚠️ 建议增加测试轮数（如10轮）观察波动")
    elif range_s > 10:
        print("  ⚠️⚠️⚠️⚠️⚠️ **波动较大（>10%）**")
        print("  ⚠️ 性能结果不稳定，需谨慎判断")
    else:
        print("  ✓ 波动较小（<10%）")
        print("  ✓ 性能结果相对稳定")
PYTHON
fi

rm -f /tmp/quick_verify_results.txt

rm -f *.om *.onnx

