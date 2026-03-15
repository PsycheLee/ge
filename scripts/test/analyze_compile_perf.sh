#!/bin/bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
#
# ATT TilingFunc 编译性能基准采集脚本
#
# 用法：
#   bash scripts/test/analyze_compile_perf.sh [选项]
#
# 选项：
#   --ascend_install_path=PATH    Ascend 安装路径（必须）
#   --build_dir=PATH              att_st 构建产物目录（测试执行后生成 TilingFunc 的目录），默认自动搜索
#   --output_dir=PATH             CSV 报告输出目录，默认 ./compile_perf_result
#   --cases=CASE_NAMES            逗号分隔的用例名（不填则分析 build_dir 下所有 *tiling_func*.cpp）
#   -h, --help                    显示帮助

set -e

# ─────────────────────────────────────────────────
# 参数解析
# ─────────────────────────────────────────────────
ASCEND_PATH=""
BUILD_DIR=""
OUTPUT_DIR="./compile_perf_result"

for arg in "$@"; do
  case "$arg" in
    --ascend_install_path=*) ASCEND_PATH="${arg#*=}" ;;
    --build_dir=*)           BUILD_DIR="${arg#*=}" ;;
    --output_dir=*)          OUTPUT_DIR="${arg#*=}" ;;
    -h|--help)
      grep '^#' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
  esac
done

if [[ -z "$ASCEND_PATH" ]]; then
  echo "[ERROR] --ascend_install_path 必须指定"
  exit 1
fi

MACHINE=$(uname -m)   # x86_64 or aarch64

# ─────────────────────────────────────────────────
# 自动搜索 build_dir（att_st 测试的工作目录）
# ─────────────────────────────────────────────────
if [[ -z "$BUILD_DIR" ]]; then
  # att_st 默认运行在 CMake build 目录下，测试用例将文件写在 cwd
  # 通常在 build/x86_64/ 或 build/test 目录下
  CANDIDATE=$(find . -name "CompilePerfG2C5R2*tiling_func*.cpp" 2>/dev/null | head -1)
  if [[ -n "$CANDIDATE" ]]; then
    BUILD_DIR=$(dirname "$CANDIDATE")
    echo "[INFO] 自动检测 build_dir: $BUILD_DIR"
  else
    echo "[WARN] 未找到生成的 tiling_func cpp 文件，请先运行 att_st 测试："
    echo "       bash scripts/test/run_autofuse_test.sh --ascend_install_path=$ASCEND_PATH -s -m att"
    echo "       或通过 --build_dir=PATH 手动指定"
    BUILD_DIR="."
  fi
fi

mkdir -p "$OUTPUT_DIR"
REPORT_CSV="$OUTPUT_DIR/compile_perf_$(date +%Y%m%d_%H%M%S).csv"
FTIME_DIR="$OUTPUT_DIR/ftime_reports"
mkdir -p "$FTIME_DIR"

# ─────────────────────────────────────────────────
# 公共编译 include 标志（与 asc_codegen_compile.py 一致）
# ─────────────────────────────────────────────────
INC_FLAGS="-I${ASCEND_PATH}/include \
  -I${ASCEND_PATH}/include/base \
  -I${ASCEND_PATH}/include/experiment \
  -I${ASCEND_PATH}/${MACHINE}-linux/include \
  -I${ASCEND_PATH}/${MACHINE}-linux/ascendc/include/highlevel_api/tiling/platform \
  -I${ASCEND_PATH}/${MACHINE}-linux/ascendc/include/highlevel_api \
  -I${BUILD_DIR}"

# 公共编译标志（不含优化级别）
BASE_FLAGS="-std=c++17 -fno-common -Wextra -Wfloat-equal -fvisibility=default -DLOG_CPP \
  -ffile-prefix-map=${BUILD_DIR}/="

# ─────────────────────────────────────────────────
# 工具函数：编译单文件并采集指标
# 参数：$1=cpp文件路径, $2=opt_level(-O0/-O2), $3=标签前缀
# 输出变量：RESULT_COMPILE_MS, RESULT_PREPROC_LINES
# ─────────────────────────────────────────────────
compile_single_file() {
  local cpp_file="$1"
  local opt_level="$2"
  local label="$3"
  local base_name
  base_name=$(basename "$cpp_file" .cpp)
  local ftime_out="$FTIME_DIR/${base_name}_${opt_level}.txt"

  # 推断 op_name_tiling_data.h 并用 -include 强制先包含（解决 TilingHead 中 AutofuseTilingData 前向依赖问题）
  # 文件命名规范：op_name_XXX_tiling_func.cpp → op_name_tiling_data.h
  local FORCE_INCLUDE_FLAGS=""
  local tiling_data_h
  # 从文件名提取 op_name（去掉最后两个下划线分隔的 token：XXX_tiling_func）
  local fname_noext
  fname_noext=$(basename "$cpp_file" .cpp)
  # op_name 是第一个下划线段落序列，tiling_data.h 的名字格式为 OpName_tiling_data.h
  # 方法：在 BUILD_DIR 里查找 *_tiling_data.h，匹配 cpp 文件名前缀
  local dir_of_cpp
  dir_of_cpp=$(dirname "$cpp_file")
  for tiling_data_h in "$dir_of_cpp"/*_tiling_data.h "$BUILD_DIR"/*_tiling_data.h; do
    [[ -f "$tiling_data_h" ]] || continue
    local td_base
    td_base=$(basename "$tiling_data_h" _tiling_data.h)
    # 检查 cpp 文件名是否以该 op_name 开头
    if [[ "$fname_noext" == "${td_base}_"* ]]; then
      FORCE_INCLUDE_FLAGS="-include $tiling_data_h"
      break
    fi
  done

  # 1. 预处理展开行数
  local preproc_lines
  preproc_lines=$(g++ $opt_level $BASE_FLAGS $INC_FLAGS $FORCE_INCLUDE_FLAGS -E "$cpp_file" 2>/dev/null | wc -l || echo 0)

  # 2. 编译并采集 ftime-report + 总耗时
  local t_start t_end compile_ms
  t_start=$(date +%s%N)
  g++ $opt_level $BASE_FLAGS $INC_FLAGS $FORCE_INCLUDE_FLAGS -ftime-report -c "$cpp_file" -o /dev/null \
    2>"$ftime_out" || true
  t_end=$(date +%s%N)
  compile_ms=$(( (t_end - t_start) / 1000000 ))

  # 3. 从 ftime-report 中提取关键阶段耗时（单位：秒，取 wall time 列，保留3位小数）
  # gcc -ftime-report 行格式示例：
  # preprocessing : user (pct) sys (pct) wall (pct) GGC kB (pct)
  # TOTAL        : user        sys        wall       GGC kB
  local preproc_sec tpl_sec total_sec
  preproc_sec=$(grep -i "^[[:space:]]*preprocessing[[:space:]]*:" "$ftime_out" 2>/dev/null \
    | head -1 \
    | awk '{cnt=0; for(i=1;i<=NF;i++) if($i ~ /^[0-9]+(\.[0-9]+)?$/){cnt++; if(cnt==3){printf "%.3f", $i; exit}}}' \
    || echo 0)
  tpl_sec=$(grep -i "^[[:space:]]*template instantiation[[:space:]]*:" "$ftime_out" 2>/dev/null \
    | head -1 \
    | awk '{cnt=0; for(i=1;i<=NF;i++) if($i ~ /^[0-9]+(\.[0-9]+)?$/){cnt++; if(cnt==3){printf "%.3f", $i; exit}}}' \
    || echo 0)
  total_sec=$(grep -i "^[[:space:]]*TOTAL[[:space:]]*:" "$ftime_out" 2>/dev/null \
    | tail -1 \
    | awk '{cnt=0; for(i=1;i<=NF;i++) if($i ~ /^[0-9]+(\.[0-9]+)?$/){cnt++; if(cnt==3){printf "%.3f", $i; exit}}}' \
    || echo 0)

  RESULT_COMPILE_MS=$compile_ms
  RESULT_PREPROC_LINES=$preproc_lines
  RESULT_PREPROC_SEC=${preproc_sec:-0}
  RESULT_TPL_SEC=${tpl_sec:-0}
  RESULT_TOTAL_SEC=${total_sec:-0}
}

# ─────────────────────────────────────────────────
# 查找所有 tiling_func cpp 文件
# ─────────────────────────────────────────────────
mapfile -t CPP_FILES < <(find "$BUILD_DIR" -maxdepth 2 -name "*tiling_func*.cpp" 2>/dev/null | sort)

if [[ ${#CPP_FILES[@]} -eq 0 ]]; then
  echo "[ERROR] 在 $BUILD_DIR 下未找到任何 *tiling_func*.cpp 文件"
  echo "        请先运行测试生成文件，参考："
  echo "        bash scripts/test/run_autofuse_test.sh --ascend_install_path=$ASCEND_PATH -s -m att"
  exit 1
fi

echo "[INFO] 找到 ${#CPP_FILES[@]} 个 tiling_func cpp 文件，开始分析..."
echo ""

# ─────────────────────────────────────────────────
# CSV 表头
# ─────────────────────────────────────────────────
echo "file,opt_level,compile_ms,preproc_lines,preproc_sec,tpl_sec,total_ftime_sec" > "$REPORT_CSV"

# ─────────────────────────────────────────────────
# 对每个文件分别以 -O0 和 -O2 编译，采集指标
# ─────────────────────────────────────────────────
for cpp_file in "${CPP_FILES[@]}"; do
  base_name=$(basename "$cpp_file")

  # 判断是否为静态 shape（从文件名或内容简单推断）
  is_static=0
  if grep -q "AutofuseIsStaticShape.*return true" "$cpp_file" 2>/dev/null; then
    is_static=1
  fi

  echo "──────────────────────────────────────────────────────"
  echo "文件: $base_name  (静态shape: $is_static)"

  # 静态 shape 使用 -O0，动态 shape 使用 -O2（与生产一致）
  if [[ $is_static -eq 1 ]]; then
    compile_single_file "$cpp_file" "-O0" "static"
    echo "  [静态 -O0] compile=${RESULT_COMPILE_MS}ms  preproc_lines=${RESULT_PREPROC_LINES}"
    echo "$base_name,-O0,$RESULT_COMPILE_MS,$RESULT_PREPROC_LINES,$RESULT_PREPROC_SEC,$RESULT_TPL_SEC,$RESULT_TOTAL_SEC" >> "$REPORT_CSV"
  else
    compile_single_file "$cpp_file" "-O2" "dynamic"
    echo "  [动态 -O2] compile=${RESULT_COMPILE_MS}ms  preproc_lines=${RESULT_PREPROC_LINES}"
    echo "$base_name,-O2,$RESULT_COMPILE_MS,$RESULT_PREPROC_LINES,$RESULT_PREPROC_SEC,$RESULT_TPL_SEC,$RESULT_TOTAL_SEC" >> "$REPORT_CSV"
  fi

  # 对比另一个优化级别（用于收益评估）
  if [[ $is_static -eq 1 ]]; then
    compile_single_file "$cpp_file" "-O2" "dynamic_ref"
    echo "  [对比 -O2] compile=${RESULT_COMPILE_MS}ms  preproc_lines=${RESULT_PREPROC_LINES}"
    echo "$base_name,-O2(ref),$RESULT_COMPILE_MS,$RESULT_PREPROC_LINES,$RESULT_PREPROC_SEC,$RESULT_TPL_SEC,$RESULT_TOTAL_SEC" >> "$REPORT_CSV"
  else
    compile_single_file "$cpp_file" "-O0" "static_ref"
    echo "  [对比 -O0] compile=${RESULT_COMPILE_MS}ms  preproc_lines=${RESULT_PREPROC_LINES}"
    echo "$base_name,-O0(ref),$RESULT_COMPILE_MS,$RESULT_PREPROC_LINES,$RESULT_PREPROC_SEC,$RESULT_TPL_SEC,$RESULT_TOTAL_SEC" >> "$REPORT_CSV"
  fi
done

# ─────────────────────────────────────────────────
# 头文件展开来源分析（Top 20）
# ─────────────────────────────────────────────────
if [[ ${#CPP_FILES[@]} -gt 0 ]]; then
  FIRST_FILE="${CPP_FILES[0]}"
  HEADER_REPORT="$OUTPUT_DIR/header_include_top20.txt"
  echo ""
  echo "[INFO] 分析头文件展开来源 Top 20（基于: $(basename $FIRST_FILE)）..."
  g++ -O2 $BASE_FLAGS $INC_FLAGS -E -H "$FIRST_FILE" -o /dev/null 2>&1 \
    | grep '^\.' \
    | sed 's/^\.*[[:space:]]*//' \
    | sort | uniq -c | sort -rn | head -20 \
    > "$HEADER_REPORT" 2>&1 || true
  echo "头文件展开 Top 20 已写入: $HEADER_REPORT"
  cat "$HEADER_REPORT"
fi

# ─────────────────────────────────────────────────
# 汇总统计
# ─────────────────────────────────────────────────
echo ""
echo "══════════════════════════════════════════════════════"
echo "[SUMMARY] 编译性能汇总"
echo "══════════════════════════════════════════════════════"

# 计算各优化级别的平均编译时间
awk -F',' 'NR>1 && $2=="-O2" {sum+=$3; cnt++} END {if(cnt>0) printf "  -O2 平均编译时间: %.0f ms (%d 文件)\n", sum/cnt, cnt}' "$REPORT_CSV"
awk -F',' 'NR>1 && $2=="-O0" {sum+=$3; cnt++} END {if(cnt>0) printf "  -O0 平均编译时间: %.0f ms (%d 文件)\n", sum/cnt, cnt}' "$REPORT_CSV"
awk -F',' 'NR>1 && $2=="-O2" {sum+=$4; cnt++} END {if(cnt>0) printf "  -O2 平均预处理行数: %.0f (%d 文件)\n", sum/cnt, cnt}' "$REPORT_CSV"

echo ""
echo "详细报告: $REPORT_CSV"
echo "ftime 详情: $FTIME_DIR/"
echo "══════════════════════════════════════════════════════"
