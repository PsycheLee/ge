#!/bin/bash

echo "Start running custom es api sample"

set +u
if [[ -z "${ASCEND_HOME_PATH}" ]]; then
  echo -e "[ERROR] 环境变量ASCEND_HOME_PATH 未配置" >&2
  echo -e "[ERROR] 请先执行: source \${install_path}/cann/bin/setenv.bash  " >&2
  exit 1
fi

BUILD_DIR="build"
if [[ -d "${BUILD_DIR}" ]]; then
  echo "[Info] 创建构建目录 ${BUILD_DIR}"gen_esb
  mkdir -p "${BUILD_DIR}"
fi

echo "[Info] 开始准备并编译目标: sample"
echo "[Info] 重新生成 CMake 构建文件并开始编译 sample"
cmake -S . -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" --target sample -j"$(nproc)"

echo "[Info] 运行 ${BUILD_DIR}/sample"
if [[ -x "${BUILD_DIR}/sample" ]]; then
  ./${BUILD_DIR}/sample
  echo "[Success] sample 执行成功，pbtxt dump 已生成在当前目录。该文件以 ge_onnx_ 开头，可以在 netron 中打开显示"
else
  echo "ERROR: 找不到或不可执行 ${BUILD_DIR}/sample" >&2
  exit 1
fi