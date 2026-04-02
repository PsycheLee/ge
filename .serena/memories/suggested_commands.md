# 建议常用命令（GE）

## 0) 基础环境
```bash
# 进入仓库
cd /Users/changan/code/ge

# 配置 CANN 环境变量（按实际安装路径调整）
source /usr/local/Ascend/cann/set_env.sh
# 或
source ${install_path}/cann/set_env.sh

# Python 依赖
pip3 install -r requirements.txt
```

## 1) 环境检查
```bash
bash scripts/check_env.sh
```

## 2) 构建
```bash
# 全量构建（默认包含 ge_compiler/ge_executor/dflow）
bash build.sh

# 仅构建指定子包
bash build.sh --ge_compiler
bash build.sh --ge_executor
bash build.sh --dflow

# 常用参数
bash build.sh -j16
bash build.sh --build_type=Debug
bash build.sh --verbose
bash build.sh --asan
bash build.sh --cov
bash build.sh --output_path=<PATH>

# 三方依赖构建
bash build_third_party.sh
```

## 3) 测试（UT/ST）
```bash
# 全量 UT / ST
bash tests/run_test.sh --ut
bash tests/run_test.sh --st

# 指定目标（推荐）
bash tests/run_test.sh --ut=<TARGET>
bash tests/run_test.sh --st=<TARGET>

# 开启覆盖率
bash tests/run_test.sh -c --ut=<TARGET>
bash tests/run_test.sh -c --st=<TARGET>

# 查看帮助与可选 TARGET
bash tests/run_test.sh -h
```

## 4) 格式化 / 格式检查
```bash
# 格式化（默认改动文件）
bash scripts/format/ge_format.sh -c
# 全量格式化
bash scripts/format/ge_format.sh -a

# 检查格式（默认全量）
bash scripts/check_clang_format.sh -a
# 检查改动文件
bash scripts/check_clang_format.sh -c
```

## 5) 一体化开发工具链（scripts/ge.sh）
```bash
cd scripts
./ge.sh -h
./ge.sh env
./ge.sh update
./ge.sh format
./ge.sh build
./ge.sh test
./ge.sh cov
./ge.sh clean
```

## 6) 样例入口（以 ACL ResNet50 为例）
```bash
cd examples/acl/1_sample_resnet50_imagenet_classification/scripts
bash build.sh
bash run.sh
```

## 7) 清理产物
```bash
rm -rf build_ut/ build_st/ output/ build/ build_out/ cov/
```

## 8) Darwin/macOS 常用命令（本地开发）
```bash
git status
git diff
rg "pattern" <path>
rg --files <path>
find . -name "*.cpp"
ls -la
sed -n '1,120p' <file>
```