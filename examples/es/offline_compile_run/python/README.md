# 样例使用指导

## 1、功能描述
本样例演示 GE Python 离线图编译执行的完整两阶段流程：

1. 使用 `aclgrph_build_initialize`、`aclgrph_build_model`、`aclgrph_save_model` 将 ES 构建出的 `Graph` 编译为 `om` 离线模型。
2. 使用 pyACL 的 `acl.mdl.load_from_file`、`acl.mdl.execute`、`acl.mdl.unload` 加载并执行上一步生成的 `om` 模型。

样例图为一个简单的二维 `Add` 图，输入为两个 `2x3` 的 `float32` Tensor，输出为逐元素相加结果。

## 2、目录结构
```text
python/
├── src/
│   ├── build_add_model.py   # 第一步：构图并编译生成 om
│   ├── common.py            # 构图与样例输入公共逻辑
│   └── run_add_model.py     # 第二步：使用 acl.mdl 执行 om
├── CMakeLists.txt           # 生成 ES Python 算子包
├── README.md                # README 文件
└── run_sample.sh            # 执行脚本
```

## 3、使用方法
### 3.1、准备 CANN 包
- 按照 [环境准备](../../../../docs/build.md#2-安装软件包) 正确安装 `toolkit` 和 `ops` 包。
- 设置环境变量，假设安装路径为 `/usr/local/Ascend/cann`：
```bash
source /usr/local/Ascend/cann/set_env.sh
```

### 3.2、准备 Python 环境
- 需要 `python3` 能导入 `acl`（pyACL）。
- 需要 `python3` 能导入当前仓构建出的 `ge-py`，并能通过 `ge.aclgrph` 导入以下新接口：
  - `aclgrph_build_model`
  - `aclgrph_save_model`
  - `aclgrph_bundle_build_model`
  - `aclgrph_bundle_save_model`

如果环境中导入的是 CANN 自带旧版 `ge`，脚本会直接报错并提示先安装当前仓构建出来的 `ge_py-*.whl`。

### 3.3、执行样例
离线编译在无卡场景下通常需要显式指定目标芯片版本，样例通过环境变量 `GE_IR_SOC_VERSION` 传入：

```bash
export GE_IR_SOC_VERSION=Ascend910B1
bash run_sample.sh -t sample_and_run_python
```

也可以拆开执行两个步骤：

```bash
export GE_IR_SOC_VERSION=Ascend910B1
bash run_sample.sh -t build_model
bash run_sample.sh -t run_infer
```

默认生成的离线模型路径为：

```text
build/offline_add.om
```

运行成功后会看到：

```text
[Success] Offline model generated: .../build/offline_add.om
[Info] Output[0]:
[[11. 22. 33.]
 [44. 55. 66.]]
[Success] ACL inference result matches expectation.
```

### 3.4、可选环境变量
- `GE_IR_SOC_VERSION`
  - 第一步离线编译使用的 `ge.socVersion`。
- `ACL_DEVICE_ID`
  - 第二步 ACL 推理使用的 Device ID，默认值为 `0`。
- `OFFLINE_MODEL_PATH`
  - 自定义生成和执行的 `om` 文件路径。

## 4、说明
- 第一步流程参考官方文档“[编译Graph生成om离线模型](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta1/graph/graphdevg/atlasag_25_0030.html)”。
- 第二步 ACL 模型执行流程遵循 pyACL 基础推理示例：准备输入/输出 dataset、执行 `acl.mdl.execute`、再将 Device 输出拷回 Host 侧处理。
- Python 封装中 `aclgrph_save_model` / `aclgrph_bundle_save_model` 成功时返回 `None`，失败抛出异常。
