# ASCIR 图结构模板

图结构根据 ASCIR 的输入数量生成。

## 确定输入数量
在代码库中搜索 `{ascir_name}` 的定义，查看其输入参数个数 N。

## 示例

**单输入（N=1）**：如 Abs, Sqrt, Exp
```mermaid
graph
Data0["Data0 | index:0"] --> Load0
Load0 --> Op["{ascir_name}"]
Op --> Store
Store --> Output0["Output0 | index:0"]
```

**双输入（N=2）**：如 Add, Mul, Div

```mermaid
graph
Data0["Data0 | index:0"] --> Load0
Data1["Data1 | index:1"] --> Load1
Load0 --> Op["{ascir_name}"]
Load1 --> Op
Op --> Store
Store --> Output0["Output0 | index:0"]
```

---

占位符说明：
- `{ascir_name}`: skill 输入参数，ASCIR 名称

