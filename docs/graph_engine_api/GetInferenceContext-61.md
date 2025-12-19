# GetInferenceContext<a name="ZH-CN_TOPIC_0000002531200365"></a>

## 头文件和库文件<a name="section094612611340"></a>

-   头文件：\#include <graph/operator.h\>
-   库文件：libgraph.so

## 功能说明<a name="section35329809"></a>

获取当前算子传递infershape推导所需要的关联信息，比如前面算子的shape和DataType信息。

## 函数原型<a name="section1159353517563"></a>

```
InferenceContextPtr GetInferenceContext() const
```

## 参数说明<a name="section49532829"></a>

无。

## 返回值<a name="section43142284"></a>

返回当前operator的推理上下文。

InferenceContextPtr是指向InferenceContext类的指针的别名：

```
using InferenceContextPtr = std::shared_ptr<InferenceContext>;
```

## 异常处理<a name="section52736237"></a>

无。

## 约束说明<a name="section4864091"></a>

无。

