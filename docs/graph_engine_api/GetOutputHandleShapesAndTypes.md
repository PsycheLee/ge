# GetOutputHandleShapesAndTypes<a name="ZH-CN_TOPIC_0000002531200347"></a>

## 头文件<a name="section1194194162918"></a>

\#include <graph/inference\_context.h\>

## 功能说明<a name="zh-cn_topic_0000001312724797_section5719164819393"></a>

在推理上下文中，获取算子输出句柄的[ShapeAndType](ShapeAndType.md)。

## 函数原型<a name="zh-cn_topic_0000001312724797_section129319456392"></a>

```
const std::vector<std::vector<ShapeAndType>> &GetOutputHandleShapesAndTypes() const
```

## 参数说明<a name="zh-cn_topic_0000001312724797_section1618815223918"></a>

无。

## 返回值<a name="zh-cn_topic_0000001312724797_section12573195503920"></a>

算子输出句柄的[ShapeAndType](ShapeAndType.md)。

## 异常处理<a name="zh-cn_topic_0000001312724797_section66861205403"></a>

无。

## 约束说明<a name="zh-cn_topic_0000001312724797_section1286618413401"></a>

无。

