# GetReliedOnResourceKeys<a name="ZH-CN_TOPIC_0000002531200351"></a>

## 头文件<a name="section1194194162918"></a>

\#include <graph/inference\_context.h\>

## 功能说明<a name="zh-cn_topic_0000001265244734_section5719164819393"></a>

一般由框架调用。

在结束读类型算子的推导后，可以调用该接口获取依赖的资源标识。

## 函数原型<a name="zh-cn_topic_0000001265244734_section129319456392"></a>

```
const std::set<ge::AscendString>& GetReliedOnResourceKeys() const
```

## 参数说明<a name="zh-cn_topic_0000001265244734_section1618815223918"></a>

无。

## 返回值<a name="zh-cn_topic_0000001265244734_section12573195503920"></a>

依赖的资源标识集合。

## 约束说明<a name="zh-cn_topic_0000001265244734_section1286618413401"></a>

无。

