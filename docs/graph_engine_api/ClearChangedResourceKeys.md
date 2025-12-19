# ClearChangedResourceKeys<a name="ZH-CN_TOPIC_0000002499360456"></a>

## 头文件<a name="section1194194162918"></a>

\#include <graph/inference\_context.h\>

## 功能说明<a name="zh-cn_topic_0000001265244726_section5719164819393"></a>

一般由框架调用。

当变化了的资源触发重新推导之后，需要调用该接口清除inference\_context中保存的变化了的资源标识。

## 函数原型<a name="zh-cn_topic_0000001265244726_section129319456392"></a>

```
void ClearChangedResourceKeys()
```

## 参数说明<a name="zh-cn_topic_0000001265244726_section1618815223918"></a>

无。

## 返回值<a name="zh-cn_topic_0000001265244726_section12573195503920"></a>

无。

## 约束说明<a name="zh-cn_topic_0000001265244726_section1286618413401"></a>

无。

