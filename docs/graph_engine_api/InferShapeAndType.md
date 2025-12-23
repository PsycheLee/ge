# InferShapeAndType<a name="ZH-CN_TOPIC_0000002499360464"></a>

## 头文件和库文件<a name="section094612611340"></a>

-   头文件：\#include <graph/operator.h\>
-   库文件：libgraph.so

## 功能说明<a name="section33063388"></a>

推导Operator输出的shape和DataType。

## 函数原型<a name="section12493310124"></a>

```
graphStatus InferShapeAndType()
```

## 参数说明<a name="section29135036"></a>

无。

## 返回值<a name="section60888739"></a>

graphStatus类型：推导成功，返回GRAPH\_SUCCESS，否则，返回GRAPH\_FAILED。

## 异常处理<a name="section11127745"></a>

无。

## 约束说明<a name="section33040847"></a>

无。

