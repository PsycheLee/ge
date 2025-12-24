# GetValue<a name="ZH-CN_TOPIC_0000002531280391"></a>

## 头文件<a name="section6743111793111"></a>

-   头文件：\#include <graph/attr\_value.h\>
-   库文件：libgraph\_base.so。

## 功能说明<a name="section3729174918713"></a>

获取属性key-value键值对中的value值，并将value值从T类型转换为DT类型。

-   支持将INT类型转换为int64\_t类型
-   支持将FLOAT类型转换为float类型
-   支持将STR类型转换为std::string类型

## 函数原型<a name="section84161445741"></a>

> [!NOTE]说明
>数据类型为string的接口后续版本会废弃，建议使用数据类型为非string的接口。

```
template<typename T, typename DT>
graphStatus GetValue(DT &val) const
graphStatus GetValue(AscendString &val)
```

## 参数说明<a name="zh-cn_topic_0182636394_section63604780"></a>

<a name="zh-cn_topic_0182636394_table47561922"></a>
<table><thead align="left"><tr id="zh-cn_topic_0182636394_row29169897"><th class="cellrowborder" valign="top" width="21.68%" id="mcps1.1.4.1.1"><p id="zh-cn_topic_0182636394_p13951479"><a name="zh-cn_topic_0182636394_p13951479"></a><a name="zh-cn_topic_0182636394_p13951479"></a>参数名</p>
</th>
<th class="cellrowborder" valign="top" width="22.57%" id="mcps1.1.4.1.2"><p id="zh-cn_topic_0182636394_p56327989"><a name="zh-cn_topic_0182636394_p56327989"></a><a name="zh-cn_topic_0182636394_p56327989"></a>输入/输出</p>
</th>
<th class="cellrowborder" valign="top" width="55.75%" id="mcps1.1.4.1.3"><p id="zh-cn_topic_0182636394_p66531170"><a name="zh-cn_topic_0182636394_p66531170"></a><a name="zh-cn_topic_0182636394_p66531170"></a>描述</p>
</th>
</tr>
</thead>
<tbody><tr id="zh-cn_topic_0182636394_row20315681"><td class="cellrowborder" valign="top" width="21.68%" headers="mcps1.1.4.1.1 "><p id="zh-cn_topic_0182636394_p34957489"><a name="zh-cn_topic_0182636394_p34957489"></a><a name="zh-cn_topic_0182636394_p34957489"></a>val</p>
</td>
<td class="cellrowborder" valign="top" width="22.57%" headers="mcps1.1.4.1.2 "><p id="zh-cn_topic_0182636394_p12984378"><a name="zh-cn_topic_0182636394_p12984378"></a><a name="zh-cn_topic_0182636394_p12984378"></a>输出</p>
</td>
<td class="cellrowborder" valign="top" width="55.75%" headers="mcps1.1.4.1.3 "><p id="zh-cn_topic_0182636394_p15921183410"><a name="zh-cn_topic_0182636394_p15921183410"></a><a name="zh-cn_topic_0182636394_p15921183410"></a>DT类型的参数。</p>
</td>
</tr>
</tbody>
</table>

## 返回值<a name="section413535858"></a>

graphStatus类型：数据类型转换成功，返回GRAPH\_SUCCESS， 否则，返回GRAPH\_FAILED。

## 异常处理<a name="section1548781517515"></a>

无。

## 约束说明<a name="section2021419196520"></a>

无。

