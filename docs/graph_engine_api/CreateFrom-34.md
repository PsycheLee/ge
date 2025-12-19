# CreateFrom<a name="ZH-CN_TOPIC_0000002499520420"></a>

## 头文件<a name="section6743111793111"></a>

-   头文件：\#include <graph/attr\_value.h\>
-   库文件：libgraph\_base.so。

## 功能说明<a name="section3729174918713"></a>

将传入的DT类型（支持int64\_t、float、std::string类型）的参数转换为对应T类型（支持INT、FLOAT、STR类型）的参数。

-   支持将int64\_t类型转换为INT类型
-   支持将float类型转换为FLOAT类型
-   支持将std::string类型转换为STR类型

## 函数原型<a name="section84161445741"></a>

```
template<typename T, typename DT>
static T CreateFrom(DT &&val)
```

## 参数说明<a name="zh-cn_topic_0182636394_section63604780"></a>

<a name="zh-cn_topic_0182636394_table47561922"></a>
<table><thead align="left"><tr id="zh-cn_topic_0182636394_row29169897"><th class="cellrowborder" valign="top" width="21.279999999999998%" id="mcps1.1.4.1.1"><p id="zh-cn_topic_0182636394_p13951479"><a name="zh-cn_topic_0182636394_p13951479"></a><a name="zh-cn_topic_0182636394_p13951479"></a>参数名</p>
</th>
<th class="cellrowborder" valign="top" width="20.810000000000002%" id="mcps1.1.4.1.2"><p id="zh-cn_topic_0182636394_p56327989"><a name="zh-cn_topic_0182636394_p56327989"></a><a name="zh-cn_topic_0182636394_p56327989"></a>输入/输出</p>
</th>
<th class="cellrowborder" valign="top" width="57.91%" id="mcps1.1.4.1.3"><p id="zh-cn_topic_0182636394_p66531170"><a name="zh-cn_topic_0182636394_p66531170"></a><a name="zh-cn_topic_0182636394_p66531170"></a>描述</p>
</th>
</tr>
</thead>
<tbody><tr id="zh-cn_topic_0182636394_row20315681"><td class="cellrowborder" valign="top" width="21.279999999999998%" headers="mcps1.1.4.1.1 "><p id="zh-cn_topic_0182636394_p34957489"><a name="zh-cn_topic_0182636394_p34957489"></a><a name="zh-cn_topic_0182636394_p34957489"></a>val</p>
</td>
<td class="cellrowborder" valign="top" width="20.810000000000002%" headers="mcps1.1.4.1.2 "><p id="zh-cn_topic_0182636394_p12984378"><a name="zh-cn_topic_0182636394_p12984378"></a><a name="zh-cn_topic_0182636394_p12984378"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="57.91%" headers="mcps1.1.4.1.3 "><p id="zh-cn_topic_0182636394_p15921183410"><a name="zh-cn_topic_0182636394_p15921183410"></a><a name="zh-cn_topic_0182636394_p15921183410"></a>DT类型的参数。</p>
</td>
</tr>
</tbody>
</table>

## 返回值<a name="section413535858"></a>

返回T类型的参数。

## 异常处理<a name="section1548781517515"></a>

无。

## 约束说明<a name="section2021419196520"></a>

无。

