# GetAttrValue<a name="ZH-CN_TOPIC_0000002531200343"></a>

## 头文件<a name="section6743111793111"></a>

-   头文件：\#include <graph/attr\_value.h\>
-   库文件：libgraph\_base.so。

## 功能说明<a name="section3729174918713"></a>

获取属性的取值。泛型类，承载具体的属性类型。

## 函数原型<a name="section84161445741"></a>

```
graphStatus GetAttrValue(int64_t &attr_value) const
graphStatus GetAttrValue(float32_t &attr_value) const
graphStatus GetAttrValue(AscendString &attr_value) const
graphStatus GetAttrValue(bool &attr_value) const
graphStatus GetAttrValue(Tensor &attr_value) const
graphStatus GetAttrValue(std::vector<int64_t> &attr_value) const
graphStatus GetAttrValue(std::vector<float32_t> &attr_value) const
graphStatus GetAttrValue(std::vector<AscendString> &attr_values) const
graphStatus GetAttrValue(std::vector<bool> &attr_value) const
graphStatus GetAttrValue(std::vector<Tensor> &attr_value) const
graphStatus GetAttrValue(std::vector<std::vector<int64_t>> &attr_value) const
graphStatus GetAttrValue(std::vector<ge::DataType> &attr_value) const
graphStatus GetAttrValue(ge::DataType &attr_value) const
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
<tbody><tr id="zh-cn_topic_0182636394_row20315681"><td class="cellrowborder" valign="top" width="21.68%" headers="mcps1.1.4.1.1 "><p id="zh-cn_topic_0182636394_p34957489"><a name="zh-cn_topic_0182636394_p34957489"></a><a name="zh-cn_topic_0182636394_p34957489"></a>attr_value</p>
</td>
<td class="cellrowborder" valign="top" width="22.57%" headers="mcps1.1.4.1.2 "><p id="zh-cn_topic_0182636394_p12984378"><a name="zh-cn_topic_0182636394_p12984378"></a><a name="zh-cn_topic_0182636394_p12984378"></a>输出</p>
</td>
<td class="cellrowborder" valign="top" width="55.75%" headers="mcps1.1.4.1.3 "><p id="zh-cn_topic_0182636394_p15921183410"><a name="zh-cn_topic_0182636394_p15921183410"></a><a name="zh-cn_topic_0182636394_p15921183410"></a>具体的属性取值。</p>
</td>
</tr>
</tbody>
</table>

## 返回值说明<a name="section413535858"></a>

graphStatus类型：成功，返回GRAPH\_SUCCESS， 否则，返回GRAPH\_FAILED。

## 异常处理<a name="section1548781517515"></a>

无

## 约束说明<a name="section2021419196520"></a>

无

