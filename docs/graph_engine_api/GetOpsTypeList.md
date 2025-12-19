# GetOpsTypeList<a name="ZH-CN_TOPIC_0000002531200381"></a>

## 头文件<a name="section18580257113011"></a>

\#include <graph/operator\_factory.h\>

## 功能说明<a name="zh-cn_topic_0000001312484725_section36893359"></a>

获取系统支持的所有算子类型列表。

## 函数原型<a name="zh-cn_topic_0000001312484725_section136951948195410"></a>

> [!NOTE]说明
>数据类型为string的接口后续版本会废弃，建议使用数据类型为非string的接口。

```
static graphStatus GetOpsTypeList(std::vector<std::string> &all_ops)
static graphStatus GetOpsTypeList(std::vector<AscendString> &all_ops)
```

## 参数说明<a name="zh-cn_topic_0000001312484725_section13189358"></a>

<a name="zh-cn_topic_0000001312484725_table32576140"></a>
<table><thead align="left"><tr id="zh-cn_topic_0000001312484725_row60665573"><th class="cellrowborder" valign="top" width="27.63%" id="mcps1.1.4.1.1"><p id="zh-cn_topic_0000001312484725_p14964341"><a name="zh-cn_topic_0000001312484725_p14964341"></a><a name="zh-cn_topic_0000001312484725_p14964341"></a>参数名</p>
</th>
<th class="cellrowborder" valign="top" width="28.12%" id="mcps1.1.4.1.2"><p id="zh-cn_topic_0000001312484725_p4152081"><a name="zh-cn_topic_0000001312484725_p4152081"></a><a name="zh-cn_topic_0000001312484725_p4152081"></a>输入/输出</p>
</th>
<th class="cellrowborder" valign="top" width="44.25%" id="mcps1.1.4.1.3"><p id="zh-cn_topic_0000001312484725_p62718864"><a name="zh-cn_topic_0000001312484725_p62718864"></a><a name="zh-cn_topic_0000001312484725_p62718864"></a>描述</p>
</th>
</tr>
</thead>
<tbody><tr id="zh-cn_topic_0000001312484725_row47063234"><td class="cellrowborder" valign="top" width="27.63%" headers="mcps1.1.4.1.1 "><p id="zh-cn_topic_0000001312484725_p54025633"><a name="zh-cn_topic_0000001312484725_p54025633"></a><a name="zh-cn_topic_0000001312484725_p54025633"></a>all_ops</p>
</td>
<td class="cellrowborder" valign="top" width="28.12%" headers="mcps1.1.4.1.2 "><p id="zh-cn_topic_0000001312484725_p14000148"><a name="zh-cn_topic_0000001312484725_p14000148"></a><a name="zh-cn_topic_0000001312484725_p14000148"></a>输出</p>
</td>
<td class="cellrowborder" valign="top" width="44.25%" headers="mcps1.1.4.1.3 "><p id="zh-cn_topic_0000001312484725_p50048984"><a name="zh-cn_topic_0000001312484725_p50048984"></a><a name="zh-cn_topic_0000001312484725_p50048984"></a>算子类型列表。</p>
</td>
</tr>
</tbody>
</table>

## 返回值<a name="zh-cn_topic_0000001312484725_section35572112"></a>

graphStatus类型：GRAPH\_SUCCESS，代表成功；GRAPH\_FAILED，代表失败。

## 约束说明<a name="zh-cn_topic_0000001312484725_section62768825"></a>

无。

