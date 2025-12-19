# SetInputHandleShapesAndTypes<a name="ZH-CN_TOPIC_0000002531280393"></a>

## 头文件<a name="section1194194162918"></a>

\#include <graph/inference\_context.h\>

## 功能说明<a name="zh-cn_topic_0000001264924914_section186199834812"></a>

在推理上下文中，设置算子输入句柄的[ShapeAndType](ShapeAndType.md)。

## 函数原型<a name="zh-cn_topic_0000001264924914_section206182817481"></a>

```
void SetInputHandleShapesAndTypes(std::vector<std::vector<ShapeAndType>> &&shapes_and_types)
```

## 参数说明<a name="zh-cn_topic_0000001264924914_section1661918174815"></a>

<a name="zh-cn_topic_0000001264924914_table112091441155512"></a>
<table><thead align="left"><tr id="zh-cn_topic_0000001264924914_row1721094195513"><th class="cellrowborder" valign="top" width="32.65%" id="mcps1.1.4.1.1"><p id="zh-cn_topic_0000001264924914_p52101341125516"><a name="zh-cn_topic_0000001264924914_p52101341125516"></a><a name="zh-cn_topic_0000001264924914_p52101341125516"></a>参数名</p>
</th>
<th class="cellrowborder" valign="top" width="26.529999999999998%" id="mcps1.1.4.1.2"><p id="zh-cn_topic_0000001264924914_p1615324594411"><a name="zh-cn_topic_0000001264924914_p1615324594411"></a><a name="zh-cn_topic_0000001264924914_p1615324594411"></a>输入/输出</p>
</th>
<th class="cellrowborder" valign="top" width="40.82%" id="mcps1.1.4.1.3"><p id="zh-cn_topic_0000001264924914_p321016411552"><a name="zh-cn_topic_0000001264924914_p321016411552"></a><a name="zh-cn_topic_0000001264924914_p321016411552"></a>描述</p>
</th>
</tr>
</thead>
<tbody><tr id="zh-cn_topic_0000001264924914_row2021010413559"><td class="cellrowborder" valign="top" width="32.65%" headers="mcps1.1.4.1.1 "><p id="zh-cn_topic_0000001264924914_p162101441155512"><a name="zh-cn_topic_0000001264924914_p162101441155512"></a><a name="zh-cn_topic_0000001264924914_p162101441155512"></a>shapes_and_types</p>
</td>
<td class="cellrowborder" valign="top" width="26.529999999999998%" headers="mcps1.1.4.1.2 "><p id="zh-cn_topic_0000001264924914_p18154445134414"><a name="zh-cn_topic_0000001264924914_p18154445134414"></a><a name="zh-cn_topic_0000001264924914_p18154445134414"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="40.82%" headers="mcps1.1.4.1.3 "><p id="zh-cn_topic_0000001264924914_p18210741175515"><a name="zh-cn_topic_0000001264924914_p18210741175515"></a><a name="zh-cn_topic_0000001264924914_p18210741175515"></a>算子输入句柄的<a href="ShapeAndType.md">ShapeAndType</a>。</p>
</td>
</tr>
</tbody>
</table>

## 返回值<a name="zh-cn_topic_0000001264924914_section7619789484"></a>

无。

## 异常处理<a name="zh-cn_topic_0000001264924914_section761978114810"></a>

无。

## 约束说明<a name="zh-cn_topic_0000001264924914_section56191280481"></a>

无。

