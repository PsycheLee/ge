# SetOutputHandleShapesAndTypes<a name="ZH-CN_TOPIC_0000002499360450"></a>

## 头文件<a name="section1194194162918"></a>

\#include <graph/inference\_context.h\>

## 功能说明<a name="zh-cn_topic_0000001265403618_section1015915114015"></a>

在推理上下文中，设置算子输出句柄的[ShapeAndType](ShapeAndType.md)。

## 函数原型<a name="zh-cn_topic_0000001265403618_section71592118012"></a>

```
void SetOutputHandleShapesAndTypes(const std::vector<std::vector<ShapeAndType>> &shapes_and_types)
void SetOutputHandleShapesAndTypes(std::vector<std::vector<ShapeAndType>> &&shapes_and_types)
```

## 参数说明<a name="zh-cn_topic_0000001265403618_section815913120013"></a>

<a name="zh-cn_topic_0000001265403618_table201598112010"></a>
<table><thead align="left"><tr id="zh-cn_topic_0000001265403618_row8159311901"><th class="cellrowborder" valign="top" width="32.629999999999995%" id="mcps1.1.4.1.1"><p id="zh-cn_topic_0000001265403618_p51591818018"><a name="zh-cn_topic_0000001265403618_p51591818018"></a><a name="zh-cn_topic_0000001265403618_p51591818018"></a>参数名</p>
</th>
<th class="cellrowborder" valign="top" width="26.55%" id="mcps1.1.4.1.2"><p id="zh-cn_topic_0000001265403618_p1615324594411"><a name="zh-cn_topic_0000001265403618_p1615324594411"></a><a name="zh-cn_topic_0000001265403618_p1615324594411"></a>输入/输出</p>
</th>
<th class="cellrowborder" valign="top" width="40.82%" id="mcps1.1.4.1.3"><p id="zh-cn_topic_0000001265403618_p13159011108"><a name="zh-cn_topic_0000001265403618_p13159011108"></a><a name="zh-cn_topic_0000001265403618_p13159011108"></a>描述</p>
</th>
</tr>
</thead>
<tbody><tr id="zh-cn_topic_0000001265403618_row101591411012"><td class="cellrowborder" valign="top" width="32.629999999999995%" headers="mcps1.1.4.1.1 "><p id="zh-cn_topic_0000001265403618_p715912113011"><a name="zh-cn_topic_0000001265403618_p715912113011"></a><a name="zh-cn_topic_0000001265403618_p715912113011"></a>shapes_and_types</p>
</td>
<td class="cellrowborder" valign="top" width="26.55%" headers="mcps1.1.4.1.2 "><p id="zh-cn_topic_0000001265403618_p18154445134414"><a name="zh-cn_topic_0000001265403618_p18154445134414"></a><a name="zh-cn_topic_0000001265403618_p18154445134414"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="40.82%" headers="mcps1.1.4.1.3 "><p id="zh-cn_topic_0000001265403618_p58441133175014"><a name="zh-cn_topic_0000001265403618_p58441133175014"></a><a name="zh-cn_topic_0000001265403618_p58441133175014"></a>算子输出句柄的<a href="ShapeAndType.md">ShapeAndType</a>。</p>
</td>
</tr>
</tbody>
</table>

## 返回值<a name="zh-cn_topic_0000001265403618_section111601611804"></a>

无。

## 异常处理<a name="zh-cn_topic_0000001265403618_section916041509"></a>

无。

## 约束说明<a name="zh-cn_topic_0000001265403618_section121601216013"></a>

无。

