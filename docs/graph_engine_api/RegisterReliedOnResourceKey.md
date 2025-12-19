# RegisterReliedOnResourceKey<a name="ZH-CN_TOPIC_0000002499360454"></a>

## 头文件<a name="section1194194162918"></a>

\#include <graph/inference\_context.h\>

## 功能说明<a name="zh-cn_topic_0000001312644733_section5719164819393"></a>

注册依赖的资源。

一般由读类型的算子调用，如stack pop。因读类型算子的shape依赖资源算子，调用该接口注册依赖的资源标识。

若资源算子shape变化可触发读类型算子的重新推导。

## 函数原型<a name="zh-cn_topic_0000001312644733_section129319456392"></a>

```
graphStatus RegisterReliedOnResourceKey(const ge::AscendString &key)
```

## 参数说明<a name="zh-cn_topic_0000001312644733_section1618815223918"></a>

<a name="zh-cn_topic_0000001312644733_table1692051423212"></a>
<table><thead align="left"><tr id="zh-cn_topic_0000001312644733_row292051453218"><th class="cellrowborder" valign="top" width="32.65%" id="mcps1.1.4.1.1"><p id="zh-cn_topic_0000001312644733_p18920141417322"><a name="zh-cn_topic_0000001312644733_p18920141417322"></a><a name="zh-cn_topic_0000001312644733_p18920141417322"></a>参数名</p>
</th>
<th class="cellrowborder" valign="top" width="26.529999999999998%" id="mcps1.1.4.1.2"><p id="zh-cn_topic_0000001312644733_p392051443210"><a name="zh-cn_topic_0000001312644733_p392051443210"></a><a name="zh-cn_topic_0000001312644733_p392051443210"></a>输入/输出</p>
</th>
<th class="cellrowborder" valign="top" width="40.82%" id="mcps1.1.4.1.3"><p id="zh-cn_topic_0000001312644733_p1992091443212"><a name="zh-cn_topic_0000001312644733_p1992091443212"></a><a name="zh-cn_topic_0000001312644733_p1992091443212"></a>描述</p>
</th>
</tr>
</thead>
<tbody><tr id="zh-cn_topic_0000001312644733_row13920171493213"><td class="cellrowborder" valign="top" width="32.65%" headers="mcps1.1.4.1.1 "><p id="zh-cn_topic_0000001312644733_p193241318133212"><a name="zh-cn_topic_0000001312644733_p193241318133212"></a><a name="zh-cn_topic_0000001312644733_p193241318133212"></a>key</p>
</td>
<td class="cellrowborder" valign="top" width="26.529999999999998%" headers="mcps1.1.4.1.2 "><p id="zh-cn_topic_0000001312644733_p17323111833214"><a name="zh-cn_topic_0000001312644733_p17323111833214"></a><a name="zh-cn_topic_0000001312644733_p17323111833214"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="40.82%" headers="mcps1.1.4.1.3 "><p id="zh-cn_topic_0000001312644733_p153211018183220"><a name="zh-cn_topic_0000001312644733_p153211018183220"></a><a name="zh-cn_topic_0000001312644733_p153211018183220"></a>资源的唯一标识。</p>
</td>
</tr>
</tbody>
</table>

## 返回值<a name="zh-cn_topic_0000001312644733_section12573195503920"></a>

graphStatus类型：GRAPH\_SUCCESS，代表成功；GRAPH\_FAILED，代表失败。

## 约束说明<a name="zh-cn_topic_0000001312644733_section1286618413401"></a>

无。

