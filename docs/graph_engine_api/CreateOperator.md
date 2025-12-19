# CreateOperator<a name="ZH-CN_TOPIC_0000002499520458"></a>

## 头文件<a name="section18580257113011"></a>

\#include <graph/operator\_factory.h\>

## 功能说明<a name="zh-cn_topic_0000001312484737_section36893359"></a>

基于算子名称和算子类型获取算子对象实例。

## 函数原型<a name="zh-cn_topic_0000001312484737_section136951948195410"></a>

> [!NOTE]说明
>数据类型为string的接口后续版本会废弃，建议使用数据类型为非string的接口。

```
static Operator CreateOperator(const std::string &operator_name, const std::string &operator_type)
static Operator CreateOperator(const char_t *const operator_name, const char_t *const operator_type)
```

## 参数说明<a name="zh-cn_topic_0000001312484737_section13189358"></a>

<a name="zh-cn_topic_0000001312484737_table32576140"></a>
<table><thead align="left"><tr id="zh-cn_topic_0000001312484737_row60665573"><th class="cellrowborder" valign="top" width="27.63%" id="mcps1.1.4.1.1"><p id="zh-cn_topic_0000001312484737_p14964341"><a name="zh-cn_topic_0000001312484737_p14964341"></a><a name="zh-cn_topic_0000001312484737_p14964341"></a>参数名</p>
</th>
<th class="cellrowborder" valign="top" width="27.389999999999997%" id="mcps1.1.4.1.2"><p id="zh-cn_topic_0000001312484737_p4152081"><a name="zh-cn_topic_0000001312484737_p4152081"></a><a name="zh-cn_topic_0000001312484737_p4152081"></a>输入/输出</p>
</th>
<th class="cellrowborder" valign="top" width="44.98%" id="mcps1.1.4.1.3"><p id="zh-cn_topic_0000001312484737_p62718864"><a name="zh-cn_topic_0000001312484737_p62718864"></a><a name="zh-cn_topic_0000001312484737_p62718864"></a>描述</p>
</th>
</tr>
</thead>
<tbody><tr id="zh-cn_topic_0000001312484737_row47063234"><td class="cellrowborder" valign="top" width="27.63%" headers="mcps1.1.4.1.1 "><p id="zh-cn_topic_0000001312484737_p54025633"><a name="zh-cn_topic_0000001312484737_p54025633"></a><a name="zh-cn_topic_0000001312484737_p54025633"></a>operator_name</p>
</td>
<td class="cellrowborder" valign="top" width="27.389999999999997%" headers="mcps1.1.4.1.2 "><p id="zh-cn_topic_0000001312484737_p14000148"><a name="zh-cn_topic_0000001312484737_p14000148"></a><a name="zh-cn_topic_0000001312484737_p14000148"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="44.98%" headers="mcps1.1.4.1.3 "><p id="zh-cn_topic_0000001312484737_p50048984"><a name="zh-cn_topic_0000001312484737_p50048984"></a><a name="zh-cn_topic_0000001312484737_p50048984"></a>算子名称。</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001312484737_row47787675"><td class="cellrowborder" valign="top" width="27.63%" headers="mcps1.1.4.1.1 "><p id="zh-cn_topic_0000001312484737_p45596481"><a name="zh-cn_topic_0000001312484737_p45596481"></a><a name="zh-cn_topic_0000001312484737_p45596481"></a>operator_type</p>
</td>
<td class="cellrowborder" valign="top" width="27.389999999999997%" headers="mcps1.1.4.1.2 "><p id="zh-cn_topic_0000001312484737_p2327487"><a name="zh-cn_topic_0000001312484737_p2327487"></a><a name="zh-cn_topic_0000001312484737_p2327487"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="44.98%" headers="mcps1.1.4.1.3 "><p id="zh-cn_topic_0000001312484737_p36936550"><a name="zh-cn_topic_0000001312484737_p36936550"></a><a name="zh-cn_topic_0000001312484737_p36936550"></a>算子类型。</p>
</td>
</tr>
</tbody>
</table>

## 返回值<a name="zh-cn_topic_0000001312484737_section35572112"></a>

算子对象实例。

## 约束说明<a name="zh-cn_topic_0000001312484737_section62768825"></a>

无。

