# SubgraphCountRegister<a name="ZH-CN_TOPIC_0000002531280423"></a>

## 头文件和库文件<a name="section094612611340"></a>

-   头文件：\#include <graph/operator.h\>
-   库文件：libgraph.so

## 功能说明<a name="section59140967"></a>

子图注册。

## 函数原型<a name="section15990165911124"></a>

```
void SubgraphCountRegister(const char_t *ir_name, uint32_t count)
```

## 参数说明<a name="section62506663"></a>

<a name="table34416674"></a>
<table><thead align="left"><tr id="row4508766"><th class="cellrowborder" valign="top" width="29.48%" id="mcps1.1.4.1.1"><p id="p29665754"><a name="p29665754"></a><a name="p29665754"></a>参数名</p>
</th>
<th class="cellrowborder" valign="top" width="9.48%" id="mcps1.1.4.1.2"><p id="p54115834"><a name="p54115834"></a><a name="p54115834"></a>输入/输出</p>
</th>
<th class="cellrowborder" valign="top" width="61.040000000000006%" id="mcps1.1.4.1.3"><p id="p48097351"><a name="p48097351"></a><a name="p48097351"></a>描述</p>
</th>
</tr>
</thead>
<tbody><tr id="row3571397"><td class="cellrowborder" valign="top" width="29.48%" headers="mcps1.1.4.1.1 "><p id="p13958182714280"><a name="p13958182714280"></a><a name="p13958182714280"></a>ir_name</p>
</td>
<td class="cellrowborder" valign="top" width="9.48%" headers="mcps1.1.4.1.2 "><p id="p10946294"><a name="p10946294"></a><a name="p10946294"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="61.040000000000006%" headers="mcps1.1.4.1.3 "><p id="p147851711143915"><a name="p147851711143915"></a><a name="p147851711143915"></a>子图名称。</p>
</td>
</tr>
<tr id="row119261235152811"><td class="cellrowborder" valign="top" width="29.48%" headers="mcps1.1.4.1.1 "><p id="p18927123520282"><a name="p18927123520282"></a><a name="p18927123520282"></a>count</p>
</td>
<td class="cellrowborder" valign="top" width="9.48%" headers="mcps1.1.4.1.2 "><p id="p2927143512289"><a name="p2927143512289"></a><a name="p2927143512289"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="61.040000000000006%" headers="mcps1.1.4.1.3 "><p id="p159271435102812"><a name="p159271435102812"></a><a name="p159271435102812"></a>动态个数子图场景（子图数量不固定），注册count个数的子图，子图名称是ir_name_0 ~ ir_name_n， n &lt; count。</p>
</td>
</tr>
</tbody>
</table>

## 返回值<a name="section25689059"></a>

无。

## 异常处理<a name="section29874939"></a>

无。

## 约束说明<a name="section439002"></a>

无。

