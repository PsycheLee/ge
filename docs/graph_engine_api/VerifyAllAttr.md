# VerifyAllAttr<a name="ZH-CN_TOPIC_0000002499520456"></a>

## 头文件和库文件<a name="section094612611340"></a>

-   头文件：\#include <graph/operator.h\>
-   库文件：libgraph.so

## 功能说明<a name="section59140967"></a>

根据disableCommonVerifier值，校验Operator中的属性是否有效，校验Operator的输入输出是否有效。

## 函数原型<a name="section15990165911124"></a>

```
graphStatus VerifyAllAttr(bool disable_common_verifier = false)
```

## 参数说明<a name="section62506663"></a>

<a name="table34416674"></a>
<table><thead align="left"><tr id="row4508766"><th class="cellrowborder" valign="top" width="33.46%" id="mcps1.1.4.1.1"><p id="p29665754"><a name="p29665754"></a><a name="p29665754"></a>参数名</p>
</th>
<th class="cellrowborder" valign="top" width="17.4%" id="mcps1.1.4.1.2"><p id="p54115834"><a name="p54115834"></a><a name="p54115834"></a>输入/输出</p>
</th>
<th class="cellrowborder" valign="top" width="49.14%" id="mcps1.1.4.1.3"><p id="p48097351"><a name="p48097351"></a><a name="p48097351"></a>描述</p>
</th>
</tr>
</thead>
<tbody><tr id="row3571397"><td class="cellrowborder" valign="top" width="33.46%" headers="mcps1.1.4.1.1 "><p id="p20847751"><a name="p20847751"></a><a name="p20847751"></a>disable_common_verifier</p>
</td>
<td class="cellrowborder" valign="top" width="17.4%" headers="mcps1.1.4.1.2 "><p id="p10946294"><a name="p10946294"></a><a name="p10946294"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="49.14%" headers="mcps1.1.4.1.3 "><p id="p12153337"><a name="p12153337"></a><a name="p12153337"></a>当false时，只校验属性有效性，当true时，增加校验Operator所有输入输出有效性。</p>
<p id="p147851711143915"><a name="p147851711143915"></a><a name="p147851711143915"></a>默认值为false。</p>
</td>
</tr>
</tbody>
</table>

## 返回值<a name="section25689059"></a>

graphStatus类型：推导成功，返回GRAPH\_SUCCESS，否则，返回GRAPH\_FAILED。

## 异常处理<a name="section29874939"></a>

无。

## 约束说明<a name="section439002"></a>

无。

