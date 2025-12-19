# GetSubgraphNames<a name="ZH-CN_TOPIC_0000002531280417"></a>

## 头文件和库文件<a name="section094612611340"></a>

-   头文件：\#include <graph/operator.h\>
-   库文件：libgraph.so

## 功能说明<a name="section35329809"></a>

获取算子IR信息中子图名称列表。

## 函数原型<a name="section1159353517563"></a>

> [!NOTE]说明
>数据类型为string的接口后续版本会废弃，建议使用数据类型为非string的接口。

```
std::vector<std::string> GetSubgraphNames() const
graphStatus GetSubgraphNames(std::vector<AscendString> &names) const
```

## 参数说明<a name="section49532829"></a>

<a name="table13077833"></a>
<table><thead align="left"><tr id="row40625737"><th class="cellrowborder" valign="top" width="27.63%" id="mcps1.1.4.1.1"><p id="p2350413"><a name="p2350413"></a><a name="p2350413"></a>参数名</p>
</th>
<th class="cellrowborder" valign="top" width="23.169999999999998%" id="mcps1.1.4.1.2"><p id="p56165728"><a name="p56165728"></a><a name="p56165728"></a>输入/输出</p>
</th>
<th class="cellrowborder" valign="top" width="49.2%" id="mcps1.1.4.1.3"><p id="p8575450"><a name="p8575450"></a><a name="p8575450"></a>描述</p>
</th>
</tr>
</thead>
<tbody><tr id="row23522831"><td class="cellrowborder" valign="top" width="27.63%" headers="mcps1.1.4.1.1 "><p id="p26301173"><a name="p26301173"></a><a name="p26301173"></a>names</p>
</td>
<td class="cellrowborder" valign="top" width="23.169999999999998%" headers="mcps1.1.4.1.2 "><p id="p50020275"><a name="p50020275"></a><a name="p50020275"></a>输出</p>
</td>
<td class="cellrowborder" valign="top" width="49.2%" headers="mcps1.1.4.1.3 "><p id="p172064541382"><a name="p172064541382"></a><a name="p172064541382"></a>获取一个算子的子图名称列表。</p>
</td>
</tr>
</tbody>
</table>

## 返回值<a name="section43142284"></a>

graphStatus类型：GRAPH\_SUCCESS，代表成功；GRAPH\_FAILED，代表失败。

## 异常处理<a name="section52736237"></a>

无。

## 约束说明<a name="section4864091"></a>

无。

