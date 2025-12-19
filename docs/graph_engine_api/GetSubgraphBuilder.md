# GetSubgraphBuilder<a name="ZH-CN_TOPIC_0000002499520446"></a>

## 头文件和库文件<a name="section094612611340"></a>

-   头文件：\#include <graph/operator.h\>
-   库文件：libgraph.so

## 功能说明<a name="section35329809"></a>

根据子图名称获取算子对应的子图构建的函数对象。

## 函数原型<a name="section1159353517563"></a>

> [!NOTE]说明
>数据类型为string的接口后续版本会废弃，建议使用数据类型为非string的接口。

```
SubgraphBuilder GetSubgraphBuilder(const std::string &name) const
SubgraphBuilder GetSubgraphBuilder(const char_t *name) const
```

## 参数说明<a name="section49532829"></a>

<a name="table63318291078"></a>
<table><thead align="left"><tr id="row6823291977"><th class="cellrowborder" valign="top" width="33.333333333333336%" id="mcps1.1.4.1.1"><p id="p1282929876"><a name="p1282929876"></a><a name="p1282929876"></a>参数名</p>
</th>
<th class="cellrowborder" valign="top" width="33.333333333333336%" id="mcps1.1.4.1.2"><p id="p1282162911714"><a name="p1282162911714"></a><a name="p1282162911714"></a>输入/输出</p>
</th>
<th class="cellrowborder" valign="top" width="33.333333333333336%" id="mcps1.1.4.1.3"><p id="p1582329970"><a name="p1582329970"></a><a name="p1582329970"></a>描述</p>
</th>
</tr>
</thead>
<tbody><tr id="row88219295713"><td class="cellrowborder" valign="top" width="33.333333333333336%" headers="mcps1.1.4.1.1 "><p id="p38217291974"><a name="p38217291974"></a><a name="p38217291974"></a>name</p>
</td>
<td class="cellrowborder" valign="top" width="33.333333333333336%" headers="mcps1.1.4.1.2 "><p id="p48212291171"><a name="p48212291171"></a><a name="p48212291171"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="33.333333333333336%" headers="mcps1.1.4.1.3 "><p id="p178292918718"><a name="p178292918718"></a><a name="p178292918718"></a>子图名称。</p>
</td>
</tr>
</tbody>
</table>

## 返回值<a name="section43142284"></a>

SubgraphBuilder对象。

## 异常处理<a name="section52736237"></a>

无。

## 约束说明<a name="section4864091"></a>

无。

