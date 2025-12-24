# AddControlInput<a name="ZH-CN_TOPIC_0000002499520434"></a>

## 头文件和库文件<a name="section094612611340"></a>

-   头文件：\#include <graph/operator.h\>
-   库文件：libgraph.so

## 功能说明<a name="section93821533102312"></a>

添加算子的控制边，控制边目前只是控制算子的执行顺序。

## 函数原型<a name="section1323919702319"></a>

```
Operator &AddControlInput(const Operator &src_oprt)
```

## 参数说明<a name="section6622193032717"></a>

<a name="table91371237195617"></a>
<table><thead align="left"><tr id="row1913743775619"><th class="cellrowborder" valign="top" width="27.63%" id="mcps1.1.4.1.1"><p id="p51371737105614"><a name="p51371737105614"></a><a name="p51371737105614"></a>参数名</p>
</th>
<th class="cellrowborder" valign="top" width="22.830000000000002%" id="mcps1.1.4.1.2"><p id="p15137237175617"><a name="p15137237175617"></a><a name="p15137237175617"></a>输入/输出</p>
</th>
<th class="cellrowborder" valign="top" width="49.54%" id="mcps1.1.4.1.3"><p id="p613803712564"><a name="p613803712564"></a><a name="p613803712564"></a>描述</p>
</th>
</tr>
</thead>
<tbody><tr id="row8138183712564"><td class="cellrowborder" valign="top" width="27.63%" headers="mcps1.1.4.1.1 "><p id="p8138037115611"><a name="p8138037115611"></a><a name="p8138037115611"></a>src_oprt</p>
</td>
<td class="cellrowborder" valign="top" width="22.830000000000002%" headers="mcps1.1.4.1.2 "><p id="p191385370562"><a name="p191385370562"></a><a name="p191385370562"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="49.54%" headers="mcps1.1.4.1.3 "><p id="p1013818371566"><a name="p1013818371566"></a><a name="p1013818371566"></a>控制边对应的源算子。</p>
</td>
</tr>
</tbody>
</table>

## 返回值<a name="section947464642719"></a>

算子对象本身。

## 异常处理<a name="section11969151184218"></a>

无。

## 约束说明<a name="section29637165284"></a>

无。

