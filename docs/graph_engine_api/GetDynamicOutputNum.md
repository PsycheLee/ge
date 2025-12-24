# GetDynamicOutputNum<a name="ZH-CN_TOPIC_0000002531200363"></a>

## 头文件和库文件<a name="section094612611340"></a>

-   头文件：\#include <graph/operator.h\>
-   库文件：libgraph.so

## 功能说明<a name="section14620318"></a>

获取算子的动态Output的实际个数。

## 函数原型<a name="section11912045718"></a>

> [!NOTE]说明
>数据类型为string的接口后续版本会废弃，建议使用数据类型为非string的接口。

```
int32_t GetDynamicOutputNum(const std::string &name) const
int32_t GetDynamicOutputNum(const char_t *name) const
```

## 参数说明<a name="section64473998"></a>

<a name="table49381354"></a>
<table><thead align="left"><tr id="row40072161"><th class="cellrowborder" valign="top" width="27.63%" id="mcps1.1.4.1.1"><p id="p24619602"><a name="p24619602"></a><a name="p24619602"></a>参数名</p>
</th>
<th class="cellrowborder" valign="top" width="23.06%" id="mcps1.1.4.1.2"><p id="p48030711"><a name="p48030711"></a><a name="p48030711"></a>输入/输出</p>
</th>
<th class="cellrowborder" valign="top" width="49.309999999999995%" id="mcps1.1.4.1.3"><p id="p53379839"><a name="p53379839"></a><a name="p53379839"></a>描述</p>
</th>
</tr>
</thead>
<tbody><tr id="row28799665"><td class="cellrowborder" valign="top" width="27.63%" headers="mcps1.1.4.1.1 "><p id="p51071544"><a name="p51071544"></a><a name="p51071544"></a>name</p>
</td>
<td class="cellrowborder" valign="top" width="23.06%" headers="mcps1.1.4.1.2 "><p id="p43154428"><a name="p43154428"></a><a name="p43154428"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="49.309999999999995%" headers="mcps1.1.4.1.3 "><p id="p3908185"><a name="p3908185"></a><a name="p3908185"></a>算子的动态Output名。</p>
</td>
</tr>
</tbody>
</table>

## 返回值<a name="section43395070"></a>

实际动态Output的个数。

当name非法，或者算子无动态Output时，返回0。

## 约束说明<a name="section25339754"></a>

无。

