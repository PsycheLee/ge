# CreateTensor<a name="ZH-CN_TOPIC_0000002487055290"></a>

## 头文件/库文件<a name="section710017525388"></a>

-   头文件：\#include <ge/ge/es\_graph\_builder.h\>
-   库文件：libeager\_style\_graph\_builder\_base.so、libeager\_style\_graph\_builder\_base.a

## 功能说明<a name="section44282627"></a>

创建指定数据类型和张量形状的张量。

## 函数原型<a name="section1831611148519"></a>

```
template <typename T>
std::unique_ptr<Tensor> CreateTensor(const T *value, const int64_t *dims, int64_t dim_num, DataType dt, Format format = FORMAT_ND);
```

## 参数说明<a name="section62999330"></a>

<a name="table10309404"></a>
<table><thead align="left"><tr id="row47530006"><th class="cellrowborder" valign="top" width="12.72%" id="mcps1.1.4.1.1"><p id="p24725298"><a name="p24725298"></a><a name="p24725298"></a>参数名</p>
</th>
<th class="cellrowborder" valign="top" width="11.129999999999999%" id="mcps1.1.4.1.2"><p id="p56592155"><a name="p56592155"></a><a name="p56592155"></a>输入/输出</p>
</th>
<th class="cellrowborder" valign="top" width="76.14999999999999%" id="mcps1.1.4.1.3"><p id="p54897010"><a name="p54897010"></a><a name="p54897010"></a>说明</p>
</th>
</tr>
</thead>
<tbody><tr id="row17472816"><td class="cellrowborder" valign="top" width="12.72%" headers="mcps1.1.4.1.1 "><p id="p1583161612618"><a name="p1583161612618"></a><a name="p1583161612618"></a>T</p>
</td>
<td class="cellrowborder" valign="top" width="11.129999999999999%" headers="mcps1.1.4.1.2 "><p id="p165822162612"><a name="p165822162612"></a><a name="p165822162612"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="76.14999999999999%" headers="mcps1.1.4.1.3 "><p id="p185820162619"><a name="p185820162619"></a><a name="p185820162619"></a>张量数据类型。</p>
</td>
</tr>
<tr id="row107217586567"><td class="cellrowborder" valign="top" width="12.72%" headers="mcps1.1.4.1.1 "><p id="p35821516364"><a name="p35821516364"></a><a name="p35821516364"></a>value</p>
</td>
<td class="cellrowborder" valign="top" width="11.129999999999999%" headers="mcps1.1.4.1.2 "><p id="p1658219161461"><a name="p1658219161461"></a><a name="p1658219161461"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="76.14999999999999%" headers="mcps1.1.4.1.3 "><p id="p11581191613619"><a name="p11581191613619"></a><a name="p11581191613619"></a>张量数据指针。</p>
</td>
</tr>
<tr id="row821633613614"><td class="cellrowborder" valign="top" width="12.72%" headers="mcps1.1.4.1.1 "><p id="p15811716166"><a name="p15811716166"></a><a name="p15811716166"></a>dims</p>
</td>
<td class="cellrowborder" valign="top" width="11.129999999999999%" headers="mcps1.1.4.1.2 "><p id="p1158111161162"><a name="p1158111161162"></a><a name="p1158111161162"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="76.14999999999999%" headers="mcps1.1.4.1.3 "><p id="p25811516365"><a name="p25811516365"></a><a name="p25811516365"></a>张量维度数组指针。</p>
</td>
</tr>
<tr id="row4240142418314"><td class="cellrowborder" valign="top" width="12.72%" headers="mcps1.1.4.1.1 "><p id="p102401624173117"><a name="p102401624173117"></a><a name="p102401624173117"></a>dim_num</p>
</td>
<td class="cellrowborder" valign="top" width="11.129999999999999%" headers="mcps1.1.4.1.2 "><p id="p62401724183110"><a name="p62401724183110"></a><a name="p62401724183110"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="76.14999999999999%" headers="mcps1.1.4.1.3 "><p id="p162402024173111"><a name="p162402024173111"></a><a name="p162402024173111"></a>张量维度数量。</p>
</td>
</tr>
<tr id="row11762635153110"><td class="cellrowborder" valign="top" width="12.72%" headers="mcps1.1.4.1.1 "><p id="p1376273513311"><a name="p1376273513311"></a><a name="p1376273513311"></a>dt</p>
</td>
<td class="cellrowborder" valign="top" width="11.129999999999999%" headers="mcps1.1.4.1.2 "><p id="p6762193503115"><a name="p6762193503115"></a><a name="p6762193503115"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="76.14999999999999%" headers="mcps1.1.4.1.3 "><p id="p4762133593117"><a name="p4762133593117"></a><a name="p4762133593117"></a>张量的数据类型。</p>
</td>
</tr>
<tr id="row1179973863113"><td class="cellrowborder" valign="top" width="12.72%" headers="mcps1.1.4.1.1 "><p id="p107997385317"><a name="p107997385317"></a><a name="p107997385317"></a>format</p>
</td>
<td class="cellrowborder" valign="top" width="11.129999999999999%" headers="mcps1.1.4.1.2 "><p id="p179912382318"><a name="p179912382318"></a><a name="p179912382318"></a>输入</p>
</td>
<td class="cellrowborder" valign="top" width="76.14999999999999%" headers="mcps1.1.4.1.3 "><p id="p1279973814313"><a name="p1279973814313"></a><a name="p1279973814313"></a>张量格式，默认为FORMAT_ND。</p>
</td>
</tr>
</tbody>
</table>

## 返回值说明<a name="section30123063"></a>

<a name="table2601186"></a>
<table><thead align="left"><tr id="row1832323"><th class="cellrowborder" valign="top" width="11.06%" id="mcps1.1.4.1.1"><p id="p14200498"><a name="p14200498"></a><a name="p14200498"></a>参数名</p>
</th>
<th class="cellrowborder" valign="top" width="16.619999999999997%" id="mcps1.1.4.1.2"><p id="p9389685"><a name="p9389685"></a><a name="p9389685"></a>类型</p>
</th>
<th class="cellrowborder" valign="top" width="72.32%" id="mcps1.1.4.1.3"><p id="p22367029"><a name="p22367029"></a><a name="p22367029"></a>说明</p>
</th>
</tr>
</thead>
<tbody><tr id="row66898905"><td class="cellrowborder" valign="top" width="11.06%" headers="mcps1.1.4.1.1 "><p id="p50102218"><a name="p50102218"></a><a name="p50102218"></a>-</p>
</td>
<td class="cellrowborder" valign="top" width="16.619999999999997%" headers="mcps1.1.4.1.2 "><p id="p1157618141266"><a name="p1157618141266"></a><a name="p1157618141266"></a>std::unique_ptr&lt;Tensor&gt;</p>
</td>
<td class="cellrowborder" valign="top" width="72.32%" headers="mcps1.1.4.1.3 "><p id="p95757141768"><a name="p95757141768"></a><a name="p95757141768"></a>返回创建的张量智能指针，失败时返回nullptr。</p>
</td>
</tr>
</tbody>
</table>

## 约束说明<a name="section24049039"></a>

无

## 调用示例<a name="section16305113853313"></a>

```
std::vector<float> data = {1.0f, 2.0f, 3.0f};
std::vector<int64_t> dims = {3};
auto tensor = ge::es::CreateTensor<float>(data.data(), dims.data(), dims.size(), ge::DT_FLOAT);
```

