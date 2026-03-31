# RFC-005: OM2 支持地址刷新

## 摘要
在 CANN 静态图执行流程中，地址刷新是其中关键一环，其核心职责在于为下发至 Device 侧的 Task 提供精确的运行时内存地址。该机制有效衔接了编译期的静态内存规划与运行期的动态内存分配，在解决二者映射问题的同时，显著降低了冗余数据拷贝，并大幅提升了内存复用效率。

## 背景
目前 GE 采用的 OM 模型基于私有二进制格式，其模型结构与算子二进制数据均封装于单一文件内，导致内部组织逻辑与分区语义对开发者完全不透明。同时，内存分配、地址刷新及下沉接口等机制均处于“黑盒”状态。这种设计显著削弱了模型的可解释性与可验证性，不仅阻碍了模型内容的直接审查、分析与复用，还大幅抬高了第三方工具链及工程化集成的技术门槛。

## 目标
在不改变 OM 模型语义及表达能力的基础上，通过 CodeGen 自动生成 OM2 地址刷新代码，实现全透明化支持，优化开发者体验。

## 范围

    使用方式区分：在线场景（主要解决生态兼容，与上层框架强相关)、离线场景（主要解决极致推理，与上层框架无关）。
    
    图形形状区分：纯静态图（MS、TF、 Helper 、Pytorch）、动态图（动态图中静态子图）。
    
    刷新范围区分：Model IO(模型IO)、FM(Feature Map)。
       
 综合如上的区分方式，当前支持的范围如下：
 
 1、离线场景分如下几种情况：
 
       1）只涉及Model IO刷新。
 
 2、在线场景分如下几种情况：
       
       1）MS静态图：Model IO是Device地址，Model IO和FM都会变化。
       
       2）TF静态图： Model IO是Host地址， FM不变化，模型IO不支持零拷贝。
       
       3）Helper静态图：Model IO是Device地址，Model IO变化，FM不变化，零拷贝刷新动作在AI CPU完成 。
       
       4）Pytorch图模式：Model IO是Device地址，Model IO和FM都会变化。
       
       5）动态图中静态子图：Model IO是Device地址，Model IO和FM都会变化，模型output存在强制拷贝。
       
   此次迭代只涉及离线场景的Model IO刷新！！！
 

## 详细设计
模型下沉原理详见[CANN模型下沉技术](https://developer.huawei.com/consumer/cn/forum/topic/0201156439927413178)，其中涉及到地址刷新的部分细节如下图所示：
 ![Screenshot from 2026-02-12 15-00-24.png](https://raw.gitcode.com/user-images/assets/8805888/241dbda6-a1e3-4e8f-8ea1-5736d1841238/Screenshot_from_2026-02-12_15-00-24.png 'Screenshot from 2026-02-12 15-00-24.png')
 
 其中涉及到的主要接口[aclrtLaunchKernelV2](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta1/API/appdevgapi/aclcppdevg_03_1960.html)如下：
 
    aclError aclrtLaunchKernelV2(aclrtFuncHandle funcHandle, uint32_t numBlocks, const void *argsData, size_t argsSize, aclrtLaunchKernelCfg *cfg, aclrtStream stream)
    
 不同的算子调用不同的RTS接口下发task，除aclrtLaunchKernelV2外，还有rtCmoTaskLaunch、rtBarrierTaskLaunch、rtStarsTaskLaunchWithFlag、rtFusionLaunch、rtModelTaskUpdate、rtFftsPlusTaskLaunchWithFlag、rtMemcpyAsyncWithCfg等接口。
    
 接下来对上图做进一步的详细阐述。
 
1、 为什么模型要下沉？

    一次性把要执行的task全部下发到Device侧，减少Host Bound模型的Device空闲时间，来提升模型调度性能，缩短模型E2E执行时间。

2、 为什么要刷新地址？

    模型每次运行时，模型的Model IO和FM基地址都有变化的可能，那么已下发task的地址就需要刷新，从而降低数据拷贝，提升内存复用效率，主要有如下几个场景：

    1）某个task以Model Input的输入作为自己的输入。

    2）某个task以自己的输出作为整个Model Output。

    3）某个task的输入 、输出、工作空间位于FM地址段。
  
  	这里需要强调的是，并非所有的算子都支持地址刷新，只有接口中的argsData参数是二级指针的才支持，目前大多数算子都是支持可刷新的，某些只支持一级指针的不能刷新（理论上应该都是可以支持的，历史原因以前的算子没有支持上来）， 不可刷新算子如下：
    
    1）RTS条件算子：rtStreamSwitch 、rtLabelSwitchByIndex。
    
    2) Milan DSA算子：新的驱动包支持，老的不支持，代码中有逻辑判断。
    
    3）Hcci算子：FM不可刷新场景（除lookup外，都不支持刷新），FM可刷新场景（都支持刷新）。
    
    4）一级指针memcopy。
    
    5）ffts场景，sdma context、dsa context。
    
      
 3、 什么是args addr和iow addrs？
   
   	1）args addr是一块Device的内存地址，是调用RTS接口传入的参数之一，该内存中存放着指向算子input/output/workspace内存的指针。
    
    2）iow是input/output/workspace的简写，iow addrs是算子执行过程中读数据、写数据、自身占用的内存地址。
    
 4、 为什么args存在内存类型？
       
       1）算子对args内存类型的要求。
       
       2）硬件层相关功能的支持情况。
 
当前GE中对args内存类型的要求如下表所示：

|类别|描述|
|-|-|
|HBM(kArgsPlacementHbm)|RT_MEMORY_HBM，Device上的High Bandwidth Memory高带宽物理内存，当前大部分算子Args都使用此种内存，默认使用|
|TS(kArgsPlacementTs)|RT_MEMORY_TS，调用rtGetTsMemType接口根据NPU是否支持NumaTs和申请size确定， 不满足则使用RT_MEMORY_HBM。同时历史上遗留问题，Fixed Feature Map直接申请TS内存， 还要防止溢出。与HcclTaskInfo、CmoAddrTaskInfo、MemcpyAddrAsyncTaskInfo和MemcpyAsyncTaskInfo有关|
|SQE(kArgsPlacementSqe)|RT_MEMORY_HBM或 RT_MEMORY_TS(RT_MEMORY_POLICY_HUGE_PAGE_ONLY，当申请大小超过4*1024才用，当前DSA中默认写死40L)，调用rtGetTsMemType接口根据NPU是否支持NumaTs和申请size确定。与DSATaskInfo有关，且DSA算子存在同时使用TS和HBM内存的情况，通过rtStarsTaskLaunchWithFlag接口下发，同时也存在DSATaskInfo申请自用内存的情况|
|HOSTSVM(kArgsPlacementHostSvm)|RT_MEMORY_HOST_SVM，Host Shared Virtual Memory主机共享虚拟内存，物理上是Host侧内存，通过共享虚拟地址空间技术，允许Device直接访问HOST内存，无需显式拷贝。当前仅KernelTaskInfo和KernelExTaskInfo使用，满足条件则使用(AI_CPU算子、自定义CUST_AI_CPU算子和CANN部署位置有关), 不满足条件则使用RT_MEMORY_HBM|

通过rtMalloc接口申请相应类型和大小的Device内存存放Args，最多有3段(RT_MEMORY_HBM、RT_MEMORY_TS和RT_MEMORY_HOST_SVM类型段)， 其中RT_MEMORY_TS段为小页内存，其它为大页内存。

 5、 为什么会有host args table和device args table？
       
       1）由于host侧无法直接修改device内存，需要通过内存拷贝的方式间接更新。
       
       2）host侧和device侧都是连续的内存空间，一一对应，只需要在host侧完成所有地址的更新，每种类型的args内存最多只需要执行一次拷贝，就可以完成整个模型的args更新，进而提升模型执行的性能。

 6、 模型除了args内存，还有哪些内存？
      
|类别|描述|
|-|-|
|Weights权重内存|RT_MEMORY_HBM，存放模型的权重数据，每个graph单独分配，不复用，单独申请|
|Feture Map内存|RT_MEMORY_HBM，存放算子的iow数据。每个graph单独分配，不复用，单独申请|
|Fixed Feature Map内存|RT_MEMORY_HBM，模型attr属性memory_size，在 Feture Map可刷新场景下，存放不可刷新算子的iow数据|
|File Constant内存|RT_MEMORY_HBM，存放外置权重数据|
|P2P内存|RT_MEMORY_P2P_DDR，模型attr属性p2p_memory_size，单独申请|
|Session Scope内存|RT_MEMORY_HBM，模型attr属性session_scope_memory_size，单独申请|
|Host 内存|RT_MEMORY_HOST，模型attr属性host_memory_size，单独申请|
|Host SVM内存|RT_MEMORY_HOST_SVM，模型attr属性host_svm_size，单独申请|
|Variable内存|RT_MEMORY_HBM，存放变量数据，单独申请|

7 、 此次迭代离线模型IO更新，具体实现如下：

![Screenshot from 2026-03-31 09-25-15.png](https://raw.gitcode.com/user-images/assets/8805888/8a7a3826-8200-44dc-becf-83bdeec29337/Screenshot_from_2026-03-31_09-25-15.png 'Screenshot from 2026-03-31 09-25-15.png')

    1）解析TaskDef，按照计算图拓扑序获取所有task的args信息，存入ArgsInfo结构体中。
         struct ArgsInfo {
         std::vector<uint64_t> args_sizes;  //task args size
         std::vector<uint64_t> args_offset; //task args offset
         std::multimap<uint64_t, uint64_t> io_addr_offset_map; // mapping between compiled offset addr to host arg offset addr 
         uint64_t host_args_len = 0U; // 已分配args长度
        };
        
    2）解析模型的Model IO偏移地址，按照顺序存放到结构体 std::vector<uint64_t> sort_mode_io_addr_offsets中，先放Data节点地址后放置NETOUTPUT节点地址，多个Data的场景按照Data中index属性排序，NETOUTPUT节点只有一个，按照节点创建后地址添加的顺序排列。
      Status SortModeIoAddrOffsets(const std::vector<ge::NodePtr> &data_nodes,
      const std::vector<ge::NodePtr> &netoutput_nodes, std::vector<uint64_t> &sort_mode_io_addr_offsets) {}
    
    3) 根据步骤1中的args_offset大小，创建host侧args表std::vector<ArgsInfo> args_info_，结构体如下，根据host_args_len长度，申请device侧args内存。
       struct ArgsInfo {
          void *host_addr;
          void *dev_addr;
          size_t size;
       };
       
    4）遍历sort_mode_io_addr_offsets中IO 偏移，从args_info.io_addr_offset_map查找相同的偏移地址，找到模型IO与taskDef中相同的地址，按顺序放入结构体 std::vector<std::vector<void *>> iow_args_addrs_中
    
    5）模型执行时从iow_args_addrs_中按顺序更新地址，执行是执行拷贝操作






