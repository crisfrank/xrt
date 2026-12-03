# XIA Image ABI 草案

## 1. 状态

本文是 compiler、runtime loader 和 XIA ISA executor 之间的设计草案，**尚未冻结，
也尚未实现**。

当前仓库中的 `XIA_SIM_ABI_VERSION=1.0` 只为 compiler/runtime 集成边界预留了版本号。
目前没有可序列化的 XIA device image，也不能把 HostRef 的 C++ closure 看作 Image
ABI v1。

冻结 Image ABI 前必须至少确定：

- XIA 数据字节序；
- ISA v1 指令编码；
- device address width 和 address space；
- kernel calling convention；
- scalar、aggregate、pointer 参数布局；
- image 容器、section 和 relocation；
- executor 的 kernel entry/exit 语义。

## 2. 设计目标

Image ABI 应满足：

- compiler 与 runtime/executor 可以独立升级并做显式兼容检查；
- image 不依赖 host C++ ABI；
- 同一 image 在相同 ISA/executor 版本上确定性执行；
- loader 在执行前即可拒绝损坏或不兼容的 image；
- kernel entry、参数布局和所需 feature 可枚举；
- 不存在 image 时绝不静默执行 HostRef 函数；
- 格式足够小，第一版解释器容易实现和测试。

不应把以下内容写入持久化 image：

- host raw pointer；
- C++ function pointer、vtable、RTTI；
- `std::function` 或 lambda object；
- 未版本化的 host-native `struct` 内存镜像。

## 3. 四个不同的 ABI 边界

必须区分：

1. **Host Runtime ABI**：host 程序调用 `cudaMalloc`/launch/runtime 的 C ABI；
2. **Image Container ABI**：磁盘或内嵌 byte blob 的布局；
3. **Kernel Launch ABI**：grid/block 和参数如何提交给某个 image entry；
4. **XIA ISA/Calling ABI**：executor 启动 entry 时寄存器和 memory 的初始状态。

版本号可以关联，但不能假设修改其中一个边界对另外三个没有影响。

## 4. 字节序决策

### 4.1 当前冲突

llvm-xw 当前使用：

```text
E-m:e-p:64:64-i64:64-n64-S64
```

`E` 表示 XIA 目标大端；常用开发 host x86_64 是小端。

CUDA `cudaMemcpy` 接口只有：

```text
destination + source + byte count + direction
```

它没有元素类型。runtime 不知道一段字节代表：

- `float[]` 或 `int[]`；
- 包含不同宽度字段和 padding 的结构体；
- 图片、压缩数据或其他必须逐字节保持的 blob；
- 内嵌 device pointer 的聚合。

所以 runtime 不能通过“所有 H2D 都 swap”修复大小端冲突。这样会破坏 byte buffer、
8 位数据、混合类型、结构体布局和 device-to-device copy。

### 4.2 建议

**建议在 ISA/Image ABI 冻结前把 XIA data memory 改成小端。**

理由：

- CUDA 风格 memcpy 可以继续保持 byte-for-byte；
- host 初始化的 `float`/`int` 数组可被 XIA 普通 load 直接解释；
- 参数、结构体和调试 memory dump 更容易与 host 对照；
- `vector_add` 等测试不需要 typed staging。

如果决定保留大端，必须选择并文档化以下替代方案之一：

- 用户显式 serialize/deserialize；
- 新增 typed-copy API；
- Clang 为已知类型生成 staging/转换代码。

这些方案都不能覆盖通过 `void *`、别名或任意 byte buffer 进行的普通 CUDA memcpy，
因此不建议作为默认 CUDA 兼容模型。

### 4.3 Container byte order

Image container 的 header byte order 可以独立于 XIA data memory。建议 header 使用一种
固定 canonical order，并在 magic 后使用单字节字段声明格式，loader 逐字段解码，不把
输入直接 `reinterpret_cast` 成 host struct。

在最终决定前，本草案不给 magic 数值或整数 byte order 分配冻结值。

## 5. Image container

第一版 runtime-consumable image 建议由固定 header、section directory 和 section
payload 组成：

```text
+--------------------------+
| fixed image header       |
+--------------------------+
| section directory        |
+--------------------------+
| string table             |
+--------------------------+
| kernel table             |
+--------------------------+
| argument metadata        |
+--------------------------+
| code                     |
+--------------------------+
| rodata / initial data    |
+--------------------------+
| relocations (if allowed) |
+--------------------------+
```

### 5.1 Header 必需语义

header 至少包含以下逻辑字段；字段宽度和编码在 ABI 冻结时确定：

| 字段 | 含义 |
|---|---|
| magic | 识别 XIA image，避免把任意文件当作代码 |
| header size | 支持向后兼容地扩展 header |
| image ABI major/minor | container/metadata 兼容版本 |
| ISA major/minor | executor decode 版本 |
| container byte order | loader 如何解析多字节字段 |
| XIA data byte order | code 中 load/store 的目标字节序 |
| pointer width | 初始目标为 64 位，但必须验证 |
| flags/features | image 所需 executor feature |
| image size | 完整 blob 大小 |
| section directory offset/count | section 索引 |
| entry table offset/count | kernel entry 索引 |
| build ID/checksum | 可选的诊断和完整性字段 |

所有 offset/size 都以 image 起点为基准。loader 必须使用 checked arithmetic 验证
`offset + size`，不能依赖自然溢出。

### 5.2 Section

建议至少定义：

| Section | 作用 |
|---|---|
| `CODE` | 固定编码的 XIA 指令，只执行不可写 |
| `RODATA` | device 只读常量 |
| `DATA` | 有初始值的可写全局数据 |
| `BSS` | 仅记录大小和 alignment，加载时清零 |
| `KERNELS` | kernel entry 元数据 |
| `ARGS` | 参数描述表 |
| `STRTAB` | 名称与诊断字符串 |
| `RELOCS` | 如果 v1 允许未完全链接 image，则保存 relocation |

v1 可以先要求 image 完全预链接，从而拒绝 `RELOCS`，以缩小 loader 范围。无论选择
flat image 还是 ELF 外层，runtime 都需要上述等价语义。LLVM 中选择
`TargetLoweringObjectFileELF` 本身不代表这些能力已经存在。

section directory entry 至少需要 type、flags、alignment、file offset、file size 和
load size。alignment 必须非零、为受支持的幂次，并受 loader 上限约束。

## 6. Kernel entry metadata

每个 `__global__` entry 至少描述：

| 字段 | 含义 |
|---|---|
| stable kernel ID | launch stub 与 registry 的主要匹配键 |
| diagnostic name | trace 和错误消息使用，不作为唯一安全身份 |
| entry PC/code offset | executor 初始 PC |
| argument count | 参数描述数量 |
| argument table offset | 对应 `ARGS` 区域 |
| argument blob size/alignment | launch stub 打包约束 |
| required features | 例如未来的 float/shared/atomic |
| static shared bytes | 当前必须为 0 |
| max block dimensions/work-items | compiler 声明的约束 |

kernel ID 不应只使用未限定的源代码函数名。可以由完整 mangled name、module identity
和 ABI version 生成，但具体算法必须在冻结前固定，并处理 hash collision。

## 7. 参数 ABI

### 7.1 参数描述项

每个参数描述项建议包含：

- kind：`SCALAR`、`DEVICE_POINTER`、`BY_VALUE_AGGREGATE`；
- scalar type/bit width，或至少足以验证大小与转换规则的信息；
- blob offset、size、alignment；
- target address space；
- flags，例如只读 pointer；
- 可选的 aggregate layout ID。

第一版应拒绝未知 kind，而不是按 raw host bytes 猜测。

### 7.2 Scalar

host launch stub 根据 metadata 把 scalar 写入参数 blob。scalar 的 byte order 必须由
ABI 明确，而不是使用 host-native struct packing。loader/executor 可按目标规则读取。

### 7.3 Device pointer

参数中不得保存可持久化 host address。launch 时 runtime 把公开的 opaque pointer
解析为 allocation，并编码为 XIA device virtual address 或 allocation handle。

executor 每次 load/store 都必须验证：

- address 属于活动 allocation 或已映射 image segment；
- 访问范围没有越界；
- alignment 符合 ISA 规则；
- 写操作没有命中只读 segment。

### 7.4 Aggregate

aggregate 是跨端 ABI 最容易出错的部分。冻结前必须定义字段 alignment、padding、
嵌套 aggregate、vector type 和 pointer field 的规则。初始实现可以只支持 scalar 和
device pointer，并对 by-value struct 返回 `cudaErrorNotSupported`。

## 8. Launch ABI

Host Runtime API 收到 launch 后，在逻辑上提交：

```text
image handle
kernel ID
gridDim
blockDim
dynamic shared-memory bytes
stream handle
argument blob
argument descriptors/version
```

这是一组语义字段，不代表可以把某个 host C struct 的 padding 原样持久化。

当前 HostRef 的 launch template 最终生成 `std::function<void()>`。真正 XIA launch
必须改为 image handle + kernel ID + 参数 blob，且不能保留可调用的 host kernel
closure。

### 8.1 当前 v0.1 限制

当前 runtime 只支持：

- `stream == nullptr`；
- `dynamic shared-memory bytes == 0`；
- 每个 block 最多 1024 个 work-item；
- 确定性、顺序的 run-to-completion work-item。

当前不支持：

- shared memory；
- barrier；
- atomic；
- stream 调度或 kernel 并发。

Image metadata 如果声明这些 feature，loader 或 launch validation 必须立即返回
`cudaErrorNotSupported`。

## 9. XIA kernel calling convention

Image ABI 和 LLVM calling convention 必须对同一组初始状态达成一致。至少需要定义：

- kernel entry 时 PC；
- grid/block dimensions 与各 builtin 的取值来源；
- 参数 blob 基址/大小放在哪个专用寄存器或 launch context；
- stack pointer 初始值、方向和 alignment；
- 通用/浮点寄存器初始状态；
- device global/constant address space；
- kernel 正常完成的 `RET`/`EXIT` 语义；
- fault 如何传播为 runtime error。

XIA v0 当前的抽象 `RET` 没有真实 return-address 或 kernel-exit 编码，不能直接充当已
冻结的 entry/exit ABI。

为了减少普通程序 ABI 对 kernel bring-up 的阻塞，第一版可以定义专门的 XIA kernel
calling convention：kernel 不被普通 device `call` 调用，参数通过 launch context
取得，退出返回 executor。后续再增加通用函数调用 ABI。

## 10. Loader 验证顺序

建议 loader 按以下顺序 fail closed：

1. blob 非空且足以读取最小 header；
2. magic 和 header size 合法；
3. image ABI major 兼容，minor 不超过 loader 能力；
4. container/data byte order、pointer width、ISA version 可支持；
5. image size 与实际 blob 一致；
6. section/entry count 不超过资源上限；
7. 所有 table、string、section range 无溢出且位于 blob 内；
8. section alignment、重叠和权限合法；
9. kernel/argument metadata 引用合法；
10. required features 全部由 executor 支持；
11. relocation 全部受支持并成功应用；
12. 映射为不可变 registry 后才允许 launch。

任何失败都不得留下部分注册的 image。

## 11. 版本与兼容

建议采用 major/minor：

- major 不同：不兼容，拒绝；
- loader minor 大于或等于 image minor：在 feature/字段检查通过后接受；
- image 使用未知 required feature：拒绝；
- 可忽略信息必须明确标记 optional，不能根据“未知字段似乎为零”猜测。

ISA version 和 Image ABI version 分开：

- 改变 opcode/encoding/指令语义时递增 ISA version；
- 改变 container、entry 或参数布局时递增 Image ABI；
- 改变 Host Runtime C API 时独立管理 Host Runtime ABI。

## 12. 可观测性

真实 XIA 路径的 trace 至少应打印：

- `engine=xia-isa-vN`；
- image build ID 和 Image/ISA ABI；
- kernel ID/name、entry PC；
- grid/block、参数 blob 大小；
- loader 或 execution fault 的稳定错误码。

调试模式可增加 instruction trace、register dump 和 memory access trace，但不能把
HostRef trace 标成 XIA trace。

## 13. 冻结前检查表

- [ ] 确定 XIA data memory 小端或大端；
- [ ] 固定 pointer width 和 device virtual-address 模型；
- [ ] 固定 ISA v1 的 opcode 和 encoding；
- [ ] 固定 kernel entry/exit calling convention；
- [ ] 固定 container header 和 section directory 字段宽度；
- [ ] 确定 flat image、ELF 或二者的封装关系；
- [ ] 确定是否允许 relocation；
- [ ] 固定 kernel ID 生成规则；
- [ ] 固定 scalar/pointer 参数 packing；
- [ ] 决定 aggregate 首版支持范围；
- [ ] 为每个 loader 验证分支添加负向测试；
- [ ] 用手工 image 对 executor 做 golden-state 测试；
- [ ] 用编译器生成 image 跑通 `vector_add`；
- [ ] 验证 XIA 路径没有 HostRef fallback。

在这些决策完成并有 producer/consumer 双向测试前，不应把 Image ABI 1.0 声明为稳定。
