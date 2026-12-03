# XIA SIM 架构

## 1. 文档目的

本文区分两个经常被混淆的目标：

1. **HostRef bring-up**：用 host C++ 执行 kernel，先验证 CUDA 风格 API 和测试程序；
2. **XIA device 执行**：Clang 生成 device IR，XIA 后端生成 image，SIM 执行 XIA ISA。

当前仓库已经完成第一条路径的 `vector_add`，第二条路径尚未完成。两条路径可以共享
runtime API 和测试，但不能共享“已经执行 XIA 指令”这一结论。

## 2. 当前 HostRef 架构

当前数据流如下：

```text
tests/vector_add.cu
        |
        | tools/xiasimcc.py 改写 <<<
        v
临时 host C++ 源文件
        |
        | /home/xuwen/projects/llvm-xw/install/release/bin/clang++
        | target: x86_64 host，使用 Clang host ABI
        v
x86_64 可执行文件 + libxia_sim_runtime.a
        |
        | cudaMalloc/cudaMemcpy/launch/synchronize
        v
host-reference-v1
        |
        | 顺序遍历 grid/block，设置 thread_local builtins
        v
直接调用编译成 host 函数的 kernel body
```

关键实现事实：

- `__global__` 在 HostRef 编译时是兼容宏，不形成真正的 device entry；
- kernel 参数通过普通 C++ 函数调用传递；
- kernel closure 使用 `std::function<void()>`，它只是进程内实现细节；
- “device allocation” 当前是 runtime 跟踪的 host allocation；
- `cudaMemcpy` 最终执行无类型的 `memmove`；
- 每个 work-item 运行到结束后才执行下一个 work-item；
- non-null stream 和非零 dynamic shared-memory launch 会返回
  `cudaErrorNotSupported`；
- 请求 `XIA_SIM_EXECUTOR=xia` 时会明确拒绝 HostRef kernel。

这个模型适合验证不需要线程间通信的 `vector_add`，不能正确模拟 barrier、shared
memory、atomic 或并发 stream。

## 3. llvm-xw 中 XIA v0 的实际边界

XIA v0 当前具有 triple、DataLayout、TargetMachine、SelectionDAG 和汇编打印骨架，
但能力被刻意限制为：

```text
LLVM IR: define void @empty() { ret void }
                         |
                         v
XIA 文本汇编: empty:  ret
```

当前约束：

- 只接受 C calling convention 的 `void(void)`；
- 有参数、非 void 返回、可变参数或函数调用都会失败；
- 只有 `R0` 和 `SP` 两个 64 位寄存器，`SP` 被保留；
- 唯一机器指令是没有固定编码的抽象 `RET`；
- 没有算术、分支、访存、浮点、栈帧或 atomic；
- MC 层没有 code emitter/object writer，不能生成 `.o`；
- Clang 尚无 XIA TargetInfo、driver 和 CUDA offload 接入。

`TargetLoweringObjectFileELF` 和 ELF 风格汇编 directive 并不等价于已经能够生成或装载
ELF 目标文件。

## 4. 最终双编译链

最终 `.cu` 必须被明确拆成 host 和 device 两条链。

### 4.1 Host 链

```text
.cu 的 host 部分
    -> Clang CUDA host compilation
    -> x86_64 LLVM IR / object
    -> host linker
    -> host executable
```

host 可执行文件包含：

- 用户的 `main` 和校验逻辑；
- `cudaMalloc`、`cudaMemcpy`、launch、synchronize 等调用；
- 由编译器生成的 kernel launch stub；
- XIA device image 的注册信息或外部 image 标识；
- 对 `libxia_sim_runtime` 稳定 C ABI 的调用。

开发环境的 host compiler 是：

```text
/home/xuwen/projects/llvm-xw/install/release/bin/clang++
```

最终 runtime 边界必须是稳定的 C ABI。当前 HostRef 中的 C++ 模板、lambda、
`std::tuple` 和 `std::function` 不得成为跨编译器、跨进程或持久化 image ABI。

### 4.2 Device 链

```text
.cu 的 __global__/__device__ 部分
    -> Clang CUDA device frontend
    -> XIA device LLVM IR
    -> XIA LLVM backend
    -> XIA object / linked device image
    -> bundler 或 host-side registration
```

这条链至少需要：

- Clang XIA TargetInfo 和 CUDA device toolchain 接入；
- kernel calling convention、参数和返回 ABI；
- XIA address space 与 device pointer 规则；
- `threadIdx`、`blockIdx`、`blockDim`、`gridDim` lowering；
- i32/i64 算术、比较、分支和地址计算；
- f32 load/add/store；
- 寄存器分配、spill、frame 和必要的函数调用；
- 指令固定编码、relocation、object/image emission；
- kernel entry metadata 和 image 注册。

### 4.3 Runtime launch 链

```text
host launch stub
    |
    | kernel ID + grid/block + 参数描述
    v
XIA SIM runtime
    |
    +--> image registry
    +--> XIA image loader
    +--> allocation/device-address translation
    `--> XIA ISA executor
             |
             `--> 每个 work-item 的寄存器、PC、memory 和 builtin 状态
```

runtime 必须根据 kernel ID 找到已注册 image 和 entry。找不到、版本不匹配或 image
无效时必须返回错误，不能调用同名 host 函数作为隐式兜底。

## 5. 组件职责

| 组件 | 当前状态 | 最终职责 |
|---|---|---|
| `xiasimcc.py` | HostRef 源码改写器 | 过渡工具；最终由 Clang host/device 流程替代 |
| CUDA 兼容头 | 有最小 API/builtin | 定义公开 host API，并与 Clang CUDA 解析兼容 |
| Runtime | Host allocation、copy、launch queue | 管理 allocation、image、参数、错误和 executor |
| HostRef executor | 可运行 `vector_add` | 作为 API 语义参考与差分测试 oracle |
| XIA image loader | 不存在 | 校验、映射、relocate、注册 kernel entry |
| XIA ISA executor | 不存在 | 解码并执行固定版本 XIA 指令 |
| XIA LLVM backend | `void(void)->ret` 文本汇编 | 生成与 executor 一致的 XIA device image |
| Clang XIA/CUDA 接入 | 不存在 | 生成 host stub 与 XIA device IR |

## 6. Host ABI 与 kernel launch ABI

### 6.1 Host ABI

host runtime API 继续使用 `extern "C"`，避免把 C++ 标准库 ABI 暴露在边界上。公开
结构需要固定宽度字段、明确 size/version 字段，且不能包含：

- `std::function`、`std::vector`、`std::string`；
- host lambda 的类型或地址；
- 依赖 host compiler 布局的未版本化 C++ 类；
- 可持久化 image 中的 host raw pointer。

### 6.2 Kernel 参数

最终 launch stub 应生成参数 blob 和参数描述表。每个参数至少需要：

- kind：scalar、device pointer 或受支持的聚合；
- size、alignment、blob offset；
- 对 scalar/aggregate 的目标端字节序规则；
- 对 pointer 的 device virtual address/handle 转换规则。

HostRef 当前直接捕获 C++ 参数，只能作为开发期实现，不能作为最终参数 ABI。

### 6.3 Device pointer

当前 `cudaMalloc` 返回的值实际是 host address。最终 executor 不应直接把它当作可
解引用 host pointer。runtime 需要维护：

```text
opaque cuda pointer / device virtual address
                   -> allocation record
                   -> simulator backing storage
```

device code只能访问经验证的 device address。越界、未对齐和已释放地址需要确定性报错。

## 7. Image loader

loader 是 compiler 和 executor 之间的版本化边界，至少要完成：

1. 校验 magic、header size、Image ABI 和 ISA version；
2. 校验 endianness、pointer width 和所需 feature；
3. 对所有 offset/size 做溢出与越界检查；
4. 映射 text、rodata、data/bss 和 kernel metadata；
5. 应用受支持 relocation，或拒绝未预链接 image；
6. 建立 kernel ID/name 到 entry PC 的 registry；
7. 验证 entry 的参数布局与 launch stub 一致；
8. 在失败时返回稳定错误并给出 trace 原因。

loader 不应执行 host function pointer，也不应因为 image 缺失而选择 HostRef。

## 8. XIA ISA executor

第一版 executor 建议采用确定性的解释器：

- 每个 work-item 独立保存 PC、通用/浮点寄存器和状态；
- grid/block/builtin 由 launch context 初始化；
- 指令 decode 严格按 ISA version；
- load/store 经过统一 memory subsystem；
- 非法 opcode、越界、未对齐、除零等行为固定并可测试；
- 提供 instruction trace、register dump 和 memory fault 信息。

为了先跑通 `vector_add`，最小 ISA 子集仍需包含：

- 64 位地址和 device pointer；
- 32/64 位整数移动、乘加、比较与条件分支；
- 32 位浮点 load/add/store；
- builtin 读取；
- kernel return/exit。

在只支持 run-to-completion work-item 的阶段，不得声称支持：

- shared memory；
- barrier；
- atomic；
- stream 并发。

这些能力需要执行器调度、内存一致性和同步语义共同设计，不能只增加几个 API 名称。

## 9. 字节序是架构决策，不是 loader 小细节

当前 XIA DataLayout：

```text
E-m:e-p:64:64-i64:64-n64-S64
```

其中 `E` 表示大端；host x86_64 为小端。`cudaMemcpy` 只复制字节，不携带元素类型。
runtime 无法判断一段内存应该按 `float`、`int`、结构体字段还是完全不转换。

因此：

- image header 可以选择固定的 canonical byte order，并由 loader 显式解析；
- kernel 参数因为有 metadata，可以按明确规则编码；
- 任意 device allocation 的 H2D/D2H 数据不能由 runtime 隐式类型化换端。

为了让任意 CUDA 风格 memcpy 保持字节透明，同时让 host 生成的数据能被 device 的普通
load 正确解释，建议在 ABI 冻结前把 XIA data endianness 改为小端。若选择继续大端，
API 必须要求显式 serialization/typed transfer，且需要承认它不等价于通常的 CUDA
memory-copy 模型。

## 10. 分阶段验收

### 阶段 A：当前 HostRef

- `vector_add` 输出 `TEST PASSED`；
- trace 明确为 `engine=host-reference-v1`；
- `XIA_SIM_EXECUTOR=xia` 明确失败。

### 阶段 B：Image ABI/loader

- loader 能接受最小合法 image；
- 截断、错误版本、错误字节序、越界 section 全部被拒绝；
- kernel registry 可定位 entry；
- 仍可用手工构造 image 测试，不依赖完整编译器。

### 阶段 C：XIA ISA executor

- 手写固定编码程序可执行算术、分支、load/store 和 builtin；
- golden trace 与最终寄存器/内存状态可重复；
- 非法访问具有确定错误。

### 阶段 D：XIA 编译器端到端

- Clang 将 `.cu` 拆成 host/device；
- XIA backend 生成 loader 可接受的 image；
- host launch stub 注册并提交该 image；
- trace 明确显示 XIA engine 和 XIA 指令；
- `vector_add` 输出 `TEST PASSED`；
- 测试中不存在 HostRef kernel function/closure 的执行路径。

只有完成阶段 D，才能宣称“`vector_add` 通过 XIA 自定义后端端到端运行”。

## 11. HostRef device printf 数据通路

当前 printf 实现刻意放在 xrt，而不是给 XIA v0 虚构一条“打印指令”：

```text
CUDA-style source
  -> xiasimcc 仅扫描 __global__/__device__ 函数体
  -> printf/std::printf/::printf 改写为稳定 C 符号 xiaSimDevicePrintf
  -> RuntimeState::execute 建立当前 launch 的 thread-local 捕获上下文
  -> 每个 work-item 的格式化文本追加到 launch 私有有界缓冲
  -> launch 完成（即同步排空队列时）一次性写入 stdout
```

这种设计让 host 输出和 kernel 输出保持分层，也保证当前串行调度下的可重复顺序。
默认缓冲上限是 1 MiB，`XIA_SIM_PRINTF_BUFFER_SIZE` 可以覆盖；溢出不会让整个
kernel launch 失败，但该次 `printf` 返回 `-1`，runtime 会明确报告输出被截断。

`xiaSimDevicePrintf(const char *, ...)` 是 HostRef 编译/运行时 ABI，不是最终 image
wire ABI。它当前使用 host varargs 和 `vsnprintf`，不能被 XIA ISA executor 直接复用。
最终 device 路径应让编译器生成不依赖 host `va_list` 的版本化记录，至少包含格式串
标识、参数个数、每个参数的类型/宽度及 payload；executor 只负责提交记录，runtime
负责容量控制、排序和主机输出。
