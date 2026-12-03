# XIA SIM Runtime

本仓库是 XIA 软件仿真环境的 runtime 原型。目前已经可以运行
`tests/vector_add.cu`，但必须准确理解这个结果：

> **当前跑通的是 `host-reference-v1`（简称 HostRef），不是 XIA 指令集后端。**

HostRef 的价值是先稳定 CUDA 风格的 host API、launch 行为、错误处理和端到端
测试。它不能证明 XIA LLVM 后端已经能够编译或执行 CUDA device code。

## 当前状态

当前可用能力：

- `cudaMalloc`、`cudaFree`、同步版 `cudaMemcpy`、`cudaMemset`；
- 单设备查询和选择；
- CUDA 风格的 `<<<grid, block>>>` launch；
- `threadIdx`、`blockIdx`、`blockDim`、`gridDim`；
- 确定性的 1D/2D/3D 网格遍历；
- launch 入队、`cudaDeviceSynchronize` 和 last-error 语义；
- HostRef 端到端 `vector_add`；
- 当请求真正的 XIA executor 时明确失败，绝不静默回退到 HostRef。

当前明确不支持：

- `__shared__` 和动态 shared memory；
- `__syncthreads()` 等 block barrier；
- atomic 操作；
- 非空 stream、异步 stream 调度和并发 kernel；
- XIA device image 的装载或执行。

### HostRef 到底做了什么

`tools/xiasimcc.py` 是 bring-up 驱动，不是最终的 XIA device compiler。它会：

1. 把 `.cu` 中的 kernel launch 改写为 XIA SIM runtime 调用；
2. 把 `__global__` 等 CUDA 声明关键字作为兼容宏处理；
3. 使用 host `clang++` 把整个程序编译成普通 x86_64 可执行文件；
4. 由 runtime 在 host 上逐个设置 CUDA builtin，并直接调用 C++ kernel 函数。

因此当前 kernel 使用的是 **Clang 的 x86_64 host ABI**，执行的是 host 指令。当前
路径不会产生 XIA 汇编、XIA 目标文件或 XIA device image。

`xiaSimGetExecutionEngine()` 会返回 `host-reference-v1`。如果设置
`XIA_SIM_EXECUTOR=xia`，runtime 会因为没有 compiler-produced XIA image 而返回
`cudaErrorNotSupported`。

## 构建与测试

项目约定使用 `llvm-xw` 安装目录中的 Clang：

```bash
cd /home/xuwen/projects/xrt

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_COMPILER=/home/xuwen/projects/llvm-xw/install/release/bin/clang++ \
  -DXIA_SIM_BUILD_TESTS=ON

cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

测试集包含三条关键路径：

- runtime 单元测试；
- HostRef `vector_add` 端到端测试；
- 请求 XIA executor 时必须失败的防静默回退测试。

## 手动运行 vector_add

运行 CMake 已生成的端到端程序：

```bash
cd /home/xuwen/projects/xrt
XIA_SIM_TRACE=1 ./build/tests/e2e/vector_add
```

预期输出包含：

```text
[xia-sim] engine=host-reference-v1 ...
TEST PASSED
```

也可以手动调用 bring-up 驱动：

```bash
cd /home/xuwen/projects/xrt

python3 tools/xiasimcc.py \
  --compiler /home/xuwen/projects/llvm-xw/install/release/bin/clang++ \
  --runtime-root /home/xuwen/projects/xrt \
  --runtime-library /home/xuwen/projects/xrt/build/libxia_sim_runtime.a \
  --verbose \
  /home/xuwen/projects/xrt/tests/vector_add.cu \
  -o /home/xuwen/projects/xrt/build/vector_add-hostref

XIA_SIM_TRACE=1 /home/xuwen/projects/xrt/build/vector_add-hostref
```

验证“没有静默伪装成 XIA”：

```bash
cd /home/xuwen/projects/xrt
XIA_SIM_EXECUTOR=xia XIA_SIM_TRACE=1 ./build/tests/e2e/vector_add
```

该命令当前应以非零状态退出，并说明 XIA executor 需要编译器生成的 XIA image。
这是预期行为。

## 与 llvm-xw 中 XIA 后端的关系

`/home/xuwen/projects/llvm-xw` 中的 XIA v0 目前只是 LLVM 后端最小骨架：

- triple 为 `xia64-xia-none`；
- DataLayout 当前是 `E-m:e-p:64:64-i64:64-n64-S64`；
- 只接受 C calling convention 的 `void(void)` 函数；
- 只定义了一个尚无二进制编码的抽象 `ret`；
- 只能输出这一最小用例的文本汇编；
- 尚不能生成 XIA 目标文件或可装载 device image。

所以 `vector_add` 所需的 kernel 参数 ABI、整数和浮点运算、比较分支、地址计算、
load/store、thread builtin lowering、指令编码及 image loader 都还没有接通。

### 必须尽早决定字节序

XIA 当前 DataLayout 是大端，而开发 host x86_64 是小端。CUDA `cudaMemcpy` 是无类型
字节复制：runtime 不知道复制的是 `float[]`、`int[]`、结构体、padding 还是混合数据，
不能可靠地自动交换字节。

例如把 host 上的 `float` 原样复制给大端 XIA 后，XIA 的 32 位 load 会按相反字节序
解释同一组字节，`vector_add` 将得到错误数值。为了保持 CUDA 风格的透明 memcpy，
**建议在 ISA/Image ABI 冻结前把 XIA 数据内存确定为小端**。如果坚持大端，就必须引入
显式序列化或编译器生成的 typed staging；这将不再是普通 CUDA memcpy 语义。

详细设计见：

- [架构说明](docs/ARCHITECTURE.md)
- [XIA Image ABI 草案](docs/XIA_IMAGE_ABI.md)

## 目录

```text
include/cuda_runtime.h       CUDA 风格公开接口
include/xia_sim/             runtime/launch/version 接口
src/runtime.cpp              HostRef runtime 实现
tools/xiasimcc.py            HostRef bring-up 编译驱动
tests/vector_add.cu          端到端用例
tests/runtime_tests.cpp      runtime 单元测试
docs/ARCHITECTURE.md         当前与最终架构
docs/XIA_IMAGE_ABI.md        device image/launch ABI 草案
```

只有当编译器确实生成 XIA image、runtime loader 装载该 image、executor 解释 XIA
指令，并且 trace 明确显示 XIA engine 时，才能把测试结果称为“XIA 后端端到端通过”。

## Kernel 侧 `printf`（HostRef）

在 `__global__` 或 `__device__` 函数体中可以直接使用 C 风格 `printf`：

```cpp
__global__ void kernel(int value) {
  printf("block=%u thread=%u value=%d\n",
         blockIdx.x, threadIdx.x, value);
}
```

当前实现路径为：

```text
device 函数中的 printf
  -> xiasimcc 定向改写为 xiaSimDevicePrintf
  -> host-reference-v1 按 work-item 执行并写入 launch 私有缓冲
  -> cudaDeviceSynchronize（或其他隐式同步 API）排空队列
  -> runtime 按确定顺序刷新到 stdout
```

语义约定：

- 只改写显式带 `__global__`/`__device__` 的函数体，host 代码中的 `printf` 不变；
- 当前顺序与 HostRef 的串行遍历一致：block z/y/x，再 thread z/y/x；
- 每个 launch 默认最多缓冲 1 MiB，可用 `XIA_SIM_PRINTF_BUFFER_SIZE`（字节）调整；
- 缓冲溢出时保留可容纳的前缀、返回 `-1`，并向 stderr 报告截断；
- 成功时返回格式化后的字符数；在 kernel 执行上下文之外调用会返回 `-1`；
- 格式解析暂时使用 host libc，因此支持范围与构建 xrt 的 host C/C++ runtime 一致。

这仍是 `engine=host-reference-v1` 的 bring-up 能力，不代表 XIA 后端已生成或执行
XIA ISA。真正的 XIA executor 需要由编译器把格式串和类型化参数写成 device record，
再由 simulator/runtime 读取记录并复用相同的缓冲、顺序和刷新语义。

验证命令：

```bash
ctest --test-dir build --output-on-failure
XIA_SIM_TRACE=1 ./build/tests/e2e/device_printf
```
