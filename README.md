# W8A8 MXFP8 负载均衡 MegaMoE

本分支可以独立检出、构建和测试。P1 训练使用 E4M3 操作数与 E8M0 scale，路由概率在第二层投影前乘入。每个逻辑专家的训练梯度由参数归属卡接收。副本可在物理执行卡上重组 WGrad 的 32 行量化组，测试同时提供按物理分组和固定逻辑分组的对照。

| 实现 | 源码入口 | 已覆盖范围 |
| --- | --- | --- |
| 原生 EP8 成本规划器 | [设备放置策略](experiments/megamoe/csrc/kernels/mega_moe/common/moonep_cost_placement.hpp) · [AIV 调用位置](experiments/megamoe/csrc/kernels/mega_moe/moonep_rank.cpp) · [SymmBuffer](experiments/megamoe/python/deep_ep_experimental/megamoe/api.py) | Ascend 950DT 单机八卡。规划器比较固定归属和逐个增加副本后的预计完成时间，复用 DeepEP 原生前反向、参数发布和归主内核。 |
| 可移植 MXFP8 前反向 | [PortableMegaMoe](experiments/megamoe/python/deep_ep_experimental/megamoe/portable_mxfp8.py) · [专家数值实现](experiments/megamoe/python/deep_ep_experimental/megamoe/mx_expert.py) | 独立实现 P1 数值、权重版本和重派发，支持每个源 rank 不同的有效 token 数。 |
| 拓扑规划与分层通信 | [路由与物理分组](experiments/megamoe/python/deep_ep_experimental/megamoe/topology_plan.py) · [分布式规划器](experiments/megamoe/python/deep_ep_experimental/megamoe/distributed_planner.py) · [有界分页通信](experiments/megamoe/python/deep_ep_experimental/megamoe/paged_transport.py) · [成本模型](experiments/megamoe/python/deep_ep_experimental/megamoe/cost_model.py) | CPU/Gloo、同机四卡 HCCL 两个逻辑域。EP64 有 CPU 路由重放，EP4096 有目录和对端配对检查。真实跨机吞吐待测。 |
| FSDPTurbo 适配 | [pre-down dispatcher](experiments/megamoe/python/deep_ep_experimental/megamoe/fsdpturbo_adapter.py) · [对照脚本](experiments/megamoe/tests/w8a8/validate_fsdpturbo.py) | 可移植路径上的 EP2 × eFSDP2，覆盖参数更新和 checkpoint 重算。 |

## 原生 EP8

在已加载 CANN 环境、装好匹配的 PyTorch 和 torch_npu 的 Linux Ascend950 机器上执行。构建脚本使用锁定的 SHMEM 与 CATLASS，并安装 wheel。下面的编译选项对应 P1 的 MTE 实验配置。[依赖版本](dependencies.lock.json)

```bash
git submodule update --init --recursive
export DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_TIMER=ON DEEPEP_MEGAMOE_UDMA=OFF
export DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE=1 DEEPEP_MEGAMOE_W8A8_DATA_STAGES=3
export DEEPEP_MEGAMOE_W8A8_SCALE_K_BLOCKS=16 DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH=1
bash experiments/megamoe/scripts/build.sh
```

在现有 W8A8 训练调用上设置 `flexbal=True`、`flexbal_proportional=True` 和 `flexbal_cost_ns=(533, 189180, 108134, 496463, 136448)` 即可复现 P1 的成本策略。五个整数的单位均为 ns，依次表示每个对齐行、归属端每个副本、执行端每个副本、启用副本路径的固定开销和候选间的估算误差。第五项可省略。省略整个 `flexbal_cost_ns` 参数即可在同一 wheel 上运行原 MoonEP 策略。这组系数标定于 EP8、每卡 4096 token、H=7168、F=2560、64 个 routed 专家、TopK=8。

八卡运行入口为 [run_training.py](experiments/megamoe/tests/w8a8/run_training.py)。它支持按 seed 生成输入或用 `--routes` 重放 int32 TopK ID，`--compare-fixed-dw` 启用固定归属 dW 对照。数值参考见 [training_reference.py](experiments/megamoe/tests/w8a8/training_reference.py) 和 [flexbal_reference.py](experiments/megamoe/tests/w8a8/flexbal_reference.py)。

## CPU 验证

在具有 C++17、NumPy、pytest 和支持 FP8 与 Gloo 的 PyTorch 环境中，从仓库根目录执行。四进程 Gloo 用例对照直接传输与分层传输，并覆盖空输入 rank、副本、输出回填和反向梯度。

```bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror \
  -I experiments/megamoe/csrc/kernels/mega_moe/common \
  experiments/megamoe/tests/w8a8/cost_placement_test.cpp -o /tmp/w8a8-cost-test
/tmp/w8a8-cost-test
OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo python -m pytest -q experiments/megamoe/tests/w8a8
```

同机 HCCL 检查由 [validate_hccl.py](experiments/megamoe/tests/w8a8/validate_hccl.py) 提供。在装好本分支 wheel 的四卡环境中运行 `torchrun --standalone --nproc-per-node=4 experiments/megamoe/tests/w8a8/validate_hccl.py --output runs/hccl`。

## 按行提前回传的反向变体

默认原生源码对应已在八卡验证的成本规划版本。首轮按行块提前交付 dP/dX 的实验使用了另一套原生反向调度，P1 对照中没有观察到稳定提速。分支自带[完整切换补丁](experiments/megamoe/variants/row-ready.patch)，可在单独工作目录还原该轮的内核、Host 接口和配套测试。

```bash
git worktree add --detach ../w8a8-row-ready HEAD
cd ../w8a8-row-ready
git apply experiments/megamoe/variants/row-ready.patch
# 使用上方相同的构建选项，建议在独立 Python 环境中安装此变体。
bash experiments/megamoe/scripts/build.sh
export DEEPEP_MEGAMOE_W8A8_ROW_PIPELINE=1
```

在该变体中，开关取 0 和 1 可用同一 wheel 对照。新设计的参考执行器与规划器保留在源码树中。原生构建携带所需的 DeepEP 运行时，第三方代码沿用各自许可。[项目许可](LICENSE) · [第三方许可](third-party/README.md)
