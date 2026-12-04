# MegaMoE 整网 Timer 接入

FSDPTurbo 跑整网 profiling 时，可同时保存选定 MegaMoE 调用的前反向 Perfetto JSON。W8A8 和 BF16 共用 `TrainingTimerSession`。用 `DEEPEP_MEGAMOE_TIMER=ON`、`DEEPEP_MEGAMOE_TIMER_DETAIL=OFF` 构建 wheel。整网采集沿用正常训练的通信配置和启动顺序，跑分专用的设备启动 barrier 保持关闭。

## 指定第几步

这份接入约定用 **从 1 起算的优化器步号**。FSDPTurbo 在每个 microbatch 进入 `train_step()` 前传 `step = self._global_step + 1`。同一次梯度累积的 microbatch 使用相同的 `step`，`microbatch` 按组内从 0 编号。层号用 MegaMoE backend 收到的 `layer`，W8A8 分块时另传从 0 编号的 `chunk`。

例如采第 **100** 个优化器步、层号 **12**、全局 rank **0**、第一个 microbatch 和 chunk。从头训练时，可把整网 profiler 窗口设为下面这样。这里的 `run.profile` 是现有 FSDPTurbo 配置。

```yaml
run:
  profile:
    enabled: true
    ranks: [0]
    skip_first: 98
    wait_steps: 0
    warmup_steps: 1
    active_steps: 1
    repeat: 1
```

第 99 步 warmup，第 100 步采集。若从已完成 95 步的 checkpoint 恢复，`skip_first` 改为 3，其余保持相同。算子 session 的 `steps` 仍填 `(100,)`。如果已有更大的 profiling 窗口，只需保证第 100 步在其中的 `RECORD` 或 `RECORD_AND_SAVE` 阶段。

## 框架侧三处改动

以下接入位置以已核对的 FSDPTurbo `c793fbd` 为例。

1. 在 `fsdp_turbo/training/profiler.py` 创建整网 profiler 时，为采集的进程创建一个 session。用本次运行专属的 `profile_run_dir`，`global_rank` 从 `dist.get_rank()` 取。将下例的步、层、rank 和采集上限接到框架侧配置。

   ```python
   from deep_ep_experimental.megamoe.timer import TrainingTimerSession

   timer_session = TrainingTimerSession(
       profile_run_dir / "megamoe",
       global_rank=global_rank,
       steps=(100,),
       layers=(12,),
       ranks=(0,),
       microbatches=(0,),
       max_captures=1,
   )
   ```

   `max_captures` 是一个 session 在本 rank 采集的总调用数。要采两个指定 microbatch，配置对应的 `microbatches` 并把上限设成 2。普通训练未启用整网 Timer 时，框架可将 `timer_session` 设为 `None`，直接走既有调用。

2. 在 `fsdp_turbo/training/trainer.py` 每个 microbatch 开始时，把步号、microbatch 编号、profiler 状态传给 backend。在 `fsdp_turbo/ops/mega_moe/mega_moe_ascendc.py` 包住一次真实的 `self.compute(...)`。BF16 在单次调用处包，W8A8 在 chunk 循环里逐次包。下面的 `compute` 是调用原有 `self.compute(...)` 并返回原结果的无参函数。

   ```python
   from contextlib import nullcontext

   import torch

   def compute_with_timer(compute, buffer, session, prof, *, step, layer, microbatch, chunk=0):
       if session is None:
           return compute()
       action = getattr(getattr(prof, "current_action", None), "name", None)
       active = (
           action in ("RECORD", "RECORD_AND_SAVE")
           and torch.is_grad_enabled()
           and chunk == 0
       )
       with session.capture(
           buffer, step=step, layer=layer, microbatch=microbatch, chunk=chunk, active=active,
       ) as marker:
           scope = torch.profiler.record_function(marker) if marker else nullcontext()
           with scope:
               return compute()
   ```

   示例只取 chunk 0。要采其他 chunk，调整 `active` 中的选择条件。如果 profiler 封装未暴露 `current_action`，用创建 profiler 时的同一个 schedule，根据当前 profiler 相对步号判断。断点恢复后相对步号和绝对训练步号仍分别取值。

   一次 capture 对应一次前向及其 autograd backward。同一 buffer 的采集范围只包住一次 `self.compute`。退出范围后，这次调用的 backward 仍会填对应的 Timer，因此多个 microbatch 逆序反向时各自成对。

3. 在现有的 `on_trace_ready` 中先调用原有整网 trace handler，再调用 `timer_session.flush()`。profiling context 退出后可以再 flush 一次，清理窗口末尾才完成的 backward。flush 只导出已经配对的调用，`pending_count` 可用于检查还有多少调用待导出。回读前按设备同步一次，已导出 pair 的 Timer 张量随后释放。

   ```python
   def on_trace_ready(prof):
       existing_trace_handler(prof)
       if timer_session is not None:
           timer_session.flush()
   ```

## 产物与核对

上例输出目录为 `megamoe/global_rank_0/step_100/layer_12/microbatch_0/chunk_0/call_id_0/`。目录内保存 `rank_<EP rank>_forward_trace.json`、`rank_<EP rank>_backward_trace.json`、原始 bin 和 `rank_<EP rank>_capture.json`。manifest 的 `metadata.profiler_label` 与整网 profiler 中的标记一致，前反向图共用该次调用的设备相对时间基准。

如果希望把解析移到训练结束后，回调改用 `timer_session.flush(parse=False)`，再用原有解析器导出 JSON。下面的 `EP_RANK` 取 manifest 的 `rank`，外层目录已经记录全局 rank。

```bash
python -m deep_ep_experimental.megamoe.timer.bf16 "$CAPTURE_DIR" --ranks "$EP_RANK" --no-include-wait
```

首轮核对第 100 步对应层只生成指定 microbatch 的一对文件，整网 trace 可搜到相同 label。随后用两个 microbatch 验证逆序反向配对，并在同输入下核对开启采集前后的输出和梯度逐 bit。
