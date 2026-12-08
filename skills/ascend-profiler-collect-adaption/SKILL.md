---
name: ascend-profiler-collect-adaption
description: Use when collecting TorchNPU profiling from an existing vLLM Ascend service, capturing a bounded Prefill or Decode window, checking the resulting trace, or integrating torch_npu.profiler into an Ascend training, inference, or RL worker.
---

# TorchNPU Profiling 采集与接入

已有采集入口的服务直接复用。需要新增入口时，再把 `torch_npu.profiler` 接到实际执行 NPU 计算的 worker 上。

## 已有 vLLM Ascend 服务

先确认已部署的 Core、vLLM Ascend 和 TorchNPU 版本，以及服务启动时是否设置了 `--profiler-config`。若已启用采集，直接用 `/start_profile` 和 `/stop_profile`。若尚未启用，在下次获准启动的测试服务上通过启动参数配置。准备好探测命令和负载，按实际采集目标核验输出。 [在线采集步骤与纯 Decode 验收](references/inference_best_practices.md)

## 框架接入

- **推理**。放在实际执行 forward 的 worker。控制请求从服务入口传到对应 worker。启动配置和已有 profiler 封装优先复用。 [vLLM Ascend 接口参考](references/inference_best_practices.md)
- **训练**。在各目标 rank 的执行进程创建 profiler，按实际训练迭代在 forward、backward、optimizer 完成后推进 `prof.step()`。 [训练范例](references/training_best_practices.md)
- **强化学习**。把采集生命周期绑定到 Actor、Rollout 或 Ref 等被测阶段，输出按角色和 rank 隔离。 [RL 范例](references/rl_best_practices.md)
- **单卡环境自检**。以下示例需要 Linux Ascend NPU 和匹配的 TorchNPU，运行后检查输出目录。业务代码采用同一生命周期，框架接入时统一封装。

```python
import torch
import torch_npu

profiler = torch_npu.profiler
matrix = torch.ones((256, 256), device="npu:0", dtype=torch.float32)

with profiler.profile(
    activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
    on_trace_ready=profiler.tensorboard_trace_handler("./profile-smoke"),
) as capture:
    torch.matmul(matrix, matrix)
    torch.npu.synchronize()
    capture.step()
```

使用 `schedule` 时，每个需要计入采集的迭代都推进一次 `prof.step()`。有限次重复要给 skip、wait、warmup、active 留足步数。以已安装版本的 `schedule` 和 trace 回调为准。每个执行进程保持一个活跃 profiler 实例。 [API 参考](references/api_reference.md)

## 验证输出

按实际导出格式找文件，例如 `trace_view.json`、`kernel_details.csv` 或 `ascend_pytorch_profiler_*.db`。确认文件可解析，并有请求对应的 worker/rank、实际 NPU 执行事件和所需窗口。只看到触发成功、输出目录新建或 API Server 的 CPU 事件时，继续查 worker 导出和采集日志。报告记录采集开关、版本、窗口、负载和文件路径。正式性能对照使用关闭 profiler 的轮次。

---

基于 [Ascend/msagent](https://github.com/Ascend/msagent/tree/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-profiler-collect-adaption) 修订。 [Mulan PSL v2](LICENSE)
