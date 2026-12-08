# verl 强化学习 TorchNPU 采集

先选角色和全局训练步。Actor、Ref、Critic 与 Rollout 可以在不同进程中执行，按实际部署版本核对各角色配置。采集服务化 Rollout 时，需要启动执行生成的引擎端 profiler。

## 采 Actor

以下是 Hydra 覆盖项，追加到已有 verl 训练命令。例子只开启 Actor rank 0，采全局训练步 1。更换模型或训练框架版本时，先确认配置键和步编号。

```bash
global_profiler.tool=npu \
global_profiler.steps='[1]' \
global_profiler.save_path=./outputs/profile \
actor_rollout_ref.actor.profiler.enable=True \
actor_rollout_ref.actor.profiler.all_ranks=False \
actor_rollout_ref.actor.profiler.ranks='[0]' \
actor_rollout_ref.actor.profiler.tool_config.npu.discrete=True \
actor_rollout_ref.actor.profiler.tool_config.npu.contents='["npu","cpu"]'
```

只诊断某个角色时，保持其他角色的 profiler 关闭。需要 schedule 时，确认它计数的是全局训练步、角色工作步，还是 update mini-batch。离散和连续模式的作用范围会随角色变化。 [verl 昇腾 Profiling 指南](https://github.com/verl-project/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/performance/ascend_profiling.rst) · [官方离散采集脚本](https://github.com/verl-project/verl/blob/main/examples/profile/run_qwen3_8b_npu_profile_discrete.sh)

## 采服务化 Rollout

确认 Rollout backend 支持采集和对应配置。对 vLLM 异步服务，Rollout 管理端触发服务方法，服务再调用 `engine.start_profile()` / `engine.stop_profile()`。验证生成引擎的 NPU trace，按角色、rank 和步检查目录。当前官方指南给出 Agent Loop 的离散采集配置。 [vLLM Rollout 服务](https://github.com/verl-project/verl/blob/main/verl/workers/rollout/vllm/vllm_async_server.py) · [verl 昇腾 Profiling 指南](https://github.com/verl-project/verl/blob/main/docs/ascend_tutorial/zh/dev_guide/performance/ascend_profiling.rst)
