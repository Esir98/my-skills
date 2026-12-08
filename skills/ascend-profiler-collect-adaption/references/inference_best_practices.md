# vLLM Ascend 在线 TorchNPU Profiling

## 1. 核对服务和采集配置

已有服务优先查它的实参、部署版本、日志和可用路由。在支持 `--profiler-config` 的版本，起测试服务时将下面的参数并入现有命令。采 Python 模块调用信息时用 `true`，只看时序时可用 `false`。旧包是否支持 `VLLM_TORCH_PROFILER_DIR` 以该版本为准。

```bash
--profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile","torch_profiler_with_stack":true}'
```

当前 Ascend 主线 wrapper 同时选 CPU/NPU 活动，使用 `Level1`、`PipeUtilization` 和文本导出。它把 CLI 的 `torch_profiler_with_stack` 传给 TorchNPU 的 `with_modules`，显式设置底层 `with_stack=False`。核对部署版本的 wrapper 和实际 trace，报告采到了哪种栈。当前 wrapper 与 `additional_config.msmonitor_use_daemon=true` 互斥，启动报冲突时检查此项。排查完整图回放时，用相同形状的 eager 辅助定位调用点，并保留图模式采集作为时序证据。 [Ascend wrapper](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/profiler/torch_npu_profiler.py) · [起服与路由说明](https://docs.vllm.ai/projects/ascend/en/main/developer_guide/performance_and_debug/service_profiling_guide.html#ascend-pytorch-profiler)

## 2. 只采需要的窗口

1. 预热服务和图档，确认目标请求可以正常完成。测纯 Decode 时，先发足够长的流式请求，等目标并发的每条请求开始出词。保留迭代日志，确认已没有 Prefill 和抢占。支持的 vLLM 版本可在启动时加 `--enable-logging-iteration-details`，记录每步的 context/generation 请求和 token 数。
2. 采集控制请求发到实际执行的引擎服务地址。在 P/D 分离场景下，纯 Decode 直接触发 D 端，联合采集时分别触发 P 和 D 并使用不同输出目录。需要认证的测试环境沿用它的认证配置。
3. 发 `/start_profile` 后留出所需执行步，尽快发 `/stop_profile` 并检查返回。采集启动成功后，负载异常或提前结束也要停止。服务返回 404 时，核对服务地址、代理是否转发和启动时是否注册了路由。

```bash
profile_url=${PROFILE_URL:-http://127.0.0.1:8000}
curl --fail-with-body -sS -X POST "$profile_url/start_profile"
# 等目标 Decode 步执行完成。保持采集窗口短于请求剩余出词时间。
curl --fail-with-body -sS -X POST "$profile_url/stop_profile"
```

支持每次请求覆盖步数的 Core 可以给 `/start_profile` 传 JSON `{"max_iterations":10}`。先看部署版本的 OpenAPI 或路由源码是否声明该字段，再核验 worker 侧实际生效。

```bash
curl --fail-with-body -sS -X POST "$profile_url/start_profile" \
  -H 'Content-Type: application/json' -d '{"max_iterations":10}'
```

旧版本用短时启停，事后从 trace 选窗口。Profiler 的迭代上限针对 worker step。需要 **10 个纯 Decode 步** 时，从采集到的 iteration/step 中核对至少 10 个符合目标并发、零 Prefill 的真实执行步，再取连续的 10 个。没有 `ProfilerStep` 标记时，把调度或 worker 迭代日志与设备任务序列对齐。缺少能对齐的记录时，将步数标为未验证。SSE 消息数和输出 token 数不能代替迭代数。 [Core Profiling 路由](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/serve/profile/api_router.py)

## 3. 验收采集产物

- 等 profiler 完成导出。对照实际配置输出目录以及 worker/rank 标识，确认每个目标 rank 都有 trace 或 DB，且包含测量窗口内的 NPU 执行活动。需要分析 Host 下发时，同一窗口还要有对应 worker 的 CPU 活动。
- 从服务日志核对计时范围、实际并发、Prefill/Decode、抢占、MTP 有效 token 和图档。若只有部分 rank 或只有框架 CPU 事件，记录缺哪些证据并核查 profiler 日志。
- 保留启动参数、Core/Ascend/TorchNPU 版本、请求配置、原始采集文件和选中的步范围。计算正式 TPOT 与吞吐时使用关闭采集的独立压测轮次。
