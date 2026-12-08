---
name: ascend-schedule-analysis
description: Use when diagnosing Ascend NPU idle intervals, operator dispatch or launch latency, stream synchronization, or suspected CPU scheduling interference using TorchNPU or msprof traces.
---

# Ascend Schedule Analysis

Locate the delayed device task and its critical dependency before attributing the delay or changing the environment.

## Core Workflow

1. Confirm the trace format, enabled activities, rank coverage, time units, and CPU/NPU clock alignment.
2. Pick a comparable rank and step range. Match Prefill or Decode phase, batch, sequence shape, graph mode and speculative width. For pure Decode, confirm zero Prefill and preemptions.
3. Find the delayed task and inspect all relevant compute, communication and copy streams, including H2D/D2H, DDR refill and stream/event waits. Compare other ranks in the same step if collectives may delay progress.
4. Trace the delayed task back to its submission and prerequisites. Report what is measured and what is inferred.

Prefer the step trace summary (e.g. `analysis.db/StepTraceTime` or `step_trace_time.csv`) as a starting point. For `ascend_pytorch_profiler_{rank_id}.db`, use a dispatch view if the installed tooling can create one. If unavailable, inspect `sqlite_schema` for the actual tables and timestamps or use the timeline export.

## Measure Idle Time

Separate preparation (step start to first relevant task), interior gaps, and tail effects. Clip activity intervals to the same step and take the **union** across streams. Count nested or overlapping intervals only once. In a 100 ms step with 60 ms compute, 40 ms DMA and 20 ms overlap, device activity occupies 80 ms. The remaining 20 ms is idle only if the relevant device tracks were captured. With incomplete coverage, call it an uncovered interval.

Use a large idle ratio (for example, 10%) to select investigation windows. A short gap can still block the critical path. Device inactivity alone leaves the cause open.

If the installed `msprof-analyze` supports `free_analysis`, use the input directory layout shown in its help. Some versions expect the cluster or single-rank parent directory. Check its CLI help for flags such as `--agent`.

## Attribute the Delay

Match framework call, kernel launch, and device execution using correlation or task IDs, rank, stream and timestamps. Verify the next task's data and event prerequisites. Distinguish between these cases:

- **Late submission (Host Bound).** The next task was ready to submit and device work had drained. A late host submission lies on the critical path.
- **Device dependency.** The next task was already submitted and waiting for an event, copy, collective, or another stream. A quiet compute lane can coexist with active copy engines.
- **Insufficient evidence.** Launch lines close to vertical show a short launch-to-run delay. They give no reason for the earlier interval. A long API also needs correlation with the delayed device task and queue state.

Measure each delay within a consistent clock domain. Align clocks before using host and NPU timestamps in the same subtraction. The compute-side trace can distinguish activity and dependencies. OS scheduling evidence is needed to separate a runnable CPU thread waiting for a core from a blocked thread.

## Check Abnormally Slow APIs

Before assigning the gap to CPU scheduling or model structure, check whether any same-kind API has abnormal latency.

Scope:

- Prefer `PYTORCH_API` and `CANN_API` records in the target step.
- Focus on `depth = 1` records when depth is available. `depth = 0` is often the outer `ProfilerStep#` wrapper and is usually too coarse for root cause.
- Compare like with like: `aten::` against other `aten::` calls of the same name, `npu::` against the same `npu::` API, `launch` against other launch APIs, and `Enqueue@` / `Dequeue@` against the same queue operation.

Procedure:

1. Group APIs by normalized name or prefix plus exact name when available.
2. Compute count, total duration, average duration, p95/p99, max duration, and the timestamp of the max event.
3. Flag an API when its max or high percentile is much larger than the same API on neighboring steps, the same rank outside the gap, or a short-Free rank in cluster data.
4. Correlate the flagged API timestamp with device Free intervals and dispatch-to-run geometry.

Interpretation:

- When a trace shows `launch` nested inside `Dequeue@`, count the overlap once.
- A long `Dequeue@` identifies a region to inspect. Use thread state and nested calls to distinguish runtime work, blocking and descheduling.
- A very long `Enqueue@` can mean the secondary pipeline `task_queue` is full and the framework dispatch thread is waiting for dequeue consumption; it can also mean the framework dispatch thread itself was interfered with.
- Abnormally long `aten::` or `npu::` APIs can also indicate framework dispatch thread interference. Judge this by the frequency, time interval pattern, and whether the slow events align with device Free intervals.
- If the API is slow but the device already has queued work, treat it as an optimization opportunity rather than proof of Host Bound.

## Root Cause Buckets

Classify findings into one or more buckets.

### Model-side dispatch pressure

Look for:

- many high-frequency small operators where launch overhead is comparable to device runtime
- sequences with repeated tiny kernels and low device occupancy
- too many individual launches that could be fused or batched

Actions:

- recommend operator fusion or model/code restructuring first
- prefer reducing launch count over micro-optimizing every tiny kernel
- use computation-side analysis for repeated `Cast`, `TransData`, `Transpose`, or other fusible sequences

### Synchronization breaks

Look for:

- `aclrtSynchronizeStream` or equivalent sync calls in the gap
- PyTorch operations such as `aten::item`, `.cpu()`, scalar extraction, host-side logging, or data-dependent control flow around the gap

Actions:

- ask whether the synchronization is semantically required
- move sync out of the hot path, batch it, or keep values on device where possible
- distinguish explicit sync from natural stream dependency waits

### CPU-only work

Look for:

- long intervals where the main dispatch thread performs CPU work without issuing device tasks
- Python preprocessing, dataloader handling, logging, metric formatting, shape/control logic, or host tensor manipulation

Actions:

- reduce hot-path Python work
- precompute or cache shape/control results
- overlap CPU preparation with device execution when possible

### CPU scheduling interference

Look for:

- dispatch thread descheduled during the gap
- CPU contention, IRQ interference, NUMA mismatch, or thread migration
- unexplained empty bubbles where the launch thread has no recorded API activity

Actions:

- match the hot worker's OS TID to `sched_wakeup` / `sched_wakeup_new` and the next `sched_switch` that runs the TID, or use `perf sched timehist`; account for container PID namespaces
- for a preempted but runnable thread, measure from switch-out to switch-in when no fresh wakeup is expected; keep that runnable delay separate from blocked or sleeping time
- correlate the CPU scheduling interval with the missing submission on the critical path; without scheduling evidence, report the CPU attribution as unconfirmed
- inspect hot threads: main forward dispatch thread, backward dispatch thread, and secondary pipeline `acl_thread`
- consider CPU affinity only after evidence shows scheduling interference or strong fast/slow-rank symptoms

### GC, locks, and allocator effects

Look for:

- periodic pauses
- lock contention around enqueue/dequeue or Python runtime activity
- memory allocation churn around the gap

Actions:

- correlate gap periodicity with GC or allocator events
- consider high-performance allocator replacement only when host allocation overhead is visible

## Optimization Map

Use the least invasive action that matches the evidence.

### TASK_QUEUE_ENABLE

Use when the evidence shows host dispatch work is not sufficiently overlapped with device execution, especially when CANN/aclnn launch work appears on the critical path and device Free time is waiting for the next task.

`TASK_QUEUE_ENABLE` controls the operator dispatch queue. Check the actual TorchNPU release, effective process configuration, and supported levels before changing it.

Values:

- `0`: disable `task_queue` operator dispatch queue optimization.
- `1`: enable Level 1 optimization in supported releases. This splits operator dispatch into two pipeline stages; part of the work, mainly aclnn operator calls, is placed on the secondary pipeline. The primary and secondary pipelines pass tasks through an operator queue and run in parallel, hiding part of dispatch latency.
- `2`: enable Level 2 optimization. This includes Level 1 and further balances primary/secondary pipeline load, mainly by moving workspace-related work to the secondary pipeline. Try this when the workload and installed version support it.

Recommended experiment:

```bash
export TASK_QUEUE_ENABLE=2
```

Interpretation rules:

- If `ASCEND_LAUNCH_BLOCKING=1`, task queue is disabled and `TASK_QUEUE_ENABLE` does not take effect.
- Level 2 can increase NPU memory peak because of memory concurrency. Mention this risk when recommending it.
- Do not recommend `TASK_QUEUE_ENABLE=2` as a generic cure-all. Tie it to evidence that first-level dispatch or aclnn/workspace-related host work is on the critical path.
- After changing it, compare step time, device Free ratio, and the dispatch-to-run geometry in the same rank/step range.

### CPU affinity

Use when dispatch threads are preempted, migrate across cores/NUMA nodes, or fast/slow-rank symptoms suggest CPU scheduling instability.

Official environment variable:

```bash
export CPU_AFFINITY_CONF='1,npu0:0-1'
```

Modes:

- `0` or unset: disable affinity
- `1`: coarse-grained affinity, bind all threads related to one NPU card into the configured CPU core range
- `2`: fine-grained affinity, bind major threads related to one NPU card to isolated cores

Examples:

```bash
export CPU_AFFINITY_CONF=1
export CPU_AFFINITY_CONF=2
export CPU_AFFINITY_CONF=1,npu0:0-1,npu1:2-5,npu3:6-6
```

Before choosing custom core ranges, check NPU/NUMA affinity and the CPUs available to the worker. Use the topology command supported by the driver:

```bash
npu-smi info -t topo
```

Warn that cross-NUMA memory access can hide the benefit of binding.

### Compile optimization

Use when the host-side framework/runtime overhead is broad rather than tied to one API. Ascend PyTorch documentation describes compiler-based optimization with Bisheng, including LTO and PGO, across Python, PyTorch, and torch_npu compatibility combinations.

Treat this as a larger environment experiment, not a first-line code fix. Recommend it after high-frequency small ops, sync points, and CPU scheduling are checked.

### High-performance memory allocator

Use when host memory allocation overhead or lock contention is visible. The official PyTorch tuning doc recommends `tcmalloc` through `LD_PRELOAD`.

Example:

```bash
LD_PRELOAD="/usr/local/lib/libtcmalloc.so" python train_script.py
```

Set `worker_pid` to the actual worker's PID in the current Linux PID namespace. Check whether the mapped libraries include tcmalloc, then compare allocation-related latency and step time in an A/B test.

```bash
grep -i 'libtcmalloc' "/proc/${worker_pid}/maps"
```

Do not recommend allocator replacement solely because a workload is Host Bound.

### ACLNN cache

Use when the dispatch bottleneck appears in first-level pipeline or dynamic-shape operator API execution.

Official behavior: `ACLNN_CACHE_LIMIT` configures the number of single-operator Host-side cache entries. The cache stores information such as workspace size, executor, and tiling data. The documented range is `[1,10000000]`, and the default is `10000`.

Example:

```bash
export ACLNN_CACHE_LIMIT=100000
```

Warn that increasing the cache raises Host memory usage. This is most plausible for dynamic-shape workloads with a large shape range.


## References

Check installed tool help and the documentation for the deployed CANN and TorchNPU versions before using version-sensitive options.

- Linux CPU scheduling events: [Kernel event tracing](https://www.kernel.org/doc/html/latest/trace/events.html), [perf sched](https://man7.org/linux/man-pages/man1/perf-sched.1.html)

- `TASK_QUEUE_ENABLE`: https://www.hiascend.com/document/detail/zh/Pytorch/720/comref/Envvariables/Envir_007.html
- CPU affinity optimization: https://www.hiascend.com/document/detail/zh/mindstudio/830/practicalcases/GeneralPerformanceIssue/toolsample6_058.html?framework=mindspore
- Compile optimization: https://www.hiascend.com/document/detail/zh/Pytorch/2600/ptmoddevg/trainingmigrguide/FrameworkPTAdapter/26.0.0/zh/pytorch_model_migration_fine_tuning/comp_opt_intro.md
- High-performance memory allocator: https://www.hiascend.com/document/detail/zh/Pytorch/2600/ptmoddevg/trainingmigrguide/FrameworkPTAdapter/26.0.0/zh/pytorch_model_migration_fine_tuning/hi_perf_mem_pool_sub.md
- Other common optimization operations and `ACLNN_CACHE_LIMIT`: https://www.hiascend.com/document/detail/zh/Pytorch/2600/ptmoddevg/trainingmigrguide/FrameworkPTAdapter/26.0.0/zh/pytorch_model_migration_fine_tuning/other_common_opt_ops.md
- Ascend docs source tree: https://gitcode.com/Ascend/docs/blob/master/FrameworkPTAdapter/26.0.0/zh/

## Output Shape

Write the final analysis in this order:

1. Conclusion: Host Bound, device dependency, mixed, or inconclusive.
2. Evidence: rank and step range, observed idle or uncovered time, related API/task names, and critical dependencies.
3. Cause bucket: small-op launch pressure, sync break, CPU-only work, CPU scheduling, GC/lock/allocator, or mixed.
4. Optimization experiments: list only actions supported by evidence.
5. Missing evidence: state exactly what would improve confidence.

Keep recommendations concrete and testable. Prefer "try `ACLNN_CACHE_LIMIT=100000` for this dynamic-shape first-level dispatch bottleneck and compare Free time" over broad statements like "optimize scheduling".

Adapted from [Ascend/msagent](https://github.com/Ascend/msagent/tree/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-schedule-analysis). [Mulan PSL v2](LICENSE)
