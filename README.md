# my-skills

个人 AI Skills、脚本与可复用工作流集合，持续整理和更新。

## 目录

```text
skills/
  <skill-name>/
    SKILL.md        # 技能说明与使用步骤
    scripts/        # 按需添加脚本
    references/     # 按需添加参考资料
    assets/         # 按需添加模板或其他资源
```

## 添加 Skill

1. 在 `skills/` 下新建以小写字母和连字符命名的目录，例如 `my-tool`。
2. 放入 `SKILL.md`，说明用途、适用场景和操作步骤。
3. 根据需要加入脚本、参考资料或模板，并在说明中使用相对路径引用。
4. 提交到仓库；可以在下方索引中添加入口。

## Skills 索引

- [ascend-profiler-collect-adaption](skills/ascend-profiler-collect-adaption/SKILL.md) · vLLM Ascend 在线 TorchNPU 采集、窗口核验与 profiler 接入。
- [ascend-schedule-analysis](skills/ascend-schedule-analysis/SKILL.md) · 对齐 Host 与 NPU 时间线，分析空泡、搬运和同步等待。
- [hf-fast-download](skills/hf-fast-download/SKILL.md) · 分别选择 Hugging Face 鉴权和权重下载线路，支持并发续传与逐文件校验。

## 使用说明

每个 Skill 的依赖、配置和使用方法以其 `SKILL.md` 为准。

上传前请移除密钥、账号凭据、内部地址和其他不适合公开的内容。
