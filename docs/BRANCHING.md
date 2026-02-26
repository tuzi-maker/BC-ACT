# 分支管理与发布建议

## 分支策略

- `main`：稳定可复现版本，仅合并验证通过的改动。
- `dev`：集成分支，用于合并多个实验分支后做统一测试。
- `exp/<date>-<topic>`：实验分支，例如 `exp/20260226-rnn-bc`。
- `fix/<topic>`：小修复分支，例如 `fix/logging`。

## 推荐流程

1. 从 `main` 切出实验分支。
2. 在实验分支完成训练/评估与记录。
3. 结果稳定后合并回 `dev`，再合并到 `main`。

## 标签与版本

- 当 `main` 达到一个可复现里程碑时打标签。
- 示例：`v0.1.0`、`v0.2.0`。

## 示例命令

创建分支：

```bash
git checkout -b exp/20260226-rnn-bc
```

合并到 dev：

```bash
git checkout dev
git merge exp/20260226-rnn-bc
```

合并到 main：

```bash
git checkout main
git merge dev
```

打标签并推送：

```bash
git tag v0.1.0
git push origin v0.1.0
```

