# 08 · VAE：让模型学会「凭空画」

自编码器 → 潜空间的洞 → 编码分布 → 先验与 KL → ELBO → 梯度在哪会断（是 0 还是断了）→ 重参数化 → sum 还是 mean → VAE 训练 → 采样与插值 → 为什么糊 → 后验塌缩 → β-VAE（13 个 milestone）。

## 运行

在仓库根目录 `uv run jupyter lab`，打开 `08_vae/08_vae.ipynb` 从头运行。无新依赖。

- MNIST 在开头后台下载到仓库根目录的 `data/`（已经有就跳过）
- 开关在顶部：`QUICK`（每个模型只训 2 个 epoch，只用来检查能否跑通，不建议开）、`RETRAIN`（无视缓存重训）
- 9 个小模型缓存在 `models/08_*.pt`（每个带 cfg），训练曲线和汇总指标在 `metrics/08_*`；首答记录在 `metrics/first_try_08.json`
- 估计 RTX 3060 Laptop 上全部训练约 5 分钟

## 手写点

| 函数 | milestone | 对应导读里的问题 |
|---|---|---|
| `kl_gaussian` | M4 | ② 两股力各往哪推 |
| `reparameterize` | M7 | ④ 梯度怎么穿过随机抽样 |
| `vae_loss` | M9 | ②⑤ 两项各推什么；sum 还是 mean |

都从最朴素的能跑版本出发、每步补一堵墙，最后自己组装。另有轻练习若干，以及 M6 的梯度判断题（让程序打印 `.grad` 给出真值）。
