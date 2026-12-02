# 06 · 总复习 + CLIP

这一节分两本 notebook，放在同一个文件夹里：

| notebook | 内容 | 状态 |
|---|---|---|
| `06a_review.ipynb` | 用新的学习方式把 01–04 再拆一遍：损失与 KL、反向传播与梯度断点、卷积与残差、注意力与 Transformer、切块与 ViT；最后 CNN vs ViT 在完整 CIFAR-10 上按真实配置从零训练，对比有无数据增强 | 已生成 |
| `06a_review_v3.ipynb` | 06a 修订版（v3）：每个概念先看朴素做法撞墙；sigmoid 求导一步步推；梯度改学「是 0 还是断了、断了怎么补」；新增因果掩码一段（随机序列上的偷看实验）；小 GPT 消融改为去掉 FFN / 去掉注意力；残差、归一化留给 08；讲解作答后才显示 | 已生成（v3），旧版保留 |
| `06a_review_v4.ipynb` | 06a v4（当前版）：梯度断点移到 07a / 07b；加回反向传播——线性层梯度逐元素推导、两层 MLP 反向传播每段先推再写并用它训练螺旋数据；新增池化（max-pool 的梯度、argmax 与 a[argmax] 的区别）；回顾题里要用的旧知识直接摆出 | 已生成（v4），旧版保留 |
| `06b_clip.ipynb` | CLIP：对比损失、温度、零样本、线性探针；迷你 CLIP 看零样本从哪来；SigLIP；DINO 手写损失后在 CIFAR-10 上从零训练，再和 DINOv2 比。**v4**：手写按「从最朴素版本出发、每步补一个零件」重做（InfoNCE、SigLIP、DINO 三处），提示集成改成演示，回顾题当场摆出要用的旧知识，数据和模型在开头后台下载 | 已生成（v4） |

## 运行

```bash
uv run jupyter lab          # 在仓库根目录
```

打开 `06a_review.ipynb`，从头运行。`answers_06a.json` 是判题用的答案哈希，和 notebook 放在同一个文件夹里。
CIFAR-10 第一次运行到 M16 时下载到仓库根目录的 `data/`。

- 开关在 notebook 顶部：`QUICK`（训练步数大幅缩短，只用来检查能否跑通，不建议开）、`RETRAIN`（无视缓存重训）
- 要训练的只有 M14（3 个小 Transformer 学排序，约 1–2 分钟）和 M16（CNN / ViT × 有无数据增强，完整 CIFAR-10、30 epoch，RTX 3060 上约 20–30 分钟），权重缓存在 `models/`，指标和每个 epoch 的曲线在 `metrics/`，文件名都带 `06a_` 前缀
- 训练后、从缓存加载后都会打印核心指标：排序的整条排对率、CIFAR-10 测试准确率

## 06a v4 说明

- 打开 `06a_review_v4.ipynb`；答案文件 `answers_06a_v4.json`，首答记录在 `metrics/first_try_06a_v4.json`
- 16 个 milestone。手写点：`manual_backward`（M5）、`conv2d_unfold`（M7）、`mha`（M12）、`gpt_forward`（M14）、`patchify` + `add_cls`（M15）
- 模型缓存与旧版共用：M14 的三个排序模型（含 v3 新增的「去掉注意力」）、M16 的四个 CIFAR 模型配置没变，直接加载
- M5 的螺旋数据训练不缓存（纯手算梯度、3000 步，几秒钟）

## 06a v3 说明

- 打开 `06a_review_v3.ipynb`；答案文件是 `answers_06a_v3.json`，首答记录在 `metrics/first_try_06a_v3.json`。旧版 `06a_review.ipynb` 和你的作答不受影响
- 模型缓存与旧版共用：M13 的「完整」「去掉 FFN」、M15 的四个 CIFAR 模型配置没变，直接加载；新训练的只有 M13「去掉注意力」（约半分钟）和 M10 的两个小模型（十几秒，不缓存）
- 手写点：`conv2d_unfold`（M7）、`mha`（M11）、`gpt_forward`（M13）、`patchify` + `add_cls`（M14）；轻练习里有 σ' 求值、判断梯度、补梯度三连（重参数化 / straight-through / stop-gradient）、造因果掩码

## 06a 的手写点（旧版）

| 函数 | milestone | 对应导读里的问题 |
|---|---|---|
| `manual_backward`（不用 autograd 的反向传播） | M4 | ③ 梯度怎么传、哪里断 |
| `conv2d_unfold`（im2col 卷积） | M7 | ④ 卷积省在哪、放弃了什么 |
| `mha`（多头因果自注意力） | M12 | ⑥ 注意力在算什么 |
| `gpt_forward`（Transformer 前向 + 损失） | M14 | ⑦ Transformer 块为什么长这样 |
| `patchify` + `add_cls` | M15 | ⑧ CNN vs ViT |

另有轻练习若干（KL、LayerNorm 均值、梯度断点判断等）。

## 06b 运行说明

- **先在仓库根目录 `uv sync`**：06b 新增依赖 `sentencepiece`（SigLIP 的分词器要用），新的 `pyproject.toml` 已一起给出
- 第一次运行会从 Hugging Face 下载三个预训练模型（CLIP ViT-B/32、SigLIP base、DINOv2 small，合计约 1.5 GB）
- **抽特征**：三个预训练模型各过一遍完整 CIFAR-10（6 万张图），RTX 3060 上合计约 15–25 分钟；结果缓存在 `features/`，之后再跑是秒级
- **两处自己训练**（权重缓存在 `models/`，曲线在 `metrics/`，文件名带 `06b_` 前缀；训练后和从缓存加载后都会打印核心指标）：
  - M6 迷你 CLIP：CIFAR-10 去掉 cat / truck 的 8 类，15 epoch，约 2–4 分钟
  - M13 从零训练 DINO：约 270 万参数的 ViT，完整 5 万张图、多裁剪、100 epoch，约 1–1.5 小时（第 1 个 epoch 后打印预计剩余时间）；另有 5 epoch 的「不做中心化」对照，约 4 分钟
- M13 会读取 06a 的 `metrics/06a_summary.pt`，把 06a 有监督 ViT 的准确率当参照；没跑完 06a 也能继续，只是少这一行
- `answers_06b.json` 是 06b 的答案哈希

## 06b 的手写点（v4：M7 改为演示）

| 函数 | milestone | 对应导读里的问题 |
|---|---|---|
| `clip_loss`（对称 InfoNCE） | M3 | ② batch 里别的样本在损失里扮演什么 |
| `siglip_loss`（逐对 sigmoid 损失） | M10 | ⑤ SigLIP 改了损失的哪一处 |
| `dino_loss`（中心化 + 锐化 + 停梯度） | M12 | ⑥ 不用文字怎么学、怎么防塌缩 |
| `ema_update`（老师的滑动平均，轻练习） | M13 | ⑥ 同上 |
