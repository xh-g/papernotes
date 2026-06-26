---
marp: true
theme: default
paginate: true
math: katex
size: 16:9
header: Flow-GRPO
footer: Liu et al., 2025
style: |
  section {
    font-family: "Noto Sans CJK SC", "Microsoft YaHei", "Helvetica Neue", Arial, sans-serif;
    font-size: 29px;
    color: #1f2933;
  }
  h1 {
    color: #102a43;
    font-size: 56px;
    letter-spacing: 0;
  }
  h2 {
    color: #102a43;
    font-size: 42px;
    letter-spacing: 0;
  }
  h3 {
    color: #334e68;
    font-size: 32px;
  }
  strong {
    color: #0b7285;
  }
  blockquote {
    border-left: 6px solid #0b7285;
    color: #334e68;
    background: #f0f7f8;
    padding: 0.4em 0.8em;
  }
  table {
    font-size: 23px;
  }
  .small {
    font-size: 23px;
  }
  .tiny {
    font-size: 19px;
  }
  .cols {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 34px;
    align-items: start;
  }
  .cols-3 {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 22px;
  }
  .box {
    border: 1px solid #c8d6e5;
    border-radius: 8px;
    padding: 18px 20px;
    background: #f8fafc;
  }
  .accent {
    border-left: 7px solid #0b7285;
    padding-left: 18px;
  }
  .center {
    text-align: center;
  }
  .flow {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 12px;
    font-size: 24px;
  }
  .step {
    border: 1px solid #bcccdc;
    border-radius: 8px;
    padding: 12px 14px;
    background: #ffffff;
    min-width: 120px;
    text-align: center;
  }
  .arrow {
    color: #0b7285;
    font-weight: 700;
  }
  .metric {
    font-size: 52px;
    color: #0b7285;
    font-weight: 700;
  }
---

<!-- _class: lead -->

# Flow-GRPO

Training Flow Matching Models via Online RL

<br>

**组会分享思路：为什么确定性的 Flow Matching 也能做 online RL？**

<br>

Jie Liu et al., NeurIPS 2025  
Code: `github.com/yifan123/flow_grpo`

---

## 这篇文章要解决什么问题？

Flow Matching / Rectified Flow 已经是主流图像生成模型 backbone。

但在一些**可验证、可打分**的任务上仍然容易犯错：

- 组合生成：数量、颜色、空间关系、属性绑定
- 视觉文字渲染：图片里准确写出 prompt 指定文本
- 人类偏好对齐：更符合审美和 prompt

> 核心问题：能不能像 LLM 一样，用 online RL 直接优化 reward？

---

## 一句话总结

Flow-GRPO 把 deterministic Flow ODE 改造成具有相同边缘分布的 SDE：

$$
\text{deterministic ODE}
\quad \Longrightarrow \quad
\text{stochastic Gaussian policy}
$$

这样就能：

- 对同一个 prompt 采样多条轨迹，做 group relative advantage
- 计算 policy ratio / KL
- 用 GRPO 直接优化图像 reward
- 训练时用少步 denoising 降低 online RL 采样成本

---

## Roadmap

1. Flow Matching 和 denoising MDP
2. 为什么 ODE 不能直接套 GRPO
3. Flow-GRPO 的两个关键设计
4. 实验结果与 ablation
5. 我的理解和讨论点

---

## Background: Rectified Flow

Rectified Flow 用线性插值连接数据和噪声：

$$
\mathbf{x}_t=(1-t)\mathbf{x}_0+t\mathbf{x}_1,
\quad t\in[0,1]
$$

目标速度场：

$$
\mathbf{v}=\mathbf{x}_1-\mathbf{x}_0
$$

训练目标：

$$
\mathcal{L}(\theta)
=
\mathbb{E}
\left[
\left\|
\mathbf{v}
-\mathbf{v}_\theta(\mathbf{x}_t,t)
\right\|^2
\right]
$$

---

## Denoising as an MDP

把生成轨迹看成一个多步决策过程：

<div class="flow">
  <div class="step">prompt c<br>noise x_T</div>
  <div class="arrow">-></div>
  <div class="step">x_{T-1}</div>
  <div class="arrow">-></div>
  <div class="step">...</div>
  <div class="arrow">-></div>
  <div class="step">image x_0</div>
  <div class="arrow">-></div>
  <div class="step">reward</div>
</div>

<br>

$$
s_t \triangleq (c,t,\mathbf{x}_t)
\qquad
a_t \triangleq \mathbf{x}_{t-1}
$$

$$
\pi(a_t\mid s_t)
\triangleq
p_\theta(\mathbf{x}_{t-1}\mid \mathbf{x}_t,c)
$$

$$
R(s_t,a_t)=
\begin{cases}
r(\mathbf{x}_0,c), & t=0\\
0, & \text{otherwise}
\end{cases}
$$

---

## GRPO: 用组内相对分数估计优势

对同一个 prompt 采样 $G$ 张图：

$$
\{\mathbf{x}_0^i\}_{i=1}^{G}
\sim
\pi_{\theta_{\mathrm{old}}}(\cdot\mid c)
$$

组内 advantage：

$$
\hat{A}_t^i
=
\frac{
R(\mathbf{x}_0^i,c)
-
\mathrm{mean}(\{R(\mathbf{x}_0^i,c)\}_{i=1}^{G})
}{
\mathrm{std}(\{R(\mathbf{x}_0^i,c)\}_{i=1}^{G})
}
$$

直觉：同一个 prompt 下，**比组内平均更好的图像被强化**。

---

## Flow-GRPO Objective

PPO / GRPO 风格 clipped objective：

$$
J_{\mathrm{Flow\text{-}GRPO}}
=
J_{\mathrm{clip}}
-
\beta D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}})
$$

其中 policy ratio 是关键：

$$
r_t^i(\theta)
=
\frac{
p_\theta(\mathbf{x}_{t-1}^i\mid \mathbf{x}_t^i,c)
}{
p_{\theta_{\mathrm{old}}}(\mathbf{x}_{t-1}^i\mid \mathbf{x}_t^i,c)
}
$$

> 问题来了：Flow Matching 的 ODE 是确定性的，这个概率密度怎么来？

---

## 难点 1：确定性 ODE 的 policy ratio 不好算

ODE 离散一步：

$$
\mathbf{x}_{t-1}=F_\theta(\mathbf{x}_t,c)
$$

给定 $\mathbf{x}_t,c$ 后，下一步是唯一的：

$$
p_\theta(\mathbf{x}_{t-1}\mid\mathbf{x}_t,c)
=
\delta(\mathbf{x}_{t-1}-F_\theta(\mathbf{x}_t,c))
$$

这不是普通连续密度。  
GRPO 需要的 ratio：

$$
\frac{p_\theta(\mathbf{x}_{t-1}\mid\mathbf{x}_t,c)}
{p_{\theta_{\mathrm{old}}}(\mathbf{x}_{t-1}\mid\mathbf{x}_t,c)}
$$

在 delta distribution 下很难直接稳定计算。

---

## 难点 2：如果硬算 density，会很贵

把整个 flow 看成变量变换：

$$
\mathbf{x}_0=F_\theta(\mathbf{x}_T)
$$

则需要：

$$
\log p_\theta(\mathbf{x}_0)
=
\log p_T(\mathbf{x}_T)
-
\log
\left|
\det
\frac{\partial \mathbf{x}_0}{\partial \mathbf{x}_T}
\right|
$$

连续时间对应：

$$
\frac{d\log p_t(\mathbf{x}_t)}{dt}
=
-
\nabla\cdot \mathbf{v}_\theta(\mathbf{x}_t,t)
$$

对图像 latent 和大模型，每个样本、每步都估计 divergence / Jacobian trace，成本很高。

---

## 难点 3：RL 需要探索

GRPO 需要同一个 prompt 下的一组不同样本：

$$
\mathbf{x}_0^1,\mathbf{x}_0^2,\ldots,\mathbf{x}_0^G
$$

但 Flow ODE 轨迹中没有额外随机性：

$$
d\mathbf{x}_t=\mathbf{v}_\theta(\mathbf{x}_t,t,c)\,dt
$$

一旦初始噪声和 prompt 固定，后续路径基本固定。

> 论文中的说法：deterministic sampling has no randomness beyond the initial seed.

---

## 核心设计 1：从 ODE 到 SDE

原始 Flow ODE：

$$
d\mathbf{x}_t=\mathbf{v}_t(\mathbf{x}_t)dt
$$

希望构造 SDE：

$$
d\mathbf{x}_t=\mu_t(\mathbf{x}_t)dt+\sigma_t d\mathbf{w}
$$

关键要求：

$$
p_t^{\mathrm{SDE}}(\mathbf{x})
=
p_t^{\mathrm{ODE}}(\mathbf{x})
\quad
\forall t
$$

也就是：**引入随机探索，但不改变原模型在每个时刻的边缘分布轨迹**。

---

## 直觉：噪声会扩散分布，所以 drift 要补偿

SDE 的概率流可以写成：

$$
J_{\mathrm{SDE}}
=
p_t
\left(
\mu_t
-
\frac{\sigma_t^2}{2}\nabla\log p_t
\right)
$$

ODE 的概率流：

$$
J_{\mathrm{ODE}}=p_t\mathbf{v}_t
$$

令二者相等，得到：

$$
\mu_t
=
\mathbf{v}_t
+
\frac{\sigma_t^2}{2}\nabla\log p_t
$$

直觉：加了随机噪声后，需要一个 score correction 抵消扩散效应。

---

## Rectified Flow 下的 SDE 形式

对 Rectified Flow，可以用速度场表达 score：

$$
\nabla_{\mathbf{x}_t}\log p_t(\mathbf{x}_t)
=
-
\frac{1}{t}
\left[
\mathbf{x}_t
+
(1-t)\mathbf{v}_t(\mathbf{x}_t)
\right]
$$

代入 reverse-time SDE 后得到论文使用的形式：

$$
d\mathbf{x}_t
=
\left[
\mathbf{v}_t(\mathbf{x}_t)
+
\frac{\sigma_t^2}{2t}
\left(
\mathbf{x}_t+(1-t)\mathbf{v}_t(\mathbf{x}_t)
\right)
\right]dt
+
\sigma_t d\mathbf{w}
$$

---

## 离散化后：策略变成高斯

Euler-Maruyama 离散化：

$$
\mathbf{x}_{t+\Delta t}
=
\mathbf{x}_t
+
\left[
\mathbf{v}_\theta(\mathbf{x}_t,t)
+
\frac{\sigma_t^2}{2t}
\left(
\mathbf{x}_t+(1-t)\mathbf{v}_\theta(\mathbf{x}_t,t)
\right)
\right]\Delta t
+
\sigma_t\sqrt{\Delta t}\epsilon
$$

其中：

$$
\epsilon\sim\mathcal{N}(0,I)
$$

因此：

$$
\pi_\theta(\mathbf{x}_{t+\Delta t}\mid \mathbf{x}_t,c)
=
\mathcal{N}
\left(
\bar{\mathbf{x}}_{t+\Delta t,\theta},
\sigma_t^2\Delta t I
\right)
$$

---

## 这一步解决了什么？

<div class="cols">
<div class="box">

### ODE

- 确定性映射
- 条件分布是 Dirac delta
- ratio / KL 难算
- 轨迹随机性弱

</div>
<div class="box">

### SDE

- 每一步都有高斯噪声
- 条件分布是 Gaussian
- ratio / KL 可闭式计算
- 更适合 RL 探索

</div>
</div>

<br>

> ODE-to-SDE 是 Flow-GRPO 能成立的核心。

---

## 闭式 KL：控制偏离 reference model

由于当前策略和 reference 策略协方差相同，只是均值不同：

$$
D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})
=
\frac{
\|\bar{\mathbf{x}}_{t+\Delta t,\theta}
-
\bar{\mathbf{x}}_{t+\Delta t,\mathrm{ref}}\|^2
}{
2\sigma_t^2\Delta t
}
$$

可以进一步写成速度场差异：

$$
D_{\mathrm{KL}}
=
\frac{\Delta t}{2}
\left(
\frac{\sigma_t(1-t)}{2t}
+
\frac{1}{\sigma_t}
\right)^2
\left\|
\mathbf{v}_\theta(\mathbf{x}_t,t)
-
\mathbf{v}_{\mathrm{ref}}(\mathbf{x}_t,t)
\right\|^2
$$

---

## 核心设计 2：Denoising Reduction

Online RL 的瓶颈是采样成本。

论文发现：训练时不需要完整高质量采样，只需要有用的 reward 信号。

<div class="cols">
<div class="box center">

### 训练采样

<div class="metric">T = 10</div>

少步、低成本  
样本可以较低质量

</div>
<div class="box center">

### 最终推理

<div class="metric">T = 40</div>

恢复默认步数  
保证图像质量

</div>
</div>

<br>

结果：减少采样开销，同时不牺牲最终测试性能。

---

## Flow-GRPO 总流程

<div class="flow">
  <div class="step">prompt c</div>
  <div class="arrow">-></div>
  <div class="step">SDE 采样<br>G 条轨迹</div>
  <div class="arrow">-></div>
  <div class="step">reward<br>打分</div>
  <div class="arrow">-></div>
  <div class="step">组内<br>advantage</div>
  <div class="arrow">-></div>
  <div class="step">GRPO loss<br>+ KL</div>
  <div class="arrow">-></div>
  <div class="step">更新<br>flow model</div>
</div>

<br>

$$
J_{\mathrm{Flow\text{-}GRPO}}
=
J_{\mathrm{clip}}
-
\beta D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})
$$

<br>

训练数据来自当前模型在线采样，而不是固定离线偏好数据。

---

## Reward 设计

论文验证了三类任务：

| 任务 | Reward / metric | 目标 |
|---|---|---|
| Compositional generation | GenEval rule-based reward | 数量、颜色、位置、属性绑定 |
| Visual text rendering | OCR edit distance reward | 图片中文字与 prompt 一致 |
| Human preference alignment | PickScore | 人类偏好、prompt 对齐、审美 |

重点：Flow-GRPO 不依赖某一种 reward，只需要能给图像打标量分数。

---

## Main Results: 能力提升明显

<div class="cols-3">
<div class="box center">

### GenEval

<div class="metric">0.63 -> 0.95</div>

SD3.5-M  
composition accuracy

</div>
<div class="box center">

### OCR

<div class="metric">0.59 -> 0.92</div>

visual text  
accuracy

</div>
<div class="box center">

### PickScore

<div class="metric">21.72 -> 23.31</div>

human preference  
alignment

</div>
</div>

<br>

同时 DrawBench 上的质量指标基本保持稳定，说明 reward 提升没有明显牺牲通用图像质量。

---

## GenEval 细分结果

| Model | Overall | Single | Two | Counting | Colors | Position | Attr. |
|---|---:|---:|---:|---:|---:|---:|---:|
| SD3.5-M | 0.63 | 0.98 | 0.78 | 0.50 | 0.81 | 0.24 | 0.52 |
| GPT-4o | 0.84 | 0.99 | 0.92 | 0.85 | 0.92 | 0.75 | 0.61 |
| SD3.5-M + Flow-GRPO | **0.95** | **1.00** | **0.99** | **0.95** | **0.92** | **0.99** | **0.86** |

<br>

提升最明显的维度：**counting、position、attribute binding**。

---

## 与 SFT / DPO 的区别

| 方法 | 训练信号 | 优化方式 | 是否直接优化 reward |
|---|---|---|---|
| SFT | 高分样本 | 模仿高 reward 样本 | 间接 |
| DPO | winner / loser pair | 偏好对优化 | 间接 |
| Flow-GRPO | 标量 reward | online policy gradient | **直接** |

Flow-GRPO 利用 reward 的连续数值结构：

$$
1.0,\;0.8,\;0.3
$$

而不是只把样本压成 winner / loser。

---

## Ablation 1：KL 防止 reward hacking

没有 KL 时，模型可能只追求任务 reward：

- Compositional / OCR：质量分数明显下降
- PickScore：图像风格和多样性容易坍缩

有 KL 时：

- 模型保持接近 pretrained reference
- reward 提升同时保留通用图像质量和多样性

> KL 不是简单 early stopping。它改变了优化目标，使策略更新始终受 reference 约束。

---

## Ablation 2：噪声强度控制探索

论文使用：

$$
\sigma_t = a\sqrt{\frac{t}{1-t}}
$$

其中 $a$ 控制 SDE 噪声大小。

| 噪声过小 | 合适噪声 | 噪声过大 |
|---|---|---|
| 探索不足 | reward 上升更快 | 图像质量受损 |
| 学习慢 | 稳定训练 | 可能训练失败 |

实验中 OCR 任务上 $a=0.7$ 效果较好。

---

## Ablation 3：Group Size

GRPO 的 advantage 来自组内归一化。

小 group size 会导致 advantage 估计方差更大：

| Group size | 现象 |
|---:|---|
| G = 6 | 训练不稳定，容易 collapse |
| G = 12 | 稳定性仍不足 |
| G = 24 | 更稳定，效果最好 |

直觉：同一个 prompt 下样本越多，组内相对分数越可靠。

---

## Generalization

作者还测试了未见过的对象和计数范围：

| Setting | SD3.5-M | + Flow-GRPO |
|---|---:|---:|
| Unseen objects overall | 0.64 | **0.90** |
| Unseen counting: 5-6 objects | 0.13 | **0.48** |
| Unseen counting: 12 objects | 0.02 | **0.12** |

说明它不是简单记住训练 prompt，而是在一定程度上改善了组合能力。

---

## 我的理解：这篇文章真正的关键

不是简单地“把 GRPO 用到图像模型”。

而是先把 Flow Matching 的采样过程变成适合 RL 的 policy：

<div class="accent">

确定性 ODE  
-> 保持边缘分布的 SDE  
-> 高斯一步转移  
-> 可采样、可算 ratio、可算 KL  
-> 可做 online GRPO

</div>

<br>

Denoising Reduction 则解决了 online RL 在图像生成中的工程成本问题。

---

## 局限和讨论

- Reward 设计仍然是核心瓶颈  
  rule-based reward 适合 GenEval / OCR，但开放生成更难。

- KL 系数需要仔细调  
  太弱容易 reward hacking，太强则学习慢。

- 视频生成更有挑战  
  采样成本高，还要同时优化质量、时序一致性、物理合理性。

- SDE 噪声带来探索，但噪声调度是否最优仍有空间。

---

## Takeaways

1. Flow-GRPO 的核心矛盾：**Flow ODE 确定性 vs. RL 需要随机探索**。

2. ODE-to-SDE 是关键解法：  
   保持边缘分布不变，同时得到 Gaussian policy。

3. Denoising Reduction 让 online RL 采样变得可承受。

4. KL regularization 对防止 reward hacking 很重要。

5. 实验显示：组合生成、文字渲染、人类偏好都能明显提升。

---

<!-- _class: lead -->

# Backup

推导细节

---

## Backup: 从概率流看 ODE-to-SDE

ODE 的连续性方程：

$$
\frac{\partial p_t(\mathbf{x})}{\partial t}
+
\nabla\cdot(p_t(\mathbf{x})\mathbf{v}_t(\mathbf{x}))
=0
$$

SDE 的 Fokker-Planck 方程：

$$
\frac{\partial p_t(\mathbf{x})}{\partial t}
=
-
\nabla\cdot(p_t(\mathbf{x})\mu_t(\mathbf{x}))
+
\frac{\sigma_t^2}{2}\Delta p_t(\mathbf{x})
$$

把 SDE 写成概率流形式：

$$
\frac{\partial p_t}{\partial t}
+
\nabla\cdot J_{\mathrm{SDE}}
=0
$$

---

## Backup: 匹配概率流

SDE 概率流：

$$
J_{\mathrm{SDE}}
=
p_t\mu_t
-
\frac{\sigma_t^2}{2}\nabla p_t
$$

利用：

$$
\nabla p_t=p_t\nabla\log p_t
$$

得到：

$$
J_{\mathrm{SDE}}
=
p_t
\left(
\mu_t
-
\frac{\sigma_t^2}{2}\nabla\log p_t
\right)
$$

令 $J_{\mathrm{SDE}}=J_{\mathrm{ODE}}=p_t\mathbf{v}_t$：

$$
\mu_t=\mathbf{v}_t+\frac{\sigma_t^2}{2}\nabla\log p_t
$$

---

## Backup: Rectified Flow 的 score

Rectified Flow:

$$
\mathbf{x}_t=(1-t)\mathbf{x}_0+t\mathbf{x}_1
$$

目标速度：

$$
\mathbf{v}=\mathbf{x}_1-\mathbf{x}_0
$$

因此：

$$
\mathbf{x}_0=\mathbf{x}_t-t\mathbf{v}
$$

取条件期望：

$$
\mathbb{E}[\mathbf{x}_0\mid \mathbf{x}_t]
=
\mathbf{x}_t-t\mathbf{v}_t(\mathbf{x}_t)
$$

---

## Backup: score 的最终表达

若 $\mathbf{x}_1\sim\mathcal{N}(0,I)$，则：

$$
\mathbf{x}_t\mid \mathbf{x}_0
\sim
\mathcal{N}((1-t)\mathbf{x}_0,t^2I)
$$

条件 score：

$$
\nabla_{\mathbf{x}_t}\log p_t(\mathbf{x}_t\mid\mathbf{x}_0)
=
-
\frac{\mathbf{x}_t-(1-t)\mathbf{x}_0}{t^2}
$$

用 $\mathbb{E}[\mathbf{x}_0\mid \mathbf{x}_t]$ 消去 $\mathbf{x}_0$：

$$
\nabla_{\mathbf{x}_t}\log p_t(\mathbf{x}_t)
=
-
\frac{1}{t}
\left[
\mathbf{x}_t+(1-t)\mathbf{v}_t(\mathbf{x}_t)
\right]
$$

---

## Backup: KL 闭式推导

一步 SDE 均值：

$$
\bar{\mathbf{x}}_{t+\Delta t,\theta}
=
\mathbf{x}_t+\Delta t f_\theta(\mathbf{x}_t,t)
$$

其中：

$$
f_\theta
=
\left(
1+\frac{\sigma_t^2(1-t)}{2t}
\right)
\mathbf{v}_\theta
+
\frac{\sigma_t^2}{2t}\mathbf{x}_t
$$

所以均值差：

$$
\bar{\mathbf{x}}_{t+\Delta t,\theta}
-
\bar{\mathbf{x}}_{t+\Delta t,\mathrm{ref}}
=
\Delta t
\left(
1+\frac{\sigma_t^2(1-t)}{2t}
\right)
(\mathbf{v}_\theta-\mathbf{v}_{\mathrm{ref}})
$$

代入同协方差高斯 KL 即得论文中的闭式表达。

---

## Backup: 讲解时可用的口头版本

如果听众不熟悉 SDE，可以这样说：

> 原来的 Flow ODE 像一条确定的轨道，RL 没法在轨道中间探索，也很难给每一步动作分配概率。  
> Flow-GRPO 给每一步加上高斯扰动，但同时修正 drift，让整体分布轨迹不变。  
> 这样每一步动作就从一个确定点变成一个高斯分布，GRPO 需要的采样、ratio 和 KL 都自然有了。
