# Notes for ReinFlow

> 本文中部分内容在Flow-GRPO中已经叙述过，不再赘述

- [ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning](https://arxiv.org/abs/2505.22094v7)

## 挑战

预训练 Flow Matching Policy 本身是确定性 ODE 采样路径，难以直接用于在线策略梯度 RL，因为 PPO/SAC 这类方法需要可计算的 $\log \pi(a|o)$，同时还需要探索噪声

## 总结核心思路

关键做法是：在 flow policy 的每个离散去噪步中注入可学习高斯噪声，把原本确定性的 ODE 轨迹变成一个离散时间 Markov 过程，从而：

- 得到精确、闭式的轨迹 likelihood；
- 让策略在 RL fine-tuning 时具备探索能力；
- fine-tuning 后丢弃噪声网络，恢复确定性 flow policy，用于快速推理。



## 模型架构

<img src="/home/xh/.config/Typora/typora-user-images/image-20260624104658961.png" alt="image-20260624104658961" style="zoom:80%;" />

##  确定性Flow到随机Markov process

- 虽然环境中真正执行的是最后一步动作 $a^K$，但 ReinFlow 生成这个动作的内部过程是：
  $$
  a^0 \rightarrow a^1 \rightarrow \cdots \rightarrow a^K
  $$

- 因此，策略概率不是只看 $\pi(a^K\mid s)$，而是看整条内部轨迹的概率：
  $$
  \pi_{\bar\theta}(\xi\mid s)
  =
  p(a^0)
  \prod_{k=0}^{K-1}
  \pi_{\bar\theta}(a^{k+1}\mid a^k,s).
  $$
  其中
  $$
  \xi = (a^0,a^1,\dots,a^K).
  $$

- 目标：证明策略梯度可以写成整条 denoising trajectory 的 log-probability 梯度之和：
  $$
  \nabla_{\bar\theta} J(\bar\theta)
  =
  \mathbb E
  \left[
  A^\pi(s,a^K)
  \nabla_{\bar\theta}
  \sum_{k=0}^{K-1}
  \log \pi_{\bar\theta}(a^{k+1}\mid a^k,s)
  \right],
  $$
  其中：$s$ 是环境状态或 observation；$a^K$ 是最终执行动作；$a^0,\dots,a^K$ 是 flow denoising chain；$\bar\theta = (\theta,\theta')$；$\theta$：velocity field / flow policy 参数；$\theta'$：noise injection network 参数；$A^\pi(s,a^K)$ 是 advantage。

- 通过加噪将确定性轨迹变成Markov chain

  原始 flow policy 通常是确定性 ODE:
  $$
  a^{k+1}
  =
  a^k + v_\theta(t_k,a^k,s)\Delta t.
  $$
  这会导致两个问题：

  - 缺少探索；
  - 难以直接得到 $\log \pi_\theta(a\mid s)$。

  ReinFlow 的处理是，在每一步加入高斯噪声(通过一个可学习的噪声网络）：
  $$
  a^{k+1}
  \sim
  \mathcal N
  \left(
  a^k + v_\theta(t_k,a^k,s)\Delta t,\,
  \sigma_{\theta'}^2(t_k,a^k,s)
  \right).
  $$
  等价地,可以写成重参数化形式
  $$
  a^{k+1}
  =
  a^k
  +
  v_\theta(t_k,a^k,o)\Delta t_k
  +
  \sigma_{\theta'}(t_k,a^k,o)\epsilon,
  \quad
  \epsilon\sim\mathcal N(0,I).
  $$
  这样一来，原来的 deterministic flow path 变成一个 Markov chain：
  $$
  p_{\bar\theta}(a^{0:K}\mid s)
  =
  p(a^0)
  \prod_{k=0}^{K-1}
  p_{\bar\theta}(a^{k+1}\mid a^k,s).
  $$
  

  由于每一步都是高斯分布，所以 $\log p_{\bar\theta}$ 有闭式表达，可以直接做策略梯度。

  取log
  $$
  \log \pi_{\bar\theta}(\xi\mid s)
  =
  \log p(a^0)
  +
  \sum_{k=0}^{K-1}
  \log \pi_{\bar\theta}(a^{k+1}\mid a^k,s).
  $$
  等价于
  $$
  \log
  \pi_{\bar\theta}(a^0,\dots,a^K|o)
  =
  \log p(a^0)
  +
  \sum_{k=0}^{K-1}
  \log
  \pi_{\bar\theta}(a^{k+1}|a^k,o).
  $$
  通常 $a^0 \sim \mathcal N(0,I)$，不依赖 $\bar\theta$，所以：
  $$
  \nabla_{\bar\theta}
  \log \pi_{\bar\theta}(\xi\mid s)
  =
  \sum_{k=0}^{K-1}
  \nabla_{\bar\theta}
  \log \pi_{\bar\theta}(a^{k+1}\mid a^k,s).
  $$

## 策略梯度

- 普通随机策略

  普通RL中：
  $$
  a_t \sim \pi_\theta(a_t\mid s_t).
  $$
  策略梯度为：
  $$
  \nabla_\theta J(\pi^\theta)
  =
  \mathbb E^{\pi^\theta}
  \left[
  \sum_{h=0}^{+\infty}
  \gamma^h
  A_h^{\pi^\theta}(o_h,a_h)
  \nabla_\theta
  \log
  \pi^\theta(a_h|o_h)
  \right].
  $$

- ReinFlow策略
  $$
  a_t^0 \rightarrow a_t^1 \rightarrow \cdots \rightarrow a_t^K,
  $$
  最终执行：
  $$
  a_t = a_t^K
  $$
  因此可以把 $\xi_h$ 看成一个“扩展动作”：
  $$
  \xi_h\sim \pi_{\bar\theta}(\xi_h|o_h),
  $$
  策略梯度为：
  $$
  \nabla_{\bar\theta} J(\pi^{\bar\theta})
  =
  \mathbb E^{\pi^{\bar\theta}}
  \left[
  \sum_{h=0}^{+\infty}
  \gamma^h
  A_h^{\pi^{\bar\theta}}(o_h,a_h)
  \nabla_{\bar\theta}
  \log
  \pi^{\bar\theta}
  (a_h^0,a_h^1,\dots,a_h^K|o_h)
  \right].
  $$
  

  再利用Markov分解
  $$
  \log
  \pi_{\bar\theta}
  (a_h^0,\dots,a_h^K|o_h)
  =
  \log p(a_h^0)
  +
  \sum_{k=0}^{K-1}
  \log
  \pi_{\bar\theta}
  (a_h^{k+1}|a_h^k,o_h).
  $$
  代入得到
  $$
  \nabla_{\bar\theta}J(\pi^{\bar\theta})
  =
  \mathbb E^{\pi^{\bar\theta}}
  \left[
  \sum_{h=0}^{+\infty}
  \gamma^h
  A_h^{\pi^{\bar\theta}}(o_h,a_h)
  \sum_{k=0}^{K-1}
  \nabla_{\bar\theta}
  \log
  \pi_{\bar\theta}
  (a_h^{k+1}|a_h^k,o_h)
  \right].
  $$
  在实现或直观理解中，常把单个环境时间步写成
  $$
  \nabla_{\bar\theta}J(\bar\theta)
  \approx
  \mathbb E
  \left[
  A^\pi(o,a^K)
  \nabla_{\bar\theta}
  \sum_{k=0}^{K-1}
  \log
  \pi_{\bar\theta}
  (a^{k+1}|a^k,o)
  \right].
  $$

  > 每一步log probability如何具体计算：
  >
  > 1. 简单高斯分布：
  >
  > 如果随机变量 $X$ 服从均值为 $\mu$、方差为 $\sigma^2$ 的高斯分布，记作：
  > $$
  > X\sim \mathcal{N}(\mu,\sigma^2)
  > $$
  > 其概率密度函数为：
  > $$
  > f(x)=\frac{1}{\sqrt{2\pi}\sigma}
  > \exp\left(
  > -\frac{(x-\mu)^2}{2\sigma^2}
  > \right)
  > $$
  >
  > 2. 多维高斯分布：
  >
  > （$d$ 维高斯分布）
  > $$
  > \mathbf{x}\sim \mathcal{N}(\boldsymbol{\mu},\Sigma)
  > $$
  > 其概率密度函数为：
  > $$
  > p(\mathbf{x})
  > =
  > \frac{1}
  > {(2\pi)^{d/2}|\Sigma|^{1/2}}
  > \exp\left(
  > -\frac12
  > (\mathbf{x}-\boldsymbol{\mu})^T
  > \Sigma^{-1}
  > (\mathbf{x}-\boldsymbol{\mu})
  > \right)
  > $$
  > 其中：
  >
  > - $\mathbf{x}\in\mathbb{R}^d$：随机向量；
  > - $\boldsymbol{\mu}\in\mathbb{R}^d$：均值向量；
  > - $\Sigma\in\mathbb{R}^{d\times d}$：协方差矩阵；
  > - $|\Sigma|$：行列式；
  > - $\Sigma^{-1}$：逆矩阵。
  >
  > 3. ReinFlow高斯偏移
  >
  > $$
  > a^{k+1}
  > \sim
  > \mathcal N
  > \left(
  > \mu_{\bar\theta}^k,
  > \Sigma_{\bar\theta}^k
  > \right),
  > $$
  >
  > 其中：
  > $$
  > \mu_{\bar\theta}^k
  > =
  > a^k + v_\theta(t_k,a^k,s)\Delta t,
  > $$
  >
  > $$
  > \Sigma_{\bar\theta}^k
  > =
  > \operatorname{diag}
  > \left(
  > \sigma_{\theta'}^2(t_k,a^k,s)
  > \right).
  > $$
  >
  > 因此：
  > $$
  > \log \pi_{\bar\theta}
  > (a^{k+1}\mid a^k,s)
  > =
  > -\frac{1}{2}
  > \left[
  > (a^{k+1}-\mu_{\bar\theta}^k)^\top
  > (\Sigma_{\bar\theta}^k)^{-1}
  > (a^{k+1}-\mu_{\bar\theta}^k)
  > +
  > \log |\Sigma_{\bar\theta}^k|
  > +
  > d\log(2\pi)
  > \right].
  > $$
  > 如果 $\Sigma_{\bar\theta}^k$ 是对角协方差，即：
  > $$
  > \sigma_{\theta'}(t_k,a^k,o)
  > =
  > (\sigma_1^k,\dots,\sigma_d^k),
  > $$
  > 则$$
  > \Sigma_{\bar\theta}^k
  > =
  > \operatorname{diag}
  > \left(
  > (\sigma_1^k)^2,\dots,(\sigma_d^k)^2
  > \right).$$
  >
  > 此时 log probability 可写成逐维求和：
  > $$
  > \log \pi_{\bar\theta}
  > (a^{k+1}\mid a^k,s)
  > =
  > -\frac{1}{2}
  > \sum_{j=1}^{d}
  > \left[
  > \frac{
  > (a_j^{k+1}-\mu_j^k)^2
  > }{
  > (\sigma_j^k)^2
  > }
  > +
  > 2\log \sigma_j^k
  > +
  > \log(2\pi)
  > \right].
  > $$
  > 所以 ReinFlow 可以精确得到$$
  > \sum_{k=0}^{K-1}
  > \log \pi_{\bar\theta}(a^{k+1}\mid a^k,s),
  > $$

  


$$
\nabla_\theta J(\pi^\theta)
=
\mathbb E^{\pi^\theta}
\left[
\sum_{h=0}^{+\infty}
\gamma^h
A_h(o_h,a_h)
\nabla_\theta
\ln
\pi^\theta(a_h^0,\dots,a_h^K|o_h)
\right].
$$
用 stationary assumption 和 discounted visitation frequency
$$
\mathbb E^{\pi^\theta}
\left[
\sum_{h=0}^{+\infty}
\gamma^h f(o_h,\xi_h)
\right]
=
\frac{1}{1-\gamma}
\mathbb E_{o\sim d_\rho^{\pi^\theta}}
\mathbb E_{\xi\sim \pi^\theta(\cdot|o)}
\left[
f(o,\xi)
\right].
$$
得到
$$
\nabla_\theta J(\pi^\theta)
=
\frac{1}{1-\gamma}
\mathbb E_{o\sim d_\rho^{\pi^\theta}}
\mathbb E_{a^0,\dots,a^K\sim \pi^\theta(\cdot|o)}
\left[
A(o,a)
\nabla_\theta
\ln
\pi^\theta(a^0,\dots,a^K|o)
\right].
$$
用 Markov factorization
$$
\ln
\pi^\theta(a^0,\dots,a^K|o)
=
\ln p(a^0)
+
\sum_{k=0}^{K-1}
\ln
\pi^\theta(a^{k+1}|a^k,o).
$$
得到公式9b
$$
\nabla_\theta J(\pi^\theta)
=
\frac{1}{1-\gamma}
\mathbb E_{o\sim d_\rho^{\pi^\theta}}
\mathbb E_{a^0,\dots,a^K\sim \pi^\theta(\cdot|o)}
\left[
A^{\pi^\theta}(o,a)
\nabla_\theta
\sum_{k=0}^{K-1}
\ln
\pi^\theta(a^{k+1}|a^k,o)
\right].
$$
可以把 $A$ 换成 $Q$，得到公式 (9a)：
$$
\nabla_\theta J(\pi^\theta)
=
\frac{1}{1-\gamma}
\mathbb E_{o\sim d_\rho^{\pi^\theta}}
\mathbb E_{a^0,\dots,a^K\sim \pi^\theta(\cdot|o)}
\left[
Q^{\pi^\theta}(o,a)
\nabla_\theta
\sum_{k=0}^{K-1}
\ln
\pi^\theta(a^{k+1}|a^k,o)
\right].
$$

-  优化目标

  1. off policy版本(SAC)

  $$
  \theta,\theta'
  =
  \underset{\theta,\theta'}{\arg\min}\;
  \frac{1}{B}
  \sum_{i=1}^{B}
  \left[
  -\,Q^{\bar\theta_{\text{old}}}(o_i,a_i)
  \sum_{k=0}^{K-1}
  \ln
  \pi^{\bar\theta}(a_i^{k+1}|a_i^k,o_i)
  +
  \alpha\cdot\mathcal R(\mathbf a_i,o_i;\bar\theta)
  \right],
  \qquad
  \bar\theta:=[\theta,\theta'].
  $$

  最小化负加权 log-probability 加正则项，也就是最大化 Q 加权 log-probability 同时满足正则约束

  2. on policy版本(PPO)

  $$
  \theta,\theta'
  =
  \underset{\theta,\theta'}{\arg\min}
  \frac{1}{B}
  \sum_{i=1}^{B}
  \left[
  -
  A^{\bar\theta_{\text{old}}}(o_i,a_i)
  \sum_{k=0}^{K-1}
  \ln
  \pi^{\bar\theta}(a_i^{k+1}|a_i^k,o_i)
  +
  \alpha\cdot\mathcal R(\mathbf a_i,o_i;\bar\theta,\bar\theta_{\text{old}})
  \right].
  $$

| 方面         | On-policy (PPO, 公式 3)                                      | Off-policy (SAC, 公式 11)                          |
| ------------ | ------------------------------------------------------------ | -------------------------------------------------- |
| 样本来源     | 当前策略 rollouts，用完即弃                                  | 可以从 replay buffer 重用历史数据                  |
| 权重信号     | $$A^{\bar\theta_{\text{old}}}(o_i,a_i)$$                     | $$Q^{\bar\theta_{\text{old}}}(o_i,a_i)$$           |
| 策略更新方式 | 通常用 clipped ratio $$\frac{\pi_{\bar\theta}}{\pi_{\bar\theta_{\text{old}}}}$$ | 这里直接优化 Q 加权 log-probability，可配合 SAC 等 |
| 正则项       | 可以包含 $W_2$ 或熵正则，但 PPO 本身已有 clipping            | 通常用熵正则来鼓励探索                             |

## Regularization

在线 RL 微调过程中，只优化 Q 值或优势函数可能让策略很快远离预训练的行为分布，导致不稳定或性能骤降。为此，ReinFlow 在第 4.4 节提供了两种可选的正则化方法：Wasserstein‑2 正则和熵正则，分别用来限制更新幅度和鼓励探索。

- Wasserstein‑2 (W₂) 正则

  W₂ 正则直接在概率分布层面约束 微调后的策略 与 预训练/旧策略 之间的距离，防止突变。

  理论上的 Wasserstein‑2 距离定义为
  $$
  W_2^2\big(\pi_{\theta_{\mathrm{old}}}(\cdot|o),\pi_{\theta}(\cdot|o)\big)
  =
  \inf_{\lambda\in\Lambda_o}
  \mathbb{E}_{x,y\sim\lambda_o}
  \left[\frac12\|x-y\|_2^2\right]
  $$
  其中 $\Lambda_o$ 是所有边缘分别为 $\pi_{\theta_{\mathrm{old}}}(\cdot|o)$ 和 $\pi_{\theta}(\cdot|o)$ 的联合分布集合。直接优化这个下确界很困难。

  ReinFlow 采用一个易于计算的上界来近似这项约束：
  $$
  \mathcal R_{W_2}(\theta,\theta_{\mathrm{old}})
  =
  \mathbb{E}_o\,
  \mathbb{E}_{a\sim\pi_\theta(\cdot|o),\;a_{\mathrm{old}}\sim\pi_{\theta_{\mathrm{old}}}(\cdot|o)}
  \left[\frac12\|a-a_{\mathrm{old}}\|_2^2\right].
  $$
  上界其实就是简单计算同一起始噪声下、新旧策略分别生成的最终动作之间的均方误差

  因为使用了同一个初始噪声，两条采样轨迹的差异完全来自策略参数的变化，从而有效地衡量策略更新带来的动作分布偏移。注意：计算 $\mathcal R_{W_2}$ 时，不会在 $\pi_\theta$ 的采样中注入噪声，即使用原始的确定性 flow path，只对比最终动作：
  $$
  a = \text{flow}_\theta(a_0,o),\qquad
  a_{\mathrm{old}} = \text{flow}_{\theta_{\mathrm{old}}}(a_0,o).
  $$
  $\mathcal R_{W_2}$ 通过一个系数 $\beta$（论文中常写作 $\beta$）添加到策略损失中，与行为克隆损失的效果类似，但其度量是 Wasserstein 意义上的分布距离。实验表明，适当减小 $\beta$（即放宽约束）能让策略超越行为克隆基线，获得更高奖励；若约束过强，则限制探索。

- 熵正则（Entropy Regularization）

  熵正则鼓励策略保持随机性，从而持续探索环境

  块熵 (per‑symbol entropy rate)ReinFlow 使用块熵（block entropy）或每符号熵率来衡量一条去噪轨迹 $(a^0,a^1,\dots,a^K)$ 的整体不确定性。定义正则项为负的块熵：
  $$
  \mathcal R_{\mathbf h}(\bar\theta)
  :=
  -\frac{1}{K+1}\,
  \mathbb{E}\left[\mathbf h(a^0,a^1,\dots,a^K|o,\bar\theta)\right],
  $$
  其中 $\mathbf h$ 是微分熵（differential entropy），对于高斯分布有闭式解。

  由于 ReinFlow 的策略是一个马尔可夫链：
  $$
  a^0\sim\mathcal N(0,I),\quad
  a^{k+1}\sim\mathcal N\big(a^k+v_\theta(t_k,a^k,o)\Delta t_k,\;\sigma_{\theta'}^2(t_k,a^k,o)\big),
  $$
  且各个转移条件独立，整条轨迹的联合熵可以分解为：
  $$
  \mathbf h(a^0,a^1,\dots,a^K|o,\bar\theta)
  =
  \mathbf h\big(\mathcal N(0,I)\big)
  +
  \sum_{k=0}^{K-1}
  \mathbf h\Big(\mathcal N\big(a^k+v_\theta\Delta t_k,\;\sigma_{\theta'}^2\big)\Big).
  $$
  因为 $\mathbf h(a^0)$ 是常数（不依赖可训练参数），参数化部分的熵完全由每一步噪声的方差决定。最小化 $\mathcal R_{\mathbf h}$ 就等于最大化这些高斯分布的熵，也就是让噪声网络的输出 $\sigma_{\theta'}$ 尽量大（受限于上限），从而使策略在 denoising 的每一步都保持较高的随机性，促进探索。

  >熵正则通过系数 $\alpha$ 加入总损失（公式 3 或 11）。默认设置中，状态输入的任务（locomotion 和 Franka Kitchen）开启熵正则，而视觉操纵任务（Robomimic）则关闭，因为那些任务对于精确性要求更高，过多的随机性可能破坏视觉特征与动作的映射。

| 正则方法 | 主要目的               | 优点                                       | 缺点                       |
| -------- | ---------------------- | ------------------------------------------ | -------------------------- |
| W₂ 正则  | 稳定更新，防止策略遗忘 | 保留预训练行为，适合离线到在线微调         | 过强约束会降低最终奖励     |
| 熵正则   | 鼓励探索               | 自动调整探索强度，在 locomotion 中提升显著 | 在高精度操作任务中可能干扰 |

在复杂的 locomotion 任务中，使用熵正则通常优于 W₂ 正则，因为前者能更有效地探索出高回报区域，而 W₂ 约束过严时可能限制性能突破。文章还指出，这与离线方法 FQL 相比是一个关键差异——FQL 过度依赖 W₂ 约束，而 ReinFlow 的在线探索机制能超越这一点。



## 算法框图

<img src="/home/xh/.config/Typora/typora-user-images/image-20260624155009141.png" alt="image-20260624155009141" style="zoom:65%;" />

<img src="/home/xh/.config/Typora/typora-user-images/image-20260624155032595.png" alt="image-20260624155032595" style="zoom:67%;" />

## 算法对比(Flow-GRPO)

ReinFlow 和 Flow-GRPO 都是将 flow matching 模型与在线强化学习结合的方法，但在噪声注入机制、策略梯度推导、可扩展性及实际应用场景上存在本质差异

- Flow-GRPO：把 GRPO 引入 flow matching，使用同一 prompt 下多张图的 group relative advantage，不需要 value model，强调训练稳定性、采样效率和防 reward hacking。
- ReinFlow：通常可理解为更接近传统 policy gradient / PPO-style 的 flow 模型强化学习方法，直接对生成轨迹做 RL 更新，往往需要显式估计 advantage 或 value，训练稳定性和采样成本压力更大。

|                        | **ReinFlow**                                                 | **Flow-GRPO**                        |
| ---------------------- | ------------------------------------------------------------ | ------------------------------------ |
| **噪声类型**           | 可学习的、自适应的高斯噪声（由噪声网络 ${\sigma}_{\theta'}$ 参数化） | 固定的、不可学习的高斯噪声           |
| **噪声作用位置**       | 每个 denoising step 的更新中                                 | 仅加在初始 $a^0$ 或某个固定点        |
| **噪声是否参与训练**   | 是，噪声网络与 velocity 网络联合优化，训练后丢弃             | 否，噪声是外部注入，不参与梯度更新   |
| **噪声是否有闭式似然** | 是，每一步转移都是高斯，整条轨迹 log-probability 精确可算    | 否，因为噪声不可学习且不一定适用分解 |



| **维度**         | **Flow-GRPO**                                                | **ReinFlow**                                                 |
| :--------------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
| **随机性怎么来** | ODE → SDE 转换：把确定性流改成一个**边缘分布不变**的 SDE，`dx = v_θ dt + σ dW`，σ 是固定噪声调度 | **可学习噪声网络** σ_θ′ ：在 ODE 路径上 inject `σ_θ′(t_k, a_k, o)·ε`，ε~N(0,I)，σ_θ′ 与 v_θ 共享视觉特征，参数量很小 |
| **理论目标**     | 保留原模型 marginal distribution，不破坏生成质量             | 把整条去噪链变成**离散时间 Markov 过程**，每一步 transition 是高斯，链上联合概率可严格算 log-likelihood |
| **RL 算法**      | **GRPO**（组相对优势，不用 value net，KL 约束防 reward hacking） | **PPO**（通用策略梯度，也可换其他 PG 方法）                  |
| **训练加速**     | **Denoising Reduction**：训练时把去噪步从 40 砍到 10，推理仍用 40，速度×4 | 靠 **1-step / 4-step 推理**本身快，对比 DPPO 墙钟省 82.63%（运动）／23.20%（操作） |
| **噪声是否可学** | 固定（SDE 的扩散系数是预设调度）                             | 可学（σ_θ′ 随策略一起训，收敛后自动衰减）                    |
| **推理时**       | 仍走 ODE（SDE 只用于 RL rollout）                            | 扔掉 σ_θ′，回到纯 ODE（1-step 也能跑）                       |



## 结果分析

- 主要对比算法
  - FQL
  - DPPO
  - ReinFlow-R (Rectified Flow)
  - ReinFlow-S（Shortcut Models)

- 实验任务
  - OpenAI Gym
  - Franka Kitchen
  - Robomimic

<img src="/home/xh/.config/Typora/typora-user-images/image-20260624161508952.png" alt="image-20260624161508952" style="zoom:67%;" />

> 更多实验结果请查看原文

- 结论

  1. ReinFlow 可以稳定地在线 fine-tune 预训练 flow matching policy。

  2. 相比 diffusion policy fine-tuning，ReinFlow 由于 flow sampling 更快，具有更好的计算效率。

  3. 相比固定噪声或 offline flow 方法，ReinFlow 的可学习噪声带来更有效的探索。

  4. 正则化设计需要按任务选择：state-input 任务更适合 entropy regularization，视觉操纵任务则倾向于减少额外随机性。