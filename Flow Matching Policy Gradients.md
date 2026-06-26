# Flow Matching Policy Gradients

**Notes for FPO**: [Flow Matching Policy Gradients](http://arxiv.org/abs/2507.21053)

>FPO 的本质是：用 advantage-weighted conditional flow matching 来实现 policy gradient

## 传统PPO的目标似然比

PPO 优化的目标是最大化带裁剪的代理目标函数：
$$
\max _ { \theta } \mathbb { E } _ { a _ { t } \sim \pi _ { \theta _ { \mathrm { old } } } ( a _ { t } | o _ { t } ) } \left[ \operatorname* { m i n } \left( r ( \theta ) \hat { A } _ { t } , \mathrm { c l i p } ( r ( \theta ) , 1 - \varepsilon ^ { \mathrm { c l i p } } , 1 + \varepsilon ^ { \mathrm { c l i p } } ) \hat { A } _ { t } \right) \right] ,
$$
其中关键项是似然比：
$$
r ( \theta ) = { \frac { \pi _ { \theta } { \bigl ( } a _ { t } \mid o _ { t } { \bigr ) } } { \pi _ { \mathrm { o l d } } ( a _ { t } \mid o _ { t } ) } } .
$$
这个比值的作用是：  

​	如果 $\hat A_t>0$，说明动作 $a_t$ 比平均好，应提高其概率；

​	如果 $\hat A_t<0$，说明动作 $a_t$ 不好，应降低其概率；

​	clip 项防止策略更新过大。

然而对于像扩散模型这样的 flow-based 策略，直接计算 $\pi_\theta(a_t \mid o_t)$ 极其昂贵甚至不可行。FPO 的解决办法是使用一个可计算的代理 $\hat{r}^{\mathrm{FPO}}$ 来替换这个比率，即FPO想保留PPO的稳定性，但避免flow模型中的显式似然计算。



## FPO的核心代理比率

---

1. **先介绍下CFM**

Flow matching 学的是一个向量场，把简单先验分布，如 Gaussian noise，运输到目标数据分布。

 Conditional FlowMatching, CFM 目标基本形式是：
$$
\mathcal{L}_{\mathrm{CFM},\theta}
=
\mathbb{E}_{\tau,q(x),p_\tau(x_\tau|x)}
\left\|
\hat v_\theta(x_\tau,\tau)
-
u(x_\tau,\tau|x)
\right\|_2^2.
$$
在 policy setting 中，可以把数据 $x$ 换成动作 $a_t$，条件换成状态或观测 $o_t$。于是得到：
$$
\mathcal{L}_{\mathrm{CFM},\theta}(a_t;o_t)
=
\mathbb{E}_{\tau,\epsilon}
\left\|
\hat v_\theta(a_t^\tau,\tau;o_t)
-
u(a_t^\tau,\tau|a_t)
\right\|_2^2.
$$
其中
$$
a_t^\tau
=
\alpha_\tau a_t+\sigma_\tau \epsilon.
$$
直观上，$$L_{CFM},θ(a_t;o_t)$$衡量的是：

> 当前 flow policy 是否能从噪声状态正确“流向”动作 ata_tat。

如果这个 loss 小，说明模型更倾向于生成该动作；如果 loss 大，说明模型不太会生成该动作。

---

2. **近似：用负 CFM loss 近似 log-likelihood**

传统 PPO 需要：
$$
\log r_\theta(t)
=
\log \pi_\theta(a_t|o_t)
-
\log \pi_{\theta_{\text{old}}}(a_t|o_t).
$$
FPO 的关键推导是把 log-probability 替换为一个 flow matching 的 ELBO 型代理：
$$
\log \pi_\theta(a_t|o_t)
\approx
-\mathcal{L}_{\mathrm{CFM},\theta}(a_t;o_t)
+
C,
$$
其中 C 是与 θ 无关的常数。

因此：
$$
\log r_\theta(t)
\approx
\left[
-\mathcal{L}_{\mathrm{CFM},\theta}(a_t;o_t)
+
C
\right]
-
\left[
-\mathcal{L}_{\mathrm{CFM},\theta_{\text{old}}}(a_t;o_t)
+
C
\right].
$$
于是 FPO 的伪概率比为
$$
r_\theta^{\mathrm{FPO}}(t)
=
\exp
\left(
\mathcal{L}_{\mathrm{CFM},\theta_{\text{old}}}(a_t;o_t)
-
\mathcal{L}_{\mathrm{CFM},\theta}(a_t;o_t)
\right).
$$

> ELBO 和 CFM loss 之间的关系:
> $$
> \mathcal{L}_{\mathrm{CFM},\theta}(a_t;o_t)
> =
> \mathbb{E}_{\tau,\epsilon}
> \left[
> \left\|
> \hat v_\theta(a_t^\tau,\tau;o_t)
> -
> u(a_t^\tau,\tau|a_t)
> \right\|_2^2
> \right].
> $$
> 如果某个动作 $a_t$ 在当前策略下“更可能被生成”，那么模型应该更容易从噪声状态恢复到它，对应的 CFM loss 应该更小。因此，CFM loss 越小，动作的模型似然越大。于是有直观关系：
> $$
> \log \pi_\theta(a_t|o_t)
> \quad \text{大}
> \iff
> \mathcal{L}_{\mathrm{CFM},\theta}(a_t;o_t)
> \quad \text{小}.
> $$
> 所以有
> $$
> \log \pi_\theta(a_t|o_t)
> \approx
> -
> \mathcal{L}_{\mathrm{CFM},\theta}(a_t;o_t)
> +
> C.
> $$
> 这里 $C$ 是与 $\theta$ 无关的常数，通常来自噪声分布、时间采样分布、方差项、归一化常数等。因为优化时只关心 $\theta$，所以这个常数不会影响梯度。
> $$
> \mathrm{ELBO}_\theta(a_t|o_t)
> =
> -
> \mathcal{L}_{\mathrm{CFM},\theta}(a_t;o_t)
> +
> C,
> $$



对于 flow-based policy，直接计算
$$
\log \pi_\theta(a_t|o_t)
$$
通常代价很高。FPO 因此不直接使用真实 log-likelihood，而是使用 ELBO 作为代理。论文中定义：
$$
\mathrm{ELBO}_\theta(a_t|o_t)
=
\log \pi_\theta(a_t|o_t)
-
\mathcal D_\theta^{\mathrm{KL}}.
$$
由于 $\mathcal D_\theta^{\mathrm{KL}}\ge 0$，有：
$$
\mathrm{ELBO}_\theta(a_t|o_t)
\le
\log \pi_\theta(a_t|o_t).
$$

> ELBO 全称是 Evidence Lower Bound，即“证据下界”。
>
> 在这里，“evidence”就是动作 $a_t$ 在观测 $o_t$ 下的边缘似然：
> $$
> \pi_\theta(a_t|o_t).
> $$
> 如果我们无法直接最大化 $\log \pi_\theta(a_t|o_t)$，就可以退而求其次最大化它的下界：
> $$
> \max_\theta \mathrm{ELBO}_\theta(a_t|o_t).
> $$

Flow matching / diffusion 模型可以通过 CFM loss 优化这个 ELBO。直观上，CFM loss 衡量模型是否能在观测 $o_t$ 条件下，从噪声扰动状态 $a_t^\tau$ 学到指向真实动作 $a_t$ 的速度场：
$$
\mathcal L_{\mathrm{CFM},\theta}(a_t;o_t)
=
\mathbb E_{\tau,\epsilon}
\left[
\left\|
\hat v_\theta(a_t^\tau,\tau;o_t)
-
u(a_t^\tau,\tau|a_t)
\right\|_2^2
\right].
$$
因此，在 ELBO 代理意义下：
$$
\mathrm{ELBO}_\theta(a_t|o_t)
\approx
-
\mathcal L_{\mathrm{CFM},\theta}(a_t;o_t)
+
C,
$$
$C$ 是与 $\theta$ 无关的常数，通常来自噪声分布、时间采样分布、方差项、归一化常数等。因为优化时只关心 $\theta$，所以这个常数不会影响梯度。

>如果某个动作 $a_t$ 在当前策略下“更可能被生成”，那么模型应该更容易从噪声状态恢复到它，对应的 CFM loss 应该更小。因此，CFM loss 越小，动作的模型似然越大。于是有直观关系：
>$$
>\log \pi_\theta(a_t|o_t)
>\quad \text{大}
>\iff
>\mathcal{L}_{\mathrm{CFM},\theta}(a_t;o_t)
>\quad \text{小}.
>$$
>所以有
>$$
>\log \pi_\theta(a_t|o_t)
>\approx
>-
>\mathcal{L}_{\mathrm{CFM},\theta}(a_t;o_t)
>+
>C.
>$$

于是 FPO 构造 ELBO ratio：
$$
r^{\mathrm{FPO}}(\theta)
=
\frac{
\exp(\mathrm{ELBO}_\theta(a_t|o_t))
}{
\exp(\mathrm{ELBO}_{\theta_{\mathrm{old}}}(a_t|o_t))
}.
$$
代入 ELBO 与 CFM loss 的关系，常数 $C$ 抵消,有：
$$
r^{\mathrm{FPO}}(\theta)
\approx
\exp
\left(
\mathcal L_{\mathrm{CFM},\theta_{\mathrm{old}}}(a_t;o_t)
-
\mathcal L_{\mathrm{CFM},\theta}(a_t;o_t)
\right).
$$
这个 ratio 再代入 PPO 的 clipped surrogate objective：
$$
\max_\theta
\mathbb E
\left[
\min
\left(
\hat r^{\mathrm{FPO}}(\theta)\hat A_t,
\operatorname{clip}
\left(
\hat r^{\mathrm{FPO}}(\theta),
1-\varepsilon^{\mathrm{clip}},
1+\varepsilon^{\mathrm{clip}}
\right)
\hat A_t
\right)
\right].
$$
核心推导：
$$
\boxed{
\log \pi_\theta(a_t|o_t)
\approx
\mathrm{ELBO}_\theta(a_t|o_t)
\approx
-
\mathcal L_{\mathrm{CFM},\theta}(a_t;o_t)
+
C
}
$$
严格来说，$$−L_{\mathrm{CFM},θ}+C$$对应的是 ELBO 代理，而不是精确的 log-likelihood。

## KL约束

另外，由于
$$
\mathrm{ELBO}_\theta
=
\log \pi_\theta
-
\mathcal D_\theta^{\mathrm{KL}},
$$
所以：
$$
r^{\mathrm{FPO}}(\theta)
=
\frac{
\exp(\mathrm{ELBO}_\theta)
}{
\exp(\mathrm{ELBO}_{\theta_{\mathrm{old}}})
}
$$
可以分解为：
$$
r^{\mathrm{FPO}}(\theta)
=
\underbrace{
\frac{
\pi_\theta(a_t|o_t)
}{
\pi_{\theta_{\mathrm{old}}}(a_t|o_t)
}
}_{\text{true likelihood ratio}}
\cdot
\underbrace{
\frac{
\exp(\mathcal D_{\theta_{\mathrm{old}}}^{\mathrm{KL}})
}{
\exp(\mathcal D_{\theta}^{\mathrm{KL}})
}
}_{\text{inverse KL gap ratio}}.
$$
因此，$$r^{\mathrm{FPO}}$$不是精确的 PPO likelihood ratio，而是 true likelihood ratio 乘上一个 inverse KL gap correction。若当前模型降低了 KL gap，则该项也会增大，从而鼓励更紧的 ELBO 近似。

## 估计FPO比率

- 普通diffusion 去噪loss:
  $$
  \mathbb E_{\tau,\epsilon}
  \left[
  \|
  \hat \epsilon_\theta(a_t^\tau,\tau)
  -
  \epsilon
  \|_2^2
  \right].
  $$

- 加权去噪损失$$L_{\theta}^w$$  (上面普通MSE的一般形式)
  $$
  \mathcal L_\theta^w(a_t)
  =
  \frac{1}{2}
  \mathbb E_{\tau \sim \mathcal U(0,1),\epsilon \sim \mathcal N(0,I)}
  \left[
  w(\lambda_\tau)
  \cdot
  \left(
  -\frac{d\lambda}{d\tau}
  \right)
  \cdot
  \left\|
  \hat \epsilon_\theta(a_t^\tau;\lambda_\tau)
  -
  \epsilon
  \right\|_2^2
  \right].
  $$

基本含义是：对一个干净动作 $$a_t$$ 加噪得到 $$a_t^\tau$$，让模型预测其中的真实噪声 $$\epsilon$$。预测误差越小，说明模型越能解释这个动作；再用两个权重项对不同噪声水平下的误差进行加权。

这个式子里每一项含义如下：

| 符号                                          | 含义                                    |
| --------------------------------------------- | --------------------------------------- |
| $a_t$                                         | 干净动作，即真实 rollout 中采样到的动作 |
| $\epsilon \sim \mathcal N(0,I)$               | 加到动作上的高斯噪声                    |
| $\tau \sim \mathcal U(0,1)$                   | flow/diffusion 的噪声时间步             |
| $a_t^\tau$                                    | 加噪后的动作                            |
| $\lambda_\tau$                                | 当前噪声水平下的 log-SNR                |
| $\hat \epsilon_\theta(a_t^\tau;\lambda_\tau)$ | 模型预测的噪声                          |
| $\epsilon$                                    | 真实加入的噪声                          |
| $w(\lambda_\tau)$                             | 权重函数                                |
| $-\frac{d\lambda}{d\tau}$                     | 噪声时间参数变化带来的权重因子          |

上式真正需要理解的是这个乘积：
$$
w(\lambda_\tau)
\cdot
\left(
-\frac{d\lambda}{d\tau}
\right).
$$
它们都在调节不同噪声水平下的 loss 贡献，但作用不同。

（1） 目标权重/噪声水平偏好
$$
w(\lambda_\tau)
$$
是一个由研究者选择的 weighting function。它决定：在不同 log-SNR 噪声水平 $$\lambda_\tau$$ 下，denoising error 对总 loss 的贡献有多大。

SNR 是 signal-to-noise ratio，信噪比。直观地：$\lambda_\tau$ 大：信号强、噪声弱，$a_t^\tau$ 更接近干净动作 $a_t$；$\lambda_\tau$ 小：信号弱、噪声强，$a_t^\tau$ 更接近纯噪声。

> 所以 $w(\lambda_\tau)$ 本质上是在说：我们希望模型在高噪声、中噪声、低噪声区域分别承担多少训练压力。

（2）变量变换/噪声日程修正
$$
-\frac{d\lambda}{d\tau}.
$$
它不是任意选择的 weighting function，而是由噪声日程 $\lambda_\tau$ 决定的

加权去噪loss中$$\mathcal L_\theta^w(a_t)
=
\frac{1}{2}
\mathbb E_{\tau \sim \mathcal U(0,1),\epsilon \sim \mathcal N(0,I)}
\left[
w(\lambda_\tau)
\cdot
\left(
-\frac{d\lambda}{d\tau}
\right)
\cdot
\left\|
\hat \epsilon_\theta(a_t^\tau;\lambda_\tau)
-
\epsilon
\right\|_2^2
\right].$$ 时间步$$\tau$$是均匀采样。

但是 ELBO / diffusion 理论中的积分通常更自然地写在 log-SNR 变量 $\lambda$ 上，而不是直接写在 $\tau$ 上。如果我们从 $\lambda$ 积分换成 $\tau$ 积分，需要变量替换：
$$
d\lambda
=
\frac{d\lambda}{d\tau} d\tau.
$$
由于很多 diffusion schedule 中，随着 $\tau$ 增大，噪声增强、SNR 下降，因此 $\lambda_\tau$ 通常随 $\tau$ 下降：
$$
\frac{d\lambda}{d\tau}<0.
$$
为了让权重为正，就写成：
$$
-\frac{d\lambda}{d\tau}.
$$
这个项可以理解为：当我们均匀采样 $$\tau$$ 时，用 $$-\frac{d\lambda}{d\tau}$$ 修正不同 $$\tau$$ 对应的 log-SNR 区间长度。

>直观理解：