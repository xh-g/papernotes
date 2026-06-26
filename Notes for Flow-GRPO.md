# Notes for Flow-GRPO

原文:[Flow-GRPO: Training Flow Matching Models via Online RL](http://arxiv.org/abs/2505.05470)

## Preliminary

- Flow-Matching公式

1. Rectified Flow 插值

$$
\mathbf{x}_t
=
(1-t)\mathbf{x}_0
+
t\mathbf{x}_1,
\quad t\in[0,1]
\tag{1}
$$

2. Flow Matching 训练目标

$$
\mathcal{L}(\theta)
=
\mathbb{E}_{t,\mathbf{x}_0\sim X_0,\mathbf{x}_1\sim X_1}
\left[
\left\|
\mathbf{v}
-
\mathbf{v}_\theta(\mathbf{x}_t,t)
\right\|^2
\right],
\tag{2}
$$

​	其中目标速度场为：
$$
\mathbf{v}
=
\mathbf{x}_1
-
\mathbf{x}_0
$$


- MDP 表示

1. MDP
   $$
   \mathcal{M} = (\mathcal{S}, \mathcal{A}, \rho_0, P, R)
   $$

$$
s_t \triangleq (c, t, \mathbf{x}_t)
$$

$$
a_t \triangleq \mathbf{x}_{t-1}
$$

$$
\pi(a_t \mid s_t) \triangleq p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t, c)
$$

$$
P(s_{t+1} \mid s_t, a_t)
\triangleq
(\delta_c, \delta_{t-1}, \delta_{\mathbf{x}_{t-1}})
$$

$$
\rho_0(s_0)
\triangleq
(p(c), \delta_T, \mathcal{N}(0,I))
$$

$$
R(s_t,a_t) \triangleq r(\mathbf{x}_0,c)
$$

​	更完整的写法是：
$$
R(s_t,a_t)
=
\begin{cases}
r(\mathbf{x}_0,c), & t=0, \\
0, & \text{otherwise}.
\end{cases}
$$

## GRPO on Flow Matching

- 一般RL 目标
  $$
  \max_\theta
  \mathbb{E}_{(s_0,a_0,\ldots,s_T,a_T)\sim\pi_\theta}
  \left[
  \sum_{t=0}^{T}
  \left(
  R(s_t,a_t)
  -
  \beta
  D_{\mathrm{KL}}
  \left(
  \pi_\theta(\cdot\mid s_t)
  \Vert
  \pi_{\mathrm{ref}}(\cdot\mid s_t)
  \right)
  \right)
  \right]
  $$

- GRPO公式

1. GRPO组内Advantage
   $$
   \hat{A}_t^i
   =
   \frac{
   R(\mathbf{x}_0^i,\mathbf{c})
   -
   \mathrm{mean}
   \left(
   \left\{
   R(\mathbf{x}_0^i,\mathbf{c})
   \right\}_{i=1}^{G}
   \right)
   }{
   \mathrm{std}
   \left(
   \left\{
   R(\mathbf{x}_0^i,\mathbf{c})
   \right\}_{i=1}^{G}
   \right)
   }.
   \tag{4}
   $$

2. Flow-GRPO 优化目标
   $$
   \mathcal{T}_{\mathrm{Flow\text{-}GRPO}}(\theta)
   =
   \mathbb{E}_{
   c\sim\mathcal{C},
   \{\mathbf{x}^i\}_{i=1}^{G}
   \sim
   \pi_{\theta_{\mathrm{old}}}(\cdot\mid c)
   }
   f(r,\hat{A},\theta,\varepsilon,\beta),
   \tag{5}
   $$
   从 prompt 集合 C 中采样 prompt，用旧策略  $\pi_{\theta_{\mathrm{old}}}$  生成 G 条轨迹/图像，然后通过函数 f 执行 GRPO 风格的策略更新.

   其中通常涉及的policy ratio是：
   $$
   r_t^i(\theta)
   =
   \frac{
   p_\theta(\mathbf{x}_{t-1}^i\mid \mathbf{x}_t^i,c)
   }{
   p_{\theta_{\mathrm{old}}}(\mathbf{x}_{t-1}^i\mid \mathbf{x}_t^i,c)
   }
   $$

3. Flow-GRPO公式
   $$
   J_{\mathrm{Flow\text{-}GRPO}}
   =
   J_{\mathrm{clip}}
   -
   \beta
   D_{\mathrm{KL}}
   (\pi_\theta \Vert \pi_{\theta_{\mathrm{old}}})
   $$
   其中简写公式
   $$
   J_{\mathrm{clip}}
   =
   \frac{1}{G}
   \sum_{i=1}^{G}
   \frac{1}{T}
   \sum_{t=0}^{T-1}
   \min
   \left(
   r_t^i(\theta)\hat{A}_t^i,
   \mathrm{clip}
   \left(
   r_t^i(\theta),
   1-\varepsilon,
   1+\varepsilon
   \right)
   \hat{A}_t^i
   \right)
   $$



## 为什么ODE（Flow-Matching)不能直接用GRPO

![image-20260622121051472](/home/xh/.config/Typora/typora-user-images/image-20260622121051472.png)

1. 计算开销大

   - 确定性一步映射本身是 Dirac delta

     假设ODE离散化后
     $$
     x_{t-1}=F_\theta(x_t,c)
     $$
     给定 $x_t,c$ 后，$x_{t−1}$ 是唯一确定的。因此条件分布不是一个普通高斯密度，而是
     $$
     p_\theta(x_{t-1}\mid x_t,c)
     =
     \delta(x_{t-1}-F_\theta(x_t,c))
     $$
     也就是说：

     ​	如果 $x_{t−1}=Fθ(xt,c)$ ，概率质量集中在那里；
     ​	如果不是这个值，概率为 0；
     ​	它不是普通意义下的连续密度函数

     这对 GRPO 的 ratio 很麻烦，因为公式 5 需要类似的policy ratio：
     $$
     r_t(\theta)
     =
     \frac{
     p_\theta(x_{t-1}\mid x_t,c)
     }{
     p_{\theta_{\mathrm{old}}}(x_{t-1}\mid x_t,c)
     }
     $$
     但两个确定性模型给出的都是 delta distribution，不容易像高斯那样直接算 log-prob。

     

   - 另一种方法把确定性流看成可逆变量变换

     1. 

     不要只看一步条件概率，而是把整个 ODE 看成从初始噪声 $x_T$ 到最终图像 $x_0$ 的确定性变换：
     $$
     x_0 = F_\theta(x_T)
     $$
     如果 $x_T∼N(0,I)$，那么 $x_0$ 的密度可以通过 change-of-variables 得到：
     $$
     p_\theta(x_0)
     =
     p_T(x_T)
     \left|
     \det
     \frac{\partial x_T}{\partial x_0}
     \right|
     $$
     或者等价地
     $$
     \log p_\theta(x_0)
     =
     \log p_T(x_T)
     -
     \log
     \left|
     \det
     \frac{\partial x_0}{\partial x_T}
     \right|
     $$
     这里的关键难点是：
     $$
     \det
     \frac{\partial F_\theta}{\partial x_T}
     $$
     即高维 Jacobian determinant。

     如果维度是 d，那么 Jacobian 是一个 d×d 矩阵：
     $$
     \frac{\partial F_\theta}{\partial x_T}
     =
     \begin{bmatrix}
     \frac{\partial x_{0,1}}{\partial x_{T,1}} & \cdots & \frac{\partial x_{0,1}}{\partial x_{T,d}} \\
     \vdots & \ddots & \vdots \\
     \frac{\partial x_{0,d}}{\partial x_{T,1}} & \cdots & \frac{\partial x_{0,d}}{\partial x_{T,d}}
     \end{bmatrix}
     $$
     意思是：

     ​    如果 $F_\theta$ 把空间放大，$\left|\det\frac{\partial F_\theta}{\partial x_T}\right|$ 大，生成密度变小；

     ​    如果 $F_\theta$ 把空间压缩，行列式小，生成密度变大；

     > 对于图像 latent(多达几万维)，这个维度非常高，直接算 Jacobian determinant 极其昂贵。

     2. 对连续时间

     $$
     \frac{dx_t}{dt}=v_\theta(x_t,t)
     $$

     概率密度随时间变化满足 instantaneous change-of-variables：
     $$
     \frac{d \log p_t(x_t)}{dt}
     =
     -
     \nabla \cdot v_\theta(x_t,t)
     $$
     推导过程

     >连续性方程
     >$$
     >\frac{\partial p_t(x)}{\partial t}
     >+
     >\nabla \cdot \bigl(p_t(x)v_\theta(x,t)\bigr)
     >=
     >0
     >$$
     >概率质量守恒：概率只是在空间里流动，不会凭空产生，也不会凭空消失。
     >
     >由连续性方程推导可得：
     >$$
     >\frac{d\log p_t(x_t)}{dt}
     >=
     >-\nabla \cdot v_\theta(x_t,t)
     >$$
     >

     其中
     $$
     \nabla \cdot v_\theta
     =
     \mathrm{Tr}
     \left(
     \frac{\partial v_\theta}{\partial x_t}
     \right)
     $$
     这就是 divergence，也就是速度场对输入的 Jacobian 的迹。

     如果想沿着确定性 ODE 计算某个样本的 log-density，需要积分：
     $$
     \log p_{t_1}(x_{t_1})
     =
     \log p_{t_0}(x_{t_0})
     -
     \int_{t_0}^{t_1}
     \nabla \cdot v_\theta(x_t,t)\,dt
     $$
     问题在于：

     ​    $x_t$ 是高维 latent；

     ​    $v_\theta$ 是大型神经网络；

     ​    $\nabla \cdot v_\theta$ 需要估计 Jacobian trace；

     ​    每个训练 step、每个 denoising step、每个样本都要算，会很贵。

   > 这就是文中说的 computationally expensive under deterministic dynamics due to divergence estimation。

   

2. RL需要探索

   GRPO 需要从同一 prompt 下采样一组不同轨迹来估计相对优势；但确定性 ODE 采样几乎不给探索

   原来的 Flow Matching 是确定性的

   ODE普通 flow matching 采样可以写成：
   $$
   d x_t = v_\theta(x_t,t,c)\,dt
   $$
   离散化后：
   $$
   x_{t+\Delta t}
   =
   x_t + v_\theta(x_t,t,c)\Delta t
   $$
   这里没有随机项。也就是说，一旦初始噪声 $x_0$ 和 prompt $c$ 固定，后面的轨迹基本固定：
   $$
   x_0 \rightarrow x_1 \rightarrow \cdots \rightarrow x_T
   $$
   所以策略分布近似退化为：
   $$
   \pi_\theta(a_t \mid s_t) \approx \delta(a_t - v_\theta(x_t,t,c))
   $$
   其中 δ(⋅)表示几乎只有一个确定动作。

   > 这就是原文说的 “no randomness beyond the initial seed”：除了初始 seed，后面没有新的探索随机性。



## From ODE to SDE

1. 要证明 Flow-GRPO 使用的 SDE 采样过程与原来的 Flow-ODE 在每个时间 $t$ 上具有相同的边缘分布 $p_t(x)$，因此可以在不改变原模型分布轨迹的前提下，引入 RL 所需的随机探索。

   已知ODE：
   $$
   d x_t = v_t(x_t)dt
   $$
   希望改成SDE:
   $$
   d x_t = \mu_t(x_t)dt+\sigma_t dw
   $$
   其中：$\mu_t(x_t)$ 是新的漂移项；$\sigma_t dw$ 是随机噪声；$dw$ 是 Wiener process；$\sigma_t$ 控制随机性强弱。

   **关键要求是：这个 SDE 的边缘分布仍然等于原 ODE 的 $p_t(x)$** :
   $$
   p_t^{\mathrm{SDE}}(x)=p_t^{\mathrm{ODE}}(x)
   $$

2. SDE 对应的 Fokker-Planck 方程

   一般 SDE：
   $$
   d x_t = \mu_t(x_t)dt+\sigma_t dw
   $$
   对应的密度演化满足 Fokker-Planck 方程：
   $$
   \frac{\partial p_t(x)}{\partial t}
   =
   -\nabla\cdot\left(p_t(x)\mu_t(x)\right)
   +
   \frac{\sigma_t^2}{2}\Delta p_t(x)
   $$
   其中:
   $$
   \Delta p_t(x)=\nabla\cdot\nabla p_t(x)
   $$

   > 这个式子是在说明：拉普拉斯算子 $\Delta$ 等于“先求梯度，再求散度”
   > $$
   > \Delta p_t
   > =
   > \sum_{k=1}^{d}
   > \frac{\partial^2 p_t}{\partial x_k^2}
   > $$
   > 
   >
   > ​	Fokker-Planck 方程里有：$\frac{\sigma_t^2}{2}\Delta p_t(x)$ 
   >
   > 表示随机噪声 $\sigma_tdw$ 在密度层面造成的扩散效应。
   >
   > 直观理解:
   >
   > ​	如果某个地方 $p_t(x)$ 很高，周围较低，概率会从高密度区域向低密度区域扩散；
   >
   > ​	$\Delta p_t$ 描述这种“弯曲程度”或“局部凸凹程度”；
   >
   > ​	$\sigma_t^2/2$ 控制扩散强度；

   注意：
   $$
   \boxed{
   \text{连续性方程}
   =
   \text{无噪声 ODE 的 Fokker-Planck 方程}
   }
   $$

   | 情况 | 动力学                    | 概率流 $J$                                | 密度方程                                        |
   | ---- | ------------------------- | ----------------------------------------- | ----------------------------------------------- |
   | ODE  | $dx_t=v_\theta dt$        | $p_tv_\theta$                             | $\partial_t p_t+\nabla\cdot(p_tv_\theta)=0$     |
   | SDE  | $dx_t=\mu_tdt+\sigma_tdw$ | $p_t\mu_t-\frac{\sigma_t^2}{2}\nabla p_t$ | $\partial_t p_t+\nabla\cdot J_{\mathrm{SDE}}=0$ |

   > 利用
   > $$
   > \nabla p_t=p_t\nabla\log p_t
   > $$
   > 得到SDE的概率流
   > $$
   > J_{\mathrm{SDE}}
   > =
   > p_t
   > \left(
   > \mu_t
   > -
   > \frac{\sigma_t^2}{2}\nabla\log p_t
   > \right)
   > $$

   如果希望二者产生相同的密度演化，最直接的做法是令概率流相等：
   $$
   J_{\mathrm{SDE}}=J_{\mathrm{ODE}}
   $$
   即
   $$
   p_t
   \left(
   \mu_t
   -
   \frac{\sigma_t^2}{2}\nabla\log p_t
   \right)
   =
   p_tv_\theta
   $$
   得到
   $$
   \mu_t
   =
   v_\theta
   +
   \frac{\sigma_t^2}{2}\nabla\log p_t
   $$
   这说明：如果你加入了随机噪声 $\sigma_tdw$，就必须相应调整漂移项 $\mu_t$，否则分布 $p_t$ 会被扩散项改变

   因此，我们可以将forward SDE重写成：
   $$
   d x_t
   =
   \left(
   v_t(x_t)
   +
   \frac{\sigma_t^2}{2}\nabla\log p_t(x_t)
   \right)dt
   +
   \sigma_t dw
   $$
   同样，我们可以将reverse-time SDE重写成：
   $$
   d x_t
   =
   \left(
   v_t(x_t)
   -
   \frac{\sigma_t^2}{2}\nabla\log p_t(x_t)
   \right)dt
   +
   \sigma_t dw
   $$
   只需得到$\nabla\log p_t(x_t)$ ，那么这个Process就可以直接被模拟出来

   > 符号差异通常来自时间方向约定：是从数据到噪声，还是从噪声到数据。核心思想不变：在漂移项中加入一个 score correction，用来抵消噪声扩散对边缘分布的改变。

3. Rectified Flow 下的具体化

   Rectified Flow:
   $$
   x_t=(1-t)x_0+t x_1
   $$
   

   目标速度是
   $$
   v=x_1-x_0
   $$
   所以也可以写成
   $$
   x_t=x_0+t(x_1-x_0)
   $$
   因此有
   $$
   x_0=x_t-tv
   $$
   对给定 $x_t$ 取条件期望，模型速度场为：
   $$
   v_t(x_t)=\mathbb{E}[x_1-x_0\mid x_t]
   $$
   所以：
   $$
   \mathbb{E}[x_0\mid x_t]
   =
   x_t-t v_t(x_t)
   $$
   若 $x_1\sim\mathcal{N}(0,I)$，则在给定 $x_0$ 时：
   $$
   x_t\mid x_0
   \sim
   \mathcal{N}\left((1-t)x_0,t^2I\right)
   $$
   条件密度为：
   $$
   p_t(x_t\mid x_0)
   \propto
   \exp\left(
   -\frac{\|x_t-(1-t)x_0\|^2}{2t^2}
   \right)
   $$
   对 $x_t$ 求梯度，得到条件 score：
   $$
   \nabla_{x_t}\log p_t(x_t\mid x_0)
   =
   -\frac{x_t-(1-t)x_0}{t^2}
   $$
   用 $v_t(x_t)$ 消去 $\mathbb{E}[x_0\mid x_t]$得
   $$
   \boxed{
   \nabla_{x_t}\log p_t(x_t)
   =
   -\frac{1}{t}
   \left[
   x_t+(1-t)v_t(x_t)
   \right]
   }
   $$
   将score表达式带入SDE：
   $$
   \boxed{
   d x_t
   =
   \left[
   v_t(x_t)
   +
   \frac{\sigma_t^2}{2t}
   \left(
   x_t+(1-t)v_t(x_t)
   \right)
   \right]dt
   +
   \sigma_tdw
   }
   $$

4. 

4. Euler-Maruyama 离散化
   $$
   dw\approx \sqrt{\Delta t}\epsilon,
   \qquad
   \epsilon\sim\mathcal{N}(0,I)
   $$
   得到：
   $$
   \boxed{
   x_{t+\Delta t}
   =
   x_t
   +
   \left[
   v_\theta(x_t,t)
   +
   \frac{\sigma_t^2}{2t}
   \left(
   x_t+(1-t)v_\theta(x_t,t)
   \right)
   \right]\Delta t
   +
   \sigma_t\sqrt{\Delta t}\epsilon
   }
   $$

5. 闭式KL散度

   先说结论：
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
   v_\theta(x_t,t)-v_{\mathrm{ref}}(x_t,t)
   \right\|^2
   $$

   - $π_θ(x_{t−1}∣x_t,c)$ 是高斯策略

     Flow-GRPO 把原来的确定性 ODE 采样改成 SDE 采样。离散一步可以写成:
     $$
     x_{t+\Delta t}
     =
     \bar{x}_{t+\Delta t,\theta}
     +
     \sigma_t\sqrt{\Delta t}\epsilon
     $$
     其中:
     $$
     \epsilon\sim\mathcal{N}(0,I)
     $$
     所以在给定当前状态 $x_t$ 和 prompt $c$ 后，下一步 $x_{t+\Delta t}$ 的分布是：
     $$
     \pi_\theta(x_{t+\Delta t}\mid x_t,c)
     =
     \mathcal{N}
     \left(
     \bar{x}_{t+\Delta t,\theta},
     \sigma_t^2\Delta t I
     \right)
     $$
     也就是说，策略不是一个确定点，而是一个各向同性高斯分布。

     > “各向同性”指协方差矩阵是：
     > $$
     > \sigma_t^2\Delta t I
     > $$

     每个维度噪声方差相同，没有方向偏置.

   - KL写成闭式

     当前策略和参考策略分别是：
     $$
     \pi_\theta
     =
     \mathcal{N}
     \left(
     \bar{x}_{t+\Delta t,\theta},
     \sigma_t^2\Delta t I
     \right)
     $$

     $$
     \pi_{\mathrm{ref}}
     =
     \mathcal{N}
     \left(
     \bar{x}_{t+\Delta t,\mathrm{ref}},
     \sigma_t^2\Delta t I
     \right)
     $$

     二者协方差相同，只是均值不同。两个同协方差高斯分布的 KL 为：
     $$
     D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})
     =
     \frac{
     \left\|
     \bar{x}_{t+\Delta t,\theta}
     -
     \bar{x}_{t+\Delta t,\mathrm{ref}}
     \right\|^2
     }{
     2\sigma_t^2\Delta t
     }
     $$

   - KL可以写成速度场形式

     Flow-GRPO 的一步均值 $\bar{x}_{t+\Delta t,\theta}$ 来自修正后的 SDE drift。其漂移项可以看成
     $$
     f_\theta(x_t,t)
     =
     v_\theta(x_t,t)
     +
     \frac{\sigma_t^2}{2t}
     \left(
     x_t+(1-t)v_\theta(x_t,t)
     \right)
     $$
     展开和 $v_\theta$ 有关的部分：
     $$
     f_\theta(x_t,t)
     =
     \left(
     1+\frac{\sigma_t^2(1-t)}{2t}
     \right)v_\theta(x_t,t)
     +
     \frac{\sigma_t^2}{2t}x_t
     $$
     两者相减时，$x_t$ 项抵消：
     $$
     f_\theta-f_{\mathrm{ref}}
     =
     \left(
     1+\frac{\sigma_t^2(1-t)}{2t}
     \right)
     \left(
     v_\theta-v_{\mathrm{ref}}
     \right)
     $$
     已知一步均值差约为
     $$
     \bar{x}_{t+\Delta t,\theta}
     -
     \bar{x}_{t+\Delta t,\mathrm{ref}}
     =
     \Delta t
     \left(
     f_\theta-f_{\mathrm{ref}}
     \right)
     $$
     所以
     $$
     \bar{x}_{t+\Delta t,\theta}
     -
     \bar{x}_{t+\Delta t,\mathrm{ref}}
     =
     \Delta t
     \left(
     1+\frac{\sigma_t^2(1-t)}{2t}
     \right)
     \left(
     v_\theta-v_{\mathrm{ref}}
     \right)
     $$
     代入闭式KL公式$D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})
     =
     \frac{
     \left\|
     \bar{x}_{t+\Delta t,\theta}
     -
     \bar{x}_{t+\Delta t,\mathrm{ref}}
     \right\|^2
     }{
     2\sigma_t^2\Delta t
     }$得到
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
     v_\theta(x_t,t)-v_{\mathrm{ref}}(x_t,t)
     \right\|^2
     $$



## Denoising Reduction

flow models 为了高质量生成通常需要很多 denoising steps，但 RL 训练时收集样本很贵。因此作者提出：
$$
T_{\mathrm{train}}=10
$$
而推理时仍然使用原始设置：
$$
T_{\mathrm{infer}}=40
$$
意思是：

- 训练时：用少量步数快速生成“低质量但有用”的样本；

- ###### 推理时：恢复完整步数，生成高质量图片。



## Finetune 方法对比

先总结：

> Flow-GRPO 是直接用 reward 做在线强化学习优化 flow matching 采样轨迹；DPO 是用“偏好对”做相对偏好优化；SFT 是把高分样本当成监督数据去模仿

| 方法          | 训练信号                                | 优化方式                                    | 是否直接优化 reward | 是否需要偏好对/标签       |
| ------------- | --------------------------------------- | ------------------------------------------- | ------------------- | ------------------------- |
| **Flow-GRPO** | 标量 reward，例如 GenEval/OCR/PickScore | 在线 RL，基于 group relative advantage 更新 | **是**              | 不需要偏好对，只要 reward |
| **DPO**       | 成对偏好：winner vs loser               | 偏好优化，拉高 winner、压低 loser           | 间接                | **需要偏好对**            |
| **SFT**       | 高分样本作为“正确答案”                  | 监督微调，模仿高 reward 样本                | 间接                | 需要筛选出的正样本        |

- DPO为什么不如Flow-GRPO

  > 对于一个 prompt $c$，给定一对偏好样本：
  >
  > ​	$x_w$：chosen / winner，高偏好样本
  >
  > ​	$x_l$：rejected / loser，低偏好样本
  >
  > DPO 的目标通常写成：
  > $$
  > \mathcal{L}_{\mathrm{DPO}}(\theta)
  > =
  > -\mathbb{E}_{(c,x_w,x_l)}
  > \left[
  > \log \sigma
  > \left(
  > \beta
  > \left[
  > \log \frac{\pi_\theta(x_w|c)}{\pi_{\mathrm{ref}}(x_w|c)}
  > -
  > \log \frac{\pi_\theta(x_l|c)}{\pi_{\mathrm{ref}}(x_l|c)}
  > \right]
  > \right)
  > \right]
  > $$
  > 其中β是控制偏离参考模型强度的超参数；$\sigma(\cdot)$是sigmoid 函数

  DPO 的关键问题是：它优化的是偏好对的相对概率，不是直接最大化 reward。

  例如对同一 prompt 生成两张图：

  ​	A 图 GenEval 得分 1.0；

  ​	B 图 GenEval 得分 0.5。

  DPO 会把 A 当 winner、B 当 loser，然后训练模型更偏向 A。

  但它不会像 Flow-GRPO 那样直接利用 reward 的具体数值结构，例如 1.0、0.8、0.3 之间的连续差异。

  另一个问题是DPO 的稳定性依赖 $\beta$。如果 $\beta$ 太小，训练可能 collapse；如果太大，又可能更新不够强

- SFT 为什么更容易退化或崩溃？

  SFT 的逻辑是：从采样结果里挑高 reward 样本，然后把它们当作监督数据训练模型。

  问题是：

  ​	只模仿正样本，不知道负样本为什么错；  

  ​	样本多样性容易下降，因为模型会反复模仿少数高分模式；  

  ​	online SFT 会放大自身偏差：当前模型采样什么，就继续训练什么，错误分布可能被强化。

## 实验分析

- KL 正则：Flow-GRPO 能避免 reward hacking 的关键

  | 版本                 | 特点                                           | 风险                                      |
  | -------------------- | ---------------------------------------------- | ----------------------------------------- |
  | **Flow-GRPO w/o KL** | 更激进地优化 reward                            | 容易 reward hacking、质量下降、多样性下降 |
  | **Flow-GRPO w/ KL**  | 在优化 reward 的同时约束模型不要偏离原模型太远 | 更稳定，图像质量更好                      |

- Effect of Denoising Reduction.

  比较了 GenEval 上不同 denoising step：Step = 5，Step = 10，Step = 40

  可以看到 step 越少，单位 GPU 时间内训练越快。

- Effect of Noise Level.

  比较 OCR 任务中不同噪声系数 

  - $a$：$a = 0.1$：探索不足，上升慢；
  - $a = 0.4$：较好；
  - $a = 0.7$：最好；
  - $a = 1.0$：前期快，但未必继续带来收益。
  - 继续增大a可能导致降低图像质量

- Effect of Group Size

  如果 $G$ 太小，比如 6 或 12，那么同一个 prompt 下样本太少，组内均值和标准差估计会很不准。

  G=24，reward 分布估计更可靠，训练稳定

- Generalization Analysis

  Flow-GRPO 在 GenEval 的未见场景上表现出强泛化能力，具体包括：

  - 未见物体：类别训练时只见过 60 个 object classes；测试时评估 20 个 unseen classes
  - 未见数量：训练时只学过生成 2、3、4 个物体；测试时要求生成 5–6 个物体，甚至 12 个物体
  - 未见组合关系：在 T2I-CompBench++ 上评估（这个 benchmark 的物体类别和关系与 GenEval-style 训练数据差异很大）

  SD3.5-M 加上 Flow-GRPO 后，在 unseen object 和 unseen counting 上都有明显提升