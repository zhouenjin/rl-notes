# TRPO（Trust Region Policy Optimization）

> 标签：#强化学习 #TRPO #高级策略梯度 #CS285 #RL算法
> 课程对应：UC Berkeley CS285 Lecture 9
> 说明：本文按 Obsidian 阅读习惯整理，主线以 TRPO 算法本身为核心，并补充公式、工程实现和常见误区。

> [!abstract] 阅读导航
> 先修内容：[[强化学习理论笔记/REINFORCE|REINFORCE]] · [[强化学习理论笔记/Actor-Critic|Actor-Critic]] · [[强化学习理论笔记/MC与TD对比|MC vs TD]]
>
> 本文主线：[[TRPO算法#TRPO 到底解决了什么问题？|TRPO 的动机]] · [[TRPO算法#TRPO 一轮迭代的极简主线|极简流程]] · [[TRPO算法#TRPO 迭代流程详细拆解|详细拆解]] · [[TRPO算法#TRPO 核心公式速查|公式速查]] · [[TRPO算法#常见误区纠正|误区纠正]] · [[TRPO算法#自检清单|自检清单]]
>
> 相关：[[强化学习理论笔记/强化学习算法全景|🗺️ 强化学习算法全景]]

> [!summary] 一句话总结
> TRPO 的核心思想是：==不要让新策略一次走太远==。它通过 ==KL 散度信任域约束== 限制策略更新幅度，从而缓解基础策略梯度中"步长调大就崩、步长调小学不动"的问题。

> [!info] 和主笔记的关系
> TRPO 是 [[强化学习理论笔记/REINFORCE|策略梯度（REINFORCE）]] 和 [[强化学习理论笔记/Actor-Critic|Actor-Critic]] 之后的进阶专题。
> 如果你对优势函数、TD 误差、on-policy/off-policy 还不够稳，建议先回到 [[强化学习理论笔记/强化学习算法全景|强化学习算法全景]] 补基础。

---

## TRPO 到底解决了什么问题？

基础策略梯度方法有一个典型痛点：

- 步长太大，策略一更新就可能直接崩掉；
- 步长太小，训练又几乎不动。

TRPO 想解决的就是这个"==方向对，但步子不好迈=="的问题。

它的核心做法是：

1. 先求出一个能提升策略性能的更新方向；
2. 再用 ==信任域（Trust Region）== 约束新旧策略之间的分布差异；
3. 最后通过线搜索，找到一个既安全又尽可能大的更新步长。

> [!tip] 速记
> ==TRPO 不是只管"往哪走"，更管"这一步能走多远"。==

### 为什么它重要

- 它给出了"策略更新要受约束"的系统化做法；
- 它是 PPO 的直接理论前身；
- 它把高级策略梯度从"拍脑袋调学习率"推进到了"显式控制策略偏移"。

---

## TRPO 一轮迭代的极简主线

先建立全局认知，整轮 TRPO 可以压缩成 6 步：

1. 初始化 Actor 策略网络和 Critic 价值网络，并设定超参数。
2. 用当前旧策略与环境交互，收集一批 on-policy 轨迹样本。
3. 基于样本计算折扣回报和 GAE 优势函数。
4. 用折扣回报拟合 Critic。
5. 为 Actor 构造带信任域约束的优化问题，并求出更新方向。
6. 用线搜索找到满足约束的安全步长，更新 Actor，丢弃旧样本，进入下一轮。

> [!tip] 速记
> ==收数据 -> 算优势 -> 训 Critic -> 解 Actor 方向 -> 线搜索更新 Actor。==

---

## TRPO 迭代流程详细拆解

### 步骤 1：网络初始化与超参数设定

#### 网络结构

| 网络类型 | 输入 | 输出 | 核心作用 |
| --- | --- | --- | --- |
| Actor 策略网络 $\pi_\theta(a \mid s)$ | 状态 $s$ | 离散动作：logits；连续动作：高斯分布参数 | 输出动作分布，是最终优化对象 |
| Critic 价值网络 $V_\phi(s)$ | 状态 $s$ | 单个标量 | 拟合状态长期价值，用于计算 TD 误差和优势函数 |

#### 常用超参数

| 符号 / 名称 | 作用 | 常见默认值 |
| --- | --- | --- |
| $\gamma$ | 奖励折扣因子，定义任务目标 | 0.99 |
| $\lambda$ | GAE 平滑系数，控制偏差-方差权衡 | 0.95 |
| $\delta$ | 信任域上限，限制平均 KL 散度 | 0.01 |
| `steps_per_epoch` | 每轮收集总步数 | 2048 / 4096 |
| `critic_epochs` | Critic 每轮更新次数 | 40-80 |
| `cg_max_iter` | 共轭梯度最大迭代次数 | 10 |
| `ls_max_backtrack` | 线搜索最大回退次数 | 10 |

> [!warning] 注意
> $\gamma$ 和 $\lambda$ 不是一回事：
> 
> - $\gamma$ 决定任务层面的未来奖励权重；
> - $\lambda$ 决定 GAE 在多大程度上向后追溯 TD 误差。

### 步骤 2：On-Policy 轨迹收集

这一轮样本必须来自当前旧策略 $\pi_{\theta_{\text{old}}}$。

每一步通常需要保存：

- 当前状态 $s_t$
- 执行动作 $a_t$
- 即时奖励 $r_{t+1}$
- 下一状态 $s_{t+1}$
- 旧策略下该动作的对数概率 $\log \pi_{\text{old}}(a_t \mid s_t)$
- 回合结束标记 $d_t$

一个简洁的伪结构可以写成：

```python
sample = {
    "obs": s_t,
    "act": a_t,
    "rew": r_t1,
    "next_obs": s_t1,
    "logp_old": log_pi_old,
    "done": d_t,
}
```

#### 为什么要存 `logp_old`

- 后面计算重要性权重时需要用到旧策略概率；
- 存对数概率更稳，数值上不容易因为概率太小而下溢；
- 内存上也更省，不需要把整条动作分布全存下来。

#### 采样阶段的关键规则

> [!warning] On-policy 硬规则
> 这一轮收集到的样本，只能服务于这一轮的 Actor / Critic 更新。
> 一旦策略更新完成，==旧样本必须全部丢弃==，下一轮必须重新采样。

> [!tip] 工程细节
> TRPO 一般按"固定步数"收集样本，而不一定非要等所有轨迹都自然结束。
> 但这会带来一个细节：==如果轨迹是因为采样预算耗尽而截断，而不是环境真正 done，那么尾部不能简单当作终止状态处理==。

### 步骤 3：计算折扣回报、TD 误差与 GAE 优势函数

这一步会产出两个核心量：

- 折扣回报 $R_t$：给 Critic 当监督标签；
- 优势函数 $A_t$：给 Actor 当更新权重。

#### 3.1 先计算价值和单步 TD 误差

先用当前 Critic 批量计算：

- 当前状态价值 $V(s_t)$
- 下一状态价值 $V(s_{t+1})$

单步 TD 误差定义为：

$$
\delta_t = r_{t+1} + \gamma V(s_{t+1})(1 - d_t) - V(s_t)
$$

这里的 $(1 - d_t)$ 用来在回合真正结束时截断未来价值。

#### 3.2 再从后往前计算折扣回报 $R_t$

折扣回报满足递推：

$$
R_t = r_{t+1} + \gamma R_{t+1}(1 - d_t)
$$

如果是真正终止状态，末尾 bootstrap 值取 0。

#### 3.3 从后往前计算 GAE 优势函数 $A_t$

GAE 的递推形式为：

$$
A_t = \delta_t + \gamma \lambda A_{t+1}(1 - d_t)
$$

等价展开形式为：

$$
A_t = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}
$$

这也是为什么 GAE 可以看成"==多步 TD 误差的加权和=="。

#### 3.4 优势函数归一化

工程上通常会做：

$$
\hat{A}_t = \frac{A_t - \operatorname{mean}(A_t)}{\operatorname{std}(A_t) + 10^{-8}}
$$

这样能显著提升训练稳定性。

> [!tip] 工程建议
> 如果轨迹是被采样预算截断而不是环境终止，那么尾部 bootstrap 值更合理的做法是使用当前 Critic 的 $V(s_T)$，而不是直接置 0。
> 这是实现 TRPO / PPO 时非常常见、也非常容易漏掉的细节。

### 步骤 4：更新 Critic 价值网络

Critic 的任务很简单：==把 $V_\phi(s_t)$ 拟合到折扣回报 $R_t$==。

损失函数通常取均方误差：

$$
L_{\text{critic}} =
\mathbb{E}_{(s_t, R_t)}
\left[
\bigl(V_\phi(s_t) - R_t\bigr)^2
\right]
$$

实践中通常用 Adam 对 Critic 训练多个 epoch。

#### 这一阶段的理解重点

- Critic 本质上是一个监督回归问题；
- 它不需要信任域约束；
- 它的主要目标是把优势函数估得更稳，让后面的 Actor 更新更靠谱。

### 步骤 5：求解 Actor 的更新方向

这一部分是 TRPO 的核心。

#### 5.1 先定义带约束的优化问题

TRPO 希望在"新旧策略不要差太多"的前提下，尽量提升新策略性能：

$$
\max_\theta \; L(\theta_{\text{old}}, \theta)
$$

满足约束：

$$
\mathbb{E}_{s \sim \text{batch}}
\left[
KL\bigl(\pi_{\text{old}}(\cdot \mid s)\,\|\,\pi_\theta(\cdot \mid s)\bigr)
\right]
\le \delta
$$

这里的替代目标一般写为：

$$
L(\theta_{\text{old}}, \theta)
=
\mathbb{E}_{(s_t, a_t)}
\left[
\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)} A_t
\right]
$$

用对数概率写更稳定：

$$
\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}
=
\exp \bigl(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\text{old}}(a_t \mid s_t)\bigr)
$$

#### 5.2 再做泰勒近似，把难问题变成局部近似问题

直接解上面的非线性约束优化问题太贵，所以 TRPO 在 $\theta_{\text{old}}$ 附近做近似。

替代目标做一阶近似：

$$
L(\theta)
\approx
L(\theta_{\text{old}})
+ g^T(\theta - \theta_{\text{old}})
$$

其中

$$
g = \nabla_\theta L(\theta)\big|_{\theta=\theta_{\text{old}}}
$$

平均 KL 约束做二阶近似：

$$
\bar{KL}(\theta)
\approx
\frac{1}{2}
(\theta - \theta_{\text{old}})^T
F
(\theta - \theta_{\text{old}})
$$

这里的 $F$ 就是 Fisher 信息矩阵，也可以理解为平均 KL 在旧参数点附近的 Hessian。

#### 5.3 最终转化为线性方程

经过拉格朗日法推导，可以得到更新方向满足：

$$
F \Delta \theta = g
$$

这说明：TRPO 真正要找的不是"普通梯度方向"，而是 ==在策略分布几何下被校正过的自然梯度方向==。

#### 5.4 为什么要用共轭梯度法

如果参数量很大，$F$ 是一个巨大矩阵，根本没法显式求逆。

所以 TRPO 使用共轭梯度法（Conjugate Gradient, CG）：

- 不显式构造 $F$；
- 只需要反复计算 $F$ 与向量的乘积；
- 通常十次左右迭代就够用。

这类乘积通常通过 HVP（Hessian-Vector Product）实现：

$$
F x =
\nabla_\theta
\left(
(\nabla_\theta \bar{KL})^T x
\right)
\Big|_{\theta=\theta_{\text{old}}}
$$

> [!tip] 直觉理解
> 共轭梯度法不是在"求完整矩阵"，而是在"只问这个矩阵沿某个方向推一下会怎样"，所以它能在高维参数空间里工作。

### 步骤 6：线搜索与安全更新

共轭梯度给出的只是方向，还没有告诉你这一步该走多长。

#### 6.1 先把方向缩放到信任域边界附近

若共轭梯度输出方向为 $\hat{x}$，常见缩放写法为：

$$
\hat{x}
\leftarrow
\hat{x}
\sqrt{
\frac{2\delta}{\hat{x}^T F \hat{x}}
}
$$

#### 6.2 再做线搜索

从初始步长 $\alpha = 1.0$ 开始，尝试：

$$
\theta_{\text{new}} = \theta_{\text{old}} + \alpha \hat{x}
$$

每次检查两个条件：

1. ==平均 KL 散度不能超过 $\delta$==；
2. ==替代目标不能变差==。

如果任一条件不满足，就把步长减半，再试一次。

#### 6.3 容错机制

如果回退很多次之后仍找不到满足条件的步长，则直接放弃本轮 Actor 更新，保留旧参数。

> [!warning] 重要理解
> TRPO 常被描述为"策略性能单调不降"，但这是在理论假设和局部近似足够好的情况下成立的。
> 真实工程里，由于有限样本、函数逼近误差、线搜索近似等因素，它更准确的说法是：==TRPO 努力让每次更新尽量安全，而不是绝对保证永不退化==。

---

## TRPO 核心公式速查

| 名称 | 公式 |
| --- | --- |
| 单步 TD 误差 | $\delta_t = r_{t+1} + \gamma V(s_{t+1})(1-d_t) - V(s_t)$ |
| 折扣回报 | $R_t = r_{t+1} + \gamma R_{t+1}(1-d_t)$ |
| GAE 优势函数 | $A_t = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$ |
| 替代目标 | $L(\theta_{\text{old}}, \theta) = \mathbb{E}\left[\frac{\pi_\theta(a \mid s)}{\pi_{\text{old}}(a \mid s)} A_t\right]$ |
| 信任域约束 | $\mathbb{E}\left[KL(\pi_{\text{old}}(\cdot \mid s)\|\pi_\theta(\cdot \mid s))\right] \le \delta$ |
| 线性方程 | $F \Delta \theta = g$ |
| Fisher 向量积 | $F x = \nabla_\theta \left((\nabla_\theta \bar{KL})^T x\right)$ |

---

## 常见误区纠正

> [!warning] 误区 1
> 把 TRPO 的安全区域叫做"置信区间"。
>
> 正确说法是 ==信任域（Trust Region）==。置信区间是统计估计概念，信任域是优化中的局部安全区域，两者完全不是同一个东西。

> [!warning] 误区 2
> 认为 $\gamma$ 和 $\lambda$ 都是"折扣因子"，作用差不多。
>
> 实际上：
>
> - $\gamma$ 属于任务目标层面；
> - $\lambda$ 属于 GAE 的估计器层面。

> [!warning] 误区 3
> 觉得 TRPO 是 off-policy，可以反复复用旧样本。
>
> 错。TRPO 是标准 ==on-policy 算法==。重要性采样在这里主要是为了构造单轮内的替代目标，而不是为了无限复用旧数据。

> [!warning] 误区 4
> 认为 TRPO 的 Actor 更新就是"算个梯度然后用 Adam 走一步"。
>
> 错。TRPO 的 Actor 更新是：
>
> 1. 先解一个受 KL 约束的方向；
> 2. 再用线搜索找安全步长。
>
> 它和普通一阶优化是两套思路。

---

## TRPO 和 PPO 的关系

PPO 可以看成对 TRPO 的工程简化版。

| 维度 | TRPO | PPO |
| --- | --- | --- |
| 约束方式 | KL 散度**硬约束** | 裁剪 / KL **惩罚（软约束）** |
| 优化器 | 共轭梯度 + 线搜索 | 普通 Adam/SGD 即可 |
| 实现复杂度 | 高 | 低 |
| 理论保证 | 较强 | 近似 |
| 工程流行度 | 学术研究为主 | ==工业界首选== |

> [!tip] 速记
> ==TRPO 给理论边界，PPO 给工程可用性。==
>
> 大多数实际项目中，PPO 是更好的默认选择。详见 [[强化学习理论笔记/强化学习算法全景|算法全景]] 中的策略路线图。

### 下一步

- 如果想继续深入 PPO → [[强化学习理论笔记/PPO算法|PPO 算法笔记]]（裁剪损失、多 epoch 训练、工程落地全拆解）
- 想看更完整的算法对比 → [[强化学习理论笔记/高频混淆点速查|高频混淆点速查]]
- 回到导航页 → [[强化学习理论笔记/强化学习算法全景|🗺️ 强化学习算法全景]]

---

## 自检清单

### 理论自检

1. 为什么策略梯度方向正确，但步长过大时策略仍可能恶化？
2. TRPO 的"信任域"到底在保护什么？它用什么指标量化？
3. 为什么 TRPO 要用 KL 约束，而不是只靠学习率调节？
4. 为什么 $F \Delta \theta = g$ 不能直接靠矩阵求逆来解？

### 工程自检

1. 能否独立写出带 `done` 截断的 TD 误差和 GAE 递推？
2. 能否说清为什么要存 `logp_old` 而不是只存动作？
3. 能否解释线搜索中的两个验收条件分别在防什么问题？
4. 能否区分"环境真正终止"和"采样预算截断"在 bootstrap 处理上的区别？
