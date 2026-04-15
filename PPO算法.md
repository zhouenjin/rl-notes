# PPO（Proximal Policy Optimization）

> 标签：#强化学习 #PPO #策略梯度 #RLHF #on-policy
> 课程对应：UC Berkeley CS285 Lecture 9 · 高级策略梯度
> 算法定位：==**TRPO 的工程化简化版，工业界绝对主流，大模型 RLHF 核心标配**==

> [!abstract] 阅读导航
> 先修内容：[[强化学习理论笔记/REINFORCE|REINFORCE]] · [[强化学习理论笔记/Actor-Critic|Actor-Critic]] · [[强化学习理论笔记/TRPO算法|TRPO]] · [[强化学习理论笔记/MC与TD对比|MC vs TD]]
>
> 本文主线：[[PPO算法#一、为什么能彻底取代 TRPO？|PPO vs TRPO]] · [[PPO算法#二、极简迭代主线|极简主线]] · [[PPO算法#三、迭代步骤详细拆解|详细拆解]] · [[PPO算法#四、关键工程落地技巧|工程技巧]] · [[PPO算法#五、易混淆误区纠正|误区纠正]] · [[PPO算法#六、自检清单|自检清单]]
>
> 相关：[[强化学习理论笔记/强化学习算法全景|🗺️ 强化学习算法全景]]

> [!summary] 一句话总结
> PPO 的核心目标与 [[强化学习理论笔记/TRPO算法|TRPO]] ==**完全一致**==——在新旧策略分布差异不超过安全范围的前提下，最大化策略性能提升。
> 核心贡献不是理论创新，而是 ==**把带约束的二阶优化问题，简化为可以用 Adam 直接训练的单损失函数**==。

---

## 一、为什么能彻底取代 TRPO？

TRPO 的核心痛点，就是 PPO 诞生的直接原因：

| TRPO 的致命缺陷 | PPO 的解决方案 |
| --- | --- |
| 需要共轭梯度、HVP、线搜索，实现极其复杂 | 无约束单损失函数，普通 Adam 优化器，==核心逻辑 3 行代码== |
| 难适配分布式训练，无法落地超大规模场景 | 标准梯度下降，完美兼容 PyTorch/TF 分布式，==大模型 RLHF 唯一标配== |
| 超参数极度敏感，不同环境需大量调参 | 一套默认参数适配 ==90% 以上场景==，全场景通用 |
| 单批样本仅能更新 **1 次**，样本效率极低 | 单批样本可安全迭代 **多个 epoch**，==样本效率提升 10 倍以上== |

> [!tip] 💡 核心关系速记
> ==**PPO 是 TRPO 的工程化简化版。目标相同，路不同。**==
>
> TRPO 给了理论保证；PPO 把这个目标做进了一个能直接训练的 loss 里。

### PPO 的两种主流实现

CS285 重点讲解两种版本，核心思想完全一致，仅约束策略差异的方式不同：

```mermaid
flowchart LR
    TRPO["TRPO\n硬约束 KL ≤ δ\n(二阶优化)"] -->|简化| PPOKL
    TRPO -->|进一步简化| PPOClip

    subgraph PPO_versions ["PPO 的两种版本"]
        PPOKL["PPO-KL\n自适应 KL 惩罚版\n——理论过渡，较少用"]
        PPOClip["PPO-Clip ⭐\n裁剪约束版\n——工业界主流，CS285 重点"]
    end

    style PPOClip fill:#e8f5e9,stroke:#2e7d32
    style PPOKL fill:#fff3e0,stroke:#e65100
```

---

## 二、极简迭代主线

PPO 与 TRPO 流程高度重合，==**90% 的前置知识可直接复用**==，仅 Actor 更新环节完全不同：

```mermaid
flowchart TD
    A["1️⃣ 初始化网络\nActor + Critic\n超参数设定"] --> B
    B["2️⃣ On-Policy 数据收集\n用旧策略 π_old 采集轨迹\n存储 logp_old"] --> C
    C["3️⃣ 目标计算\n折扣回报 R_t（Critic标签）\nGAE优势函数 A_t（Actor信号）"] --> D
    D["4️⃣ 多 epoch 训练 🆕\nPPO-Clip / PPO-KL 损失更新 Actor\nMSE 损失更新 Critic\n同一批数据重复 train_epochs 次"] --> E
    E["5️⃣ 迭代闭环\n丢弃旧样本\n用新策略重新采集"] --> B

    style D fill:#fce4ec,stroke:#c62828
    style A fill:#e3f2fd
```

> [!info] 📌 与 TRPO 完全相同的步骤
> 步骤 1、2、3：网络初始化、on-policy 数据收集、GAE/折扣回报计算 —— 与 [[强化学习理论笔记/TRPO算法|TRPO]] **完全一致**，可直接复用。

---

## 三、迭代步骤详细拆解

### 步骤 1：网络初始化与超参数设定

#### 网络结构（与 TRPO 完全一致）

| 网络类型 | 输入 | 输出 | 核心作用 |
| --- | --- | --- | --- |
| Actor 策略网络 $\pi_\theta(a \mid s)$ | 状态 $s$ | 离散：动作 logits；连续：高斯分布参数 | 输出动作分布，优化目标为 PPO 裁剪损失 |
| Critic 价值网络 $V_\phi(s)$ | 状态 $s$ | 单个标量 | 拟合状态价值，用于计算 TD 误差与 GAE |

#### 核心超参数与工业界默认值

| 超参数 | 核心作用 | 工业界通用默认值 |
| --- | --- | --- |
| $\gamma$ | 奖励折扣因子，衡量未来奖励在当下的价值 | `0.99` |
| $\lambda$ | GAE 平滑系数，控制偏差-方差权衡 | `0.95` |
| $\epsilon$ | ==**PPO 裁剪系数，硬限制新旧策略最大差异**== | `0.2`（大模型 RLHF 常用 0.1） |
| `steps_per_epoch` | 每轮与环境交互总步数 | `2048` / `4096` |
| `train_epochs` | ==**单批样本训练轮次**==（PPO 特有） | `10` |
| `batch_size` | Mini-batch 大小 | `64` / `128` / `256` |
| `actor_lr` | Actor 学习率 | `3e-4` |
| `critic_lr` | Critic 学习率 | `3e-4` |

> [!warning] ⚠️ $\gamma$ 和 $\lambda$ 的区别
> - ==$\gamma$==：属于**任务目标层面**，决定未来奖励的折扣权重
> - ==$\lambda$==：属于**估计器层面**，控制 GAE 向后追溯多远的 TD 误差
>
> 详见 [[强化学习理论笔记/TRPO算法|TRPO 超参数说明]]

---

### 步骤 2：On-Policy 轨迹数据收集（与 TRPO 完全一致）

用当前固定的旧策略 $\pi_{\theta_{\text{old}}}$ 与环境交互，收集固定步数的轨迹片段，每步存储：

```python
sample = {
    "obs":      s_t,          # 当前状态
    "act":      a_t,          # 采样执行的动作
    "rew":      r_t1,         # 即时奖励
    "next_obs": s_t1,         # 下一状态
    "logp_old": log_pi_old,   # 旧策略对数概率 log π_old(a_t | s_t)
    "done":     d_t,          # 回合结束标记
}
```

> [!warning] ⚠️ On-Policy 硬性规则
> PPO 是标准 ==**on-policy 算法**==，本轮样本**仅用于本轮训练**，训练完成后必须**全部丢弃**，不可跨轮重复使用。
>
> 同一批数据可以训练多个 epoch，但**不可以把上一轮的数据拿来用**，否则会出现严重分布偏移。

---

### 步骤 3：折扣回报与 GAE 优势函数计算（与 TRPO 完全一致）

#### 折扣回报 $R_t$（Critic 训练标签）

从后往前倒序计算：

$$
R_t = r_{t+1} + \gamma \cdot R_{t+1} \cdot (1 - d_t)
$$

初始值 $R_T = 0$；$(1 - d_t)$ 用于截断跨回合的错误计算。

#### GAE 优势函数 $A_t$（Actor 更新信号）

先算单步 TD 误差：

$$
\delta_t = r_{t+1} + \gamma \cdot V(s_{t+1}) \cdot (1 - d_t) - V(s_t)
$$

再从后往前倒序递推：

$$
A_t = \delta_t + (\gamma \lambda) \cdot A_{t+1} \cdot (1 - d_t)
$$

可以展开理解为"==多步 TD 误差的加权和=="，详见 [[强化学习理论笔记/TRPO算法|TRPO · GAE 部分]]。

#### 优势函数归一化（工程第一关键技巧）

$$
\hat{A}_t = \frac{A_t - \operatorname{mean}(A_t)}{\operatorname{std}(A_t) + 10^{-8}}
$$

> [!tip] 💡 工程建议
> 优势归一化是 ==提升训练稳定性的最重要单一技巧==，**任何 PPO 实现都应该加**。
> 如果轨迹是被采样预算截断而非环境终止，尾部 bootstrap 值应取 $V(s_T)$ 而非 0。

---

### 步骤 4：Critic 价值网络更新（与 TRPO 完全一致）

用均方误差损失拟合折扣回报：

$$
\mathcal{L}_{\text{critic}} =
\mathbb{E}_{(s_t, R_t)} \left[ \bigl(V_\phi(s_t) - R_t\bigr)^2 \right]
$$

用 Adam 优化器训练 `train_epochs` 个 epoch，与 Actor 网络**分开优化**效果更稳定。

---

### 步骤 5：PPO 核心 —— Actor 网络更新

这是 PPO 与 TRPO 唯一的核心区别，也是 PPO 的灵魂所在。

---

#### 版本一：PPO-KL（自适应 KL 惩罚版）

TRPO 的直接简化版，将 KL 硬约束转化为损失函数里的**惩罚项**。

##### 核心损失函数

$$
\mathcal{L}_{\text{PPO-KL}}(\theta) =
\mathbb{E} \left[
\frac{\pi_\theta(a \mid s)}{\pi_{\text{old}}(a \mid s)} \cdot A_t
- \beta \cdot KL\!\bigl(\pi_{\text{old}} \,\|\, \pi_\theta\bigr)
\right]
$$

- **第一项**：重要性采样估算新策略性能提升（最大化）
- **第二项**：KL 散度惩罚，$\beta$ 越大约束越强（最小化）

##### 自适应调整 $\beta$

| 观测结果 | 调整操作 | 意图 |
| --- | --- | --- |
| 本轮平均 $\overline{KL} > \delta_{\max}$ | $\beta \leftarrow \beta \times 2$ | 策略走太远，加大惩罚 |
| 本轮平均 $\overline{KL} < \delta_{\min}$ | $\beta \leftarrow \beta \div 2$ | 策略几乎没动，减小惩罚 |

> [!info] 定位说明
> PPO-KL 理论衔接性强，但稳定性不如 PPO-Clip。工业界使用较少，主要作为理论过渡版本理解。

---

#### 版本二：PPO-Clip（裁剪约束版）⭐ 工业界主流

CS285 核心重点，OpenAI 官方实现默认版本，==大模型 RLHF、游戏 AI、机器人控制全场景通用==。

##### 核心思想

不用 KL 散度，==**直接对重要性权重做硬裁剪**==，从根源上限制新旧策略的最大差异。

##### 重要性权重定义

$$
r_t(\theta)
= \frac{\pi_\theta(a \mid s)}{\pi_{\text{old}}(a \mid s)}
= \exp\!\bigl(\log \pi_\theta(a \mid s) - \log \pi_{\text{old}}(a \mid s)\bigr)
$$

| $r_t$ 的值 | 含义 |
| --- | --- |
| $r_t = 1$ | 新旧策略对该动作的概率完全一致 |
| $r_t > 1$ | 新策略**更倾向**选该动作 |
| $r_t < 1$ | 新策略**更不倾向**选该动作 |

##### 裁剪损失函数

$$
\mathcal{L}_{\text{PPO-Clip}}(\theta) =
\mathbb{E} \left[
\min\!\Bigl(
r_t(\theta) \cdot A_t,\;
\operatorname{clip}\!\bigl(r_t(\theta),\, 1-\epsilon,\, 1+\epsilon\bigr) \cdot A_t
\Bigr)
\right]
$$

##### 🔑 逐项拆解：$\min$ 是灵魂

$\min$ 的作用是 ==**永远取最保守的收益估计**==，保证不会因更新过大得到虚假的收益估计。

分两种场景完全拆解：

| 场景 | 优化方向 | 裁剪行为 | 大白话 |
| --- | --- | --- | --- |
| ==**$A_t > 0$（好动作）**== | 让 $r_t$ 尽可能大，提升好动作概率 | $r_t > 1+\epsilon$ 时裁掉，收益上限锁死 | 好动作鼓励多做，但最多提升 $\epsilon=20\%$，不能一步拉满 |
| ==**$A_t < 0$（坏动作）**== | 让 $r_t$ 尽可能小，降低坏动作概率 | $r_t < 1-\epsilon$ 时裁掉，损失下限锁死 | 坏动作鼓励少做，但最多降低 $\epsilon=20\%$，不能一步砍到 0 |

> [!important] 🎯 关键结论
> 无论动作是好是坏，PPO-Clip 都==**硬限制了新旧策略的最大差异**==。
> 完美实现了 TRPO 的信任域目标，却**完全不需要二阶优化、共轭梯度和线搜索**。

##### 图示理解裁剪行为

```mermaid
flowchart LR
    subgraph good ["A_t > 0（好动作）"]
        direction TB
        G1["r_t 自由上升"] -->|"超过 1+ε"| G2["裁剪到 1+ε\n收益上限锁死"]
        G1 -->|"在 [1-ε, 1+ε] 内"| G3["正常更新"]
    end

    subgraph bad ["A_t < 0（坏动作）"]
        direction TB
        B1["r_t 自由下降"] -->|"低于 1-ε"| B2["裁剪到 1-ε\n损失下限锁死"]
        B1 -->|"在 [1-ε, 1+ε] 内"| B3["正常更新"]
    end

    style G2 fill:#ffcdd2,stroke:#c62828
    style B2 fill:#ffcdd2,stroke:#c62828
    style G3 fill:#e8f5e9,stroke:#2e7d32
    style B3 fill:#e8f5e9,stroke:#2e7d32
```

##### PPO-Clip 核心代码（仅 3 行）

```python
import torch

def ppo_clip_loss(log_pi_new, log_pi_old, advantages, epsilon=0.2):
    """
    PPO-Clip 核心损失函数
    Args:
        log_pi_new:  新策略对采样动作的对数概率  [batch_size]
        log_pi_old:  旧策略对采样动作的对数概率  [batch_size]（数据收集时存储）
        advantages:  归一化后的 GAE 优势函数     [batch_size]
        epsilon:     裁剪系数，默认 0.2
    Returns:
        loss: 标量，用梯度下降最小化
    """
    # 1. 计算重要性权重 r_t(θ)
    ratio = torch.exp(log_pi_new - log_pi_old)
    # 2. 裁剪后的重要性权重
    ratio_clipped = torch.clamp(ratio, 1 - epsilon, 1 + epsilon)
    # 3. 取保守估计的最小值，取负号适配梯度下降（minimize = maximize -L）
    loss = -torch.min(ratio * advantages, ratio_clipped * advantages).mean()
    return loss
```

> [!tip] 💡 为什么用对数概率之差算 $r_t$？
> 直接计算 $\pi_{\text{new}} / \pi_{\text{old}}$ 在概率极小时容易数值下溢；
> 用 $\exp(\log\pi_{\text{new}} - \log\pi_{\text{old}})$ 数值更稳定，效果完全等价。

---

### 步骤 6：多 epoch 训练流程

这是 PPO 与 TRPO ==**最直观的工程差异**==，也是样本效率大幅提升的核心原因。

#### 单个 epoch 的完整执行流程

```mermaid
flowchart TD
    A["打乱完整样本集顺序"] --> B["划分为多个 Mini-Batch\n大小 = batch_size"]
    B --> C{"遍历每个 Mini-Batch"}
    C --> D["前向传播\n计算 log_pi_new 和 V_ϕ(s)"]
    D --> E["计算 Actor 损失 (PPO-Clip)\n计算 Critic 损失 (MSE)"]
    E --> F["反向传播\n可选: 梯度范数裁剪 max_norm=0.5"]
    F --> G["Adam 更新参数"]
    G --> C
    C -->|"所有 batch 遍历完"| H["✅ 当前 epoch 结束"]
    H --> I{"已训练 train_epochs 次?"}
    I -- 否 --> A
    I -- 是 --> J["丢弃旧样本 → 下一轮迭代"]

    style A fill:#e3f2fd
    style J fill:#fce4ec
```

#### 多 epoch 的注意事项

> [!warning] ⚠️ 不是训练越多越好！
> 通用最优范围为 **10–20 个 epoch**，训练过多会导致两个核心问题：
> 1. ==**过拟合**==到当前批次样本，泛化能力下降
> 2. 策略==**缓慢漂移**==，积累到一定程度仍会出现分布偏移

| 场景 | 推荐 epoch 数 |
| --- | --- |
| 样本质量高、环境噪声小 | 20–30 |
| 通用场景 | **10–20（默认）** |
| 环境噪声大、动态变化快 | 5–10 |

**可选 Early Stopping**：当本轮平均 KL 散度超过预设阈值（如 `0.02`）时，提前停止训练，避免策略漂移。

#### 为什么 PPO 可以多 epoch 而 TRPO 不行？

> [!important] 🎯 本质原因
> - ==**PPO**==：裁剪损失持续限制策略漂移，保证每次 mini-batch 更新后近似仍然有效
> - ==**TRPO**==：泰勒近似仅在初始旧策略附近有效，Actor **更新一次后近似就失效**，必须重新采样

---

### 步骤 7：迭代闭环

本轮训练完成 → 丢弃所有旧样本 → 用更新后的新策略重新与环境交互收集数据 → 回步骤 2。

---

## 四、关键工程落地技巧

| 技巧 | 说明 | 重要度 |
| --- | --- | --- |
| **优势函数归一化** | 每轮训练前减均值、除标准差，提升训练稳定性 | ⭐⭐⭐⭐⭐ 必须 |
| **梯度范数裁剪** | `max_norm=0.5`，避免梯度爆炸 | ⭐⭐⭐⭐ |
| **正交初始化** | 比 Xavier/He 更适配 RL 场景，训练更稳定 | ⭐⭐⭐ |
| **学习率线性衰减** | 训练过程中从初始值线性衰减到 0，避免后期震荡 | ⭐⭐⭐ |
| **熵正则化** | 在 Actor 损失中加入策略熵惩罚，鼓励探索，避免过早收敛 | ⭐⭐⭐ |

### 熵正则化总损失公式

$$
\mathcal{L}_{\text{total}} =
\mathcal{L}_{\text{actor}}
+ c_1 \cdot \mathcal{L}_{\text{critic}}
- c_2 \cdot \mathbb{E}\!\left[\pi_\theta(a \mid s) \cdot \log \pi_\theta(a \mid s)\right]
$$

- $c_1$：Critic 损失权重，常用 `0.5`
- $c_2$：熵正则系数，常用 `0.01`
- 第三项：策略熵，加负号是因为**我们要最大化熵**（鼓励探索）

---

## 五、易混淆误区纠正

> [!warning] ❌ 误区 1：PPO 是 off-policy，可以跨轮重复使用旧样本
>
> ✅ **正确**：PPO 是标准 ==**on-policy 算法**==。
>
> 可以用**同一批样本**训练多个 epoch，但**不可以把上一轮的样本拿来用**。训练完成后旧样本必须全部丢弃，否则会出现严重分布偏移。

> [!warning] ❌ 误区 2：PPO-Clip 裁剪的是策略的动作概率分布
>
> ✅ **正确**：PPO 裁剪的是 ==**重要性权重 $r_t(\theta)$**==，不是直接裁剪概率分布本身。
>
> 通过限制权重范围，间接约束了新旧策略的差异。

> [!warning] ❌ 误区 3：PPO 比 TRPO 有全新的理论创新，效果远超 TRPO
>
> ✅ **正确**：PPO 的核心理论与 TRPO ==**完全一致**==，没有新的理论创新。
>
> 核心贡献是**工程化简化**。绝大多数场景下 PPO 效果与 TRPO **持平甚至略低**，但实现难度、训练速度、泛用性远超 TRPO。

> [!warning] ❌ 误区 4：裁剪系数 $\epsilon$ 越大，效果越好
>
> ✅ **正确**：这是一个 ==速度与稳定性的权衡==。
>
> | $\epsilon$ | 允许更新幅度 | 训练速度 | 稳定性 |
> | --- | --- | --- | --- |
> | 大（如 0.4） | 大 | 快 | 差 |
> | **0.2（通用值）** | **中等** | **均衡** | **均衡** |
> | 小（如 0.05） | 小 | 慢 | 好 |

> [!warning] ❌ 误区 5：PPO 能多 epoch 训练的核心原因是计算量小
>
> ✅ **正确**：核心原因是 ==**裁剪损失持续限制了策略漂移**==，保证近似始终有效。
>
> TRPO 无法多 epoch 训练的本质原因是**泰勒近似仅在旧策略附近有效**，更新一次后近似就失效了。计算量小只是次要原因。

---

## 六、自检清单

### 理论自检

1. PPO 的核心优化目标是什么？它和 TRPO 的核心区别是什么？为什么 PPO 能取代 TRPO 成为工业界主流？
2. PPO-Clip 的裁剪损失函数中，为什么要取两个值的 $\min$？分 $A_t > 0$ 和 $A_t < 0$ 两种情况说明。
3. 为什么 PPO-Clip 能实现 TRPO 的信任域约束效果，却不用 KL 散度？
4. 为什么 PPO 可以用同一批样本训练多个 epoch，而 TRPO 通常只训练 1 次？训练多个 epoch 的核心好处与风险是什么？

### 工程自检

1. 能否独立写出 PPO-Clip 的核心损失函数（不看笔记）？
2. PPO 的训练流程中，哪些步骤和 TRPO 完全一致？哪些是 PPO 独有的？
3. 提升 PPO 训练稳定性的核心工程技巧有哪些？各自解决什么问题？

---

## PPO 核心公式速查

| 名称 | 公式 |
| --- | --- |
| 单步 TD 误差 | $\delta_t = r_{t+1} + \gamma V(s_{t+1})(1-d_t) - V(s_t)$ |
| GAE 优势函数 | $A_t = \delta_t + (\gamma\lambda) A_{t+1}(1-d_t)$ |
| 折扣回报 | $R_t = r_{t+1} + \gamma R_{t+1}(1-d_t)$ |
| 优势归一化 | $\hat{A}_t = (A_t - \mu) / (\sigma + 10^{-8})$ |
| 重要性权重 | $r_t(\theta) = \exp(\log\pi_\theta - \log\pi_{\text{old}})$ |
| PPO-Clip 损失 | $\mathcal{L} = -\mathbb{E}\bigl[\min(r_t A_t,\; \text{clip}(r_t, 1\!-\!\epsilon, 1\!+\!\epsilon) A_t)\bigr]$ |
| PPO-KL 损失 | $\mathcal{L} = \mathbb{E}\bigl[r_t A_t - \beta \cdot KL(\pi_{\text{old}} \| \pi_\theta)\bigr]$ |
| Critic 损失 | $\mathcal{L}_{\text{critic}} = \mathbb{E}[(V_\phi(s_t) - R_t)^2]$ |
| 总损失（含熵） | $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{actor}} + c_1 \mathcal{L}_{\text{critic}} - c_2 H(\pi_\theta)$ |

---

## 关联

- **直接前身**：[[强化学习理论笔记/TRPO算法|TRPO]] · [[强化学习理论笔记/Actor-Critic|Actor-Critic]]
- **前置概念**：[[强化学习理论笔记/REINFORCE|REINFORCE]] · [[强化学习理论笔记/MC与TD对比|MC vs TD]]
- **混淆点对比**：[[强化学习理论笔记/高频混淆点速查|高频混淆点速查]]
- **上级导航**：[[强化学习理论笔记/强化学习算法全景|🗺️ 强化学习算法全景]]
