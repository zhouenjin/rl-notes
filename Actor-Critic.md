# Actor-Critic

> 标签：#强化学习 #Actor-Critic #策略梯度 #TD方法 #on-policy
> 来源：[[强化学习理论笔记/强化学习理论|原始笔记]]
> 算法定位：==**策略梯度 + 价值评估**== 的结合体

---

## 一句话定位

Actor-Critic 可以看成 ==**"策略梯度 + 价值评估"**== 的结合：

| 组件 | 职责 | 一句话 |
| --- | --- | --- |
| **Actor** | 选动作 | 输出动作分布 $\pi_\theta(a \mid s)$ |
| **Critic** | 做评价 | 估计状态价值 $V_w(s)$ |
| **联动** | TD 误差 $\delta_t$ | 同时驱动两者更新 |

核心优势：通常可以 ==**单步更新**==（不用等整局结束）。

---

## Actor 和 Critic 的分工

| 模块 | 负责什么 | 输出 | 更新目标 |
| --- | --- | --- | --- |
| **Actor** $\pi_\theta$ | 按策略选动作 | 动作分布 $\pi_\theta(a \mid s)$ | 提高好动作概率，降低差动作概率 |
| **Critic** $V_w$ | 估计状态价值 | 状态价值 $V_w(s)$ | 让价值估计更准确 |

```mermaid
flowchart LR
    subgraph Actor ["Actor 🎭"]
        direction TB
        S["状态 s"] --> PI["π_θ(a|s)"]
        PI --> A["动作 a"]
    end
    
    subgraph Critic ["Critic 📊"]
        direction TB
        S2["状态 s"] --> VW["V_w(s)"]
        S2p["状态 s'"] --> VW2["V_w(s')"]
    end
    
    A --> ENV["环境"]
    ENV -->|"r, s'"| TD["δ_t = r + γV(s') - V(s)"]
    VW --> TD
    VW2 --> TD
    
    TD -->|"更新 θ"| PI
    TD -->|"更新 w"| VW
    
    style TD fill:#fff9c4,stroke:#f9a825
```

---

## 核心公式

### TD 误差（联动的桥梁）

$$
\delta_t = r + \gamma V_w(s') - V_w(s)
$$

这是 Actor 和 Critic 共享的关键信号：
- $\delta_t > 0$：这一步结果 ==比 Critic 预期的更好==
- $\delta_t < 0$：这一步结果 ==比 Critic 预期的更差==

### Actor 更新（用 TD 误差代替完整回报）

$$
\theta \leftarrow \theta + \alpha_\theta \nabla_\theta \log \pi_\theta(a \mid s)\, \delta_t
$$

对比 REINFORCE 用的是 $G_t$（完整回报），这里用 $\delta_t$（单步 TD 误差），==方差更低==。

### Critic 更新（回归问题）

$$
w \leftarrow w + \alpha_w \delta_t \nabla_w V_w(s)
$$

这就是标准的 TD 学习 / 半梯度下降。

若当前步已终止，取 $V_w(s') = 0$，于是 $\delta_t = r - V_w(s)$。

---

## 完整流程

1. 初始化 Actor 参数 $\theta$ 和 Critic 参数 $w$
2. 在当前状态 $s$ 下，Actor 输出动作分布并**采样**动作 $a$
3. 执行动作 $a$，环境返回奖励 $r$、下一状态 $s'$ 和 $\text{done}$
4. Critic 计算 $V_w(s)$ 和 $V_w(s')$
5. 用当前的 Critic 输出构造 **TD 误差 $\delta_t$**
6. 用**同一个** $\delta_t$ 同时更新 Actor 和 Critic
7. 将状态切换到 $s'$，继续下一步
8. 重复多个回合，直到两个网络逐渐稳定

---

## 与 REINFORCE 的对比

| 维度 | REINFORCE | Actor-Critic |
| --- | --- | --- |
| 更新单位 | 整局 | ==单步== |
| 更新信号 | 完整回报 $G_t$ | TD 误差 $\delta_t$ |
| 方差 | 高 | 低 |
| 偏差 | 无偏 | 有偏（自举引入） |
| 是否需要价值函数 | 不需要 | 需要 Critic |
| 样本效率 | 低 | 较高 |

> [!tip] 💡 直觉理解
>
> REINFORCE 像"整局复盘"——等游戏结束才总结；
>
> Actor-Critic 像"实时教练"——每一步都有反馈和调整。

---

## 易错点

> [!warning] ⚠️ 易错点 1：更新单位
>
> Actor-Critic 的核心更新单位是 ==**单步**==，不是整局。
>
> 它和 [[强化学习理论笔记/REINFORCE|REINFORCE]] 的**关键区别就在这里**。

> [!warning] ⚠️ 易错点 2：理解 TD 误差的含义
>
> $\delta_t > 0$不是说"奖励被改大了"，而是说 ==**这一步结果比 Critic 原先估计得更好**==，所以 Actor 会提高该动作概率。

> [!warning] ⚠️ 易错点 3：Critic 不选动作
>
> ==**Critic 不负责选动作**==。选动作永远是 Actor 的职责。
>
> Critic 只是"裁判"，只打分不参与决策。

---

## 进阶扩展

基础 Actor-Critic 有很多改进变体：

| 变体 | 核心改进 |
| --- | --- |
| **Advantage Actor-Critic (A2C)** | 用优势函数 $A(s,a) = Q - V$ 替代 TD 误差 |
| **A3C** | 异步多线程并行采集数据 |
| **PPO** | 加信任域约束，防止更新过大 |
| **SAC** | 引入最大熵，提升探索 |

---

## 记忆句

> [!success] 💡 速记口诀
> ==**Actor 选动作，Critic 做评价，TD 误差同时推着两边走。**==
>
> 一个负责行动，一个负责打分，配合默契。

---

## 关联

- **前置算法**：[[强化学习理论笔记/REINFORCE|REINFORCE]]（纯策略梯度）
- **相关概念**：[[强化学习理论笔记/MC与TD对比|MC vs TD]]
- **进阶版本**：[[强化学习理论笔记/TRPO算法|TRPO]] · [[强化学习理论笔记/DQN|DQN]]（另一条路线）
- **上级导航**：[[强化学习理论笔记/强化学习算法全景|🗺️ 强化学习算法全景]]
