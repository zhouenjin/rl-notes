# Bellman 方程

> 标签：#强化学习 #Bellman方程 #基础理论
> 相关：[[强化学习理论笔记/MDP|MDP]]

---

## 定义

Bellman 方程描述了 ==当前状态的价值与未来状态价值之间的递推关系==。它是所有值函数方法的理论根基。

### Bellman 期望方程

$$
V^\pi(s) = \sum_a \pi(a \mid s) \sum_{s', r} P(s', r \mid s, a) \left[ r + \gamma V^\pi(s') \right]
$$

直观理解：

> 当前状态的价值 = 即时奖励期望 + 折扣后的下一状态价值期望

### Bellman 最优方程

$$
V^*(s) = \max_a \sum_{s', r} P(s', r \mid s, a) \left[ r + \gamma V^*(s') \right]
$$

对于动作价值：

$$
Q^*(s, a) = \sum_{s', r} P(s', r \mid s, a) \left[ r + \gamma \max_{a'} Q^*(s', a') \right]
$$

---

## 直觉图解

```mermaid
flowchart LR
    V_s["V(s)"] -->|"即时奖励 r"| R["r"]
    V_s -->|"折扣 γ × 未来"| F["γV(s')"]
    
    R --> Sum["+"]
    F --> Sum
    Sum --> Result["= V(s)"]
    
    style Result fill:#e8f5e9,stroke:#2e7d32
```

---

## 与各算法的关系

| 算法 | 如何利用 Bellman 方程 |
| --- | --- |
| [[强化学习理论笔记/Q-learning\|Q-learning]] | 迭代逼近 Bellman 最优方程 |
| [[强化学习理论笔记/Sarsa\|Sarsa]] | 基于 Bellman 期望方程的策略评估 |
| [[强化学习理论笔记/DQN\|DQN]] | 用神经网络拟合 Bellman 最优算子 |
| [[强化学习理论笔记/Actor-Critic\|Actor-Critic]] | Critic 用 TD 学习近似 Bellman 期望 |

---

## 关联

- 上级：[[强化学习理论笔记/MDP|MDP]]
- 导航：[[强化学习理论笔记/强化学习算法全景|🗺️ 强化学习算法全景]]
