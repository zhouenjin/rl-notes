# Sarsa

> 标签：#强化学习 #Sarsa #表格型方法 #on-policy
> 来源：[[强化学习理论笔记/强化学习理论|原始笔记]]
> 算法定位：==`on-policy` 表格型方法==

---

## 一句话定位

Sarsa 是一种 ==`on-policy` 表格型方法==，核心思想是：

> ==更新目标依赖当前策略真正选出来的下一个动作。==

名字来源：**S**tate - **A**ction - **r**eward - **s**tate - **A**ction，描述了一次完整的五元组转移。

---

## 核心公式

**目标值（Target）：**

$$
\text{target} = r + \gamma Q(s', a')
$$

注意：这里的 $a'$ 是 ==当前策略实际采样出来的动作==，不是 $\max$！

**更新式：**

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \bigl(\text{target} - Q(s, a)\bigr)
$$

---

## 与 Q-learning 的本质区别

| 维度 | Q-learning | Sarsa |
| --- | --- | --- |
| 策略类型 | `off-policy` | `on-policy` |
| 更新目标 | $r + \gamma \max_{a'} Q(s', a')$ | $r + \gamma Q(s', a')$ |
| 目标动作 | 下一状态的最优动作 | 当前策略实际选出的动作 |
| 探索敏感度 | 较低（更新时忽略探索） | 较高（更新时考虑探索） |
| 典型场景 | 目标是学最优策略 | 需要考虑探索安全性的场景 |

> [!important] 🎯 关键区别图解
>
> ```mermaid
> flowchart LR
>     subgraph Qlearning [Q-learning]
>         Q1[s'] --> Q2["max<sub>a'</sub> Q(s',a')"]
>         style Q2 fill:#e1f5fe
>     end
>
>     subgraph Sarsa [Sarsa]
>         S1[s'] --> S2["ε-贪心 选出 a'"]
>         S2 --> S3["Q(s',a')"]
>         style S3 fill:#fff3e0
>     end
> ```
>
> Q-learning 在 $s'$ 处直接取 max（不管实际选了什么）；Sarsa 先用策略选出 $a'$，再用这个 $a'$ 的 Q 值。

---

## 完整流程

```mermaid
flowchart TD
    A[初始化 Q 表] --> B[状态 s, ε-贪心选 a]
    B --> C[执行 a, 得到 r 和 s']
    C --> D[在 s' 下用同一 ε-贪心策略选 a']
    D --> E["计算 target = r + γQ(s',a')"]
    E --> F[更新 Q(s,a)]
    F --> G[(s,a) ← (s',a')]
    G --> D
    G --> H{回合结束?}
    H -- 否 --> D
    H -- 是 --> I[下一回合]
```

1. 初始化 Q 表，通常取 $Q(s, a) = 0$
2. 初始化环境，得到状态 $s$，并用 $\varepsilon$-贪心策略选择动作 $a$
3. 执行动作 $a$，获得奖励 $r$ 和下一状态 $s'$
4. 在状态 $s'$ 下，用**同样的** $\varepsilon$-贪心策略选择下一个动作 $a'$
5. 按 $\text{target} = r + \gamma Q(s', a')$ 计算目标值
6. 更新当前表项 $Q(s, a)$
7. 将 $(s, a)$ 更新为 $(s', a')$，继续下一步
8. 重复多个回合，直到 Q 表收敛

---

## 易错点

> [!warning] ⚠️ 核心易错点
> Sarsa 不直接取 $\max$，而是使用 ==**当前策略下实际选到的 $a'$**==。
>
> 因此它比 [[强化学习理论笔记/Q-learning|Q-learning]] 更"跟着自己的行为策略走"，在需要**安全探索**的任务中表现更好（如悬崖行走）。

---

## 记忆句

> [!success] 💡 速记口诀
> ==**Sarsa：跟当前策略走，再更新。**==
>
> 选什么就信什么，说到做到。

---

## 关联

- **对比算法**：[[强化学习理论笔记/Q-learning|Q-learning]]（off-policy 兄弟）
- **相关概念**：[[强化学习理论笔记/MC与TD对比|MC vs TD]]
- **理论基础**：[[强化学习理论笔记/MDP|MDP]]
- **上级导航**：[[强化学习理论笔记/强化学习算法全景|🗺️ 强化学习算法全景]]
