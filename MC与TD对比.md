# MC vs TD（蒙特卡洛 vs 时序差分）

> 标签：#强化学习 #MC #TD #基础概念
> 来源：[[强化学习理论笔记/强化学习理论|原始笔记 · 统一对比速查]]

---

## 核心对比

| 维度 | 蒙特卡洛（MC） | 时序差分（TD） |
| --- | --- | --- |
| **更新时机** | ==整局结束后== 更新 | ==单步即可== 更新 |
| **更新目标** | 真实完整回报 $G_t$ | 自举目标 $r + \gamma V(s')$ |
| **偏差（Bias）** | 通常 ==无偏== | 通常 ==有偏== |
| **方差（Variance）** | ==高== | ==低== |
| **代表算法** | REINFORCE | Q-learning, Sarsa, Actor-Critic |

---

## 直觉理解

```mermaid
flowchart LR
    subgraph MC ["蒙特卡洛 (MC)"]
        direction TB
        M1[开始] --> M2[s₀,a₀,r₁]
        M2 --> M3[s₁,a₁,r₂]
        M3 --> M4["..."]
        M4 --> M5[s_T, 终止]
        M5 --> M6["✅ 现在才更新！<br/>用完整回报 G_t"]
        
        style M6 fill:#e8f5e9
    end

    subgraph TD_method ["时序差分 (TD)"]
        direction TB
        T1[开始] --> T2[s₀,a₀,r₁,s₁]
        T2 --> T3["🔄 每步都更新！<br/>用 TD 误差 δ_t"]
        T3 --> T4[s₁,a₂,r₂,s₂]
        T4 --> T5["🔄 继续更新..."]
        
        style T3 fill:#fff3e0
    end
```

---

## 一句话总结

> [!summary] 📌 核心结论
>
> ==**MC 更真，TD 更快。**==
>
> - MC 拿到的是真实回报，但必须等整局结束，方差大
> - TD 用自举估计，有偏差但可以在线更新，效率更高
>
> 后来的算法大多在两者之间找平衡：
> - **REINFORCE** → 纯 MC
> - **Q-learning / Actor-Critic** → 纯 TD
> - **$n$-step TD / GAE / $\lambda$-return** → MC 与 TD 的折中

---

## 关联

- **MC 代表**：[[强化学习理论笔记/REINFORCE|REINFORCE]]
- **TD 代表**：[[强化学习理论笔记/Q-learning|Q-learning]] · [[强化学习理论笔记/Sarsa|Sarsa]] · [[强化学习理论笔记/Actor-Critic|Actor-Critic]]
- **折中方案**：GAE（见 [[强化学习理论笔记/TRPO算法|TRPO]] 笔记中的 GAE 部分）
- **上级导航**：[[强化学习理论笔记/强化学习算法全景|🗺️ 强化学习算法全景]]
