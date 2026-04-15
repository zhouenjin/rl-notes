# DQN（Deep Q-Network）

> 标签：#强化学习 #DQN #深度强化学习 #off-policy
> 来源：[[强化学习理论笔记/强化学习理论|原始笔记]]
> 算法定位：==**神经网络版的 Q-learning**==

---

## 一句话定位

DQN 可以理解为 ==**"神经网络版的 Q-learning"**==：它用神经网络近似 Q 函数，从而处理大规模状态空间。

2015 年 Nature 论文，是 ==深度强化学习的里程碑工作==。

---

## 核心创新：三大组件

| 组件 | 解决的问题 | 核心作用 |
| --- | --- | --- |
| **在线网络** $Q_{\text{online}}$ | 函数近似 | 输出当前 Q 值，参与梯度更新 |
| **目标网络** $Q_{\text{target}}$ | 目标值不稳定 | 提供相对稳定的目标值 |
| **经验回放** Replay Buffer | 样本相关性 | 打乱样本相关性，稳定训练 |

> [!tip] 💡 为什么需要这三个？
>
> 表格 Q-learning 在小状态空间下很完美，但一旦状态空间变大：
> 1. **表格存不下** → 需要函数近似（神经网络）
> 2. **神经网络在变，目标也在变** → 训练震荡 → 需要**目标网络**
> 3. **连续样本高度相关** → 梯度方向偏 → 需要**经验回放**

---

## 核心公式

**目标值（Target）：**

$$
\text{target} =
\begin{cases}
r, & \text{done} = \text{True} \\
r + \gamma \max_{a'} Q_{\text{target}}(s', a'), & \text{done} = \text{False}
\end{cases}
$$

**损失函数：**

$$
\mathcal{L} = \bigl(Q_{\text{online}}(s, a) - \text{target}\bigr)^2
$$

---

## 架构图

```mermaid
flowchart LR
    subgraph Environment [环境]
        S1["当前状态 s"]
    end

    subgraph Agent [DQN Agent]
        direction TB
        S1 --> Online["在线网络 Q_online<br/>(选动作 + 更新)"]
        S1 --> Target["目标网络 Q_target<br/>(计算 target, 冻结)"]
        
        Online -->|"ε-贪心"| Action["动作 a"]
        
        RB["经验回放池<br/>(s,a,r,s',done)"] -->|"随机采样 batch"| Online
        
        Target -->|"计算 target"| Online
    end

    Action -->|"执行"| EnvOut["奖励 r, 下一状态 s'"]
    EnvOut --> RB
```

---

## 完整流程

```mermaid
flowchart TD
    A[初始化 online 和 target 网络<br/>参数复制] --> B[初始化经验回放池]
    B --> C[获取状态 s]
    C --> D[online + ε-贪心 选 a]
    D --> E[执行 a, 得到 r, s', done]
    E --> F[(s,a,r,s',done) 存入回放池]
    F --> G{每 N 步?}
    G -- 否 --> H[s ← s']
    H --> C
    G -- 是 --> I[从回放池随机采样 batch]
    I --> J[online 计算 Q(s,a)]
    J --> K[target 计算 target]
    K --> L["计算损失 L = (Q - target)²"]
    L --> M[反向传播更新 online]
    M --> N{每 K 步?}
    N -- 是 --> O[target ← online 参数复制]
    N -- 否 --> H
    O --> H
```

1. 初始化在线网络和目标网络，将在线网络参数复制给目标网络
2. 初始化经验回放池，存储样本 $(s, a, r, s', \text{done})$
3. 用在线网络结合 $\varepsilon$-贪心策略选择动作 $a$
4. 执行动作 $a$，获得奖励 $r$、下一状态 $s'$ 和终止标记 $\text{done}$
5. 将当前样本**存入经验回放池**
6. 每隔若干步，从回放池中**随机采样一个 batch**
7. 用在线网络计算当前 Q 值，用**目标网络**计算目标值 $\text{target}$
8. 计算损失 $\mathcal{L}$，通过反向传播更新**在线网络**
9. 每隔固定步数，将在线网络参数复制给目标网络
10. 重复直到网络收敛

---

## 深入理解两大组件

### 经验回放（Experience Replay）

经验回放不是单纯"多存数据"，而是为了 ==**打破连续样本的强相关性**==。

- ✅ 随机采样让训练样本更接近 i.i.d.
- ✅ 梯度方向不会长期朝同一方向猛冲
- ✅ 新旧经验混合训练，减轻灾难性遗忘

### 目标网络（Target Network）

目标网络的作用是 ==**让目标值不要跟着在线网络一起剧烈抖动**==。

如果更新目标和被更新对象同时快速变化：

> 就像"追着自己的尾巴跑" —— 训练容易震荡甚至发散。

目标网络定期从在线网络同步参数，其余时间保持冻结。

---

## 易错点

> [!warning] ⚠️ 常见混淆：目标网络 vs 目标值
>
> 在 DQN 里，==**目标网络 $Q_{\text{target}}$ 和目标值 $\text{target}$ 不是一回事**==：
>
> | 概念 | 本质 | 说明 |
> | --- | --- | --- |
> | $Q_{\text{target}}$ | 一个**神经网络** | 参数冻结的网络实例 |
> | $\text{target}$ | 一个**标量数值** | 用目标网络计算出来的具体数字 |
>
> 很多初学者会混用这两个词，面试时容易被扣分。

---

## DQN 变体与改进

| 变体 | 改进点 |
| --- | --- |
| **Double DQN** | 解除 max 操作的过估计 bias |
| **Prioritized Replay** | 优先回放高 TD-error 样本 |
| **Dueling DQN** | 分解 V(s) 和 A(s,a)，加速收敛 |
| **Rainbow DQN** | 集成以上所有改进 |

---

## 记忆句

> [!success] 💡 速记口诀
> ==**DQN：在线网络学，目标网络稳，经验回放打乱样本。**==
>
> 三个组件各司其职，缺一不可。

---

## 关联

- **表格原型**：[[强化学习理论笔记/Q-learning|Q-learning]]
- **同族算法**：[[强化学习理论笔记/Sarsa|Sarsa]]
- **进阶阅读**：[[强化学习理论笔记/高频混淆点速查|高频混淆点速查]]
- **理论基础**：[[强化学习理论笔记/MDP|MDP]]
- **上级导航**：[[强化学习理论笔记/强化学习算法全景|🗺️ 强化学习算法全景]]
