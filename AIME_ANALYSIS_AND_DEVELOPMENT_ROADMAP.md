# MIND 仓库原始代码分析（历史参考）

> **文档类型**：原始代码分析与历史方案记录  
> **目标仓库**：https://github.com/feiyushaw/MIND  
> **分析基线**：main，commit 9f2666c26549eb480c68e31cba2597f02bce1d52  
> **上游项目**：https://github.com/HKUST-Aerial-Robotics/MIND  
> **当前有效开发规格**：[PASSENGER_CAR_INTERACTIVE_PLANNING_DESIGN.md](PASSENGER_CAR_INTERACTIVE_PLANNING_DESIGN.md)  
> **范围状态**：本文保留早期分析，其中的半挂卡车开发建议已延期，不属于当前分支实施范围  
> **效力说明**：若本文与 Passenger-Car 详细设计规格存在冲突，以后者为准

---

> **Scope Update（2026-12-30）**：当前开发仅聚焦乘用车 AIME 交互探索、Path-Time MINCO/L-BFGS 与 Tree-MINCO。本文中的卡车动力学、半挂包络和跨车型计划仅作为历史讨论记录，不应转化为当前开发任务。

## 1. 执行摘要

MIND（Multi-modal Integrated Prediction and Decision-making）的核心价值，不是某一个预测网络，也不是单独的 iLQR 求解器，而是把**多模态交互未来的探索、场景树构建和条件化规划**组织成一个闭环。

本仓库后续开发不以复现或迁移 MIND 的预测网络为目标。建议保留并重构其中的 AIME（Adaptive Interaction Modality Exploration）思想，将其独立为一个**预测器无关的交互场景探索模块**。预测结果由外部接口提供，可以来自现有神经网络、贝叶斯意图推断、运动学预测或多个预测器融合。

规划后端方面，建议研究 MIGHTY 使用的 **L-BFGS** 优化框架，但不应将其原样替换进 MIND。MIGHTY 的 L-BFGS 求解器与其样条参数化、无人机/地面机器人动力学及代价函数有较强耦合。面向半挂卡车，更合理的路线是：

1. 保留 AIME 的自适应分支、剪枝和交互模态管理能力；
2. 将预测网络替换为标准化 PredictionProvider 接口；
3. 以 Dynamic MINCO 或状态/控制样条作为轨迹参数化；
4. 采用 MIGHTY 风格的 L-BFGS 目标函数—梯度接口；
5. 将单场景求解器扩展为带共享前缀和条件化后缀的 Tree-Dynamic-MINCO；
6. 使用独立的半挂动力学、整车包络和安全验证模块进行最终可行性检查。

**推荐目标架构：AIME + PredictionProvider + Tree-Dynamic-MINCO/L-BFGS + Truck Safety Verification。**

需要明确：L-BFGS 优化得到的是条件化轨迹解，不会自动产生 Tree-iLQR 那样的反馈增益。闭环执行仍需滚动重规划、轨迹跟踪/反馈控制和独立安全层。

## 2. 仓库定位与分析范围

### 2.1 项目定位

MIND 论文提出一种多模态预测与决策框架，利用学习式场景预测形成社会一致的交互模态，再通过 modality-aware dynamic branching 构造场景树，最后在交互不确定性下执行 contingency planning。

仓库 README 的闭环示例基于 Argoverse 2 场景与仿真环境。主要工程入口包括：

| 模块 | 代码位置 | 职责 |
|---|---|---|
| 规划入口 | planners/mind/planner.py | 组织观测、场景树生成、轨迹树优化和候选选择 |
| AIME 场景树 | planners/mind/scenario_tree.py | 预测调用、分支触发、剪枝、拓扑合并和场景树导出 |
| 轨迹树优化 | planners/mind/trajectory_tree.py | 将场景树转换为代价树并调用 iLQR |
| iLQR 求解器 | planners/ilqr/solver.py | 前向 rollout、反向递推、反馈增益和线搜索 |
| 动力学接口 | planners/ilqr/dynamics.py | Theano 自动微分动力学模型 |
| 代价接口 | planners/ilqr/cost.py | 状态、控制及终端代价的导数接口 |
| 规划配置 | planners/mind/configs/planning/ | 分支深度、代价权重、状态边界和采样参数 |
| 场景树基础结构 | planners/basic/tree.py | 树节点及父子关系管理 |

本次分析聚焦规划与交互算法，不对 MIND 的预测网络精度、训练流程和数据集表现作独立评价。

### 2.2 本仓库后续开发的范围边界

**纳入范围**

- AIME 的预测器解耦与独立实现；
- 交互假设、场景树、概率质量和拓扑关系管理；
- Tree-iLQR 与 L-BFGS/Dynamic MINCO 后端的结构性比较；
- 共享前缀、条件化后缀、多场景风险优化；
- 单铰接牵引半挂卡车动力学与整车包络适配；
- 离线回放、闭环仿真、实时性和安全验证。

**不纳入范围**

- 不复现、不训练、不迁移 MIND 原有预测网络；
- 不把 MIND 的神经网络输出层作为 AIME 的固定依赖；
- 不直接照搬 MIGHTY 面向 UAV 的动力学、推力、倾角等约束；
- 不以 L-BFGS 的惩罚项收敛代替独立安全保证；
- 不把单次开环轨迹优化描述成完整反馈策略。

## 3. 当前 MIND 的规划算法分析

### 3.1 总体数据流

当前实现的主链路如下：

1. MINDPlanner 接收 ego 与周围交通参与者的历史观测；
2. 对目标车道进行重采样，并将地图/参与者历史组织成网络输入；
3. ScenarioTreeGenerator 初始化根场景，调用预测模块生成多模态结果；
4. 对预测模态执行概率剪枝、交互拓扑合并；
5. 根据预测不确定性的变化确定下一次分支时刻；
6. 将分支预测结果写入场景树，并将预测历史作为后续分支的条件输入；
7. 导出一个或多个场景树；
8. TrajectoryTreeOptimizer 将场景树映射成代价树，运行 Tree-iLQR；
9. MINDPlanner 对各候选轨迹树评分，选出一棵并输出下一步控制。

关键入口：

- [MINDPlanner.plan](https://github.com/feiyushaw/MIND/blob/main/planners/mind/planner.py#L104-L149)
- [ScenarioTreeGenerator.branch_aime](https://github.com/feiyushaw/MIND/blob/main/planners/mind/scenario_tree.py#L38-L71)
- [TrajectoryTreeOptimizer](https://github.com/feiyushaw/MIND/blob/main/planners/mind/trajectory_tree.py)

### 3.2 AIME：自适应交互模态探索

AIME 的关键不是固定地把所有预测模态展开到整个规划时域，而是根据交互不确定性的演化决定**何时需要产生新的条件分支**。

当前代码中的主要步骤：

| 步骤 | 当前实现 | 作用 |
|---|---|---|
| 初始化 | 根节点携带当前历史观测 | 建立初始场景 |
| 模态展开 | 调用预测器输出分类概率、轨迹回归和辅助速度等结果 | 生成候选交互未来 |
| 概率剪枝 | 场景联合概率低于 0.001 时丢弃 | 控制场景数量 |
| 目标相关性剪枝 | ego 预测位置与目标车道距离扣除不确定性后仍超过阈值时丢弃 | 去掉与当前高层目标明显不一致的模态 |
| 拓扑合并 | 比较 ego 与其他参与者相对向量的累计角度变化，阈值约为 30° | 合并相似交互演化 |
| 分支时刻 | 检查预测协方差增长率，超过阈值时提前结束当前预测片段并重新分支 | 在不确定性显著变化前展开条件未来 |
| 递归更新 | 将当前预测片段拼接到历史，再构造新的条件预测输入 | 形成分阶段场景树 |

对应代码：

- 预测调用与分支循环：[scenario_tree.py](https://github.com/feiyushaw/MIND/blob/main/planners/mind/scenario_tree.py#L38-L108)
- 概率剪枝与拓扑合并：[scenario_tree.py](https://github.com/feiyushaw/MIND/blob/main/planners/mind/scenario_tree.py#L281-L412)
- 预测历史更新：[scenario_tree.py](https://github.com/feiyushaw/MIND/blob/main/planners/mind/scenario_tree.py#L467-L567)
- 不确定性分支触发：[scenario_tree.py](https://github.com/feiyushaw/MIND/blob/main/planners/mind/scenario_tree.py#L569-L611)

当前配置中，最大树深度为 5，目标车道距离阈值为 10 m。协方差增长判断使用固定倍数阈值 9，并且隔一个预测采样点检查一次。这些是原论文实现中的工程参数，不应直接视为适合卡车场景的最优参数。

### 3.3 AIME 与预测网络的耦合位置

当前 ScenarioTreeGenerator 在构造时直接持有 network，并在 predict_scenes 中调用：

- network.pre_process(data)
- network(data)

因此，AIME 的场景树机制与预测网络实现存在接口耦合，但算法职责并不要求二者必须绑定。

需要保留的输入信息包括：

- 每个交通参与者的 ID、类别和当前状态；
- 多模态轨迹及其时间戳；
- 每个模态的条件概率；
- 轨迹不确定性或占据区域；
- 坐标系、采样周期、预测时域和置信度语义；
- 当前分支的历史与条件上下文。

**后续不迁移 MIND 网络。** 将 predict_scenes 替换成外部 PredictionProvider 调用即可。若需要递归 AIME，PredictionProvider 必须能根据分支条件上下文重新生成条件预测；如果外部模块只能提供一次性固定预测，则只能做有限的初始模态展开，不能完整复现递归条件化探索。

### 3.4 当前 AIME 的不足与优化方向

#### A. 分支触发仅依赖协方差增长

当前逻辑主要检查 max covariance 的增长倍数。它有两个局限：

1. 低不确定性但高交互风险的确定性场景，可能不会及时分支；
2. 协方差快速增长不一定意味着会产生新的交互决策模态。

建议把分支触发升级为多信号判据：

- 不确定性变化：协方差增长率、熵变化或置信区间扩张；
- 交互事件：冲突点到达时间区间重叠、潜在 cut-in、让行/抢行、并线和汇入；
- 安全风险：TTC、动态安全距离余量、占据区域重叠；
- 拓扑变化：冲突点通过顺序、车道归属、前后关系或超越关系可能发生改变。

分支应由“未来是否可能改变 ego 的策略选择”驱动，而不只是由预测方差驱动。

#### B. 拓扑合并过于依赖单一几何特征

当前通过 ego—agent 相对位置向量的累计角度变化判断场景是否相似。该方法可作为低成本启发式，但不足以稳定表达道路交互语义。

建议为每个交互场景生成 topology signature，至少包含：

- 参与者与 ego 的冲突区域/冲突点关联；
- 各参与者通过冲突点的先后顺序；
- 让行、抢行、跟随、超越、切入、汇入等交互关系；
- 车道/路径归属及相对侧向关系；
- 轨迹几何距离与时间对齐后的差异。

只有在交互拓扑一致、几何轨迹足够接近、概率语义可合并时才执行 merge。不同通过顺序或不同安全响应要求的模态必须保留，即使它们的空间轨迹局部很接近。

#### C. 合并时应保持概率质量

当前 prune_merge 选取一个代表模态后，会丢弃被判定为相似的候选，但没有将被合并候选的概率质量累加到代表模态。后续 get_scenario_tree 又会对保留下来的子节点概率重新归一化。

这会改变原预测分布的概率语义。建议：

- 每个边保存条件概率；
- merge 时将等价候选的条件概率求和；
- 每个父节点的子边条件概率之和保持为 1；
- 节点联合概率由根到该节点的边概率连乘得到；
- 剪枝时记录被移除的概率质量，并对安全关键场景采用保留策略；
- 导出前验证整棵树的概率质量守恒。

不要仅通过最后一次归一化掩盖前面剪枝/合并造成的概率质量损失。

#### D. 场景预算需要显式化

只用 max_depth 控制树规模不够。建议同时约束：

- 最大深度；
- 最大叶节点数；
- 最大总节点数；
- 每个交互事件的最低覆盖数；
- 安全关键分支保留数；
- 单次规划的预测与优化时间预算。

采用“概率排序 + 安全关键保留 + 拓扑覆盖”的预算分配，而不是单纯 top-k。

#### E. 目标车道剪枝需要避免误删防御性场景

当前基于 ego 预测与目标车道的距离执行剪枝。对卡车而言，绕障、避让、为挂车留出转弯空间等动作可能短暂偏离目标车道。建议将该逻辑降级为软相关性指标，不允许仅因偏离目标车道就剪掉安全关键的防御性模态。

## 4. 当前 Tree-iLQR 后端分析

### 4.1 轨迹树如何构造

TrajectoryTreeOptimizer 遍历 AIME 输出的场景树，为场景节点中的时间片段建立对应的轨迹代价节点，并通过父子关系保持分支结构。

当前每隔一个预测采样点建立一个优化节点。代价由以下部分构成：

- 目标车道距离场；
- 期望状态（例如目标速度）；
- 状态上下界约束；
- 控制量惩罚；
- ego 与外部参与者预测不确定性构造的空间势场。

部分代价权重乘以场景概率。场景概率因此会参与树上代价的分配，但具体安全势场项与期望项的概率处理并不完全相同。

参考：[trajectory_tree.py](https://github.com/feiyushaw/MIND/blob/main/planners/mind/trajectory_tree.py#L1-L170)。

### 4.2 当前动力学模型

当前状态维度为 6，控制维度为 2，采样周期为 0.2 s。状态可理解为：

\[
x=[p_x,p_y,v,\psi,a,\delta]
\]

控制为：

\[
u=[\dot a,\dot\delta]
\]

离散更新使用简化运动学自行车模型：

\[
\begin{aligned}
p_{x,k+1}&=p_{x,k}+v_k\cos\psi_k\Delta t\\
p_{y,k+1}&=p_{y,k}+v_k\sin\psi_k\Delta t\\
v_{k+1}&=v_k+a_k\Delta t\\
\psi_{k+1}&=\psi_k+\frac{v_k}{L}\tan\delta_k\Delta t\\
a_{k+1}&=a_k+\dot a_k\Delta t\\
\delta_{k+1}&=\delta_k+\dot\delta_k\Delta t
\end{aligned}
\]

当前代码将轴距参数固定传为 2.5 m。该模型适用于原仓库的简化地面机器人/车辆演示，不包含牵引半挂的铰接动力学、挂车横摆、牵引点偏移和整车包络。

### 4.3 当前 iLQR 的求解机制

当前 iLQR 并非简单地对一条线性时间序列执行普通 iLQR，而是对 TreeCost 进行树形前向与反向递推：

1. 前向 rollout：从初始状态沿控制序列传播各树节点状态；
2. 线性化动力学并计算局部代价的一、二阶导数；
3. 反向递推：从子节点向父节点累计值函数梯度和 Hessian；
4. 求解每个节点的前馈增益 k 与反馈增益 K；
5. 通过带反馈项的前向线搜索更新控制与状态；
6. 使用 Levenberg–Marquardt 风格正则化改善数值稳定性。

树分支处，后续子节点的值函数信息被回传并累计到父节点，因此它具备树形动态规划结构。其重要能力是**可以为不同分支生成条件化的反馈增益**，而不仅仅是多条开环轨迹。

参考：

- [iLQR.fit 与前向线搜索](https://github.com/feiyushaw/MIND/blob/main/planners/ilqr/solver.py#L50-L250)
- [树形反向递推与反馈增益](https://github.com/feiyushaw/MIND/blob/main/planners/ilqr/solver.py#L330-L430)

### 4.4 当前 MIND 的候选选择方式

MINDPlanner 会遍历 AIME 导出的顶层场景树，对每棵树分别调用 Tree-iLQR，随后用舒适性、速度效率和目标车道距离构成的简化成本进行选择。

这里需要区分：

- 每棵输入场景树内部可以有条件分支，并由 Tree-iLQR 联合求解；
- AIME 导出的不同根子场景被分别优化；
- 最后由 evaluate_traj_tree 计算节点成本的简单平均并选出一棵候选。

因此，当前代码并不是把所有初始交互模态放进一个统一的概率风险优化问题中。最终候选评分也没有显式使用完整的场景概率分布或 CVaR 尾部风险。

对于安全关键规划，建议未来统一场景树的根节点，并在同一优化问题中处理所有初始模态；至少应在候选选择层加入概率加权成本、尾部风险和安全关键场景约束，避免仅凭节点均值选择策略。

## 5. 是否用 MIGHTY 的 L-BFGS 替换 Tree-iLQR

### 5.1 名称与算法边界

MIGHTY 使用的是 **L-BFGS（Limited-memory BFGS）**，不是 LFGPS。L-BFGS 是拟牛顿优化算法，通过目标函数与梯度接口迭代优化参数。

参考项目：

- [Claude-Samson/mighty](https://github.com/Claude-Samson/mighty)
- [MIT ACL upstream](https://github.com/mit-acl/mighty)
- [MIGHTY L-BFGS solver header](https://github.com/Claude-Samson/mighty/blob/main/include/mighty/lbfgs_solver.hpp)
- [MIGHTY objective and analytic gradient](https://github.com/Claude-Samson/mighty/blob/main/src/mighty/lbfgs_solver.cpp#L1810-L2874)
- [MIGHTY optimize entry](https://github.com/Claude-Samson/mighty/blob/main/src/mighty/lbfgs_solver.cpp#L2895-L2911)

MIGHTY 的求解流程包含：

- 以样条节点位置、速度、加速度及分段时间构造决策变量；
- 根据节点状态重构分段多项式/Bezier 控制点；
- 计算时间、Jerk、静态走廊、速度、加速度等目标项；
- 在融合目标—梯度计算中处理动态障碍物等项；
- 通过 L-BFGS 的 objective/gradient callback 完成数值优化。

### 5.2 为什么不能直接替换

MIGHTY 的 L-BFGS 求解器不是一个与轨迹表示无关的通用规划后端。它的决策变量布局、样条重构、时间变量变换、梯度链式传播、障碍物代价和部分约束均与 MIGHTY 自己的轨迹模型绑定。

直接把 MIND 的 iLQR 调用替换成 MIGHTY 的 SolverLBFGS，会遇到至少四个接口问题：

1. MIND 的优化变量是离散树节点上的状态/控制序列；MIGHTY 优化的是样条参数及分段时间；
2. MIND 的动力学通过离散状态转移传播；MIGHTY 的轨迹由连续样条重构；
3. MIND 的分支结构需要共享前缀和分支后缀；MIGHTY 原始求解器面向单条或多 agent 轨迹，不等同于 contingency scenario tree；
4. MIGHTY 的机器人约束不是牵引半挂的动力学与几何约束。

因此，推荐复用的是 **L-BFGS 求解模式、变量缩放、解析梯度组织方式、线搜索与数值诊断方法**，而不是直接复制整个 SolverLBFGS 作为卡车规划器。

### 5.3 Tree-L-BFGS 的合理定义

建议将新后端定义为 Tree-Dynamic-MINCO，而不是“把每个场景单独跑一次 L-BFGS”。

决策变量按共享前缀和条件化后缀组织：

\[
z=[z_{\mathrm{shared}},z_1^{\mathrm{suffix}},\ldots,z_S^{\mathrm{suffix}}]
\]

其中：

- z_shared：分支发生前所有场景共用的轨迹参数；
- z_s_suffix：场景 s 分支后专属的轨迹参数；
- 分支时刻由 AIME 给出或在受限范围内优化；
- 每个场景的后缀必须与共享前缀在分支状态处连续。

对于五次样条，至少检查位置、速度、加速度连续性：

\[
p_s(t_b)=p_{\mathrm{shared}}(t_b),\quad
v_s(t_b)=v_{\mathrm{shared}}(t_b),\quad
a_s(t_b)=a_{\mathrm{shared}}(t_b)
\]

若采用车辆状态/控制参数化，还应保证分支处的车辆姿态、速度、转向状态和挂车铰接状态一致。

共享前缀应通过**变量共享或显式非预见性约束**实现，而不是仅用很大的惩罚系数逼近。否则优化结果可能在分支前就隐含使用了尚不可观测的未来信息。

### 5.4 多场景目标函数

可采用概率加权期望成本与尾部风险的组合：

\[
J(z)=\sum_{s\in\mathcal S}p_sJ_s(z_s)
+\lambda_{\mathrm{risk}}\operatorname{CVaR}_{\alpha}(R_s)
+\lambda_{\mathrm{reg}}J_{\mathrm{smooth}}
\]

其中：

- p_s：场景概率；
- J_s：该场景的效率、舒适性、目标跟踪和动态可行性成本；
- R_s：场景安全风险；
- CVaR：抑制优化器忽略低概率高风险场景；
- J_smooth：轨迹连续性及控制平滑成本。

共享前缀的成本只累计一次，分支后成本按场景概率质量累计。若使用 CVaR，应采用可微近似或引入辅助变量并明确其优化形式。

**安全约束不能只依赖期望成本或 CVaR。** 对安全关键场景，仍需逐场景施加约束并执行独立验证。CVaR 是风险优化工具，不是碰撞安全证明。

### 5.5 L-BFGS 与 Tree-iLQR 的能力差异

| 对比项 | 当前 Tree-iLQR | Tree-Dynamic-MINCO/L-BFGS |
|---|---|---|
| 优化变量 | 离散状态/控制节点 | 样条参数、状态/控制参数及时间 |
| 动力学处理 | 离散动力学 rollout | 样条重构 + 动力学一致性约束/验证 |
| 树结构 | 原生树形反向递推 | 需要显式共享变量与分支后缀 |
| 输出 | 状态/控制轨迹及反馈增益 | 条件化连续轨迹 |
| 分支前信息一致性 | 由树结构与共同父节点处理 | 必须实现非预见性约束 |
| 梯度 | iLQR 局部二次近似 | 对整体参数化目标计算梯度 |
| 反馈能力 | 可输出节点反馈增益 K | L-BFGS 本身不产生反馈增益 |
| 适配卡车 | 需替换原运动学模型 | 需重建参数化、动力学和约束 |

关键结论：**Tree-Dynamic-MINCO/L-BFGS 是条件化轨迹优化后端，不是 Tree-iLQR 的数学等价替代。** 如果需要反馈策略，需结合滚动重规划、轨迹跟踪控制器或额外的局部反馈/MPC 层。

## 6. 面向 49 t 单铰接半挂卡车的适配

### 6.1 车辆边界

目标车辆为 49 t 牵引半挂组合，车头约 7.5 m、挂车约 13 m，组合长度约 20.5 m，单节铰接。目标应用包括城市道路、路口转弯和连续弯道，目标速度区间为 60–80 km/h。

现有 MIND 的 2.5 m 轴距运动学自行车模型不能直接作为该车辆的规划动力学模型。

### 6.2 动力学模型分层

建议分两级开发：

**第一级：单铰接运动学模型**

用于接口验证、低速几何测试和早期 Tree-Dynamic-MINCO 原型。模型至少描述：

- 牵引车后轴/参考点位姿；
- 牵引车速度、航向和转向状态；
- 牵引点相对牵引车参考点的纵向偏移；
- 挂车航向和铰接角；
- 挂车轴到牵引点的距离。

该模型用于验证挂车 off-tracking、转弯扫掠和分支连续性，不应被视为 60–80 km/h 下的最终动力学模型。

**第二级：高速动态铰接模型**

针对 60–80 km/h，建议采用牵引车与挂车平面动力学耦合模型。状态至少覆盖牵引车纵/横向速度、横摆角速度、转向状态、牵引车航向，以及挂车航向/铰接状态和必要的挂车横摆状态。通过牵引点约束与轮胎侧向力建立耦合。

需要纳入：

- 牵引车与挂车质量、质心位置和横摆转动惯量；
- 前后轴及挂车轴轮胎侧偏刚度和摩擦限制；
- 牵引点位置、挂车轴距和铰接角；
- 转向角、转向速率、纵向加速度/制动约束；
- 侧向加速度、横摆率和轮胎附着约束；
- 挂车摆振、折刀风险和转弯内轮差。

车辆参数必须来自真实车辆配置、标定或可靠技术资料，不在算法层臆造轴距、惯量或轮胎参数。

### 6.3 Dynamic MINCO 的实施原则

对于单铰接半挂，不能未经验证就假设整车系统具有可直接使用的全局微分平坦性。建议采用：

1. 使用 MINCO/样条表示牵引车参考轨迹、速度/时间分配，或直接表示状态与控制；
2. 通过动态模型 rollout 或 direct collocation 约束牵引车—挂车动力学一致性；
3. 对位置、姿态、速度、加速度、Jerk、转向、铰接角及轮胎约束计算可微代价/约束；
4. 通过 L-BFGS 原型验证解析梯度；复杂约束阶段采用增广拉格朗日或平滑约束处理；
5. 优化后执行独立高精度动力学 rollout，拒绝不满足物理约束的轨迹。

优先比较两种参数化：

- **Path-time MINCO**：优化牵引车路径与时间标定，挂车状态由动力学传播；结构简单，但动态一致性和可行域表达需要仔细处理；
- **State-control MINCO / collocation**：将牵引车与挂车状态、控制用样条或分段多项式表示，并显式施加动力学缺陷约束；更适合高速动态约束，但变量规模和求解难度更高。

建议先用 Path-time 版本验证端到端接口，再以 State-control/collocation 版本作为高速物理可行性主线。

### 6.4 整车安全几何

碰撞检查不能只使用牵引车质心或单个圆形近似。至少应分别表示：

- 牵引车车身多边形；
- 挂车车身多边形；
- 牵引点与铰接几何；
- 挂车转弯时的内轮差和尾部外摆；
- 随时间变化的整车 swept envelope。

安全验证应在连续时间或足够密集的自适应采样上执行，不能仅依赖稀疏轨迹节点。对每个场景分别检查静态障碍、动态参与者、道路边界和可行驶区域。

规划代价/约束建议包含：

- TTC；
- 动态安全距离余量；
- 牵引车与挂车的 swept-envelope clearance；
- 车道/道路边界侵入；
- 最大铰接角及折刀风险；
- 侧向加速度、横摆率、转向速率和轮胎附着余量。

安全层应独立于 L-BFGS 优化器：若优化失败、超时、梯度异常或轨迹验证不通过，应触发可定义的安全降级/制动策略，而不是输出未验证解。

## 7. 推荐软件架构与接口

建议逐步把原仓库从 MIND demo 结构整理为以下逻辑模块，不要求一次性大规模重构：

| 模块 | 建议职责 |
|---|---|
| prediction_interface | 定义外部预测结果与条件化预测请求 |
| aime | 自适应分支触发、剪枝、合并和场景预算 |
| scenario_tree | 节点、边、概率、事件签名和序列化 |
| trajectory_backend | 统一规划后端接口 |
| dynamic_minco | 样条参数化、时间分配和轨迹重构 |
| lbfgs_optimizer | 目标/梯度 callback、线搜索、缩放和收敛诊断 |
| truck_dynamics | 单铰接牵引车—挂车模型 |
| truck_geometry | 牵引车/挂车多边形与 swept envelope |
| safety_verifier | TTC、动态安全距离、碰撞、道路边界和动力学可行性 |
| benchmark | 场景回放、闭环评测、性能与回归报告 |

建议的核心接口语义：

**PredictionProvider**

输入：当前观测、分支历史、分支上下文、请求时域。  
输出：多个 InteractionHypothesis，每个假设包含条件概率、参与者预测、时间戳、不确定性和交互标签。

**AIMEExplorer**

输入：Observation + PredictionProvider。  
输出：ScenarioTree。  
不持有、不训练、不依赖任何特定神经网络类。

**TrajectoryBackend**

输入：ScenarioTree + ego 初始状态 + 地图/走廊 + 车辆模型。  
输出：每个分支的条件化轨迹、优化状态、目标函数分解和可行性信息。

**SafetyVerifier**

输入：候选轨迹树、动态障碍预测、车辆几何和动力学参数。  
输出：逐场景安全检查结果、最大约束违反、失败原因及是否允许执行。

场景树中建议明确区分：

- edge conditional probability；
- node joint probability；
- branch time；
- interaction topology signature；
- prediction source/version；
- terminal reason；
- safety-critical flag；
- merge provenance。

这样可以保证概率语义、调试可追溯性和后续 benchmark 可复现。

## 8. 分阶段开发路线

### Phase 0 — 基线复现与行为冻结

**目标**：建立可比较的 MIND 原始行为基线。

工作项：

- 固定当前 fork 的 main commit；
- 复现 README 的闭环示例；
- 保存若干代表性交互场景的预测输出、AIME 场景树、Tree-iLQR 轨迹树和控制序列；
- 记录运行时、树深度、节点数、分支数和求解器迭代情况；
- 为 AIME 与 Tree-iLQR 建立独立回归测试。

验收条件：

- 同一输入可重复生成相同或容差内一致的场景树；
- 树节点概率、父子关系和终止条件可审计；
- 能稳定复现原始候选轨迹与控制输出。

### Phase 1 — AIME 与预测器解耦

**目标**：不改 AIME 的核心行为，先去掉对 MIND 网络类的直接依赖。

工作项：

- 定义 PredictionProvider 与 PredictionResult；
- 将 predict_scenes 改为 provider 调用；
- 把 MIND 原有 tensor 输出转换为适配器，仅作为可选测试 adapter，不作为目标部署依赖；
- 将预测坐标系、采样时间、概率和协方差语义显式化；
- 支持分支条件上下文和递归预测请求；
- 建立 deterministic mock predictor，确保 AIME 不需要真实网络即可运行。

验收条件：

- AIME 模块不 import MIND network；
- 使用 mock predictor 可完整构建和导出场景树；
- 不同预测器通过相同接口产生一致的数据语义；
- 单次预测模式与递归条件预测模式的能力边界明确。

### Phase 2 — AIME 交互探索增强

**目标**：把固定协方差分支规则升级为交互事件驱动的场景探索。

工作项：

- 加入冲突点到达时间、TTC、动态安全距离和交互事件触发；
- 构造 topology signature；
- merge 时累加概率质量并记录 merge provenance；
- 对低概率但安全关键的场景实施保留规则；
- 增加最大节点数、最大叶节点数和时间预算；
- 将目标车道距离剪枝降级为软相关性或可配置过滤；
- 明确 max-depth、timeout、no-feasible-branch 等终止原因；
- 修复候选为空时的错误处理。

验收条件：

- 父节点子边条件概率和为 1；
- 合并前后概率质量守恒；
- 安全关键交互拓扑不会因低概率或几何相似被错误剪除；
- 节点预算与最坏运行时间可控；
- 每个终止叶节点都有明确 terminal reason。

### Phase 3 — 单场景 Dynamic MINCO + L-BFGS

**目标**：不引入场景树复杂度，先证明新后端能稳定优化单条卡车轨迹。

工作项：

- 选择并冻结第一版轨迹参数化；
- 构造 L-BFGS objective/gradient callback；
- 加入时间、平滑性、速度、加速度、Jerk、道路走廊和动态障碍代价；
- 建立变量缩放与数值归一化；
- 对解析梯度进行中心差分/方向导数检查；
- 记录线搜索、迭代次数、目标分解、梯度范数和终止状态；
- 建立失败解与 warm-start 回退机制。

验收条件：

- 目标函数和梯度通过有限差分检查；
- 多种初始轨迹下收敛行为可解释；
- 优化解通过独立动力学 rollout；
- 单场景性能达到预先定义的周期预算；
- 不以目标函数下降替代动力学可行性。

### Phase 4 — Tree-Dynamic-MINCO / Tree-L-BFGS

**目标**：实现真正的多场景条件化联合优化。

工作项：

- 将 ScenarioTree 映射为 shared-prefix + branch-suffix 决策变量；
- 实现分支前变量共享或严格非预见性约束；
- 在分支点保证状态连续，必要时保证加速度/控制连续；
- 对共享前缀成本只累计一次；
- 对各场景后缀按联合概率计算期望成本；
- 加入 CVaR 或其他尾部风险项；
- 对安全关键场景保留逐场景约束；
- 支持不同分支时刻的时间对齐与样条重构；
- 与原 Tree-iLQR 做同场景、同动力学、同成本口径对照。

验收条件：

- 分支前所有场景的轨迹/控制一致；
- 分支点状态连续性误差满足容差；
- 概率加权成本可独立复算；
- 低概率高风险场景不会被期望成本掩盖；
- Tree-L-BFGS 相比逐场景独立优化能够减少非预见性冲突；
- 运行时随树规模增长的规律可测量。

### Phase 5 — 半挂动力学与整车包络安全

**目标**：将通用交互规划后端升级为真实牵引半挂卡车规划模型。

工作项：

- 实现单铰接运动学模型用于基础几何测试；
- 实现牵引车—挂车平面动态模型；
- 接入车辆质量、惯量、轴距、牵引点、挂车轴距和轮胎参数；
- 加入转向、制动、轮胎附着、横摆和铰接角约束；
- 实现牵引车与挂车独立多边形碰撞检测；
- 实现整车 swept envelope 与道路边界检查；
- 增加动态安全距离、TTC 和折刀风险检查；
- 对 60–80 km/h 城市道路、路口转弯和连续弯道进行专项验证。

验收条件：

- 规划轨迹通过高精度车辆模型 rollout；
- 牵引车与挂车均无几何碰撞和道路边界侵入；
- 铰接角、横摆率、侧向加速度和轮胎约束满足标定边界；
- 在速度、曲率和附着变化下完成边界测试；
- 优化器失败时安全层能可靠接管。

### Phase 6 — 闭环集成与性能验收

**目标**：证明整套架构在闭环交互中有效，而不是只在离线轨迹上得到较低成本。

工作项：

- 以滚动时域方式运行 AIME 与 Tree-Dynamic-MINCO；
- 每个周期根据真实新观测更新预测与场景树；
- 通过反馈控制器跟踪当前选定分支；
- 对分支切换、预测变化和重规划失败进行压力测试；
- 接入现有回放与闭环验证流程；
- 记录 CPU/GPU 使用、内存、单周期 P50/P95/P99 和超时率。

验收条件：

- 闭环碰撞、近碰、动态安全距离违反和道路边界指标满足门槛；
- 分支切换不会造成控制突变；
- 规划延迟满足目标周期预算；
- 超时、无可行解和预测异常均有确定的安全降级路径；
- 所有关键结果均有原始数据、配置、版本和可复现报告。

## 9. Benchmark 与消融设计

不能只比较最终轨迹图或平均目标函数。建议建立分层评价。

### 9.1 AIME 评价

| 指标 | 评价目的 |
|---|---|
| Interaction Topology Coverage | 是否覆盖不同让行/抢行/并线/超越顺序 |
| Safety-critical Branch Recall | 高风险交互模态是否被保留 |
| Branch Timing Error | 分支是否发生在策略需要改变之前 |
| Probability Mass Conservation | 剪枝、合并前后概率是否一致 |
| Merge Precision/Recall | 是否错误合并不同拓扑或漏合并等价模态 |
| Tree Size / Leaf Count | 场景复杂度 |
| AIME Latency P50/P95/P99 | 实时性 |

### 9.2 优化器评价

- 目标函数分项及收敛曲线；
- 解析梯度相对误差；
- L-BFGS 迭代次数与线搜索失败率；
- 动力学缺陷和约束最大违反；
- 分支点位置/速度/加速度连续性；
- 不同树规模下的求解时间和内存；
- warm-start 成功率和失败回退率。

### 9.3 闭环安全与驾驶质量

- Collision Rate；
- Near-miss / TTC；
- Dynamic Safety Distance Violation；
- Drivable-boundary Intrusion；
- Tractor/Trailer Swept-envelope Clearance；
- Articulation Angle / Jackknife Events；
- Lane Progress 与任务完成率；
- 加速度、Jerk、横摆和转向舒适性；
- 规划延迟及安全接管次数。

### 9.4 必须完成的消融

| 实验组 | 场景探索 | 优化后端 | 目的 |
|---|---|---|---|
| B0 | 原始 MIND AIME | 原始 Tree-iLQR | 复现基线 |
| B1 | 解耦 AIME（行为保持） | 原始 Tree-iLQR | 验证解耦没有改变基线行为 |
| B2 | 增强 AIME | 原始 Tree-iLQR | 单独验证 AIME 改进 |
| B3 | 固定场景 | 单场景 Dynamic MINCO/L-BFGS | 验证新后端 |
| B4 | 增强 AIME | Tree-Dynamic-MINCO/L-BFGS | 验证整体方案 |
| B5 | 同 B4 | 去除 CVaR/尾部风险 | 验证风险项贡献 |
| B6 | 同 B4 | 去除拓扑感知 merge | 验证拓扑管理贡献 |

对照实验应固定初始状态、地图、预测假设、场景概率、车辆参数、规划时域和评价口径。不能让新方案使用更有利的预测输入而把性能提升归因于优化器。

## 10. 主要风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| 外部预测器不支持条件化重预测 | AIME 只能做浅层/一次性模态展开 | 将递归能力定义为可选接口能力，并标注降级模式 |
| 场景概率校准不可靠 | 期望成本与 CVaR 失真 | 先做概率校准评估，安全关键场景另行保留 |
| 拓扑 merge 错误 | 关键交互模态被合并 | 拓扑签名 + 几何验证 + merge provenance |
| L-BFGS 局部最优 | 复杂场景可能收敛到不理想轨迹 | 多初值、warm-start、变量缩放和独立可行性筛选 |
| L-BFGS 软约束不严格 | 可能产生约束违反 | 增广拉格朗日 + 独立安全验证 + 安全接管 |
| MINCO 与铰接动力学不匹配 | 样条平滑但车辆不可行 | 动力学 rollout/collocation，不假设全局微分平坦 |
| 树规模导致优化延迟 | 无法满足规划周期 | 节点预算、风险覆盖剪枝、分层求解和 warm-start |
| 缺少反馈增益 | 开环轨迹对扰动敏感 | MPC/反馈跟踪与安全过滤层 |
| 车辆参数误差 | 动态可行性结论不可信 | 真实车辆标定、参数区间和鲁棒性测试 |

## 11. 代码层面优先核验与修正项

以下问题来自当前代码静态阅读，建议在 Phase 0/1 中用最小测试复现后修复：

1. **候选为空判断无效**：MINDPlanner.plan 中使用 len(scen_trees) < 0，列表长度不可能小于 0。应改为显式空列表判断，并对 traj_trees 为空、best_traj_idx 未赋值增加安全处理。
2. **max-depth 终止语义需要核验**：decide_branch 在达到 max_depth 时设置 terminate_flag，但 get_end_set 只收集 end_flag 节点。应明确深度上限节点是否应该作为合法终端叶节点输出，避免分支被静默丢弃或最终无 end node。
3. **merge 概率质量未累加**：prune_merge 合并相似候选时只保留代表项，没有把被合并模态的概率累加到代表项。修复后应加入概率质量守恒测试。
4. **分支触发常数硬编码**：协方差增长倍数和偶数采样检查不应散落在代码中，应进入配置并纳入 benchmark。
5. **树规模与运行时间缺少硬预算**：max_depth 不能单独约束宽度，应增加最大节点/叶节点数及耗时预算。
6. **预测输出语义耦合**：当前 AIME 直接依赖特定网络输出 tensor tuple 和固定数据字段，应由 adapter 转成标准 PredictionResult。
7. **车辆模型不适用半挂**：当前 6 维运动学模型和 2.5 m 轴距仅作为原始基线保留，不可直接用于目标卡车。
8. **候选评价缺少完整概率风险语义**：当前 evaluate_traj_tree 对轨迹树节点做简单均值，建议在统一场景树优化中改为概率加权和尾部风险评价。

## 12. 开发优先级与最终建议

按风险和依赖关系，建议顺序为：

1. **先冻结原始行为基线**：确保后续改动可以与原始 AIME + Tree-iLQR 做同输入对照。
2. **先解耦 AIME，不先换优化器**：将预测器作为外部输入，建立稳定的场景树接口。
3. **修复概率与拓扑管理**：概率质量守恒、安全关键模态保留和分支预算是后续多场景优化的前提。
4. **独立实现单场景 Dynamic MINCO + L-BFGS**：先证明轨迹参数化、梯度和动力学可行性，不同时引入树结构。
5. **再做 Tree-Dynamic-MINCO**：实现共享前缀、条件化后缀和多场景风险优化。
6. **最后接入真实半挂动力学和整车安全几何**：通过独立 rollout 与 swept-envelope 检查后，才进入闭环集成。

### 最终架构判断

- AIME 值得从 MIND 中抽取，作为预测器无关的交互模态探索模块；
- MIND 原始预测网络不是本项目的开发目标；
- Tree-iLQR 的核心价值是树形反馈优化，不能简单等同于轨迹平滑优化；
- MIGHTY 的 L-BFGS 值得作为数值优化后端参考，但其完整求解器不能直接替代 MIND 的 Tree-iLQR；
- 对半挂卡车，推荐以 Dynamic MINCO/状态控制样条为参数化，以 L-BFGS 为数值优化器，以显式共享变量构造 Tree-Dynamic-MINCO；
- L-BFGS 轨迹优化必须与滚动重规划、反馈控制和独立安全验证结合。

**建议将本仓库的演进目标定义为：面向多交通参与者交互的预测器无关 AIME 场景探索与树形动态轨迹优化框架，而不是 MIND 预测网络的二次开发。**

---

## 13. 参考资料与代码入口

### MIND

- [MIND paper (arXiv:2408.13742)](https://arxiv.org/abs/2408.13742)
- [MIND README](https://github.com/feiyushaw/MIND/blob/main/README.md)
- [MINDPlanner](https://github.com/feiyushaw/MIND/blob/main/planners/mind/planner.py)
- [ScenarioTreeGenerator / AIME](https://github.com/feiyushaw/MIND/blob/main/planners/mind/scenario_tree.py)
- [TrajectoryTreeOptimizer](https://github.com/feiyushaw/MIND/blob/main/planners/mind/trajectory_tree.py)
- [Tree-iLQR solver](https://github.com/feiyushaw/MIND/blob/main/planners/ilqr/solver.py)
- [Dynamics abstraction](https://github.com/feiyushaw/MIND/blob/main/planners/ilqr/dynamics.py)
- [Cost abstraction](https://github.com/feiyushaw/MIND/blob/main/planners/ilqr/cost.py)

### MIGHTY / L-BFGS

- [Claude-Samson/mighty](https://github.com/Claude-Samson/mighty)
- [MIT ACL MIGHTY upstream](https://github.com/mit-acl/mighty)
- [MIGHTY L-BFGS solver header](https://github.com/Claude-Samson/mighty/blob/main/include/mighty/lbfgs_solver.hpp)
- [MIGHTY objective and gradient implementation](https://github.com/Claude-Samson/mighty/blob/main/src/mighty/lbfgs_solver.cpp)
- [MIGHTY optimize entry](https://github.com/Claude-Samson/mighty/blob/main/src/mighty/lbfgs_solver.cpp#L2895-L2911)

### License note

当前 MIND 仓库声明 GPL-3.0；MIGHTY 仓库声明 BSD 3-Clause。若后续复制或改造 MIGHTY 源码，应保留 BSD 版权与许可声明，并在发布前核对组合工程及其依赖的许可证义务。仅借鉴算法思想、独立实现接口与目标函数时，也应保留来源引用。
