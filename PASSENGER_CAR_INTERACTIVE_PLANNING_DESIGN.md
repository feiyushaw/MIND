# Passenger-Car Interactive Planning
## AIME 解耦、交互场景树与 MINCO/L-BFGS 规划器详细设计

> **文档类型**：可执行工程设计基线（Engineering Design Specification）  
> **仓库**：https://github.com/feiyushaw/MIND  
> **开发分支**：feat/vehicle-agnostic-aime-planning  
> **设计基线**：分支提交 c335fb8fa3834317aebdc12a43cfd48223c7f2cc  
> **原始算法基线**：MIND AIME + Scenario Tree + Tree-iLQR  
> **第一阶段目标平台**：Passenger Car（乘用车）  
> **核心目标**：Prediction-agnostic AIME + Passenger-car MINCO/L-BFGS + Risk-aware Contingency Planning  
> **状态**：设计规格，尚未代表代码实现、实验通过或实车验证

---

## 0. 本文的效力与范围决策

### 0.1 当前唯一开发目标：乘用车

本分支当前阶段只围绕**乘用车交互规划**开展实现和验证。卡车、半挂、多节铰接车辆不属于本阶段开发范围。

此前的 Vehicle-Agnostic / Passenger-Car + Truck 双平台方案不再作为当前实施依据。本文是本分支唯一有效的详细设计基线。

作出这个收敛不是否定未来的车型扩展，而是避免在 AIME、场景树和新优化器尚未验证前，同时承担多刚体动力学、车辆几何抽象和跨车型验证的额外复杂度。

当前设计只保留必要的软件边界：
- 乘用车参数集中配置，不把轴距、车宽、转向限值散落在算法代码中；
- 预测输入与规划算法解耦；
- 车辆运动学模型与 MINCO/L-BFGS 优化逻辑分开；
- 不建立通用多车型插件系统，不建立多刚体车辆模型框架。

### 0.2 第一阶段要回答的三个核心问题

1. **AIME 是否能比固定时刻展开或简单 top-k 模态枚举，更有效地发现真正会改变 ego 决策的交互未来？**
2. **MINCO + L-BFGS 是否能在乘用车动力学和道路约束下，稳定求解连续、平滑且可验证的轨迹？**
3. **将 AIME 场景树与共享前缀/条件化后缀优化结合后，是否能在闭环中优于原始 Tree-iLQR 和单模态规划？**

本阶段的成功标准是回答这三个问题，而不是追求抽象层数量或代码重构规模。

### 0.3 当前明确不做的事情

- 不训练、复现或改进 MIND 原始预测网络；
- 不将 MIND 的预测网络结构、checkpoint 或 tensor tuple 作为新 AIME 的硬依赖；
- 不实现半挂卡车、牵引车—挂车、多节铰接动力学；
- 不实现通用 VehicleModel 插件市场或跨车型配置体系；
- 不直接复制 MIGHTY 的完整求解器代码；
- 不在第一版同时重写原始 Tree-iLQR；
- 不把 L-BFGS 的收敛或软惩罚项下降视为安全通过；
- 不把单次开环轨迹优化宣称为反馈策略或完整 contingency policy。

### 0.4 核心技术决策

| 问题 | 当前决策 |
|---|---|
| 交互探索 | 抽取并增强 MIND AIME |
| 预测网络 | 外部输入；通过 PredictionProvider 解耦 |
| 预测模式语义 | 优先使用 joint scene hypotheses，保留参与者间相关性 |
| 场景组织 | 概率可审计的 Scenario Tree |
| 第一版车辆模型 | Extended Kinematic Bicycle |
| 第一版轨迹参数化 | Passenger-car Path-Time MINCO |
| 数值优化 | L-BFGS 接口；优先用现有 SciPy 的 L-BFGS-B 完成原型 |
| 自动微分 | 优先使用现有 PyTorch double precision 或解析梯度 |
| 多场景优化 | Tree-MINCO：共享前缀 + 分支后缀 |
| 风险目标 | 期望成本 + 可配置 CVaR |
| 安全门禁 | 独立 SafetyVerifier |
| 原始算法 | 保留 AIME + Tree-iLQR 作为 baseline |
| 闭环执行 | Receding-horizon replanning + 现有车辆跟踪接口 |

---

## 1. 当前仓库基线与代码现状

本节用于明确新开发代码与原始 MIND 的关系。以下是对分支源码的静态阅读结论，不代表已经在当前环境执行了完整仿真。

### 1.1 当前主要代码入口

| 文件 | 当前职责 | 新开发中的处理 |
|---|---|---|
| planners/mind/planner.py | MINDPlanner，加载网络、生成场景树、调用轨迹树优化、选择控制 | 保留为 legacy baseline |
| planners/mind/scenario_tree.py | ScenarioTreeGenerator、AIME 分支、预测、剪枝和合并 | 抽取算法思想到新模块，逐步解耦 |
| planners/mind/trajectory_tree.py | 场景树转轨迹代价树，调用 Tree-iLQR | 保留为旧后端和对照组 |
| planners/ilqr/solver.py | iLQR 前向 rollout、反向递推、正则化和线搜索 | 第一阶段不修改 |
| planners/ilqr/dynamics.py | Theano 自动微分动力学 | 只供 legacy iLQR 使用 |
| planners/ilqr/cost.py | 普通 Cost 和 TreeCost | 只供 legacy iLQR 使用 |
| planners/ilqr/potential.py | 状态、控制、约束和势场 | 可作为代价语义参考，不直接耦合新后端 |
| planners/basic/tree.py | 原始树结构 | 可参考；新 ScenarioTree 应有明确概率语义 |
| agent.py | CustomizedAgent、规划触发、车辆状态与控制接口 | 通过 adapter 接入新规划器 |
| simulator.py | Argoverse 2 场景回放与闭环仿真 | 第一阶段继续复用 |
| planners/mind/configs/planning/demo_1.py | AIME 与 Tree-iLQR 参数 | 作为 baseline 配置，不直接承载新配置 |
| requirements.txt | 当前 Python 依赖 | 优先复用已有 NumPy / SciPy / PyTorch |

### 1.2 当前 MINDPlanner 的关键行为

当前 MINDPlanner 在构造时直接：

1. 读取 JSON planner config；
2. 加载 network config；
3. 实例化预测网络并加载 checkpoint；
4. 创建 ScenarioTreeGenerator；
5. 创建 TrajectoryTreeOptimizer。

plan() 的主要顺序为：

1. reset ScenarioTreeGenerator；
2. 重采样目标车道；
3. 调用 branch_aime()；
4. 对返回的场景树逐棵调用 get_traj_tree()；
5. 对候选轨迹树调用 evaluate_traj_tree()；
6. 选择最低成本轨迹树；
7. 读取根节点的第一个子节点控制量作为本周期输出。

新规划器不得继续沿用“planner 构造时必须加载某个预测网络”的架构。

### 1.3 当前 AIME 的实际流程

当前 ScenarioTreeGenerator 的核心流程：

1. process_data() 将 ego、其他参与者历史和地图组织为预测输入；
2. init_scenario_tree() 创建 root；
3. predict_scenes() 调用网络生成预测；
4. prune_merge() 执行概率剪枝、目标车道相关性剪枝和交互拓扑合并；
5. create_nodes() 创建场景节点；
6. decide_branch() 决定哪些叶节点需要重新预测；
7. update_obser() 更新分支条件历史；
8. get_branch_time() 根据协方差变化确定下一次分支时刻；
9. 重复直到所有叶节点终止；
10. get_scenario_tree() 导出场景树。

AIME 值得保留的是“按交互模态变化自适应展开条件未来”的机制，不是它当前对某个网络输入格式的依赖。

### 1.4 当前 AIME 的重要实现细节

当前 prune_merge()：

- 从网络输出中读取分类概率、轨迹回归和辅助速度；
- 将局部坐标系预测转换回全局坐标系；
- 使用 parent_prob × scene_prob 计算场景联合概率；
- 使用 0.001 作为固定低概率剪枝阈值；
- 使用 ego 预测位置到目标车道的距离进行相关性剪枝；
- 计算 ego 与其他参与者相对向量的累计角度变化；
- 使用约 π/6 的拓扑变化阈值合并相似模态。

当前 get_branch_time()：

- 使用协方差增长倍数 9；
- 只检查偶数预测时间步；
- 第一次分支时对比较时刻做特殊偏移；
- 在发现增长超过阈值的位置截断当前预测片段。

这些阈值是原始实现参数，不是已证明适合所有交通交互的普适阈值。

### 1.5 当前 Tree-iLQR 的实际建模

当前 TrajectoryTreeOptimizer：

- 状态维度由 config 设置为 6；
- 控制维度由 config 设置为 2；
- 时间步长 dt = 0.2 s；
- 在 _get_dynamic_model() 中将 wheelbase 固定为 2.5 m；
- 使用离散运动学自行车模型；
- 状态排列为 [x, y, v, heading, acceleration, steering]；
- 控制排列为 [jerk, steering_rate]；
- 通过 Theano AutoDiffDynamics 计算一阶动力学导数；
- 将 ScenarioTree 转成带有 StatePotential、ControlPotential、StateConstraint 和 PotentialField 的 TreeCost；
- 使用 Tree-iLQR 优化控制序列。

当前 demo 配置中的速度上界为 8 m/s、转向角边界为 ±0.2 rad 等。这些只是原 demo 配置，不能当作新乘用车模型的通用物理参数。

### 1.6 当前闭环频率

当前 CustomizedAgent 的规划频率为 10 Hz，Simulator 的仿真步长为 0.02 s。

新规划器第一阶段应优先兼容这一运行节奏：
- 仿真/状态更新仍由现有 simulator 驱动；
- 规划器以可配置频率更新；
- 先保证每次规划有明确的成功/失败状态；
- 后续通过 P50/P95/P99 评估是否达到实时预算。

不要在尚未测量时承诺新 L-BFGS 后端已经满足 10 Hz。

### 1.7 已知问题与迁移时必须处理的事项

| ID | 位置 | 问题 | 处理要求 |
|---|---|---|---|
| LEG-01 | MINDPlanner.plan() | 使用 len(scen_trees) < 0 判断空列表，该条件永远不成立 | 改为显式空判断，并覆盖空树、空轨迹树 |
| LEG-02 | ScenarioTreeGenerator.decide_branch() | max_depth 时设置 terminate_flag，但 get_end_set() 只收集 end_flag | 统一 terminal 状态和终止原因 |
| LEG-03 | ScenarioTreeGenerator.prune_merge() | 相似模态合并后未累加被合并模态的概率质量 | 增加概率质量守恒 |
| LEG-04 | ScenarioTreeGenerator.prune_merge() | 目标车道距离剪枝可能删除合理防御性模态 | 降级为可配置相关性信号，不得单独删除安全关键模态 |
| LEG-05 | ScenarioTreeGenerator.get_branch_time() | 协方差增长倍数和偶数步检查硬编码 | 移入配置并加入触发原因日志 |
| LEG-06 | AIME | 对零外部参与者、空模态、NaN/Inf 预测缺少明确契约 | 增加边界测试和确定性终止 |
| LEG-07 | MINDPlanner.plan() | best_traj_idx 可能保持 None，后续索引会失败 | 定义 no_candidate / infeasible / timeout 结果 |
| LEG-08 | TrajectoryTreeOptimizer | wheelbase 硬编码 2.5 m | 新车模型从配置读取 |
| LEG-09 | TrajectoryTreeOptimizer | 目标、约束、障碍物势场的概率加权语义需要审计 | 形成独立成本复算测试 |
| LEG-10 | Legacy planner | 逐棵场景树优化后再按简化成本选择 | 新 Tree-MINCO 采用统一场景树问题，保留旧方式对照 |

---

## 2. 总体架构

### 2.1 新旧实现并行，不直接覆盖

新代码放在独立的 planners/interactive_car/ 包中。原始 planners/mind/ 和 planners/ilqr/ 保持可运行，不在第一阶段做大规模移动或重构。

~~~text
MIND/
├── planners/
│   ├── mind/                       # 原始 MIND，baseline only
│   ├── ilqr/                       # 原始 Tree-iLQR，baseline only
│   └── interactive_car/            # 新乘用车交互规划实现
│       ├── __init__.py
│       ├── planner.py
│       ├── types.py
│       ├── prediction/
│       │   ├── base.py
│       │   ├── mock_provider.py
│       │   └── adapters/
│       │       └── argo2_observation.py
│       ├── aime/
│       │   ├── explorer.py
│       │   ├── branch_policy.py
│       │   ├── topology.py
│       │   ├── pruning.py
│       │   └── probability.py
│       ├── scenario/
│       │   ├── tree.py
│       │   ├── node.py
│       │   └── serialization.py
│       ├── vehicle/
│       │   ├── passenger_car.py
│       │   ├── bicycle_model.py
│       │   ├── geometry.py
│       │   └── constraints.py
│       ├── trajectory/
│       │   ├── minco/
│       │   │   ├── polynomial.py
│       │   │   ├── path_time_minco.py
│       │   │   └── time_allocation.py
│       │   ├── tree_problem.py
│       │   └── warm_start.py
│       ├── optimization/
│       │   ├── base.py
│       │   ├── lbfgs_backend.py
│       │   ├── objective.py
│       │   ├── constraints.py
│       │   └── diagnostics.py
│       ├── safety/
│       │   ├── verifier.py
│       │   ├── collision.py
│       │   ├── road_boundary.py
│       │   └── risk_metrics.py
│       └── execution/
│           ├── receding_horizon.py
│           └── fallback.py
├── configs/
│   └── interactive_car/
│       ├── planner.json
│       ├── aime.json
│       ├── vehicle.json
│       └── optimizer.json
├── tests/
│   └── interactive_car/
│       ├── prediction/
│       ├── aime/
│       ├── scenario/
│       ├── vehicle/
│       ├── minco/
│       ├── optimization/
│       ├── safety/
│       └── integration/
└── docs/
    └── ...
~~~

以上是目标目录结构。允许按实现需要微调文件拆分，但模块职责和依赖方向不能反转。

### 2.2 依赖方向

~~~text
Observation / Map / Route
          |
          v
   PredictionProvider
          |
          v
 Joint Interaction Hypotheses
          |
          v
   AIME / ScenarioTree
          |
          +--------------------+
          |                    |
          v                    v
   PassengerCarModel     Branch/Topology
          |                    |
          +---------+----------+
                    |
                    v
           Tree Planning Problem
                    |
                    v
           MINCO Parameterization
                    |
                    v
              L-BFGS Backend
                    |
                    v
            Candidate Trajectory
                    |
                    v
             SafetyVerifier
                    |
          +---------+----------+
          |                    |
          v                    v
       Execute             Fallback
          |
          v
 Receding-horizon replanning
~~~

约束：
- AIME 不 import network implementation；
- AIME 不 import MINCO 或 L-BFGS；
- MINCO 不直接依赖 Argoverse 2 数据结构；
- L-BFGS 不知道场景树如何生成，只接收标准 OptimizationProblem；
- SafetyVerifier 不复用优化器内部的软惩罚值作为安全结论；
- Legacy planner 通过独立 adapter 接入，不反向污染新核心模块。

### 2.3 最小化抽象原则

第一阶段只需要：
- 一个 PredictionProvider 协议；
- 一个 joint interaction hypothesis 数据结构；
- 一个 ScenarioTree；
- 一个 PassengerCarModel；
- 一个 PassengerCarGeometry；
- 一个 MINCO 参数化；
- 一个 L-BFGS backend；
- 一个 SafetyVerifier。

暂时不需要：
- 通用车辆插件注册中心；
- 多刚体 footprint 抽象；
- 多车型状态空间工厂；
- 通用动力学 DSL；
- 复杂分布式推理服务；
- 数据库或在线模型注册服务。

---

## 3. 数据契约

所有新模块首先统一输入输出。时间单位为秒，距离为米，速度为 m/s，角度为 rad，坐标使用同一个显式声明的局部笛卡尔坐标系。

### 3.1 ObservationFrame

建议字段：

~~~python
@dataclass
class EgoObservation:
    timestamp: float
    x: float
    y: float
    heading: float
    speed: float
    acceleration: float
    steering_angle: float

@dataclass
class ActorObservation:
    actor_id: str
    actor_type: str
    timestamp: float
    x: float
    y: float
    heading: float
    vx: float
    vy: float
    length: float | None
    width: float | None
    is_valid: bool

@dataclass
class ObservationFrame:
    timestamp: float
    coordinate_frame: str
    ego: EgoObservation
    actors: list[ActorObservation]
    route_polyline: np.ndarray
    drivable_area: object | None
    source_id: str
~~~

要求：
- 每个参与者使用稳定 actor_id；
- 无效观测不能伪装成零速度有效观测；
- 参与者缺失、遮挡和离开视野需要显式状态；
- route_polyline 的坐标系必须与 ego/actors 一致；
- 不能将 Argoverse 2 Track 或 ObjectState 直接传进 AIME 核心。

### 3.2 PredictionRequest

~~~python
@dataclass
class PredictionRequest:
    observation: ObservationFrame
    branch_context_id: str | None
    conditioned_history: object | None
    horizon_s: float
    sample_period_s: float
    coordinate_frame: str
    request_id: str
~~~

PredictionProvider 可以是用户自己的神经网络、贝叶斯推断模块、运动学预测器或其融合。当前任务不实现任何预测网络。

### 3.3 JointInteractionHypothesis

必须优先保留 joint scene mode，而不是把每个 actor 的 marginal modes 独立组合。

~~~python
@dataclass
class ActorPredictedTrajectory:
    actor_id: str
    timestamps: np.ndarray       # [T]
    positions: np.ndarray        # [T, 2]
    headings: np.ndarray | None  # [T]
    velocities: np.ndarray | None  # [T, 2]
    covariance: np.ndarray | None  # [T, 2, 2]
    occupancy: object | None
    shape_length: float | None
    shape_width: float | None

@dataclass
class JointInteractionHypothesis:
    mode_id: str
    conditional_probability: float
    actor_trajectories: dict[str, ActorPredictedTrajectory]
    interaction_tags: set[str]
    topology_hint: object | None
    confidence_semantics: str
    source_id: str
~~~

要求：
- 一个 hypothesis 表达一个联合交互未来；
- 同一 joint mode 中不同 actor 的轨迹相关性必须保留；
- 不得在没有独立性假设依据时，将 actor marginal probability 简单相乘；
- 每个 actor 轨迹必须有明确时间戳；
- covariance 必须声明所描述的状态量和坐标系；
- 如果预测器提供 occupancy 而不是 Gaussian covariance，接口应保留 occupancy，不强行转换成伪协方差；
- 条件概率应在同一个 parent context 下定义。

### 3.4 PredictionBatch

~~~python
@dataclass
class PredictionBatch:
    request_id: str
    parent_context_id: str | None
    hypotheses: list[JointInteractionHypothesis]
    supports_conditioned_prediction: bool
    prediction_latency_ms: float
    provider_name: str
    provider_version: str
~~~

校验：
- hypothesis 列表非空或明确返回 no_prediction；
- 所有概率有限且非负；
- 原始概率和在数值容差内为 1，或明确声明未归一化及归一化规则；
- 时间戳严格递增；
- actor ID 与 observation/context 可关联；
- 预测 horizon 不足时明确标记，不允许静默外推。

### 3.5 PredictionProvider

~~~python
from typing import Protocol

class PredictionProvider(Protocol):
    def predict(self, request: PredictionRequest) -> PredictionBatch:
        ...

    @property
    def supports_conditioned_prediction(self) -> bool:
        ...
~~~

条件化能力：
- 如果 provider 支持条件预测，AIME 可以在分支后携带新的历史上下文重新请求预测；
- 如果 provider 不支持条件预测，只允许执行一次性模态展开或明确标记的 open-loop mode tree；
- 不得把复制同一条预测轨迹伪装成递归条件预测；
- mock provider 用于 AIME 单元测试和算法验证，不用于声称真实预测效果。

### 3.6 ScenarioNode / ScenarioEdge

概率语义必须拆开保存。

~~~python
@dataclass
class ScenarioEdge:
    parent_id: str
    child_id: str
    branch_time_s: float
    conditional_probability: float
    hypothesis_id: str
    topology_signature: str

@dataclass
class ScenarioNode:
    node_id: str
    parent_id: str | None
    joint_probability: float
    timestamp: float
    branch_context_id: str | None
    terminal_reason: str | None
    safety_critical: bool
    merged_from: list[str]
    pruned_probability_mass: float
~~~

强制关系：

\[
P(child)=P(parent)\,P(child\mid parent)
\]

每个 parent 下：
- 保留子节点条件概率之和；
- 被剪枝概率质量；
- 被合并概率质量；
- residual/unknown mass；

必须能够独立复算。禁止通过最后一次无条件归一化掩盖剪枝或合并造成的概率质量变化。

推荐不变量：

\[
\sum_{c\in children(parent)}P(c\mid parent)
+P_{\mathrm{pruned}}(parent)=1
\]

如果存在 residual mass，风险优化必须显式处理它，例如保守风险项或 OTHER 假设；不能简单丢弃后继续声称完整覆盖了原预测分布。

### 3.7 PlannerResult

~~~python
@dataclass
class PlannerResult:
    status: str
    selected_trajectory: object | None
    scenario_tree: object | None
    optimization_report: object | None
    safety_report: object | None
    planning_latency_ms: float
    fallback_reason: str | None
~~~

status 至少包含：
- SUCCESS；
- NO_PREDICTION；
- NO_FEASIBLE_SCENARIO；
- OPTIMIZATION_FAILED；
- OPTIMIZATION_TIMEOUT；
- SAFETY_REJECTED；
- INVALID_INPUT。

任何失败都必须返回明确状态，不允许返回上一次轨迹并伪装成本周期成功。

---

## 4. AIME 交互探索设计

### 4.1 设计目标

AIME 不负责预测，也不负责直接优化 ego 轨迹。它的职责是：

1. 管理多个 joint interaction hypotheses；
2. 判断哪些模态在未来会改变 ego 的可行策略；
3. 选择合适的分支时刻；
4. 对相同交互拓扑的模态执行受控合并；
5. 对低价值模态剪枝，同时记录概率质量；
6. 输出有预算限制、可解释、可复现的 ScenarioTree。

### 4.2 AIME 的处理阶段

~~~text
ObservationFrame
      |
      v
PredictionProvider.predict()
      |
      v
Validate PredictionBatch
      |
      v
Build Joint Hypothesis Set
      |
      v
Interaction Topology Analysis
      |
      v
Safety-critical / Strategy-sensitive Analysis
      |
      v
Prune + Merge + Probability Accounting
      |
      v
Branch-time Decision
      |
      +---- no branch ----> terminal leaf
      |
      +---- branch -------> conditioned PredictionRequest
                               |
                               v
                          next tree depth
~~~

### 4.3 不再只依赖 covariance growth

原始实现主要使用协方差增长倍数触发分支。这会遗漏两类重要情况：

- 预测方差不大，但不同模态代表不同的让行/抢行顺序；
- 协方差增长明显，但不同预测模态不会改变 ego 的规划策略。

新 AIME 采用四类可解释信号：

| 信号 | 说明 | 第一版处理 |
|---|---|---|
| Prediction Uncertainty | covariance、occupancy 扩张、模态熵变化 | 触发辅助条件 |
| Interaction Event | cut-in、merge、yield、crossing、lead braking | 主要触发条件 |
| Safety Risk | TTC、冲突区占用、动态安全距离余量 | 安全关键保留条件 |
| Ego Strategy Sensitivity | 不同模态是否要求不同的 ego 动作/可行走廊 | 核心价值判据 |

不要一开始就训练一个黑盒 BranchScore 网络。第一版使用规则化、可解释的触发逻辑，后续再通过 benchmark 校准。

### 4.4 交互事件定义

第一版至少支持：

- LEAD_BRAKING；
- CUT_IN；
- LANE_CHANGE；
- MERGE；
- YIELD；
- CROSSING_CONFLICT；
- OVERTAKING；
- FOLLOWING；
- MULTI_AGENT_CONFLICT_ORDER_CHANGE。

每个事件应携带：
- actor IDs；
- event time interval；
- conflict region / conflict point；
- topology relation；
- confidence；
- source hypothesis IDs。

事件识别不要求在第一阶段覆盖所有交通行为，但数据结构必须支持增加事件类型。

### 4.5 Topology Signature

建议将场景拓扑签名表达为：

- ego 与 actor 是否存在潜在冲突区；
- 冲突点通过先后顺序；
- ego/actor 前后关系；
- 让行/抢行关系；
- actor 是否切入 ego 当前路径；
- lane/route relation；
- 时间对齐后的轨迹几何差异。

合并条件必须同时满足：
1. 交互拓扑一致；
2. 关键 actor 的轨迹距离和时间差异在阈值内；
3. 不改变冲突点通过顺序；
4. 不改变 ego 需要采取的安全响应；
5. 合并后概率质量可以准确累加。

不同冲突顺序的两个模态即使几何轨迹局部接近，也不能直接合并。

### 4.6 Branch-time Policy

分支时刻不应由单一 covariance ratio 决定。

第一版采用可配置规则：
- 如果不同模态在冲突点通过顺序上开始分化，且分化会影响 ego 策略，则在分化信息可用的最早时刻分支；
- 如果 cut-in、merge 或 crossing 的时间区间进入 ego 的安全响应窗口，则触发分支；
- 如果预测不确定性增长到影响安全走廊判断，则触发分支；
- 如果低概率模态构成安全关键风险，则保留该模态并允许提前分支；
- 如果不同模态对 ego 的可行走廊和首段控制没有实质影响，可以推迟分支或合并。

推荐输出 BranchDecision：

~~~python
@dataclass
class BranchDecision:
    should_branch: bool
    branch_time_s: float | None
    trigger_reasons: list[str]
    affected_actor_ids: list[str]
    topology_signatures: list[str]
    safety_critical: bool
~~~

触发原因必须写入 debug report，方便事后定位。

### 4.7 概率剪枝与合并

建议执行顺序：

1. 验证输入概率；
2. 按安全关键事件标记候选；
3. 对拓扑等价模态聚类；
4. 合并时对概率求和；
5. 对非安全关键低概率模态执行预算剪枝；
6. 记录被剪枝质量；
7. 若残余质量不可忽略，保留 OTHER/UNKNOWN 风险分支或施加显式保守风险项；
8. 输出概率审计报告。

不能只按 top-k probability 截断。安全关键分支应优先于概率排序。

### 4.8 树规模预算

配置项至少包括：
- max_depth；
- max_total_nodes；
- max_leaf_nodes；
- max_children_per_node；
- min_mode_probability；
- max_pruned_probability_mass；
- max_prediction_calls；
- aime_time_budget_ms。

当达到预算时，必须明确输出：
- BUDGET_TERMINATED；
- MAX_DEPTH；
- NO_INTERACTION；
- NO_PREDICTION；
- PREDICTION_HORIZON_REACHED；
- ALL_MODES_MERGED。

不能只设置 terminate_flag 却没有可导出的终端叶节点。

---

## 5. 乘用车动力学与几何

### 5.1 第一版模型：Extended Kinematic Bicycle

第一版只实现乘用车扩展运动学自行车模型。它用于算法开发和闭环仿真，不宣称覆盖所有高速极限操纵和轮胎非线性行为。

状态：

\[
x=[p_x,p_y,v,\psi,a,\delta]^T
\]

控制：

\[
u=[j,\omega_{\delta}]^T
\]

其中：
- p_x, p_y：后轴中心或统一选定的车辆参考点位置；
- v：纵向速度；
- ψ：航向角；
- a：纵向加速度；
- δ：前轮等效转向角；
- j：纵向 jerk；
- δ_dot：转向角速度。

连续动力学：

\[
\dot p_x=v\cos\psi
\]

\[
\dot p_y=v\sin\psi
\]

\[
\dot v=a
\]

\[
\dot\psi=\frac{v}{L}\tan\delta
\]

\[
\dot a=j
\]

\[
\dot\delta=\omega_{\delta}
\]

注意最后一项中的控制符号在代码中建议命名为 steering_rate，避免与状态 delta 混淆。

### 5.2 离散化

新模型第一版采用 RK4 或经过验证的高阶积分，而不是直接复制 legacy 的 forward Euler。

要求：
- dt 可配置；
- 支持连续动力学和离散 propagate；
- 对角度使用 wrap-aware difference；
- 速度接近零时避免数值奇异；
- 线性化 Jacobian 可解析或自动微分；
- 与独立高精度积分器进行一致性对照。

Legacy 模型仍保留原离散更新方式用于公平复现，不在原始 baseline 上悄悄替换积分器。

### 5.3 车辆参数

所有参数进入 vehicle.json：

~~~json
{
  "model": "extended_kinematic_bicycle",
  "reference_point": "rear_axle",
  "wheelbase_m": 2.7,
  "length_m": 4.7,
  "width_m": 1.9,
  "front_overhang_m": 0.9,
  "rear_overhang_m": 1.1,
  "max_speed_mps": 15.0,
  "max_acceleration_mps2": 2.5,
  "max_deceleration_mps2": 5.0,
  "max_jerk_mps3": 4.0,
  "max_steering_rad": 0.55,
  "max_steering_rate_radps": 0.5,
  "max_lateral_acceleration_mps2": 3.0
}
~~~

以上数值只是配置结构示例，不是已标定的目标车辆参数。正式实验必须记录参数来源、版本和单位。

### 5.4 状态和控制约束

第一版至少考虑：

\[
0\leq v\leq v_{\max}
\]

\[
a_{\min}\leq a\leq a_{\max}
\]

\[
|\delta|\leq\delta_{\max}
\]

\[
|\dot{\delta}|\leq\dot{\delta}_{\max}
\]

\[
|j|\leq j_{\max}
\]

\[
v^2|\kappa|\leq a_{y,\max}
\]

并检查曲率与转向角一致性：

\[
\delta=\arctan(L\kappa)
\]

这些限制进入优化问题和独立验证器。对于 L-BFGS，非线性约束可通过增广拉格朗日或平滑 barrier 处理，但最终仍需独立 verifier 检查最大违反量。

### 5.5 车辆几何

第一版只使用单车身多边形：
- length；
- width；
- front/rear overhang；
- reference point offset；
- 可选的安全膨胀 margin。

车辆局部坐标中的矩形多边形通过位姿变换到世界坐标。

安全检查需要覆盖：
- 静态障碍物；
- 动态参与者预测占据；
- 可行驶区域边界；
- 车道边界；
- 路口冲突区域。

不要只检查 ego 参考点到障碍物中心的距离。

### 5.6 Dynamic Bicycle 的位置

Dynamic Bicycle 不属于第一阶段 MVP，但应作为乘用车后续增强项：

- 当速度较高、横向速度和横摆动态不可忽略时再引入；
- 使用 vx、vy、yaw_rate、steering 等状态；
- 纳入轮胎侧偏刚度、质量、质心位置和横摆惯量；
- 通过同一组场景比较 Kinematic Bicycle 与 Dynamic Bicycle 的差异；
- 不得仅因为模型复杂就默认它更准确，必须用车辆参数和数据验证。

---

## 6. MINCO 轨迹参数化

### 6.1 设计选择

MIGHTY 的价值在于展示了将连续轨迹参数化与 L-BFGS 目标—梯度优化结合的工程路线，但不能将其无人机或地面机器人模型直接搬入本项目。

本项目第一版采用乘用车 Path-Time MINCO：
- 几何路径与时间进度分开表达；
- 轨迹在连续时间上可微；
- 通过路径曲率和时间律计算速度、加速度、转向角及转向速率；
- 场景树分支通过共享前缀参数实现；
- 独立 BicycleModel rollout 验证动力学一致性。

### 6.2 路径和时间律

用连续几何路径 p(s) 表示空间轨迹：

\[
p(s)=[x(s),y(s)]^T,\quad s\in[0,1]
\]

用单调时间律 s(t) 表示沿路径的进度：

\[
s(0)=0,\quad s(T)=1,\quad \dot{s}(t)\geq0
\]

最终轨迹：

\[
p(t)=p(s(t))
\]

这种表达的一个好处是：车辆可以在路径上停车，路径切向仍然定义车辆航向，不需要在速度为零时直接用 p_dot 计算 heading。

### 6.3 MINCO 多项式

第一版建议使用分段多项式，并以最小 snap 或经过对照验证的最小 jerk 作为平滑性准则。

若使用 7 次多项式：

\[
p_i(s)=\sum_{k=0}^{7}c_{ik}s^k
\]

目标项可包含：

\[
J_{\mathrm{snap}}=
\int_0^1\left\|p^{(4)}(s)\right\|^2ds
\]

节点处至少保证位置、切向和曲率连续；若要约束转向速率平滑，进一步保证所需高阶导数连续。

MINCO 内层根据端点边界条件和中间约束求解多项式系数；外层 L-BFGS 优化中间点、路径偏移和时间分配变量。

具体采用 minimum-jerk 还是 minimum-snap，必须通过：
- 轨迹连续性；
- 转向角/转向速率连续性；
- 梯度稳定性；
- 优化耗时；
- 闭环舒适性；

进行一次明确的技术选择，不允许同时实现多种参数化后长期没有默认方案。

### 6.4 从路径导出车辆状态

设 p_s、p_ss 为路径对 s 的一阶和二阶导数：

\[
\psi(s)=\operatorname{atan2}(y_s,x_s)
\]

\[
\kappa(s)=
\frac{x_s y_{ss}-y_s x_{ss}}
{(x_s^2+y_s^2)^{3/2}}
\]

\[
v(t)=\|p_s(s)\|\dot{s}(t)
\]

\[
\delta(t)=\arctan(L\kappa(s(t)))
\]

加速度、jerk 和 steering rate 由时间律与路径高阶导数链式计算。

必须对以下情况做数值处理：
- 路径切向范数接近零；
- 路径曲率异常；
- 速度为零或接近零；
- 时间律不单调；
- 过短路径段；
- 端点高阶边界条件不一致。

### 6.5 第一版 MINCO 决策变量

建议先使用：

\[
z=[w_1,\ldots,w_K,\eta_1,\ldots,\eta_M]
\]

其中：
- w_i：中间路径约束点或相对参考线的偏移参数；
- eta_i：时间分配的无约束变量；
- 实际时间段由正值变换得到，确保 duration > 0。

先固定少量分段、固定拓扑和固定障碍物输入，完成单场景优化。不要在第一版同时优化场景树拓扑、分支时刻、路径拓扑和时间分配。

### 6.6 Path-Time MINCO 的边界

Path-Time MINCO 适合以几何路径和速度规划为主的乘用车轨迹优化，但它不自动保证车辆动力学可行。

因此必须通过 BicycleModel 派生状态并执行：
- 转向角；
- 转向速率；
- 纵向加速度；
- jerk；
- 横向加速度；
- 曲率；
- 速度；
- 碰撞与道路边界；

检查。

如果后续 Dynamic Bicycle 的状态约束无法由当前路径参数化可靠表达，再引入 State-Control MINCO 或 Direct Collocation。不要在第一阶段提前建设两套求解器。

---

## 7. L-BFGS 优化后端

### 7.1 为什么不是直接把 MIGHTY 的 solver 替换进来

MIGHTY 的 L-BFGS 与其自身的轨迹变量、样条重构、时间参数化、目标函数和梯度链路紧密耦合。

MIND 当前 iLQR 优化的是树节点上的状态/控制序列。二者的优化变量和问题结构不同。

本项目复用的是：
- L-BFGS 的有限内存拟牛顿优化思想；
- 目标函数与梯度 callback；
- 变量缩放；
- line search；
- 收敛诊断；
- MINCO 参数化与优化器的组合方式。

不直接复制 MIGHTY 的完整 solver，也不引入其无人机动力学和专用约束。

### 7.2 第一版实现选择

当前 requirements.txt 已包含 SciPy 1.10.1 和 PyTorch 2.1.1。第一版优先使用已有依赖：

- SciPy optimize.minimize(method="L-BFGS-B")；
- 目标函数返回 objective 与 gradient；
- gradient 优先采用 PyTorch autograd double precision 或经过验证的解析梯度；
- 有限差分只用于梯度检查，不作为大规模优化的默认梯度实现；
- 通过统一 OptimizerBackend 接口隔离具体求解器。

如果后续需要 MIGHTY 自定义 L-BFGS 的线搜索或内存策略，可以在同一接口下替换实现，不改变上层 MINCO 和 ScenarioTree。

### 7.3 优化问题接口

~~~python
@dataclass
class OptimizationProblem:
    initial_variables: np.ndarray
    objective_and_gradient: object
    bounds: object | None
    constraint_evaluator: object | None
    metadata: dict

@dataclass
class OptimizationResult:
    success: bool
    status: str
    variables: np.ndarray | None
    objective: float
    gradient_norm: float
    iterations: int
    function_evaluations: int
    elapsed_ms: float
    constraint_violation_max: float
    message: str
~~~

OptimizerBackend：

~~~python
class OptimizerBackend:
    def solve(self, problem, warm_start=None) -> OptimizationResult:
        raise NotImplementedError
~~~

### 7.4 目标函数

单场景成本建议拆分为：

\[
J=
w_{\mathrm{ref}}J_{\mathrm{ref}}+
w_{\mathrm{progress}}J_{\mathrm{progress}}+
w_{\mathrm{smooth}}J_{\mathrm{smooth}}+
w_{\mathrm{comfort}}J_{\mathrm{comfort}}+
w_{\mathrm{obs}}J_{\mathrm{obs}}+
w_{\mathrm{lane}}J_{\mathrm{lane}}+
w_{\mathrm{terminal}}J_{\mathrm{terminal}}
\]

具体含义：

| 成本项 | 含义 |
|---|---|
| J_ref | 与参考路线/目标走廊的偏差 |
| J_progress | 沿路线的有效前进和目标速度 |
| J_smooth | snap/jerk 等轨迹平滑性 |
| J_comfort | 纵向加速度、横向加速度、转向速率 |
| J_obs | 与动态参与者及静态障碍的距离代价 |
| J_lane | 车道和可行驶区域边界余量 |
| J_terminal | 终端位置、速度和航向目标 |

每个成本项必须能够单独输出数值，不能只记录一个总 objective。

### 7.5 约束处理

L-BFGS-B 原生支持变量 box bounds，但不直接处理一般非线性不等式约束。

第一版采用：
- box bounds：直接传入 L-BFGS-B；
- 非线性动力学/道路/障碍约束：增广拉格朗日或可微 barrier；
- 独立 SafetyVerifier：检查真实最大约束违反；
- 对不满足硬门槛的轨迹拒绝执行。

优化目标中的 obstacle penalty 不能替代碰撞检测。求解器返回 success 也不能替代 verifier。

### 7.6 梯度验证

必须实现以下测试：

1. 单变量中心差分；
2. 随机方向导数检查；
3. 不同变量尺度下的梯度相对误差；
4. 时间分配变量梯度检查；
5. MINCO 系数对 waypoint 的梯度检查；
6. obstacle cost 梯度检查；
7. 多场景概率权重梯度检查；
8. CVaR 平滑近似梯度检查。

梯度容差应按 double precision、问题尺度和有限差分步长配置，不能把一个固定误差阈值无条件用于所有变量。

### 7.7 数值稳定性与 warm start

必须记录：
- objective；
- gradient norm；
- line-search status；
- iteration count；
- function evaluation count；
- variable min/max；
- constraint violation；
- timeout；
- warm-start source；
- fallback reason。

对轨迹位置、时间、速度、曲率和概率变量做尺度归一化。概率极小值、接近零的速度和路径导数必须有数值保护。

---

## 8. Tree-MINCO：多场景 contingency optimization

### 8.1 为什么需要 Tree-MINCO

只对每个场景独立求解，再从中选择一条轨迹，会导致分支前策略不一致：规划器可能在尚未观测到交互结果之前，就隐含使用了未来场景信息。

Tree-MINCO 的关键是：
- 分支前所有场景共享同一条轨迹和控制；
- 只有到达可观测分支时刻后，才允许使用不同的条件化后缀；
- 分支点状态连续；
- 多场景目标按概率质量计算；
- 关键风险场景不能被期望成本掩盖。

### 8.2 决策变量结构

\[
z=[z_{\mathrm{shared}},z_1^{\mathrm{suffix}},
z_2^{\mathrm{suffix}},\ldots,z_S^{\mathrm{suffix}}]
\]

共享前缀只存一份变量，不能为每个场景复制一份再用大惩罚系数要求它们相等。

对于多层场景树，每个 tree edge 对应一个轨迹段参数块；共享父节点的边由树结构自然复用。

### 8.3 分支点连续性

在分支时刻 t_b，所有子分支必须满足：

\[
p_s(t_b)=p_{\mathrm{shared}}(t_b)
\]

\[
v_s(t_b)=v_{\mathrm{shared}}(t_b)
\]

\[
\psi_s(t_b)=\psi_{\mathrm{shared}}(t_b)
\]

\[
a_s(t_b)=a_{\mathrm{shared}}(t_b)
\]

\[
\delta_s(t_b)=\delta_{\mathrm{shared}}(t_b)
\]

控制连续性根据车辆执行器约束决定；至少不能造成不合理的 jerk 或 steering-rate 跳变。

### 8.4 多场景目标

期望成本：

\[
J_{\mathrm{expected}}=
\sum_{s\in\mathcal S}p_sJ_s
\]

尾部风险：

\[
\operatorname{CVaR}_{\alpha}(R)=
\min_{\eta}\left[
\eta+\frac{1}{1-\alpha}
\sum_s p_s\max(R_s-\eta,0)
\right]
\]

联合目标：

\[
J_{\mathrm{tree}}=
J_{\mathrm{expected}}+
\lambda_{\mathrm{risk}}\operatorname{CVaR}_{\alpha}(R)
\]

其中 R_s 是每个场景的风险损失，不是任意轨迹成本。

实现要求：
- CVaR 的 alpha、权重和风险定义进入配置；
- 对 max 使用可微平滑近似或辅助变量；
- 期望成本和 CVaR 分项报告；
- 场景概率必须使用经过审计的 joint probability；
- residual/unmodeled mass 必须显式处理。

### 8.5 共享前缀成本不能重复累计

对树的每条 edge 按其发生概率累计成本。一个共享前缀只在概率意义上累计一次，不允许按叶节点数量重复加权。

建议通过树形 dynamic programming 或 edge probability accounting 实现，另写独立复算器对随机小树验证。

### 8.6 安全关键场景

期望成本和 CVaR 不能代替逐场景安全约束。

第一版采用：
- 所有保留场景执行碰撞和道路边界验证；
- 安全关键分支必须保留；
- 关键场景发生硬碰撞时，候选不得执行；
- 对被剪枝的 residual mass 施加保守风险处理；
- 规划器必须报告哪些场景参与了优化、哪些场景只参与 verifier。

### 8.7 执行策略

L-BFGS 输出的是条件化轨迹树，不输出 Tree-iLQR 的反馈增益矩阵。

运行时：
1. 当前观测更新后重新构建 AIME tree；
2. 计算 shared prefix；
3. 只执行 shared prefix 的短时控制；
4. 新观测到来后判断实际交互分支；
5. 重新请求条件预测并滚动优化；
6. 如果观测结果与所有保留分支不匹配，触发立即重规划或安全降级。

因此闭环鲁棒性来自 receding-horizon replanning、跟踪控制器和安全过滤，不应声称 L-BFGS 本身提供反馈控制。

---

## 9. SafetyVerifier

### 9.1 独立性原则

SafetyVerifier 必须与优化目标分离：
- 可以共享车辆参数和地图几何；
- 不共享优化器的 soft penalty 数值作为安全结论；
- 使用独立的轨迹采样、车辆 footprint 和障碍物距离检查；
- 输出可复现的最小距离、发生时刻和失败对象。

### 9.2 检查项目

| 类别 | 检查 |
|---|---|
| 动态碰撞 | ego footprint 与 actor predicted occupancy |
| 静态碰撞 | ego footprint 与静态障碍 |
| 道路边界 | footprint 是否越出 drivable area |
| 车道边界 | 车身是否侵入不可行驶区域 |
| TTC | 关键交互对象的碰撞时间 |
| Dynamic Safety Distance | 纵向/冲突方向安全距离余量 |
| 运动学 | 速度、加速度、曲率、转向角和转向速率 |
| 平滑性 | jerk、横向加速度和 steering-rate |
| 概率覆盖 | 场景概率质量、剪枝质量和安全关键场景保留情况 |

### 9.3 动态安全距离

纵向跟驰场景可采用制动距离差构造动态安全距离，例如：

\[
d_{\mathrm{safe}}=
d_0+
\max\left(
0,\,
v_e\tau+\frac{v_e^2}{2b_e}
-\frac{v_l^2}{2b_l}
\right)
+m_{\mathrm{uncertainty}}
\]

其中：
- v_e：ego 速度；
- v_l：前车速度；
- tau：反应/系统延迟；
- b_e、b_l：采用的保守制动减速度；
- d_0：静态余量；
- m_uncertainty：预测不确定性余量。

该式是纵向跟驰的基础形式，不直接覆盖横穿、交叉口和侧向切入。其他交互应通过冲突区占用、TTC 和二维 footprint clearance 评价。

所有制动参数和余量都必须配置化，且与车辆能力和道路条件一致。

### 9.4 连续时间检查

规划轨迹节点较稀疏时，仅检查节点会漏掉节点之间的碰撞。

建议：
- 按空间位移和航向变化自适应插值；
- 在高速或曲率变化快的位置加密；
- 对动态参与者轨迹做时间对齐；
- 记录 verifier 的时间分辨率和误差边界；
- 不将离散采样检查描述成严格连续时间碰撞证明。

### 9.5 SafetyReport

~~~python
@dataclass
class SafetyReport:
    accepted: bool
    scenario_results: dict
    min_obstacle_clearance_m: float
    min_lane_clearance_m: float
    min_ttc_s: float | None
    min_dynamic_safety_margin_m: float
    max_speed_violation: float
    max_acceleration_violation: float
    max_steering_violation: float
    max_lateral_acceleration_violation: float
    failure_reasons: list[str]
~~~

---

## 10. 闭环集成与运行流程

### 10.1 新规划器入口

新增 InteractiveCarPlanner，不直接替换 MINDPlanner。

建议入口：

~~~python
class InteractiveCarPlanner:
    def __init__(self, config, prediction_provider):
        ...

    def reset(self):
        ...

    def update_observation(self, observation):
        ...

    def plan(self, observation) -> PlannerResult:
        ...
~~~

### 10.2 与现有 agent.py 的集成

新增 adapter 将：
- AgentObservation；
- ego state；
- LocalSemanticMap；
- target lane；
- target velocity；

转换为 ObservationFrame。

新 planner 输出 PlannerResult 后，adapter 将短时控制或轨迹参考交给现有车辆执行接口。

第一阶段不修改原始 CustomizedAgent 的行为；可增加配置开关选择 legacy MINDPlanner 或 InteractiveCarPlanner。

### 10.3 运行流程

~~~text
New Observation
      |
      v
PredictionProvider
      |
      v
AIME ScenarioTree
      |
      v
Passenger-car capability / branch evaluation
      |
      v
Tree-MINCO problem
      |
      v
L-BFGS optimization
      |
      v
Independent SafetyVerifier
      |
      +---- accepted ----> execute short prefix
      |
      +---- rejected ----> replan / fallback
      |
      v
Next observation and replanning
~~~

### 10.4 Warm Start

warm start 优先级：
1. 上一周期仍有效的轨迹；
2. 上一周期 shared prefix 与对应 branch suffix；
3. 当前目标车道的参考轨迹；
4. 简单运动学 rollout。

warm start 必须在新观测后重新检查碰撞、时间对齐和边界条件。不能无条件复用上一周期轨迹。

### 10.5 Fallback

至少定义：
- prediction invalid；
- AIME empty tree；
- optimizer timeout；
- optimizer numerical failure；
- no feasible candidate；
- verifier rejection；
- branch mismatch。

fallback 应由现有车辆执行/安全策略定义，不在规划算法内部随意输出未经验证的制动或转向值。

---

## 11. 配置设计

建议将配置分成 planner、AIME、vehicle、optimizer、safety 五部分。

### 11.1 planner.json

~~~json
{
  "planner_type": "interactive_car",
  "planning_rate_hz": 10.0,
  "planning_horizon_s": 8.0,
  "sample_period_s": 0.2,
  "prediction_provider": "external",
  "aime_config": "configs/interactive_car/aime.json",
  "vehicle_config": "configs/interactive_car/vehicle.json",
  "optimizer_config": "configs/interactive_car/optimizer.json",
  "enable_safety_verifier": true,
  "enable_tree_optimization": false,
  "fallback_policy": "configured_safe_stop"
}
~~~

第一阶段 enable_tree_optimization=false，先验证单场景 MINCO/L-BFGS；通过门禁后再启用 Tree-MINCO。

### 11.2 aime.json

~~~json
{
  "max_depth": 4,
  "max_total_nodes": 64,
  "max_leaf_nodes": 24,
  "max_children_per_node": 5,
  "min_mode_probability": 0.01,
  "max_pruned_probability_mass": 0.05,
  "branch_on_topology_change": true,
  "branch_on_conflict_event": true,
  "branch_on_uncertainty_growth": true,
  "preserve_safety_critical_modes": true,
  "merge_topology_equivalent_modes": true,
  "time_budget_ms": 20.0
}
~~~

这些值是初始开发配置示例，需要通过场景集和运行时数据校准，不是论文复现参数或已验证最优值。

### 11.3 optimizer.json

~~~json
{
  "backend": "scipy_lbfgsb",
  "max_iterations": 200,
  "gradient_tolerance": 1e-6,
  "function_tolerance": 1e-9,
  "max_time_ms": 60.0,
  "use_autodiff": true,
  "variable_scaling": true,
  "use_augmented_lagrangian": true,
  "risk": {
    "use_cvar": false,
    "alpha": 0.95,
    "weight": 0.0
  },
  "warm_start": true
}
~~~

初始 max_time_ms 仅用于接口和测试示例。真实周期预算要根据本地 CPU/GPU、树规模和闭环频率实测后设定。

---

## 12. 分阶段开发计划与验收门禁

开发遵循小步提交。每一阶段只改变一个主要技术变量，并保留可回退的 baseline。

### Phase 0 — Legacy Baseline Freeze

**目标**：得到原始 MIND 可比较的行为基线。

任务：
- 固定本分支原始 MIND commit；
- 检查数据、checkpoint 和 Argoverse 2 场景依赖；
- 复现 README 的闭环 demo；
- 导出固定场景的预测、AIME 树、轨迹树和控制序列；
- 记录树深度、节点数、叶节点数、分支时刻和运行时间；
- 对 MINDPlanner 的空候选与终止逻辑建立 bug reproduction tests；
- 原始代码只修复影响测试运行的最小问题，修复前后分别留存结果。

验收：
- 至少有一组固定场景可重复运行；
- baseline 版本和配置可追溯；
- 失败时能够区分环境缺失与算法失败；
- 不修改原始预测网络训练代码。

交付：
- baseline config；
- baseline output；
- baseline run notes；
- regression fixtures。

### Phase 1 — Prediction Contract

**目标**：把 AIME 输入从具体网络 tensor 解耦。

任务：
- 新增 ObservationFrame；
- 新增 PredictionRequest；
- 新增 JointInteractionHypothesis；
- 新增 PredictionBatch；
- 新增 PredictionProvider Protocol；
- 新增 DeterministicMockProvider；
- 新增 Argoverse 2 observation adapter；
- 原始 MIND 网络如需用于 legacy 对照，只通过单独 adapter 提供输入，不能进入 AIME core。

测试：
- 单 actor；
- 多 actor；
- 多 joint modes；
- 零外部参与者；
- 缺失 actor；
- 非单调 timestamp；
- NaN/Inf；
- 概率和不为 1；
- prediction horizon 不足；
- 不支持 conditioned prediction。

验收：
- AIME 新模块不 import 原始 network 类；
- mock provider 可生成合法预测；
- 所有输入语义可验证；
- 原始网络是否存在不影响 AIME 单元测试。

### Phase 2 — AIME Extraction / Behavior Parity

**目标**：先把原始 AIME 从 ScenarioTreeGenerator 中抽取出来，暂不引入新的分支策略。

任务：
- 新增 ScenarioTree；
- 新增 AIMEExplorer；
- 将预测调用改为 PredictionProvider；
- 将原始概率剪枝、拓扑合并和 covariance branch rule 封装成 legacy-compatible policy；
- 保留 legacy behavior 配置；
- 将树导出格式标准化；
- 新旧 AIME 使用同一 PredictionBatch 做对照。

验收：
- 固定输入下，新旧树的主要拓扑和分支时刻在预期容差内一致；
- 节点概率可以逐层复算；
- 预测网络完全不属于 AIME core；
- 所有 leaf 有 terminal_reason；
- 空树不会导致 planner 崩溃。

### Phase 3 — AIME Correctness

**目标**：修复概率、终止和拓扑合并的正确性问题。

任务：
- merge probability aggregation；
- pruned probability accounting；
- residual probability mass；
- terminal reason；
- max-depth handling；
- empty hypothesis handling；
- no-exo-agent handling；
- stable topology signature；
- node/leaf/time budgets；
- target-lane pruning 降级为软相关性。

测试：
- 两个等价模态合并后概率求和；
- 两个不同通过顺序的模态不能合并；
- prune 前后 retained + pruned mass 守恒；
- max_depth 节点能作为有效终端节点导出；
- 零外部参与者能产生合法单叶树；
- 所有候选被剪枝时返回明确状态；
- 达到时间预算时输出可审计终止原因。

验收：
- 概率质量误差在配置容差内；
- 没有无终止原因的叶节点；
- 不存在空列表索引异常；
- 预算触发行为确定且可复现。

### Phase 4 — Passenger-Car Model and Safety Geometry

**目标**：建立新规划器使用的乘用车动力学和几何基线。

任务：
- 新增 Extended Kinematic Bicycle；
- 新增车辆参数配置；
- 实现 RK4 propagate；
- 实现 linearize；
- 实现状态/控制约束；
- 新增单车矩形 footprint；
- 新增动态参与者碰撞检测；
- 新增 drivable-area / lane-boundary verifier；
- 新增 TTC 与 dynamic safety distance；
- 建立独立 rollout 测试。

验收：
- 直线、恒定曲率、加减速和转向测试通过；
- Jacobian 通过方向导数检查；
- 单位和坐标系一致；
- footprint 变换正确；
- verifier 能识别节点间碰撞；
- 车辆参数全部来自配置；
- legacy 的 wheelbase=2.5 不再进入新模型。

### Phase 5 — Interaction-aware AIME

**目标**：从 covariance-driven branching 升级到 interaction-driven branching。

任务：
- 新增 interaction event detection；
- 新增 conflict point / conflict zone 表达；
- 新增 topology signature；
- 新增 ego strategy sensitivity evaluator；
- 新增 safety-critical branch preservation；
- 增加 branch timing reason；
- 通过 car model 与 safety geometry 评价不同模态是否改变 ego 可行策略。

验收：
- 同一预测输入中，不同通过顺序能产生不同 topology；
- 关键 cut-in / yield / crossing 分支不会被低概率直接剪掉；
- 分支时刻能说明触发原因；
- AIME 不因不相关 covariance 增长产生大量无效分支；
- 树规模和时间预算稳定。

### Phase 6 — Single-scenario MINCO + L-BFGS

**目标**：先证明连续轨迹参数化和数值优化可靠，不引入场景树联合变量。

任务：
- 实现 Path-Time MINCO；
- 实现 polynomial coefficient solver；
- 实现 waypoint / time allocation parameterization；
- 实现 objective terms；
- 实现 SciPy L-BFGS-B adapter；
- 使用 PyTorch autograd 或解析梯度；
- 实现 variable scaling；
- 实现 augmented Lagrangian；
- 实现 gradient checker；
- 实现 independent dynamics rollout；
- 与 legacy iLQR 在相同单场景、相同动力学和成本口径下比较。

测试：
- 直线路径；
- 单次换道；
- 双向避障；
- 静态障碍；
- 单前车急减速；
- 目标速度变化；
- 低速停车；
- 曲率边界；
- 时间段极短；
- 初值差异；
- 优化超时和梯度异常。

验收：
- MINCO 边界条件和连续性正确；
- objective/gradient 通过数值检查；
- 优化结果通过独立车辆 rollout；
- 不满足动力学约束的结果被拒绝；
- 失败状态和 warm-start fallback 明确；
- 对照结果可复算。

### Phase 7 — Tree-MINCO

**目标**：将单场景 MINCO 扩展为多场景 contingency optimization。

任务：
- ScenarioTree 到 tree optimization graph 的映射；
- shared-prefix parameter blocks；
- branch-suffix parameter blocks；
- branch state continuity；
- non-anticipativity；
- expected cost；
- CVaR；
- residual probability risk handling；
- scenario-wise safety verification；
- warm-start tree mapping。

测试：
- 两个分支、同一 branch time；
- 两个分支、不同 branch time；
- 多层分支；
- 同拓扑 merge；
- 概率不均衡；
- 低概率高风险场景；
- branch point state continuity；
- shared prefix exact equality；
- residual mass；
- no-feasible-scenario。

验收：
- 分支前共享变量只有一份；
- 分支点状态连续；
- 概率加权成本独立复算一致；
- CVaR 对尾部风险变化方向正确；
- 逐场景 verifier 不因期望成本低而跳过；
- 运行时间随树规模增长可测量。

### Phase 8 — Closed-loop Integration and Benchmark

**目标**：验证算法在闭环中是否真正改善交互规划。

任务：
- 新增 InteractiveCarPlanner；
- 新增 agent adapter；
- 与 Simulator 配置开关集成；
- 保留 legacy MINDPlanner；
- 增加 planner timeout；
- 增加 safety fallback；
- 增加 planning latency profiler；
- 运行固定场景回归；
- 运行多场景闭环 benchmark；
- 输出结构化报告和可视化。

验收：
- 旧 planner 可继续运行；
- 新 planner 可独立启用/关闭；
- 每次规划有明确状态；
- 无效候选不执行；
- branch mismatch 能触发重规划；
- 统计 P50/P95/P99；
- 对照实验使用相同初始状态和预测输入；
- 关键安全指标有原始证据。

---

## 13. Benchmark 设计

### 13.1 场景类别

第一批乘用车交互场景：

1. Lead vehicle hard braking；
2. Adjacent vehicle cut-in；
3. Lane change with rear-vehicle interaction；
4. Unprotected left turn / crossing conflict；
5. Merge and yield；
6. Multi-agent crossing；
7. Static obstacle avoidance with moving traffic；
8. Stop-and-go following；
9. Lane narrowing / drivable boundary constraint；
10. Prediction mode switch / late observation update。

优先使用现有 Argoverse 2 闭环回放入口，必要时构造 deterministic synthetic interaction fixtures，用于隔离算法行为。

### 13.2 对照组

| ID | 预测输入 | AIME | 优化器 | 目的 |
|---|---|---|---|---|
| B0 | 原始 MIND 输出 | 原始 AIME | Tree-iLQR | 原始算法基线 |
| B1 | 固定 joint hypotheses | 解耦但行为保持 AIME | Tree-iLQR | 验证解耦正确性 |
| B2 | 相同 joint hypotheses | 增强 AIME | Tree-iLQR | 单独验证 AIME |
| B3 | Top-1 hypothesis | 不展开 | Single MINCO/L-BFGS | 单场景优化基线 |
| B4 | 多模态 hypotheses | 固定场景集合 | 独立 MINCO 候选 | 对比场景枚举 |
| B5 | 多模态 hypotheses | AIME tree | Tree-MINCO expected cost | 验证联合树优化 |
| B6 | 多模态 hypotheses | AIME tree | Tree-MINCO + CVaR | 验证尾部风险项 |
| B7 | 多模态 hypotheses | AIME tree without topology merge | Tree-MINCO | 拓扑合并消融 |
| B8 | 多模态 hypotheses | AIME without strategy sensitivity | Tree-MINCO | 分支价值消融 |

B0 需要原始网络及其 checkpoint；如果环境中不可用，则 B0 标记为不可运行，不得用 mock provider 伪称复现了原始 MIND。

B1–B8 使用相同 PredictionBatch，确保预测质量不会混入规划器对比。

### 13.3 AIME 指标

- Joint Mode Coverage；
- Interaction Topology Coverage；
- Safety-critical Branch Recall；
- Branch Timing；
- Merge Precision；
- Merge Recall；
- Probability Mass Conservation Error；
- Pruned Probability Mass；
- Tree Nodes / Leaves / Depth；
- Prediction Calls；
- AIME Latency P50/P95/P99。

### 13.4 优化器指标

- Objective by component；
- Gradient relative error；
- L-BFGS iterations；
- Function evaluations；
- Line-search failures；
- Convergence status；
- Dynamics rollout residual；
- Max constraint violation；
- Branch continuity error；
- Optimization latency P50/P95/P99；
- Warm-start success rate。

### 13.5 闭环指标

- Collision Rate；
- Near-miss Rate；
- Minimum Footprint Clearance；
- TTC distribution；
- Dynamic Safety Distance Violation；
- Drivable-boundary Intrusion；
- Route Progress；
- Task Completion；
- Acceleration / Lateral Acceleration；
- Jerk；
- Steering Rate；
- Replanning Frequency；
- Fallback Rate；
- Planning Timeout Rate。

### 13.6 统计原则

- 相同初始状态；
- 相同地图；
- 相同预测输入；
- 相同预测时间戳和概率；
- 相同车辆参数；
- 相同规划时域；
- 相同 SafetyVerifier；
- 相同闭环执行频率；
- 每个指标保留场景级原始值；
- 同时报告均值、中位数、分位数和失败案例；
- 不只展示成功案例或轨迹截图。

---

## 14. 工程测试规范

### 14.1 测试层级

| 层级 | 目标 | 是否依赖真实预测网络 |
|---|---|---|
| Unit | 数学函数、概率、几何、梯度 | 否 |
| Module | AIME、MINCO、optimizer、verifier | 否 |
| Integration | planner + mock provider + simulator adapter | 否 |
| Legacy Regression | 原始 MIND 对照 | 是，或需标记缺失 |
| Closed-loop Benchmark | 真实/固定预测输入下的闭环行为 | 取决于预测源 |

### 14.2 必须建立的测试

AIME：
- probability validation；
- probability merge；
- prune residual；
- terminal reason；
- topology signature；
- branch-time policy；
- max node budget；
- empty modes；
- no exo actors。

Vehicle：
- bicycle dynamics；
- RK4 convergence；
- Jacobian directional derivative；
- steering limit；
- acceleration limit；
- footprint transform；
- wrap angle。

MINCO：
- polynomial boundary conditions；
- C2/C3 continuity according to selected order；
- time monotonicity；
- positive segment duration；
- path curvature；
- zero-speed behavior；
- waypoint sensitivity；
- gradient check。

Tree-MINCO：
- shared prefix identity；
- branch state continuity；
- probability weighted cost；
- residual mass；
- CVaR；
- multi-level tree；
- branch-time alignment。

Safety：
- static collision；
- dynamic collision；
- crossing conflict；
- boundary intrusion；
- between-node collision；
- TTC；
- dynamic safety distance。

Integration：
- planner success；
- no prediction；
- optimizer timeout；
- invalid gradient；
- safety reject；
- fallback；
- branch mismatch；
- warm-start invalidation。

### 14.3 测试工具

当前 requirements.txt 没有固定 pytest 版本。建议新增开发依赖而不是把测试框架混入 runtime dependencies。

推荐：
- pytest；
- pytest-cov；
- numpy.testing；
- scipy finite difference utilities；
- 固定随机种子；
- JSON fixtures；
- 小规模 deterministic synthetic scenarios。

测试不得依赖在线下载数据或实时网络服务。

---

## 15. 开发规范与提交策略

### 15.1 分支内开发规则

- 本分支是新乘用车交互规划开发分支；
- main 保持不动；
- 原始 planners/mind 和 planners/ilqr 在新模块稳定前保持 baseline；
- 新代码优先放在 planners/interactive_car；
- 不把大规模格式化、目录移动和算法改动混在同一提交；
- 每个 Phase 完成后形成独立 commit；
- 未达到门禁的 Phase 不进入下一阶段。

### 15.2 推荐提交顺序

~~~text
docs: freeze passenger-car interactive planning design
test: add legacy MIND baseline fixtures
feat: add prediction provider contracts
feat: add deterministic mock prediction provider
feat: extract AIME scenario tree core
fix: preserve scenario probability mass
fix: normalize terminal and budget semantics
feat: add passenger-car kinematic bicycle model
feat: add passenger-car geometry and safety verifier
feat: add interaction-aware branch policy
feat: add path-time MINCO parameterization
feat: add L-BFGS optimization backend
feat: add single-scenario MINCO planner
feat: add tree-MINCO shared-prefix optimization
feat: integrate interactive planner into simulator
test: add closed-loop interaction benchmark
~~~

### 15.3 每个提交必须提供

- 变更目的；
- 文件变更清单；
- 算法/接口差异；
- 单元测试结果；
- 集成测试结果；
- 与 baseline 的差异；
- 性能数据；
- 未解决问题；
- 是否满足下一阶段准入条件。

### 15.4 禁止事项

- 不允许无测试地重写 AIME；
- 不允许把预测概率丢失隐藏在归一化里；
- 不允许把不同交互拓扑合并成一个模态；
- 不允许 L-BFGS 返回失败却继续执行；
- 不允许只靠 obstacle penalty 声称无碰撞；
- 不允许把每个场景独立优化后选一条轨迹称为共享前缀 contingency planning；
- 不允许把 L-BFGS 输出称为反馈控制策略；
- 不允许用不同预测输入比较 AIME 和优化器的独立贡献。

---

## 16. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| 外部预测器不支持条件重预测 | 递归 AIME 能力受限 | 明确 one-shot mode，保留 provider capability |
| joint mode 概率未校准 | 期望成本/CVaR 失真 | 概率校准评估，安全关键分支单独保留 |
| AIME 分支过多 | 规划延迟增加 | node/leaf/time budgets |
| topology merge 错误 | 关键交互未来被丢弃 | topology + trajectory + strategy 三重检查 |
| MINCO 局部最优 | 得到次优轨迹 | warm start、多初值、合理变量缩放 |
| 梯度错误 | L-BFGS 收敛异常 | directional derivative tests |
| 非线性约束软化 | 轨迹违反车辆/道路约束 | 独立 verifier 和 fallback |
| Tree-MINCO 变量爆炸 | 求解超时 | 场景预算、分层优化、共享参数 |
| 分支前非预见性错误 | 使用未来信息 | shared variable blocks |
| L-BFGS 缺少反馈增益 | 对扰动敏感 | 高频重规划、跟踪控制、安全过滤 |
| 预测模式切换 | warm start 不再适用 | 重新验证并按 topology 对齐 |
| 只在离线轨迹上表现好 | 闭环效果不成立 | 必须做闭环 benchmark |

---

## 17. 第一周本地开发建议

为避免一开始进入大规模算法重写，建议第一周只完成下列垂直切片。

### Day 1 — Baseline and repository setup

- [ ] checkout 当前开发分支；
- [ ] 检查 Argoverse 2 数据与 checkpoint；
- [ ] 运行一个原始 demo；
- [ ] 保存配置、日志和可视化；
- [ ] 记录当前运行失败点；
- [ ] 建立 tests/interactive_car 目录。

### Day 2 — Prediction contracts

- [ ] 新建 types.py；
- [ ] 定义 ObservationFrame；
- [ ] 定义 JointInteractionHypothesis；
- [ ] 定义 PredictionBatch；
- [ ] 定义 PredictionProvider；
- [ ] 写 deterministic mock provider；
- [ ] 写输入校验测试。

### Day 3 — Scenario tree contracts

- [ ] 定义 ScenarioNode / ScenarioEdge；
- [ ] 定义 conditional/joint probability；
- [ ] 定义 terminal_reason；
- [ ] 定义 pruned_probability_mass；
- [ ] 写概率质量守恒测试；
- [ ] 写序列化和反序列化测试。

### Day 4 — AIME extraction skeleton

- [ ] 建立 AIMEExplorer；
- [ ] 接入 mock provider；
- [ ] 建立 legacy-compatible branch policy；
- [ ] 支持单层分支；
- [ ] 支持递归分支上下文；
- [ ] 不接 MINCO，不改原始 MINDPlanner。

### Day 5 — Car model skeleton

- [ ] 建立 Extended Kinematic Bicycle；
- [ ] 建立参数配置；
- [ ] 建立 RK4 propagate；
- [ ] 建立 linearize；
- [ ] 写直线、转弯、加速测试；
- [ ] 写 Jacobian directional derivative test。

第一周结束时的交付不是一个能在复杂场景中闭环行驶的完整规划器，而是：

**一个不依赖 MIND 预测网络、能接收 mock joint hypotheses、构建概率可审计 AIME 场景树，并具有独立乘用车动力学接口的可测试新模块骨架。**

---

## 18. 本地启动

从仓库根目录：

~~~bash
git fetch origin
git switch --track origin/feat/vehicle-agnostic-aime-planning
git status --short --branch
~~~

建议先建立开发环境并确认原始依赖：

~~~bash
conda create -n mind-interactive-car python=3.10 -y
conda activate mind-interactive-car
pip install -r requirements.txt
~~~

测试目录初始化后，安装开发依赖：

~~~bash
pip install pytest pytest-cov
~~~

运行新模块测试：

~~~bash
pytest -q tests/interactive_car
~~~

运行 legacy demo（需要对应数据和 checkpoint）：

~~~bash
python run_sim.py --config configs/demo_1.json
~~~

新规划器配置完成后，再通过 simulator config 的 planner selector 启用，不要直接替换 legacy 默认入口。

---

## 19. 最终设计结论

1. 本分支当前只做乘用车交互规划，卡车不进入当前实施范围。
2. AIME 是本项目的交互探索核心，预测网络只作为外部 PredictionProvider。
3. joint interaction hypotheses 必须保留多参与者相关性，不能随意拆成独立 actor modes。
4. ScenarioTree 必须明确保存条件概率、联合概率、合并质量、剪枝质量和终止原因。
5. AIME 分支由交互拓扑、冲突事件、安全风险和 ego 策略敏感性共同决定，不再只看 covariance growth。
6. 第一版车辆模型采用 Extended Kinematic Bicycle；Dynamic Bicycle 留作乘用车后续增强。
7. 第一版优化采用 Path-Time MINCO + L-BFGS；先做单场景，再做 Tree-MINCO。
8. Tree-MINCO 通过共享变量实现 non-anticipativity，不能仅用惩罚项近似。
9. CVaR 用于尾部风险偏好，不替代逐场景安全门禁。
10. L-BFGS 不产生反馈增益，闭环依靠滚动重规划、跟踪控制器和 SafetyVerifier。
11. 原始 MIND AIME + Tree-iLQR 保留为对照基线。
12. 所有算法提升必须通过相同预测输入、相同车辆参数和相同闭环条件的 benchmark 证明。

**最终目标：先构建一套真正可验证的乘用车 AIME 交互探索与 Tree-MINCO/L-BFGS contingency planning 系统，再根据实验结果决定是否扩展到其他车辆平台。**

---

## 20. 参考代码与资料

### MIND

- [MIND paper, arXiv:2408.13742](https://arxiv.org/abs/2408.13742)
- [Fork repository](https://github.com/feiyushaw/MIND)
- [MINDPlanner](https://github.com/feiyushaw/MIND/blob/main/planners/mind/planner.py)
- [AIME / ScenarioTreeGenerator](https://github.com/feiyushaw/MIND/blob/main/planners/mind/scenario_tree.py)
- [TrajectoryTreeOptimizer](https://github.com/feiyushaw/MIND/blob/main/planners/mind/trajectory_tree.py)
- [Tree-iLQR solver](https://github.com/feiyushaw/MIND/blob/main/planners/ilqr/solver.py)
- [Dynamics abstraction](https://github.com/feiyushaw/MIND/blob/main/planners/ilqr/dynamics.py)
- [Cost abstraction](https://github.com/feiyushaw/MIND/blob/main/planners/ilqr/cost.py)
- [Agent integration](https://github.com/feiyushaw/MIND/blob/main/agent.py)
- [Simulator](https://github.com/feiyushaw/MIND/blob/main/simulator.py)

### L-BFGS / MINCO

- [Claude-Samson/mighty](https://github.com/Claude-Samson/mighty)
- [MIGHTY upstream](https://github.com/mit-acl/mighty)

### License

当前 MIND 仓库采用 GPL-3.0。MIGHTY 仓库采用 BSD 3-Clause。若后续复制 MIGHTY 源代码，必须保留其版权和许可证声明，并核对组合工程的许可证义务。本文建议优先独立实现优化接口与目标函数，不直接复制完整 solver。
