# Vehicle-Agnostic Interactive Planning — 统一架构设计与开发实施计划

> **文档类型**：架构设计基线 / 详细开发计划  
> **仓库**：https://github.com/feiyushaw/MIND  
> **开发分支**：\`feat/vehicle-agnostic-aime-planning\`  
> **基线提交**：\`3cc4782b0a900591f9bfce0ce496fb3b88712520\`（从 main 创建）  
> **原始项目**：HKUST-Aerial-Robotics/MIND  
> **目标平台**：Passenger Car + Articulated Tractor-Semitrailer  
> **核心方向**：Prediction-agnostic AIME + Vehicle-agnostic planning interfaces + vehicle-specific dynamics/geometry plugins  
> **文档状态**：设计与实施计划；尚未代表代码实现或实车验证完成

---

## 0. 设计决策摘要

### 0.1 核心决策

本项目不应演进为 Truck-specific MIND，也不应为了兼容乘用车而把半挂卡车动力学抽象成一个过度简化的“通用自行车模型”。

目标应定义为：

**Vehicle-Agnostic Interactive Planning Framework：共享交互探索、场景树和优化器框架，通过车辆模型插件适配不同车辆的动力学、几何与安全约束。**

乘用车和牵引半挂卡车从架构设计阶段就是两个正式目标平台。区别在于实施节奏：

- **现在就考虑卡车**：接口、状态维度、几何表达、约束系统、分支可行性评价和测试契约必须从第一版设计就支持铰接车辆。
- **不要求第一阶段就完成卡车全动态模型**：先完成通用契约和两类车辆的模型适配骨架，再分别实现乘用车和半挂卡车的高保真模型。
- **不能只先做乘用车，再把卡车当作后续补丁**：否则很容易把固定状态维度、单刚体 footprint、单一曲率/转向约束和固定动力学 rollout 写进核心，后续重构成本很高。

### 0.2 推荐总体架构

\`\`\`text
                 Observation / Map / Route
                           |
                   PredictionProvider
                           |
                Interaction Hypotheses
                           |
              AIME / Interaction Scenario Tree
              (vehicle-aware branch relevance)
                           |
               Shared-prefix / Branch-suffix
                           |
               Trajectory Optimization API
                 /                    \\
       Passenger-car backend      Truck backend
       MINCO + bicycle model      MINCO + articulated
       car footprint              dynamics / collocation
                 \\                    /
                  Vehicle-specific constraints
                           |
                 Independent Safety Verifier
                           |
             Receding-horizon controller / MRM
\`\`\`

共享的是算法框架和数据契约，不是所有车辆的状态方程。

### 0.3 必须保持的架构不变量

1. AIME 不直接依赖任何特定神经网络、深度学习框架或预测模型类。
2. 核心规划代码不得假设车辆状态固定为 6 维，也不得假设控制固定为 2 维。
3. 车辆动力学、几何 footprint、约束集合和能力边界必须由 VehicleModel/VehicleGeometry 提供。
4. 同一套交互场景可以被不同车辆模型消费，但 AIME 的分支相关性和 ego 可行性评价允许依车辆能力产生差异。
5. MINCO 是轨迹参数化/优化表达，不等价于车辆动力学模型；轨迹平滑不代表动力学可行。
6. Tree-L-BFGS 必须显式保证分支前的非预见性（non-anticipativity），不能让优化器在分支前使用未来场景信息。
7. 优化器输出不是安全证明。所有候选轨迹必须经过独立动力学与几何安全验证。
8. L-BFGS 不产生 Tree-iLQR 的反馈增益；闭环必须依赖滚动重规划、车辆跟踪控制器及独立安全接管逻辑。

---

## 1. 项目目标、范围与非目标

### 1.1 项目目标

在保留 MIND 的 AIME 自适应交互模态探索思想的基础上，形成一个面向多交通参与者交互的可扩展规划框架：

- 预测器可插拔；
- AIME 能够根据交互事件和策略敏感性自适应分支；
- 场景树具有明确的条件概率、联合概率和拓扑语义；
- 乘用车和半挂卡车使用同一套规划入口与求解器接口；
- 不同车辆可使用各自适合的动力学、轨迹参数化约束和几何模型；
- 支持共享前缀、条件化后缀和多场景风险优化；
- 通过独立安全验证器完成逐场景、逐车体的安全门禁；
- 能够接入离线回放和闭环仿真进行可复现评价。

### 1.2 纳入范围

- MIND AIME 的预测器解耦；
- InteractionHypothesis 与 ScenarioTree 标准数据契约；
- 车辆模型、车辆几何、车辆能力和约束插件；
- 乘用车运动学/动力学自行车模型；
- 单铰接牵引半挂运动学及平面动态模型；
- Path-Time MINCO / State-Control MINCO 参数化；
- L-BFGS、增广拉格朗日与树形联合优化；
- 场景概率、尾部风险和安全关键分支；
- TTC、动态安全距离、整车 swept envelope 与动力学可行性验证；
- 离线 benchmark、闭环评测、回归测试和性能分析。

### 1.3 非目标

- 不迁移或训练 MIND 原始预测网络；
- 不在第一阶段实现新的通用预测网络；
- 不承诺一个统一车辆状态方程覆盖所有车型；
- 不把 MIGHTY 原始 L-BFGS 源码直接复制后当作通用车辆求解器；
- 不假设单铰接半挂系统存在可直接使用的全局微分平坦参数化；
- 不以概率平均成本或 CVaR 替代安全关键场景的硬门禁；
- 不在缺少真实参数标定时声称卡车模型已经具备实车级可信度。

---

## 2. 从 MIND 到通用交互规划框架

### 2.1 保留的核心思想

MIND 的核心价值在于 AIME 与场景树驱动的 contingency planning：

1. 从当前观测与外部预测结果构造多个交互假设；
2. 识别未来可能改变 ego 决策的交互模态；
3. 在有意义的时刻展开条件分支，而不是从起点无差别地展开所有预测组合；
4. 将不同交互未来组织成具有父子关系和条件概率的场景树；
5. 在分支前保持共同决策，分支后允许条件化策略；
6. 在多个可能未来下评价效率、舒适性和安全性。

上述思想与 ego 是乘用车还是卡车没有本质冲突，但**哪些未来会改变 ego 的可行策略**取决于车辆的动力学和几何能力。因此 AIME 的核心算法可以共享，分支相关性评价需要读取车辆能力信息。

### 2.2 需要从原仓库解耦的内容

| 原始耦合点 | 目标设计 |
|---|---|
| ScenarioTreeGenerator 直接持有 network | 改为持有 PredictionProvider |
| 预测输出依赖特定 tensor tuple | 转为标准 InteractionHypothesis |
| 分支主要依赖预测协方差增长 | 增加交互事件、风险和 ego 策略敏感性 |
| 拓扑合并主要依赖几何角度特征 | 使用交互拓扑签名 + 几何一致性 |
| 固定状态/控制维度 | 由 VehicleModel 描述任意状态和控制维度 |
| 固定车辆轴距和简化 bicycle dynamics | 使用车型插件 |
| 轨迹树优化与特定动力学绑定 | TrajectoryBackend 接口 |
| 单一轨迹树评分 | 概率风险评价 + 逐场景安全门禁 |

### 2.3 AIME 并非完全“车辆无关”

必须避免一个过度抽象：AIME 的预测假设与交互拓扑可以是通用的，但**分支价值（branch utility）和策略可行性是 ego-vehicle-conditioned 的**。

例如，同样是前车突然减速：

- 乘用车可能有较短制动距离，并有机会通过变道绕行；
- 49 t 半挂卡车需要更长的制动距离，变道还要考虑 20.5 m 组合车身和挂车扫掠区域；
- 对卡车而言，某个低概率 cut-in 可能更早触发分支；
- 对乘用车而言，另一个侧向并线模态可能更值得保留。

因此建议将 AIME 拆成两部分：

- **Interaction Core**：预测模态管理、拓扑签名、概率质量、树构造；
- **Ego-conditioned Branch Evaluator**：结合车辆可达集、制动能力、几何包络、操纵约束判断分支是否影响策略。

同一组预测假设可以复用，但不同车辆允许得到不同的裁剪结果、分支时刻和候选策略。

---

## 3. 目标软件架构

### 3.1 分层模块

| 层级 | 模块 | 职责 | 车辆相关性 |
|---|---|---|---|
| 数据层 | observation / map / route | 统一观测和地图语义 | 部分相关 |
| 预测层 | PredictionProvider | 提供参与者多模态预测 | 原则上无关 |
| 交互层 | InteractionHypothesis | 表达交互模态、概率和不确定性 | 原则上无关 |
| 探索层 | AIMEExplorer | 分支、剪枝、合并、场景预算 | 需要 ego capability |
| 树结构层 | ScenarioTree | 条件概率、拓扑、父子关系 | 无关 |
| 车辆层 | VehicleModel | 状态方程、控制、动力学约束 | 强相关 |
| 几何层 | VehicleGeometry | 单体/多节车体 footprint 与 swept envelope | 强相关 |
| 轨迹层 | TrajectoryParameterization | MINCO、样条、时间分配 | 可插拔 |
| 优化层 | TrajectoryBackend | L-BFGS、约束处理、树形联合优化 | 共享框架 + 车型约束 |
| 安全层 | SafetyVerifier | 独立动力学和几何安全检查 | 强相关 |
| 闭环层 | RecedingHorizonExecutor | 重规划、跟踪、分支切换和降级 | 部分相关 |
| 评价层 | Benchmark | 离线/闭环对照与统计 | 共享指标 + 车型专项指标 |

### 3.2 建议的目录结构

这是目标结构，不要求在第一笔提交中一次性移动所有旧文件：

\`\`\`text
MIND/
├── planners/
│   ├── mind_legacy/              # 原始 MIND 基线，逐步冻结
│   ├── interaction/
│   │   ├── prediction_interface.py
│   │   ├── hypotheses.py
│   │   ├── topology.py
│   │   ├── aime.py
│   │   ├── branch_evaluator.py
│   │   └── scenario_tree.py
│   ├── vehicles/
│   │   ├── base.py
│   │   ├── capabilities.py
│   │   ├── constraints.py
│   │   ├── passenger_car/
│   │   │   ├── bicycle_kinematic.py
│   │   │   ├── bicycle_dynamic.py
│   │   │   ├── geometry.py
│   │   │   └── config.py
│   │   └── articulated_truck/
│   │       ├── tractor_trailer_kinematic.py
│   │       ├── tractor_trailer_dynamic.py
│   │       ├── geometry.py
│   │       └── config.py
│   ├── trajectory/
│   │   ├── parameterization.py
│   │   ├── minco/
│   │   ├── tree_problem.py
│   │   └── backends/
│   │       ├── lbfgs.py
│   │       └── tree_minco.py
│   ├── safety/
│   │   ├── verifier.py
│   │   ├── collision.py
│   │   ├── swept_envelope.py
│   │   └── risk_metrics.py
│   └── execution/
│       ├── receding_horizon.py
│       └── fallback.py
├── configs/
│   ├── passenger_car/
│   └── articulated_truck/
├── tests/
│   ├── interaction/
│   ├── vehicles/
│   ├── trajectory/
│   ├── safety/
│   └── cross_vehicle/
└── docs/
    ├── architecture/
    └── development/
\`\`\`

---

## 4. 核心数据契约与接口

接口先于具体模型实现。所有接口都应允许状态维度、控制维度、车体数量和约束数量可变。

### 4.1 PredictionProvider

预测器只负责描述其他交通参与者可能如何运动，不负责替规划器决定 ego 应采取什么策略。

建议请求结构：

\`\`\`python
@dataclass
class PredictionRequest:
    observation: Observation
    branch_context: BranchContext
    prediction_horizon_s: float
    sample_period_s: float
    coordinate_frame: str
    timestamp: float
\`\`\`

建议输出结构：

\`\`\`python
@dataclass
class InteractionHypothesis:
    hypothesis_id: str
    actor_id: str
    trajectory: Array       # [T, state_or_pose_dim]
    timestamps: Array       # [T]
    conditional_probability: float
    covariance_or_occupancy: Optional[Array]
    interaction_tags: set[str]
    source_id: str
    confidence_semantics: str
\`\`\`

必须明确：

- 概率是 conditional probability 还是 marginal probability；
- 坐标系、时间戳和采样间隔；
- covariance 表达的是位置、速度还是联合状态；
- 多模态概率是否经过校准；
- 预测是否支持 branch-conditioned re-query；
- 不支持条件重预测时，接口必须显式标记为 open-loop-only，不能伪装成完整递归 AIME。

PredictionProvider 可以由神经网络、贝叶斯推断、运动学预测器或融合模块实现。AIME 不应依赖其内部算法。

### 4.2 VehicleModel

不要使用固定的 6 维 state 和 2 维 control。建议使用带元数据的向量/结构体，并通过模型实例解释状态字段。

概念接口：

\`\`\`python
class VehicleModel(Protocol):
    state_spec: StateSpec
    control_spec: ControlSpec
    parameter_spec: VehicleParameterSpec

    def propagate(self, state, control, dt, parameters): ...
    def linearize(self, state, control, dt, parameters): ...
    def continuous_dynamics(self, state, control, parameters): ...
    def constraint_residuals(self, state, control, parameters): ...
    def reachable_tube(self, initial_state, horizon, limits): ...
    def stopping_envelope(self, state, road_condition): ...
\`\`\`

最低要求：

- 状态/控制维度由模型声明；
- 支持离散 rollout 和连续动力学接口；
- 支持解析或自动微分 Jacobian；
- 支持动力学约束残差；
- 支持状态和控制边界；
- 能计算车辆能力或可达包络；
- 能给出模型参数版本和单位；
- 支持独立 rollout 复算。

VehicleModel 不应直接承担全部几何碰撞工作，几何表达单独由 VehicleGeometry 提供。

### 4.3 VehicleGeometry

\`\`\`python
class VehicleGeometry(Protocol):
    body_count: int

    def body_polygons(self, state, parameters): ...
    def swept_envelope(self, trajectory, parameters, tolerance): ...
    def collision_residuals(self, state, obstacle_set, parameters): ...
    def road_boundary_residuals(self, state, drivable_area, parameters): ...
\`\`\`

- 乘用车：通常为一个刚性车身多边形，可扩展后视镜等附属几何。
- 半挂卡车：至少分别计算牵引车和挂车多边形，并考虑铰接角、牵引点、内轮差、尾部外摆和扫掠包络。
- 车体多边形应以车辆局部坐标定义，再由车辆状态变换到世界坐标。
- 几何碰撞必须按时间连续性或自适应采样验证，不能只检查稀疏规划节点。

### 4.4 VehicleCapability

AIME 不应通过读取具体车型名称来判断卡车还是乘用车。建议提供能力快照：

\`\`\`python
@dataclass
class EgoCapabilitySnapshot:
    reachable_tube: ReachableTube
    stopping_envelope: StoppingEnvelope
    footprint_envelope: FootprintEnvelope
    maneuver_limits: ManeuverLimits
    model_confidence: float
\`\`\`

BranchEvaluator 使用这些能力信息判断：

- 当前交互模态是否会改变 ego 可行策略；
- 是否需要更早分支；
- 是否需要保留某个低概率安全关键模态；
- 某种避让动作是否对当前车辆可行；
- 分支后策略是否存在动力学可行解。

### 4.5 ScenarioTree

节点和边必须分开保存概率语义：

\`\`\`python
@dataclass
class ScenarioEdge:
    parent_id: str
    child_id: str
    conditional_probability: float
    branch_time_s: float
    interaction_signature: InteractionSignature

@dataclass
class ScenarioNode:
    node_id: str
    joint_probability: float
    prediction_context_id: str
    safety_critical: bool
    terminal_reason: Optional[str]
    merge_provenance: list[str]
\`\`\`

强制不变量：

1. 同一父节点的有效子边条件概率之和为 1（在显式记录剪枝质量后）。
2. 子节点 joint probability = 父节点 joint probability × 边 conditional probability。
3. merge 必须累计被合并模态的概率质量。
4. prune 必须记录移除概率质量和移除原因。
5. 不同交互拓扑不能仅因空间轨迹接近就被合并。
6. 每个叶节点必须具有明确终止原因。
7. 场景树必须可序列化，并保留预测器、配置和模型版本。

---

## 5. AIME：车辆条件化的交互模态探索

### 5.1 分支触发由单一协方差阈值升级为多信号判据

建议分支触发考虑四类信号：

\[
B(t)=
w_u U(t)+
w_i I(t)+
w_r R(t)+
w_v V(t)
\]

其中：

- \(U(t)\)：预测不确定性变化；
- \(I(t)\)：交互事件显著性；
- \(R(t)\)：碰撞、TTC、动态安全距离等风险信号；
- \(V(t)\)：ego vehicle 的策略敏感性，即车辆可行策略是否因不同模态发生改变。

该式是组织信号的接口示意，不应在未标定前把固定权重当作最终方法。

### 5.2 交互事件

至少支持：

- cut-in / lane change；
- merge / yield / priority conflict；
- lead vehicle braking；
- crossing conflict；
- overtaking / following；
- pedestrian/cyclist crossing；
- multi-agent conflict-order change。

每个事件应携带参与者、冲突区域、时间区间、交互拓扑和置信度。

### 5.3 Topology Signature

建议将交互拓扑表达为：

- actor 与 ego 的冲突区域关联；
- 冲突点通过顺序；
- 前后关系、让行/抢行关系；
- 车道归属和路径关系；
- 超越、跟随、切入和汇入关系；
- 时间对齐后的轨迹几何差异。

只有拓扑一致、几何接近、概率语义可合并的模态才允许 merge。

### 5.4 车辆条件化的分支相关性

BranchEvaluator 不直接把车辆类型硬编码为 if/else，而是读取 VehicleCapabilitySnapshot。

例如：

- 如果某个 cut-in 模态导致乘用车仍有充足制动或变道空间，但卡车已进入制动边界，则卡车的分支价值更高；
- 如果某个路口转弯模态会导致挂车扫掠边界侵入，则即使牵引车参考点轨迹相同，卡车也必须保留该场景；
- 如果某个模态不会改变当前车辆任何可行策略，可以在满足安全关键覆盖条件后合并或降低优先级。

### 5.5 场景预算

同时约束：

- max depth；
- max total nodes；
- max leaves；
- max branching factor；
- per-event coverage；
- safety-critical branch minimum；
- prediction and planning time budget。

剪枝策略应为：

**安全关键保留 > 交互拓扑覆盖 > 概率排序 > 计算预算。**

不能仅按 top-k probability 保留场景。

---

## 6. 车辆模型适配：乘用车与半挂卡车

### 6.1 乘用车适配器

建议分两级实现。

#### A. Kinematic Bicycle

用于第一阶段算法联调、低/中速场景和轨迹优化接口验证。

典型状态：

\[
x=[X,Y,\psi,v,\delta]
\]

典型控制：

\[
u=[a,\dot{\delta}]
\]

动力学：

\[
\dot X=v\cos\psi,\quad
\dot Y=v\sin\psi,\quad
\dot\psi=\frac{v}{L}\tan\delta,\quad
\dot v=a,\quad
\dot\delta=u_\delta
\]

这是乘用车的简化模型，不应默认覆盖高速极限操纵。

#### B. Dynamic Bicycle

用于较高速度、横向动力学和轮胎附着边界更重要的场景。

状态至少包括纵/横向速度、横摆角速度、航向、位置及转向状态。应根据实际车辆参数配置前后轴侧偏刚度、质心位置、质量和横摆惯量。

### 6.2 单铰接半挂卡车适配器

目标验证平台可使用当前项目车辆配置作为一个 profile：

- 牵引车约 7.5 m；
- 挂车约 13 m；
- 组合长度约 20.5 m；
- 单节铰接；
- 目标速度场景包括 60–80 km/h；
- 城市道路、路口转弯和连续弯道。

上述是一个具体验证 profile，不应写死在通用接口中。

#### A. Kinematic Tractor-Trailer

第一阶段用于：

- 接口和状态维度验证；
- 铰接几何关系；
- 低速转弯；
- off-tracking；
- 整车 swept envelope；
- 分支点状态连续性。

至少描述：

- 牵引车参考点位置和航向；
- 牵引车速度；
- 转向状态；
- 牵引点相对牵引车参考点的位置；
- 挂车航向；
- 铰接角；
- 挂车轴到牵引点距离。

#### B. Dynamic Tractor-Trailer

用于高速动态可行性。应根据真实车辆结构建立牵引车与挂车的平面耦合模型，纳入：

- 牵引车和挂车质量、质心和横摆惯量；
- 前后轴及挂车轴轮胎侧偏刚度；
- 牵引点位置与铰接几何；
- 牵引车/挂车纵横向速度和横摆状态；
- 转向、制动和驱动约束；
- 轮胎摩擦圆/椭圆或等效附着限制；
- 横摆率、侧向加速度、铰接角及折刀风险。

参数必须来自车辆配置、标定或可靠技术资料。没有参数时只能标记为 prototype/simulation model，不得称为实车模型。

### 6.3 为什么两个模型不能被强行统一成同一套状态方程

乘用车可使用一个刚体 bicycle model 描述主要运动；半挂卡车至少有牵引车和挂车两个刚体，以及一个铰接自由度。

二者可以共用：

- 统一的状态/控制元数据接口；
- 离散 rollout 和连续动力学 API；
- 约束残差接口；
- 线性化接口；
- 轨迹优化器；
- 目标函数组件；
- 独立安全验证框架。

二者不能共用：

- 固定维度状态向量；
- 固定轴距模型；
- 单刚体 footprint；
- 单一曲率约束；
- 单一横向动力学参数；
- 单车碰撞检查逻辑。

---

## 7. MINCO 与 L-BFGS：共享优化框架，车型化可行性约束

### 7.1 统一接口不意味着同一条样条自动适用于所有车辆

MINCO 可以提供统一的平滑轨迹参数化、时间分配和梯度优化接口。但轨迹变量应与车辆模型解耦。

建议定义：

- TrajectoryParameterization：如何从决策变量重构连续轨迹；
- VehicleModel：车辆状态如何演化；
- VehicleGeometry：车辆占据哪些空间；
- ConstraintSet：车辆动力学和几何约束；
- ObjectiveTerms：效率、舒适性、风险和目标跟踪代价。

### 7.2 乘用车路径—时间参数化

第一版可采用 Path-Time MINCO：

- MINCO 表示平滑参考路径；
- 时间分配决定速度曲线；
- 由曲率、速度和加速度推导车辆可行性；
- 在优化中加入转向角、转向速率、纵向加速度、横向加速度和 jerk 等限制；
- 高速动态场景使用 Dynamic Bicycle rollout 或 collocation 约束。

### 7.3 半挂卡车参数化

建议分阶段：

**阶段 1：Tractor Path-Time MINCO + Trailer State Propagation**

- MINCO 表示牵引车参考路径和时间分配；
- 挂车状态由铰接动力学传播；
- 在优化过程中计算挂车状态和整车几何约束；
- 不允许只优化牵引车中心线、最后再简单检查挂车。

**阶段 2：State-Control MINCO / Direct Collocation**

- 将牵引车和挂车状态、控制作为优化变量；
- 对动力学缺陷显式施加约束；
- 处理转向、制动、轮胎、横摆和铰接约束；
- 对高速场景进行高精度 rollout 验证。

是否采用完全统一的 MINCO 状态表示，应由梯度质量、动力学缺陷和实时性实验决定，不能预先假设。

### 7.4 L-BFGS 的角色

L-BFGS 负责数值优化，不负责定义车辆动力学，也不提供自动安全保证。

建议采用：

- L-BFGS objective/gradient callback；
- 变量尺度归一化；
- 解析梯度或自动微分；
- 中心差分/方向导数检查；
- augmented Lagrangian 处理复杂约束；
- warm-start 和多初值；
- 线搜索、梯度范数和收敛状态诊断；
- 优化失败、超时和 infeasible 解的显式返回。

软惩罚或增广拉格朗日不能替代硬安全门禁。优化后仍需独立 verifier。

### 7.5 Tree-Dynamic-MINCO

对多场景联合优化，决策变量必须按共享前缀与分支后缀组织：

\[
z=[z_{\mathrm{shared}},z_1^{\mathrm{suffix}},\ldots,z_S^{\mathrm{suffix}}]
\]

- 分支前共享相同轨迹和控制变量；
- 分支后各场景有独立的条件化后缀；
- 分支点处车辆完整状态连续；
- 对半挂还要保证挂车航向和铰接状态连续；
- 分支前非预见性通过变量共享实现，而不是只用大惩罚项；
- 共享前缀成本只累计一次；
- 分支后成本按场景概率累计。

建议目标：

\[
J(z)=\sum_s p_s J_s(z_s)+
\lambda_{\mathrm{risk}}\operatorname{CVaR}_{\alpha}(R_s)+
\lambda_{\mathrm{smooth}}J_{\mathrm{smooth}}
\]

逐场景安全约束仍然必须独立成立。CVaR 只用于风险偏好和尾部风险优化，不作为碰撞安全证明。

### 7.6 与 Tree-iLQR 的关系

Tree-iLQR 具有树形反向递推和反馈增益，L-BFGS/MINCO 主要产生条件化轨迹。

因此：

- 原 Tree-iLQR 应保留为基线和可选后端；
- Tree-Dynamic-MINCO 不应被宣称为 Tree-iLQR 的等价替代；
- L-BFGS 方案通过 receding-horizon replan、车辆跟踪控制器和安全过滤层实现闭环；
- 如果后续需要显式分支反馈策略，应另行研究局部反馈增益、SQP/iLQR refinement 或 belief/contingency MPC。

---

## 8. 独立安全验证与闭环执行

### 8.1 SafetyVerifier

Verifier 必须独立于优化器实现，避免目标函数和验证器共享同一错误假设。

输入：

- 候选轨迹树；
- 场景树和概率；
- 车辆模型与参数版本；
- 车辆几何；
- 地图、道路边界和动态参与者；
- 时间采样与数值容差。

输出：

- 每个场景的 collision result；
- 最小动态安全距离余量；
- TTC 相关结果；
- 道路边界侵入；
- 动力学约束最大违反；
- 牵引车/挂车 swept-envelope clearance；
- 铰接角、横摆率、侧向加速度等约束；
- 失败原因、时间位置和可复现证据；
- 是否允许执行。

### 8.2 通用指标与车型专项指标

| 指标 | 乘用车 | 半挂卡车 |
|---|---|---|
| Collision / Near-miss | 必须 | 必须 |
| TTC | 必须 | 必须 |
| Dynamic Safety Distance | 必须 | 必须 |
| Drivable-boundary intrusion | 必须 | 必须 |
| Longitudinal / lateral acceleration | 必须 | 必须 |
| Steering rate / curvature feasibility | 必须 | 必须 |
| Yaw rate / tire utilization | 视动态模型 | 必须 |
| Articulation angle | 不适用 | 必须 |
| Jackknife risk | 不适用 | 必须 |
| Tractor/trailer swept envelope | 不适用 | 必须 |
| Off-tracking / tail swing | 不适用 | 必须 |

### 8.3 闭环执行

执行链路建议：

1. 获取当前观测；
2. 调用 PredictionProvider；
3. 更新 AIME 场景树；
4. 用当前 VehicleModel 生成能力快照；
5. 构造 Tree-Dynamic-MINCO 优化问题；
6. 优化并返回候选；
7. SafetyVerifier 逐场景验证；
8. 根据观测到的实际交互状态选择当前可执行分支；
9. 输出短时控制并滚动重规划；
10. 失败、超时或无可行解时进入明确的安全降级策略。

不能在实际分支尚未可观测时提前执行依赖未来分支信息的控制。

---

## 9. 开发阶段、任务与验收门禁

开发顺序采用“先统一契约、再打通单车、并行验证车型适配、最后树形联合优化”的方式。

### Phase 0 — 原始基线冻结

**目标**：确保新架构可与原始 MIND 比较。

任务：

- 冻结原始 AIME + Tree-iLQR 的可运行基线；
- 保存代表性交互场景输入；
- 导出原始场景树、分支时刻、概率、轨迹树和控制序列；
- 记录树节点数、叶节点数和运行时间；
- 增加原始实现的回归测试。

验收：

- 基线可以按固定输入重现；
- 关键输出有配置和版本记录；
- 不将原始预测网络作为新架构的硬依赖。

### Phase 1 — PredictionProvider 与 AIME 解耦

任务：

- 定义 PredictionRequest/PredictionResult；
- 实现 deterministic mock provider；
- 将原 network 调用包在 legacy adapter 中；
- AIME 只消费标准交互假设；
- 明确 conditional re-query 能力；
- 固定时间戳、坐标系、概率和 covariance 语义。

验收：

- AIME 不 import 原始 network；
- mock provider 可完整构建场景树；
- 单次预测与条件化递归预测的能力边界可测试；
- 同一预测输入下解耦前后树结构在容差内一致。

### Phase 2 — VehicleModel / VehicleGeometry 契约

任务：

- 定义可变维度 StateSpec/ControlSpec；
- 定义 propagate、linearize、constraint residuals；
- 定义单体和多车体 VehicleGeometry；
- 定义 VehicleCapabilitySnapshot；
- 实现 PassengerCar Kinematic Bicycle adapter；
- 实现 ArticulatedTruck Kinematic adapter；
- 建立统一模型单元测试。

验收：

- 核心代码无固定 state/control 维度；
- 乘用车模型和半挂运动学模型通过同一接口；
- 半挂可表达至少两个刚体 footprint 和铰接状态；
- Jacobian 通过有限差分/方向导数检查；
- 模型单位、坐标系和参数来源明确。

**此阶段必须有卡车适配器的接口级测试，不能只定义一个空类。**

### Phase 3 — AIME 交互与车辆能力感知

任务：

- 增加 InteractionSignature；
- 加入冲突点顺序、cut-in、yield、merge 等事件；
- 增加 vehicle-conditioned branch utility；
- 加入安全关键模态保留；
- 修复 merge probability mass；
- 增加树节点/叶节点/耗时预算；
- 为 car 和 truck 建立同一预测输入的差异化分支测试。

验收：

- 概率质量守恒；
- 不同交互拓扑不会被错误合并；
- 安全关键模态不会仅因概率低而消失；
- 同一预测输入允许因车辆能力不同而产生合理不同的分支；
- 分支变化有可解释的事件/风险原因。

### Phase 4 — 统一 MINCO 参数化与单场景优化

任务：

- 定义 TrajectoryParameterization；
- 实现 Path-Time MINCO；
- 建立 L-BFGS objective/gradient；
- 实现车辆约束插件；
- 完成梯度数值检查；
- 先在乘用车完成端到端单场景优化；
- 用半挂运动学模型验证参数化是否能表达铰接几何约束。

验收：

- 单场景目标和梯度通过检查；
- 乘用车轨迹通过独立动力学 rollout；
- 半挂轨迹通过牵引车/挂车几何和运动学检查；
- 优化失败和 infeasible 状态显式返回；
- 不将软约束收敛当成安全通过。

### Phase 5 — 半挂动态模型与高速可行性

任务：

- 实现牵引车—挂车动态模型；
- 接入标定车辆参数；
- 建立动态轮胎和铰接约束；
- 对 60–80 km/h 场景进行动力学验证；
- 比较 Path-Time MINCO 与 State-Control/Collocation；
- 建立独立高精度 rollout。

验收：

- 参数有真实来源；
- 动力学方程与数值积分经过独立核验；
- 约束残差在规定容差内；
- 不发生不可接受的铰接/轮胎/横摆边界违反；
- 连续弯道和路口转弯的挂车包络可验证。

### Phase 6 — Tree-Dynamic-MINCO

任务：

- ScenarioTree 到优化变量图的映射；
- shared-prefix 与 branch-suffix；
- 非预见性约束；
- 分支点完整车辆状态连续性；
- 期望成本与 CVaR；
- 逐场景安全约束；
- 与原 Tree-iLQR 对照。

验收：

- 分支前控制完全共享；
- 分支点位置、速度、姿态和车辆内部状态连续；
- 半挂分支点铰接状态连续；
- 概率加权成本可独立复算；
- 不同树规模下运行时间可测量；
- 新方案的安全门禁不弱于基线。

### Phase 7 — 跨车型闭环 Benchmark

任务：

- 建立 PassengerCar Profile；
- 建立 ArticulatedTruck Profile；
- 对同类交互事件构建跨车型测试集；
- 进行离线回放和闭环仿真；
- 记录 P50/P95/P99、超时率和安全指标；
- 对 AIME、MINCO、L-BFGS、CVaR 和 VehicleModel 做消融。

验收：

- 两类车型使用同一规划入口；
- 两类车型使用同一场景树数据契约；
- 车型专属动力学和几何约束均生效；
- 关键安全指标可复现；
- 失败案例可定位到预测、分支、优化、动力学或安全验证层。

---

## 10. Benchmark 与消融矩阵

### 10.1 跨车型共享场景

应构建一套交互事件驱动的测试场景，并分别使用乘用车和半挂车辆模型运行：

- 前车急减速；
- 邻车 cut-in；
- 汇入/让行冲突；
- 无保护左转/交叉冲突；
- 行人/骑行者横穿；
- 连续弯道中的动态障碍；
- 受限道路绕障；
- 车道变窄或边界侵入风险。

同一场景不要求两类车输出相同轨迹；要求的是同一输入语义、模型约束正确、风险评价可解释。

### 10.2 实验矩阵

| 组别 | AIME | 车辆模型 | 后端 | 目的 |
|---|---|---|---|---|
| E0 | 原始 AIME | 原始简化模型 | Tree-iLQR | 代码基线 |
| E1 | 解耦 AIME | PassengerCar | Tree-iLQR | 解耦行为保持 |
| E2 | 解耦 AIME | ArticulatedTruck Kinematic | Tree-iLQR/验证基线 | 车辆接口验证 |
| E3 | 增强 AIME | PassengerCar | MINCO/L-BFGS | 乘用车新后端 |
| E4 | 增强 AIME | ArticulatedTruck Dynamic | MINCO/L-BFGS | 卡车动态适配 |
| E5 | 增强 AIME | 两类车型 | Tree-Dynamic-MINCO | 跨车型统一规划框架 |
| E6 | 去除 vehicle-conditioned branch evaluator | 两类车型 | 同 E5 | 验证车辆能力对 AIME 的作用 |
| E7 | 去除 topology-aware merge | 两类车型 | 同 E5 | 验证拓扑管理贡献 |
| E8 | 去除 CVaR | 两类车型 | 同 E5 | 验证尾部风险项贡献 |

### 10.3 评价指标

**交互探索**

- Interaction Topology Coverage；
- Safety-critical Branch Recall；
- Branch Timing Error；
- Probability Mass Conservation；
- Merge Precision/Recall；
- Tree Size / Leaf Count；
- AIME Latency P50/P95/P99。

**优化器**

- objective component breakdown；
- gradient relative error；
- L-BFGS iterations / line-search failure；
- dynamics defect；
- constraint violation；
- branch continuity error；
- runtime and memory vs. tree size。

**乘用车**

- collision / near-miss；
- TTC / dynamic safety distance；
- lane-boundary intrusion；
- acceleration / lateral acceleration / jerk；
- steering and curvature feasibility；
- task progress / completion；
- planning latency。

**半挂卡车**

- tractor collision / trailer collision；
- minimum swept-envelope clearance；
- off-tracking / tail swing；
- articulation angle；
- jackknife-related constraint margin；
- yaw rate / lateral acceleration；
- tire utilization / friction margin；
- TTC / dynamic safety distance；
- road-boundary intrusion；
- planning latency and fallback rate。

---

## 11. 关键风险与工程防线

| 风险 | 具体问题 | 防线 |
|---|---|---|
| 过度通用化 | 抽象层复杂但无法形成可用模型 | 先定义最小稳定接口，禁止无用泛型 |
| 乘用车假设污染核心 | 固定 6D/2D、单刚体、固定轴距 | 可变维度契约和 truck interface tests |
| 卡车模型被过度简化 | 只优化牵引车中心线 | 铰接状态、挂车动力学和双车体几何 |
| AIME 忽略车辆能力 | 对卡车保留不足或分支太晚 | VehicleCapabilitySnapshot |
| 预测概率失真 | CVaR/期望成本无意义 | 概率校准、概率质量守恒和安全分支保留 |
| L-BFGS 局部最优 | 复杂场景找到较差解 | warm-start、多初值、收敛诊断 |
| 软约束被误认为硬安全 | 仍可能输出违规轨迹 | 独立 verifier 和安全接管 |
| Tree 变量规模膨胀 | 场景树导致实时性不可控 | 节点预算、拓扑覆盖剪枝和分层求解 |
| 缺少反馈 | 轨迹优化不能抵抗扰动 | receding horizon + tracking controller |
| 参数不可信 | 卡车动态结论不可信 | 参数来源、标定版本和敏感性分析 |
| 车型间指标不公平 | 不同车辆用同一绝对阈值 | 共用语义指标 + 车型化约束阈值 |

---

## 12. 代码审查与迁移约束

### 12.1 原始实现需要保留为基线

在新接口行为稳定前：

- 不删除原始 MIND planner；
- 不大规模移动旧目录；
- 不改变原始 AIME 的默认配置；
- 新实现放入独立模块；
- 所有行为变化由显式配置开关控制。

### 12.2 迁移时优先修复的已知问题

根据当前 fork 的静态分析，优先核验：

1. MINDPlanner 中候选列表空判断使用了不可能成立的负长度条件，应改为显式空判断并测试。
2. max-depth 的 terminate_flag 与 end_flag 收集逻辑需要统一，确保深度上限节点不会静默丢失。
3. prune_merge 应累加被合并模态的概率质量。
4. 协方差分支倍数和采样间隔不应硬编码。
5. 树宽度、节点总数和耗时应有明确预算。
6. 预测输出应通过 adapter 进入统一数据契约。
7. 原始简化 bicycle dynamics 仅保留为 legacy baseline，不得成为通用 VehicleModel 默认实现。
8. 候选树评分应显式处理概率和尾部风险，并保留逐场景安全门禁。

### 12.3 每个阶段的变更边界

每个 Phase 必须单独提交并包含：

- 设计变更说明；
- 新增/修改文件清单；
- 单元测试和集成测试；
- 基线对照结果；
- 性能数据；
- 未解决问题；
- 是否允许进入下一阶段的门禁结论。

禁止把 AIME 重构、车型模型开发、MINCO 求解器重写和 benchmark 重构塞进同一笔大提交。

---

## 13. 第一轮工程任务拆解

建议本开发分支的第一轮只完成接口与最小垂直切片，不直接进入大规模算法重写。

### Task A — Architecture Contract

- [ ] 定义 PredictionProvider；
- [ ] 定义 InteractionHypothesis；
- [ ] 定义 ScenarioTree 节点/边及概率语义；
- [ ] 定义 VehicleModel；
- [ ] 定义 VehicleGeometry；
- [ ] 定义 VehicleCapabilitySnapshot；
- [ ] 定义 TrajectoryBackend；
- [ ] 定义 SafetyVerifier。

### Task B — 两类车型最小适配器

- [ ] PassengerCar Kinematic Bicycle；
- [ ] PassengerCar Geometry；
- [ ] ArticulatedTruck Kinematic Model；
- [ ] ArticulatedTruck Geometry（tractor + trailer）；
- [ ] 统一 rollout/linearization/constraint tests；
- [ ] 车辆参数文件与单位规范。

### Task C — AIME Prediction Decoupling

- [ ] deterministic mock predictor；
- [ ] legacy MIND network adapter；
- [ ] AIME 输入改为标准预测假设；
- [ ] 分支上下文结构；
- [ ] 条件化重预测能力标记；
- [ ] 行为保持回归测试。

### Task D — AIME Probability and Topology

- [ ] conditional probability；
- [ ] joint probability；
- [ ] merge probability aggregation；
- [ ] prune probability accounting；
- [ ] topology signature；
- [ ] safety-critical branch preservation；
- [ ] node/leaf/time budget。

### Task E — Single-Scenario Optimization Prototype

- [ ] MINCO parameterization interface；
- [ ] L-BFGS objective/gradient；
- [ ] gradient finite-difference tests；
- [ ] passenger-car single-scenario optimization；
- [ ] articulated-truck kinematic feasibility prototype；
- [ ] independent verifier。

### Task F — Cross-Vehicle Integration Gate

- [ ] 同一 PredictionResult 输入两类车型；
- [ ] 两类车型通过同一个规划入口；
- [ ] 允许产生不同的 vehicle-conditioned scenario tree；
- [ ] 验证不同车体 footprint；
- [ ] 验证车辆模型约束确实进入优化/验证；
- [ ] 导出统一格式的 benchmark report。

---

## 14. 最终架构结论

1. **现在就考虑卡车，但不把卡车模型写进 AIME 核心。** 从第一天就让接口支持可变状态维度、多刚体 footprint、铰接状态和车型化约束。
2. **乘用车和半挂卡车共用交互探索框架。** PredictionProvider、InteractionHypothesis、ScenarioTree、拓扑管理和概率语义共享。
3. **AIME 是 vehicle-aware，而不是 vehicle-specific。** 分支相关性读取车辆能力快照，避免同一套剪枝规则对所有车型一刀切。
4. **车辆动力学和几何必须插件化。** 乘用车使用 Kinematic/Dynamic Bicycle；半挂使用 Tractor-Trailer Kinematic/Dynamic Model。
5. **MINCO 与 L-BFGS 可以共享优化框架，但可行性约束必须车型化。** 不能假设一个几何样条天然对乘用车和半挂都动力学可行。
6. **Tree-Dynamic-MINCO 共享前缀、条件化后缀。** 分支前非预见性通过变量共享保证；分支点连续性覆盖完整车辆状态。
7. **安全验证独立于优化器。** 半挂必须检查牵引车与挂车两个车体的 swept envelope、铰接和动态约束。
8. **原始 Tree-iLQR 保留为基线。** L-BFGS 不产生反馈增益，闭环仍需滚动重规划和反馈跟踪。
9. **先契约、再单场景、再树形联合优化。** 不同时重写 AIME、车辆模型和求解器。

最终建议将该分支的开发目标固定为：

> **构建一套以 AIME 为交互探索核心、以 VehicleModel/VehicleGeometry 插件为车型适配边界、以 MINCO/L-BFGS 为可选轨迹优化后端、以独立 SafetyVerifier 为安全门禁的车辆平台无关交互规划框架。首批验证平台为乘用车与单铰接牵引半挂卡车。**

---

## 15. 参考代码与资料

### MIND

- [MIND paper](https://arxiv.org/abs/2408.13742)
- [Fork repository](https://github.com/feiyushaw/MIND)
- [Original MIND upstream](https://github.com/HKUST-Aerial-Robotics/MIND)
- [AIME Scenario Tree](https://github.com/feiyushaw/MIND/blob/main/planners/mind/scenario_tree.py)
- [MIND Planner](https://github.com/feiyushaw/MIND/blob/main/planners/mind/planner.py)
- [Trajectory Tree Optimizer](https://github.com/feiyushaw/MIND/blob/main/planners/mind/trajectory_tree.py)
- [Tree-iLQR Solver](https://github.com/feiyushaw/MIND/blob/main/planners/ilqr/solver.py)

### L-BFGS / MINCO 参考

- [MIGHTY fork](https://github.com/Claude-Samson/mighty)
- [MIGHTY upstream](https://github.com/mit-acl/mighty)

### License

当前 MIND 项目采用 GPL-3.0。MIGHTY 仓库采用 BSD 3-Clause。若复制或改造 MIGHTY 源代码，必须保留其版权与许可证声明，并核对组合工程的许可证义务。独立实现优化接口和数学方法时仍应保留来源引用。
