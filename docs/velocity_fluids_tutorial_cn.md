# VelMCFluids 教程指南（以 `apps/velocity_fluids.cu` 为主线）

这份教程的目标不是“只看懂能跑”，而是把你带到“知道每一步为什么这样写、下一步怎么改也不怕”的程度。  
核心文件是：

- `apps/velocity_fluids.cu`（2D 主程序）
- `common/velocity_fluids_host.cu`（Host 侧调度 + OptiX 管线搭建）
- `common/velocity_fluids_optix.cu`（投影步骤的设备端实现）
- `common/fluids_common_optix.cu`（扩散步骤的设备端实现）
- `common/geometry.cuh` / `common/geometry_optix.cu`（几何采样、交点、winding number）
- `common/common.cuh` / `common/utils.hpp`（网格采样、坐标映射、随机数、I/O）

---

## 1. 作者是怎么把这套“复杂代码”写出来的

从工程结构看，作者是按“数学算子分层 + 执行层分离”来写的：

1. 先固定物理流程：`Advection -> (Buoyancy) -> Diffusion -> Projection`。
2. 再固定职责边界：
   - `apps/*.cu` 只管时间推进与场变量交换。
   - `common/velocity_fluids_host.cu` 只管把数据喂给 OptiX/Thrust。
   - `common/*_optix.cu` 真正做 Monte Carlo 估计。
3. 最后做可扩展性：
   - 2D/3D 用模板统一。
   - `DeviceConfig` / `Config` 分离 host-only 与 device-usable 字段。
   - 投影支持 pointwise 与 VPL 两种路径（同一个 API 下切换）。

你看到“复杂”，本质是**把复杂分散到了正确位置**，不是堆在一个函数里。

---

## 2. 总体执行流（先有全局脑图）

每个时间步做的事情（2D 版本）：

1. 交换 `old/new` 缓冲。
2. 特殊场景修正入口条件（Karman street）。
3. 若障碍物在运动，更新刚体变换并重算 `winding_number`。
4. Advect 三个场：
   - `concentration`
   - `temperature`
   - `velocity`
5. 可选 buoyancy 源项。
6. 可选 diffusion（标量/速度可分别开关）。
7. 对无界域做 `grid_breadth_first_fill`（填补固体外无效区）。
8. Projection（强制无散）。
9. 输出中间场到二进制文件。

对应代码入口在 `apps/velocity_fluids.cu`：

- 初始化与 Step0：`13-196`
- 主循环：`197-323`

---

## 3. 主程序 `apps/velocity_fluids.cu` 逐段拆解

## 3.1 配置与资源初始化

- `Config<Dim> config = load_config<Dim>(...)`：读 JSON，做参数合法性与默认值处理。
- 创建输出目录，并把输入 JSON 复制到输出目录（保证可复现实验）。
- 创建 `Scene<Dim>`，该对象会完成：
  - OBJ/线段几何加载
  - pseudo-boundary 生成（无界域时）
  - OptiX context/module/raygen/SBT 搭建

## 3.2 栅格场与随机状态

- 统一使用 `thrust::universal_vector`，host/device 都可访问。
- `random_state` 与 `vpl_random_state` 分开：一个用于点评估，一个用于 VPL 路径构建。
- `evaluation_point` 是每个 grid cell center 的物理坐标。

## 3.3 初始条件

`scene_number` 控制初场：

- `0`：零速度/零标量。
- `1`：环流速度场。
- `2`：Karman 街入口流 + 染料入口。
- `3/4`：双涡结构（含数值积分近似 Biot-Savart）。

然后统一做一件重要的混合：

- `blend_weight = winding`（有界域）或 `1 + winding`（无界域）
- `velocity = blend_weight * fluid_velocity + (1-blend_weight) * solid_velocity`

意思是：障碍物内部速度直接绑定刚体速度。

## 3.4 Step 0（只投影，不平流扩散）

Step0 先把初始速度场投影一次，得到可用于后续 advection 的“近似无散”初值。

## 3.5 每步主循环

- `swap(old,new)` 是避免额外拷贝的关键模式。
- 先 advect，再加体力（buoyancy），再 diffusion，最后 projection。
- `enable_inplace_advection` 会影响 projection/diffusion 使用哪个速度作为采样速度。

---

## 4. `Config` 参数到底怎么映射到算法

参数解析逻辑在 `common/velocity_fluids_host.cu:39-220`。

常见高频参数的真实作用：

- `domain_type`：`BoundedDomain` 或 `UnboundedDomain`，决定 winding 语义与 pseudo-boundary 是否启用。
- `grid_res`, `domain_size`：定义离散网格与物理域尺寸。
- `advection_mode`：`Euler / MacCormack(RK2) / RK3 / RK4`，用于 backtrace。
- `path_length`, `num_path_samples`：边界路径随机行走深度与样本数，直接决定投影/扩散噪声与耗时。
- `num_volume_samples_direct/indirect`：体积分估计样本数。
- `num_pseudo_boundary_samples_direct/indirect`：无界域伪边界项样本数。
- `num_winding_samples`：是否通过随机射线估计体积指示函数（0 时直接采样 grid winding）。
- `num_init_winding_samples`：初始化 winding number 的采样预算。
- `dGdx_regularization`：避免 `|r|` 接近 0 时核梯度爆炸。
- `enable_vpl`：是否启用 VPL 加速路径项。
- `enable_inplace_advection`：是否允许“边平流边作为下游步骤输入”的缓存策略。
- `velocity_diffusion_coefficient / concentration_diffusion_coefficient / temperature_diffusion_coefficient`：分别控制三个场是否扩散与扩散强度。
- `buoyancy_*`：浮力项参数。
- `velocity_sources`：点源形式的速度势项。

---

## 5. `Scene` 构造函数是整套系统的“装配厂”

位置：`common/velocity_fluids_host.cu:222-729`

主要步骤：

1. 读 OBJ/line 数据（2D 用 line，3D 用 triangle）。
2. 计算每个 primitive 法线、面积、CDF（后续 boundary importance sampling 用）。
3. 无界域时构建 pseudo-boundary（2D 是外框线段，3D 是包围盒三角面）。
4. 创建 OptiX context + 3 个 PTX module：
   - `geometry_optix_ptx`
   - `velocity_fluids_optix_ptx`
   - `fluids_common_optix_ptx`
5. 创建几何加速结构与 instance transform。
6. 创建并配置 raygen：
   - projection（pointwise）
   - projection VPL construct
   - projection VPL gather
   - scalar/vector diffusion
   - winding number

你可以把这段理解成“把数学模型编译成 GPU 可执行管线”的桥接层。

---

## 6. 关键数学与数值实现（设备端）

## 6.1 坐标与插值基础

`common/common.cuh` 提供：

- `idx_to_domain_point`：网格索引 -> 物理坐标
- `domain_point_to_idx`：物理坐标 -> 连续索引坐标
- `sample_buffer_linear`：2D/3D 线性插值（支持 Clamp/Repeat）
- `KahanSum`：减少随机估计累计误差

所有 advection / 投影 / diffusion 采样都依赖这套工具。

## 6.2 Advection（半拉格朗日）

`common/fluids_common.cuh`：

- `backtrace(position, velocity, dt, config)`：按配置的时间积分阶数回溯。
- `get_advected_value(...)`：回溯到上一步位置后做线性插值。

在 host 端 `Scene::advect` 里对每个 grid 节点并行执行。

## 6.3 Projection（核心：Neumann WoB）

主要在 `common/velocity_fluids_optix.cu`：

- `project(...)`：pointwise 版本，直接在每个评估点估计压力梯度。
- `project_vpl_construct(...)`：预先构建边界路径贡献（VPL record）。
- `project_vpl_gather(...)`：在点评估阶段复用 VPL 数据。

压力梯度项由以下部分组成（符号上是 `u_new = u_old - grad p`）：

1. 体积分项 `estimate_volume_term`
2. 伪边界项 `estimate_pseudo_boundary_term`（无界域）
3. 点速度源项 `estimate_velocity_source_term`
4. 真边界多次反射路径项（可直接估计或 VPL 复用）

`dGdx` 是 Green 函数梯度核，`dGdx_regularization` 用于防止奇异。

如果你想看接近“逐行注释”的版本，请直接看：

- `docs/velocity_fluids_projection_line_by_line_cn.md`

### 6.3.0 `project(...)` 参数到底在干什么（重点：`rand_state` / 双 velocity buffer / source）

以 `common/velocity_fluids_optix.cu:31` 的 `project(...)` 为准：

1. `original_position`：当前评估点位置 `x`。
2. `rand_state`：该评估点的随机数状态（会在函数内部持续推进）。
3. `grid_winding_number_buf`：体积分可见性/内外判定用的 winding 网格。
4. `grid_velocity_buf`：被采样的速度场“值本体”。
5. `grid_advection_velocity_buf`：用于回溯位置（backtrace）的速度场，可为空。
6. `solid_velocity`：固体边界速度 `u_s`。
7. `velocity_source_buf`：点速度源数组，每项是 `Dim+1`（位置 + 强度）。
8. `velocity_source_count`：点速度源个数。
9. `dt`：时间步长。
10. `acc_structure`：OptiX 加速结构（边界相交采样/winding Monte Carlo）。
11. `mesh`：真实固体边界。
12. `pseudo_boundary_mesh`：无界域伪边界。
13. `config`：采样数、路径长度、正则化等算法参数。

#### 为什么必须有 `rand_state`？

Projection 是 Monte Carlo 估计器，不是确定性卷积。它在一次调用里会多次随机采样：

- 体积分采样：`strongly_singular_ball_sample`（`common/velocity_fluids_optix.cu:77`）
- 伪边界采样：`cdf_boundary_sample`（`common/velocity_fluids_optix.cu:109`）
- 路径起点/递归跳点：`cdf_boundary_sample`、`line_intersection_boundary_sample`（`common/velocity_fluids_optix.cu:142`, `common/velocity_fluids_optix.cu:159`）
- 可选 winding Monte Carlo：`volume_integral_multiplier`（`common/velocity_fluids_optix.cu:59`）

`rand_state` 是“每个评估点自己的 RNG 流状态”，RayGen 会读出后传入 `project(...)`，结束再写回：

- 读状态：`common/velocity_fluids_optix.cu:510`
- 写回：`common/velocity_fluids_optix.cu:526`
- VPL 构建阶段同理：读 `common/velocity_fluids_optix.cu:572`，写 `common/velocity_fluids_optix.cu:580`

这样做的原因：

1. 每个网格点有独立随机序列，避免点间强相关噪声。
2. 跨时间步延续随机流，不会每步都从同一随机点重启。
3. 复现实验更稳定（给定相同初始种子和执行路径，结果可重现）。

Host 侧也明确只在 size 不匹配时初始化随机状态，而不是每步重置：

- `common/velocity_fluids_host.cu:826` 到 `common/velocity_fluids_host.cu:829`
- VPL 的独立状态在 `common/velocity_fluids_host.cu:882` 到 `common/velocity_fluids_host.cu:885`

#### 为什么同时要 `grid_velocity_buf` 和 `grid_advection_velocity_buf`？

`get_velocity` 的语义是“在位置 `x` 取用于 projection 的速度值”，它有两种模式：

- 若 `grid_advection_velocity_buf != nullptr`：
  `get_advected_value(x, grid_advection_velocity_buf, grid_velocity_buf, dt, config)`  
  先用 `grid_advection_velocity_buf` 回溯位置，再从 `grid_velocity_buf` 读值（`common/velocity_fluids_optix.cu:42` 到 `common/velocity_fluids_optix.cu:43`）。
- 若为空：
  直接插值 `grid_velocity_buf`（`common/velocity_fluids_optix.cu:44` 到 `common/velocity_fluids_optix.cu:47`）。

所以二者职责不同：

1. `grid_velocity_buf`：被采样的“场值”。
2. `grid_advection_velocity_buf`：定义“从哪里采样”的回溯速度。

Host 侧通过 `enable_inplace_advection` 决定是否把第二个指针置空：

- `common/velocity_fluids_host.cu:842` 到 `common/velocity_fluids_host.cu:844`

你在 `apps/velocity_fluids.cu` 里经常看到两者都传 `old_velocity`（`apps/velocity_fluids.cu:307`），这是允许的；即使指向同一块内存，语义仍然是“一个管值、一个管回溯”。

#### `velocity_source_buf` 在论文里对应哪里？

短结论：**论文 Appendix A 的 Eq. (16)-(24) 没有显式写“点速度源”这一项**。代码里的 `estimate_velocity_source_term` 是工程扩展项。

- 论文在 Section 2.3.2 里写过：其方程“包含来自 Poisson 方程源项的体积分项（volume integral terms）”，但没有把“离散点源 buffer”作为单独实现接口写出来。
- 本仓库把它实现为可配置的 `velocity_sources`（JSON -> `velocity_source_buf`），在 projection 中额外叠加  
  `strength * dGdx(x - source_position)`（`common/velocity_fluids_optix.cu:120` 到 `common/velocity_fluids_optix.cu:125`）。
- 例子见 `configs/config_circle_buoyancy_with_sink.json:44`（配置了一个负强度 source，等效 sink）。

下面把论文 `velocity_based.pdf` Appendix A（尤其 Eq. (16)-(24)）和实现逐项对齐。

### 6.3.1 从论文方程到 `project(...)` 主体

- Eq. (12)/(16) 的“非递归直接项”，在代码里先被放进：
  - `pressure_grad_total = -(volume + pseudo_boundary + velocity_source)`  
    对应 `common/velocity_fluids_optix.cu:131` 到 `common/velocity_fluids_optix.cu:134`。
- 然后再加上 Eq. (24) 的“路径项均值”：
  - `pressure_grad_total += pressure_grad_sum / num_path_samples`  
    对应 `common/velocity_fluids_optix.cu:203`。
- 最后做速度更新：
  - `return original_vel - pressure_grad_total`  
    对应 `common/velocity_fluids_optix.cu:205`，就是 `u_new = u_old - grad p`。

另外，论文 Eq. (11) 用了 velocity shift `u(y)-u(x)` 降低奇异阶，代码里就是：

- 体积分核内用 `vel_diff = get_velocity(y) - x_vel`  
  `common/velocity_fluids_optix.cu:90`
- 伪边界项也用 `get_velocity(point.position) - x_vel`  
  `common/velocity_fluids_optix.cu:115`

### 6.3.2 三个直接估计器在代码里怎么落地

1. `estimate_volume_term`（Eq. (13) / Eq. (24) 里的 `E_V`）
   - 采样策略是强奇异球采样 `strongly_singular_ball_sample`：  
     `common/velocity_fluids_optix.cu:77`
   - 体积分核形状对应论文里的 `S(x,y)` 张量形式，代码写成  
     `Dim * dot(r_hat, vel_diff) * r_hat - vel_diff`：  
     `common/velocity_fluids_optix.cu:91`
   - `enable_antithetic_sampling` 开启时会加对称样本 `r -> -r` 降方差：  
     `common/velocity_fluids_optix.cu:81` 到 `common/velocity_fluids_optix.cu:86`
   - 样本点会乘两个指示因子：
     - 是否在流体区域（winding / Monte Carlo winding）：`is_point_outside_solid`
     - 是否在仿真盒内：`is_point_inside_simulation_box`
2. `estimate_pseudo_boundary_term`（Eq. (16) 里 `∂Ω_s \ ∂Ω`）
   - 仅无界域启用；有界域直接返回 0：  
     `common/velocity_fluids_optix.cu:106`
   - 通过 `cdf_boundary_sample(pseudo_boundary_mesh)` 在伪边界均匀面积采样：  
     `common/velocity_fluids_optix.cu:109`
3. `estimate_velocity_source_term`（实现层附加项）
   - 对每个点速度源累加 `strength * dGdx(x - x_source)`：  
     `common/velocity_fluids_optix.cu:120` 到 `common/velocity_fluids_optix.cu:125`
   - 它不是论文 Eq. (16)-(24) 的主推导项，而是工程上增加的外力/源注入通道。

`dGdx` 本身写在 `common/velocity_fluids_optix.cu:97`，并在 `common/velocity_fluids_optix.cu:99` 用
`dGdx_regularization` 截断分母，避免近场数值爆炸。

### 6.3.3 Appendix A 路径递归（Eq. (19)-(24)）到代码

论文 Appendix A 的 forward WoB 路径，在 `project(...)` 里是这套流程：

1. 采样路径起点 `x_0`（对应 `P_U`）
   - `cdf_boundary_sample(mesh, rand_state)`：`common/velocity_fluids_optix.cu:142`
2. 计算路径的非递归基项（Eq. (19)/(20) 对应的组合）
   - `source_terms = volume_indirect + pseudo_indirect + velocity_source`：  
     `common/velocity_fluids_optix.cu:147` 到 `common/velocity_fluids_optix.cu:152`
   - `length 0.5 and 1 contributions`：  
     `common/velocity_fluids_optix.cu:154` 到 `common/velocity_fluids_optix.cu:157`
3. 路径推进（对应 Eq. (21)/(22)）
   - `line_intersection_boundary_sample(...)` 采样下一跳：  
     `common/velocity_fluids_optix.cu:159`、`common/velocity_fluids_optix.cu:179`
   - `si_x = sign * num_intersections` 对应 Eq. (23) 的  
     `κ(y,x) * sgn(...)`：  
     `common/velocity_fluids_optix.cu:165`、`common/velocity_fluids_optix.cu:185`
   - 两条递归链分别落在：
     - `multiplier_n_5`（length `n+0.5`）
     - `multiplier_n`（length `n+1`）  
     定义与更新在 `common/velocity_fluids_optix.cu:169` 到 `common/velocity_fluids_optix.cu:194`
4. 截断偏置（论文里“最长路径乘 0.5”）
   - `i == path_length-1` 时 `multiplier_n *= 0.5`
   - `i == path_length` 时 `multiplier_n_5 *= 0.5; multiplier_n = 0`  
   对应 `common/velocity_fluids_optix.cu:189` 到 `common/velocity_fluids_optix.cu:194`
5. 最终按 Eq. (24) 形式，把每个路径节点贡献乘 `dGdx(x_m - x)` 累积：
   - `pressure_grad += (...) * dGdx(point_x.position - original_position)`  
     `common/velocity_fluids_optix.cu:175`、`common/velocity_fluids_optix.cu:196`

### 6.3.4 VPL 版本怎么对应 Appendix A 的“缓存子路径”

Appendix A 说先缓存子路径再连接所有评估点。代码完全按这个思路拆成两段：

1. `project_vpl_construct(...)`（只建路径，不连评估点）
   - 每条路径生成 `path_length+1` 个记录，写进 `ProjectionVPLRecord{position,value}`：  
     结构定义 `common/velocity_fluids.cuh:6`  
     写入位置 `common/velocity_fluids_optix.cu:317`、`common/velocity_fluids_optix.cu:337`、`common/velocity_fluids_optix.cu:358`
2. `project_vpl_gather(...)`（评估点阶段统一 gather）
   - 先加直接项 `-(volume + pseudo + source)`：  
     `common/velocity_fluids_optix.cu:476` 到 `common/velocity_fluids_optix.cu:479`
   - 再加“长度 0 边界直连项” `estimate_boundary_term`：  
     `common/velocity_fluids_optix.cu:455` 到 `common/velocity_fluids_optix.cu:485`
   - 最后遍历全部 `vpl_data`，累加 `value * dGdx(...)`：  
     `common/velocity_fluids_optix.cu:487` 到 `common/velocity_fluids_optix.cu:489`

host 侧调度对应 Appendix A 的 two-pass：

- 分配缓存：`vpl_data.resize(num_path_samples * (path_length + 1))`  
  `common/velocity_fluids_host.cu:881`
- 先 `project_vpl_construct` 再 `project_vpl_gather`：  
  `common/velocity_fluids_host.cu:1012` 到 `common/velocity_fluids_host.cu:1018`
- 是否走 VPL 路径由 `config.enable_vpl` 控制：  
  `common/velocity_fluids_host.cu:789`

## 6.4 Diffusion（WoB for heat equation）

`common/fluids_common_optix.cu`：

- `diffuse(...)` 实现扩散方程的 WoB 随机估计。
- 通过 `gamma_1_sample` / `gamma_1_5_sample` 采样时间尺度随机变量（2D/3D 不同）。
- 每条路径反复做 boundary intersection，累计边界贡献 + 初值项修正。

标量与向量扩散只是在模板参数上不同，流程一致。

## 6.5 Winding Number 与几何采样

`common/geometry.cuh` + `common/geometry_optix.cu`：

- `cdf_boundary_sample`：按 primitive 面积 CDF 采样边界点。
- `line_intersection_boundary_sample`：随机方向发射，统计交点并做 reservoir-style 更新。
- `winding_number_estimator`：通过随机射线与 any-hit 累积法向符号估计内外关系。
- `volume_integral_multiplier`：把 winding 变成“流体区域指示函数”。

这就是代码里大量 `blend_weight` 的来源。

---

## 7. VPL 路径为何更快

不开 VPL（pointwise）时：

- 每个网格点都要自己做完整边界路径采样，代价很高。

开 VPL 时：

1. 先用 `num_path_samples` 构建一批路径记录 `vpl_data`。
2. 对每个网格点评估时只做 gather，把路径值乘 `dGdx` 累加。

本质是把“路径构建成本”从每点评估分摊到了全局共享数据。

---

## 8. 2D 与 3D 的关键差异

1. 几何输入：
   - 2D：OBJ line 被转成“竖直薄三角片”以复用三角几何管线。
   - 3D：直接三角网格。
2. 采样维度：
   - 方向采样、奇异核、gamma 分布参数随维度变化。
3. 复杂度：
   - 3D 每步采样预算和内存压力显著更高。
4. 场源：
   - 3D 版本支持从 `smoke_source_field` 读入 2D 掩码再扩展到 3D 注入。

---

## 9. 如何“真正吃透”这套代码（建议阅读顺序）

1. `apps/velocity_fluids.cu`：只看数据流，不陷入公式。
2. `common/velocity_fluids_host.cuh`：先看 API 面。
3. `common/velocity_fluids_host.cu`：看 Scene 构造与各步骤 launch 参数。
4. `common/common.cuh` + `common/fluids_common.cuh`：看采样与回溯基础。
5. `common/velocity_fluids_optix.cu`：只盯 `project / project_vpl_construct / project_vpl_gather`。
6. `common/fluids_common_optix.cu`：把扩散路径和投影路径对照着看。
7. `common/geometry.cuh` + `common/geometry_optix.cu`：最后补几何估计细节。

如果你一次想看“每个细节”，会很累。按这个顺序分 3 轮阅读，效率会高很多：

- 第 1 轮：只抓数据流和对象关系。
- 第 2 轮：把每个 Monte Carlo 估计项映射到代码。
- 第 3 轮：再看数值稳定性与性能优化（采样预算、缓存、inplace 策略）。

---

## 10. 你接下来最该做的 5 个实验

1. 固定场景，改 `num_path_samples`（比如 `1e4 -> 1e5 -> 1e6`），观察噪声与耗时。
2. 切换 `enable_vpl`，比较质量/速度。
3. 切换 `advection_mode`（Euler/RK3/RK4），观察旋涡保持程度。
4. 把 `dGdx_regularization` 提大或减小，观察稳定性变化。
5. 分别只打开一种 diffusion，确认三种扩散路径独立生效。

---

## 11. 快速定位索引（高频跳转）

- 主循环：`apps/velocity_fluids.cu:197`
- 初始场 `scene_number`：`apps/velocity_fluids.cu:69`
- Config 解析：`common/velocity_fluids_host.cu:39`
- Scene 构造：`common/velocity_fluids_host.cu:222`
- projection API：`common/velocity_fluids_host.cu:770`
- pointwise projection launch：`common/velocity_fluids_host.cu:804`
- VPL construct/gather launch：`common/velocity_fluids_host.cu:867`, `common/velocity_fluids_host.cu:926`
- diffusion launch：`common/velocity_fluids_host.cu:1025`, `common/velocity_fluids_host.cu:1087`
- advection（host 并行）：`common/velocity_fluids_host.cu:1140`
- grid BFS fill：`common/velocity_fluids_host.cu:1298`
- 投影核（device）：`common/velocity_fluids_optix.cu:31`
- VPL 核（device）：`common/velocity_fluids_optix.cu:209`, `common/velocity_fluids_optix.cu:366`
- 扩散核（device）：`common/fluids_common_optix.cu:22`
- 几何采样核心：`common/geometry.cuh:258`, `common/geometry.cuh:343`
- winding any-hit/raygen：`common/geometry_optix.cu:3`, `common/geometry_optix.cu:69`

---

如果你愿意，我可以在下一步继续给你做一版“逐函数注释版”（按函数一段一段解释输入/输出/数学意义/潜在坑），直接覆盖 `apps/velocity_fluids.cu`、`common/velocity_fluids_host.cu` 和 `common/velocity_fluids_optix.cu` 三个核心文件。
