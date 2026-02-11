# Projection 逐行注释（`common/velocity_fluids_optix.cu`）

这份文档是对 `common/velocity_fluids_optix.cu` 里 Projection 核心实现的“接近逐行”说明。

覆盖范围：

- `project(...)`：`common/velocity_fluids_optix.cu:31`
- `project_vpl_construct(...)`：`common/velocity_fluids_optix.cu:209`
- `project_vpl_gather(...)`：`common/velocity_fluids_optix.cu:366`

阅读约定：

- 行号都是按当前仓库版本。
- 我会用“1-3 行一个说明单元”，尽量保持逐行粒度，同时避免纯机械复述。
- 数学符号默认沿用论文 Appendix A / Eq. (16)-(24)。

---

## 0) 先回答三个高频问题（参数 / `rand_state` / `source_buf`）

### 0.1 `project(...)` 每个参数的作用

对应 `common/velocity_fluids_optix.cu:31-37`：

1. `original_position`：当前评估点 `x`。
2. `rand_state`：该点评估的 RNG 状态（会被推进并写回）。
3. `grid_winding_number_buf`：winding 网格（体积分掩码/内外判定）。
4. `grid_velocity_buf`：被采样的速度场。
5. `grid_advection_velocity_buf`：回溯位置用的速度场（可空）。
6. `solid_velocity`：固体速度 `u_s`。
7. `velocity_source_buf`：点速度源数组（位置 + 强度）。
8. `velocity_source_count`：速度源数量。
9. `dt`：时间步长。
10. `acc_structure`：OptiX 场景加速结构。
11. `mesh`：真实边界。
12. `pseudo_boundary_mesh`：伪边界（无界域）。
13. `config`：采样预算与算法参数。

### 0.2 为什么一定要 `rand_state`？

因为 projection 的每一项都是 MC 采样器，需要随机序列：

- `strongly_singular_ball_sample`：`common/velocity_fluids_optix.cu:77`
- `cdf_boundary_sample`：`common/velocity_fluids_optix.cu:109`, `common/velocity_fluids_optix.cu:142`
- `line_intersection_boundary_sample`：`common/velocity_fluids_optix.cu:159`
- `volume_integral_multiplier`（可选）：`common/velocity_fluids_optix.cu:59`

并且这个状态是“每个评估点独立持久化”的：

- RayGen 读取：`common/velocity_fluids_optix.cu:510`
- RayGen 写回：`common/velocity_fluids_optix.cu:526`
- VPL construct 也会读写：`common/velocity_fluids_optix.cu:572`, `common/velocity_fluids_optix.cu:580`

Host 侧只初始化一次，不会每步重置：

- `common/velocity_fluids_host.cu:826-829`
- VPL 专用 RNG：`common/velocity_fluids_host.cu:882-885`

### 0.3 为什么有 `grid_velocity_buf` 和 `grid_advection_velocity_buf` 两个？

在 `get_velocity` 里，这两个参数职责不同（`common/velocity_fluids_optix.cu:41-47`）：

1. `grid_velocity_buf`：提供“要取的速度值”。
2. `grid_advection_velocity_buf`：提供“从哪里取值”的回溯速度（backtrace）。

当第二个指针非空时：

- 调 `get_advected_value(x, grid_advection_velocity_buf, grid_velocity_buf, dt, config)`  
  （`common/velocity_fluids_optix.cu:42-43`）

为空时：

- 直接插值 `grid_velocity_buf`（`common/velocity_fluids_optix.cu:44-47`）

Host 侧用 `enable_inplace_advection` 控制是否传空（`common/velocity_fluids_host.cu:842-844`）。

---

## 1) `project(...)` 逐行（`common/velocity_fluids_optix.cu:31-205`）

### 函数签名与输入

- `31`：模板函数，`Dim` 支持 2 或 3 维。
- `32`：`original_position` 是当前要投影的评估点 `x`；`rand_state` 是该点评估的 RNG 状态。
- `33-34`：网格场输入（winding、velocity、advection_velocity）以及固体速度。
- `35`：点速度源 buffer（位置+强度）与数量。
- `36-37`：OptiX 场景句柄、真实边界 mesh、伪边界 mesh、设备配置。
- `39`：预计算 `half_domain_size`，后续频繁用于盒内判定。

### 局部访问器 `get_velocity`

- `41`：定义局部 lambda，统一速度读取入口。
- `42-43`：若给了 `grid_advection_velocity_buf`，走 `get_advected_value(...)`（in-place advection 路径）。
- `44-47`：否则直接对 `grid_velocity_buf` 做线性插值（ClampToEdge）。
- 设计意图：同一个 projection 内兼容“直接采样速度”和“按 advection velocity 回溯采样速度”。

### 几何/域指示函数

- `50`：`is_point_outside_solid(y)` 返回体积分可见性权重（0 或接近 1，可能是软值）。
- `52`：`num_winding_samples == 0` 时，直接查预计算 `grid_winding_number_buf`。
- `53-56`：`y -> idx` 再线性采样 winding。
- `57`：有界域用 `winding`，无界域用 `1+winding`（和工程里 blend 语义一致）。
- `58-61`：否则在线 Monte Carlo 估计（`volume_integral_multiplier`），通过随机射线近似内外测试。
- `65`：`is_point_inside_simulation_box(y)` 检查 `y` 是否在仿真盒内。
- `66-69`：2D/3D 分支分别检查各轴 `abs(coord) <= half_domain_size`。

### 直接体积分项 `estimate_volume_term`

- `72-73`：定义体积分估计器，输入点 `x`、该点速度 `x_vel`、样本数 `num_samples`。
- `74`：采样半径取“能覆盖整个仿真域的球半径”（到最远角点距离）。
- `75`：KahanSum 累积，减轻大量样本下的浮点误差。
- `76`：主循环跑 `num_samples` 次。
- `77`：`strongly_singular_ball_sample` 采样 `r_vec` 和 `inv_pdf`，对应论文对强奇异核的 importance sampling。
- `78`：核分母，2D 用 `|r|^2`，3D 用 `|r|^3`。
- `79`：单位方向 `r_hat`。
- `81`：启用 antithetic 时提前把循环计数 `v` 加 1（把对称样本计到预算里）。
- `82`：内层循环次数 = `1` 或 `2`（是否 antithetic）。
- `83-86`：第二个样本取 `r -> -r`（对称采样）。
- `88`：样本位置 `y = x + r`。
- `89`：乘以两类掩码：流体可见性 * 是否在仿真盒内。
- `90`：速度差 `u(y)-u(x)`，对应论文 velocity shift。
- `91`：把 `S(x,y)*(u(y)-u(x))` 的向量形式写成 `Dim * dot(r_hat, vel_diff) * r_hat - vel_diff`。
- `94`：做常数归一化，除 `num_samples * 2*(Dim-1)*pi`。

### Green 梯度核 `dGdx`

- `97`：定义 `dGdx(r_vec)`。
- `98`：2D 分母 `|r|`，3D 分母 `|r|^2`（对应 `∇G`）。
- `99`：分母至少为 `dGdx_regularization`，抑制奇异爆炸。
- `100`：最终核值 `normalize(r) / (divisor * 2*(Dim-1)*pi)`。
- `101`：若出现 NaN/Inf，返回零向量。

### 伪边界项 `estimate_pseudo_boundary_term`

- `104-105`：定义伪边界项估计器。
- `106`：有界域直接返回 0（伪边界只用于无界域截断）。
- `107`：KahanSum 累加。
- `108`：采样 `num_samples` 次。
- `109`：在 `pseudo_boundary_mesh` 上采样点和 `inv_pdf`。
- `110`：乘以流体可见性（避免采到固体内部时带来错误贡献）。
- `111-115`：累加 `dGdx(point-x) * inv_pdf * dot(n(point), u(point)-u(x))`。
- `117`：除样本数得到均值。

### 点速度源项 `estimate_velocity_source_term`

- `120`：定义速度源项估计器。
- `121`：KahanSum 累加。
- `122`：遍历所有速度源。
- `123`：读取源位置（前 `Dim` 分量）。
- `124`：强度（第 `Dim` 分量）乘 `dGdx(x - source_position)`。
- `126`：返回总和。

备注：这个 `velocity_source_buf` 是实现扩展。论文 Appendix A 的 Eq. (16)-(24) 没有把“点源 buffer”写成独立项；论文描述的是 Poisson 源项导致的积分项，代码这里额外暴露了可配置点源接口。

### 直接项汇总

- `129`：先取 `original_vel = u(x)`。
- `131-134`：先构造直接梯度项：
  `-(volume_direct + pseudo_boundary_direct + velocity_source)`。

### 真实边界路径项（WoB 递归）

- `136`：只有真实边界存在时才做路径项（`mesh.num_primitives > 0`）。
- `137`：`pressure_grad_sum` 对所有路径样本做 Kahan 累加。
- `138`：循环 `num_path_samples` 条路径。
- `139`：注释提醒：length 0 的边界直连项在循环外/其他路径处理中体现。
- `140`：每条路径局部梯度初值为 0。

#### 路径起点与基项

- `142`：采样边界起点 `x_0` 与 `source_inv_pdf`（`P_U` 对应）。
- `143`：若点不在仿真盒内，贡献归零。
- `144-145`：取起点法线 `n(x_0)`。
- `146`：起点速度 `u(x_0)`。
- `147-152`：计算 `source_terms`（间接路径用的 `volume_indirect + pseudo_indirect + velocity_source`）。
- `154`：注释说明这一段是 length 0.5/1 的贡献。
- `155-157`：加上起点连接到评估点 `x` 的贡献：
  `dGdx(x_0-x) * source_inv_pdf * dot(n(x_0), u(x)+u(x_0)+2*(source_terms-u_s))`。

#### 第一次跳转（得到 x1）

- `159-160`：采样 `x_1`（line intersection sampling）。
- `161`：盒外则交点计数归零。
- `162-163`：读取 `x_1` 法线。
- `164`：通过法线与连线方向求符号（`+1/-1`）。
- `165`：`si_x = sign * num_intersections`，对应 Eq. (23) 的 `kappa * sgn`。
- `166`：读取 `u(x_1)`。
- `169`：初始化 `multiplier_n_5`（路径 `n+0.5` 族）。
- `171-172`：初始化 `multiplier_n`（路径 `n+1` 族）。
- `175`：把这两族在 `x_1` 的贡献加到梯度上（length 1.5/2）。

#### 后续递归跳转（x2...xM）

- `177`：`point_y` 保存“上一跳点”。
- `178`：从第 2 跳到 `path_length` 逐次推进。
- `179-180`：采样新点 `point_x`。
- `181`：盒外抑制贡献。
- `182-183`：取当前点法线。
- `184-185`：算当前步 `si_x`。
- `187-188`：两条递归链都乘当前 `si_x`，对应 Eq. (21)/(22) 的递推。
- `189-194`：截断偏置：
  - 倒数第二层把 `multiplier_n` 乘 `0.5`
  - 最后一层把 `multiplier_n_5` 乘 `0.5` 且清空 `multiplier_n`
- `196`：当前层贡献 `= (multiplier_n_5 + multiplier_n) * dGdx(point_x - x)`。
- `198`：推进 `point_y = point_x`。

#### 单条路径与总路径汇总

- `201`：单条路径的 `pressure_grad` 加入 `pressure_grad_sum`。
- `203`：路径均值加回 `pressure_grad_total`。
- `205`：返回 `u(x) - grad_p_total`。

---

## 2) `project_vpl_construct(...)` 逐行（`common/velocity_fluids_optix.cu:209-363`）

### 函数形态

- `209`：这个函数只“构建 VPL 记录”，不返回速度。
- `210-214`：输入基本和 `project(...)` 相同，只是额外有 `vpl_data_buf` 输出数组。
- `216-305`：定义了与 `project(...)` 基本同构的一组局部函数：
  - `get_velocity`
  - `is_point_outside_solid`
  - `is_point_inside_simulation_box`
  - `estimate_volume_term`（注意这里固定用 `num_volume_samples_indirect`）
  - `dGdx`
  - `estimate_pseudo_boundary_term`（固定用 `num_pseudo_boundary_samples_indirect`）
  - `estimate_velocity_source_term`

### 只缓存路径节点贡献

- `306`：有真实边界才构建路径缓存。
- `307-314`：采样起点 + 算 `source_terms`，和 `project(...)` 一致。
- `316`：注释说明写的是 length 0.5/1 贡献。
- `317-319`：`vpl_data_buf[0]` 写入第一条记录：
  - `position = x_0`
  - `value = source_inv_pdf * dot(n(x_0), u(x_0)+2*(source_terms-u_s))`
  这里没有 `u(x_eval)`，因为 eval 点未知，留到 gather 时通过 `dGdx(position - x_eval)` 连接。
- `321-334`：第一次跳转并初始化 `multiplier_n_5/multiplier_n`，逻辑同 `project(...)`。
- `337`：`vpl_data_buf[1] = {x_1, multiplier_n_5 + multiplier_n}`。
- `339-361`：继续递归推进，和 pointwise 同步更新递归乘子。
- `358`：每一层都写一条 `ProjectionVPLRecord` 到 `vpl_data_buf[i]`。

结果：每条路径输出 `path_length+1` 条记录，供后续所有评估点共享。

---

## 3) `project_vpl_gather(...)` 逐行（`common/velocity_fluids_optix.cu:366-495`）

### 函数形态

- `366`：gather 阶段返回某个评估点的最终投影后速度。
- `367-372`：输入里包含 `vpl_data_buf`（construct 的输出）。
- `374-472`：再次定义与 `project(...)` 类似的局部函数。

与 `project(...)` 的关键差别：

- `407-429` 的体积分用 `num_volume_samples_direct`（因为是点评估的直接项）。
- `439-453` 的伪边界项用 `num_pseudo_boundary_samples_direct`。
- `455-463` 新增 `estimate_boundary_term`：
  - 这是“长度 0 边界直连项”的单次采样器。
  - 返回 `inv_pdf * dot(n(point), x_vel) * dGdx(point-x)`。

### 汇总逻辑

- `474`：读 `original_vel = u(x)`。
- `476-479`：先加直接项 `-(volume + pseudo + source)`。
- `481`：路径相关项单独累计。
- `483`：有真实边界时才加路径项。
- `484-485`：先做 `num_path_samples` 次 `estimate_boundary_term`（长度 0 直连项）。
- `487`：`data_count = num_path_samples * (path_length + 1)`。
- `488-489`：遍历所有 VPL 记录，累加 `value * dGdx(vpl_position - x)`。
- `491`：除 `num_path_samples` 做均值，合并进总梯度。
- `494`：输出 `u(x) - grad_p_total`。

---

## 4) 你在调参/改代码时最容易踩的点

- `dGdx_regularization`（`common/velocity_fluids_optix.cu:99`, `common/velocity_fluids_optix.cu:434`）：
  太小会炸噪声和极值，太大则过度平滑，压力梯度偏弱。
- `enable_antithetic_sampling`（`common/velocity_fluids_optix.cu:81`, `common/velocity_fluids_optix.cu:258`, `common/velocity_fluids_optix.cu:416`）：
  开启后循环计数会手动 `+1`，别误以为 sample count 没变。
- `path_length` 截断偏置（`common/velocity_fluids_optix.cu:189-194`, `common/velocity_fluids_optix.cu:351-356`）：
  这是有意的 biased truncation，不是 bug。
- `is_point_inside_simulation_box`：
  它让无界问题在有限盒上近似；如果盒子太小，边界与体积分都会系统偏差。
- `project_vpl_construct` 写入值不含 `x_eval`：
  这是 VPL 共享的核心；不要把 `dGdx` 提前乘进去，否则会失去“对所有评估点复用”的意义。
