# DG-SWE：一维/二维不连续伽辽金浅水方程求解器
# DG-SWE: Discontinuous Galerkin Solver for the 1-D & 2-D Shallow Water Equations

[中文](#中文) | [English](#english)

---

## 中文

`dam_break.py` 是一个单文件的求解器，解平底、无摩擦的一维浅水方程
（守恒变量 U = (h, q)），算例是湿床溃坝，并与 Stoker 精确解对比。

默认算例（P=2，100 个单元，t=4 s，水深 2 m / 1 m）的结果：
黑线为 Stoker 精确解，蓝点为数值解；上游稀疏波、中间星区、下游激波
三段结构与精确解吻合，剖面单调无振荡。

![溃坝算例结果](dam_break.png)

### 数值方法

- **空间离散**：不连续伽辽金（DG）。每个单元上 P 阶多项式，配置点取
  Legendre-Gauss-Lobatto（LGL）节点；弱形式 + LGL 求积；单元界面用 HLL
  近似黎曼通量；域两端为开边界（直接取内部状态的外推通量）。
- **时间离散**：三步三阶强稳定保持 Runge-Kutta（SSPRK3），
  `dt = CFL·dx/((P+1)²·a_max)`，`a_max = max(|u| + √(g·h))`。
- **振荡控制**：Legendre 矩限制器（minmod），另加节点值钳制——h 和 q 的节点值
  不得越过相邻单元均值的范围，防止强激波前端的过冲和后端的欠冲/负水深。
  限制器保持单元均值，因此保持守恒。`--no-limiter` 可关闭。
- **初始条件**：坝在单元界面上时间断被精确表示（界面两侧节点各按所属单元
  赋值），因此初始数据无误差且镜像对称（`--h-left 2 --h-right 1` 与
  `--h-left 1 --h-right 2` 的解严格互为镜像）。

### 用法

依赖 Python 3 + numpy + matplotlib：

```bash
python dam_break.py                    # 默认：P=2，100 个单元，t=4 s，水深 2 m / 1 m
python dam_break.py -p 3 -n 200        # 3 阶多项式、200 个单元
python dam_break.py -p 0               # 退化为有限体积法（一阶）
python dam_break.py --no-limiter       # 看纯 DG 的 Gibbs 振荡
python dam_break.py --h-left 3 --h-right 0.5   # 更强的激波
python dam_break.py -h                 # 全部参数
```

运行后打印 h、u 对精确解的 L1/L2 误差和总水量守恒检查，并画出对比图
（`-o` 指定文件名）。

### 注意事项

- 只支持**湿床**溃坝（两侧水深 > 0）。
- 终止时刻必须早于波到达计算域边界的时刻（默认算例约 5.6 s），
  超过程序会拒绝运行并提示改 `-t` 或 `-L`。
- CFL（默认 1.0）：P=0 时约 1.3 以下、P≥1 时约 3 以下稳定，默认值留有裕量。
- 无限制器时水深比超过约 2:1 会不稳定；限制器默认开启，任意水深比下都稳定。

### 验证结果（Ne=100，t=4 s，与精确解比）

| 配置 | L1 误差 (h) | 说明 |
|---|---|---|
| P=0（有限体积） | 1.52 | 一阶格式 |
| P=1 + 限制器 | 0.33 | 收敛率 ≈ 1.0 |
| P=2 + 限制器（默认） | 0.30 | 收敛率 ≈ 1.0，剖面单调无振荡 |
| P=3 + 限制器 | 0.29 | 收敛率 ≈ 1.0 |
| P=2 无限制器 | 0.19 | 更锐利但可见 Gibbs 振荡 |

- 带限制器时水深比从 1.5:1 到 100:1 全部稳定（无限制器约 3:0.5 起失稳）。
- 总水量守恒到机器精度（~1e-13，含边界通量的情形）。
- 光滑问题（线性对流算子测试）：P=2 达 3 阶、P=3 达 4 阶，
  即 DG 算子本身达到 P+1 阶；溃坝问题因间断被限制器压成 1 阶（TVD 行为，
  理论预期）。想看高阶精度可 `--no-limiter` 跑光滑初始数据的算例。

---

## 二维算例：Fennema-Chaudhry 部分溃坝

`dam_break_2d.py` 把同一套 DG 方法推广到二维，复现论文
Fennema & Chaudhry (1990) 的部分溃坝基准：200 m × 200 m 平底无摩擦渠道，
厚 10 m 的坝位于 x ∈ [90, 100]，在 y ∈ [30, 105] 处开 75 m 宽的非对称
溃口，上游水深 10 m、下游 5 m，四周固壁反射，结果取 t = 7.1 s。

![二维部分溃坝结果](dam_break_2d.png)

- **方法**：四边形单元张量积 LGL 节点 DG；单元界面用法向 HLL 通量；
  坝体占据的单元不演化，其表面按反射固壁处理；二维勒让德矩限制器 +
  节点值钳制 + Jameson 型人工粘性（κ=0.5，论文式 27-30 的半离散形式）+
  湿/干守恒修正。SSPRK3 时间推进，二维默认 CFL=0.5。
- **用法**：`python dam_break_2d.py`（默认 80×80 单元）；`-n 200` 可算
  1 m 网格（约 26 分钟）。注意：单元宽度必须能整除 90、100、30、105，
  否则程序拒绝运行。
- **结果**（上图，80×80，t=7.1 s）：与论文 Fig. 5 定性吻合——溃口扇形
  涌波、角部降水凹坑、坝后回流涡、上游反射稀疏波。总水量机器精度守恒。
- **运行时间参考**：40×40 约 17 s，80×80 约 68 s（CFL 0.5）。

---

## English

`dam_break.py` is a single-file solver for the 1-D shallow water equations
(conservative variables U = (h, q)) on a flat, frictionless channel.
The test case is a wet-bed dam break, compared against the exact
Stoker (1957) solution.

Result of the default case (P=2, 100 elements, t=4 s, depths 2 m / 1 m):
the black line is the exact Stoker solution, blue dots the numerical one.
The rarefaction, the star (intermediate) region and the shock all match the
exact solution, with a monotone, oscillation-free profile.

![Dam break result](dam_break.png)

### Numerical method

- **Spatial discretization**: discontinuous Galerkin (DG). A degree-P
  polynomial per element, with collocation at Legendre-Gauss-Lobatto (LGL)
  nodes; the weak form is assembled with LGL quadrature. Element interfaces
  use the HLL approximate Riemann flux; the domain ends are open boundaries
  (extrapolated flux of the interior state).
- **Time integration**: three-stage, third-order strong-stability-preserving
  Runge-Kutta (SSPRK3), with `dt = CFL·dx/((P+1)²·a_max)`,
  `a_max = max(|u| + √(g·h))`.
- **Oscillation control**: a Legendre moment limiter (minmod), plus nodal
  clamping — nodal values of h and q may not exceed the range of the
  neighbouring cell means, preventing over-/undershoots (and negative
  depths) at strong shocks. The limiter preserves cell means, hence mass.
  Disable with `--no-limiter`.
- **Initial condition**: the dam sits exactly on an element interface and the
  discontinuity is represented exactly (interface nodes take the value of
  the element they belong to), so the initial data are error-free and mirror
  symmetric (`--h-left 2 --h-right 1` and `--h-left 1 --h-right 2` give
  exact mirror solutions).

### Usage

Requires Python 3 + numpy + matplotlib:

```bash
python dam_break.py                    # default: P=2, 100 elements, t=4 s, 2 m / 1 m
python dam_break.py -p 3 -n 200        # 3rd-order polynomials, 200 elements
python dam_break.py -p 0               # reduces to the finite volume method (1st order)
python dam_break.py --no-limiter       # see the Gibbs oscillations of raw DG
python dam_break.py --h-left 3 --h-right 0.5   # a stronger shock
python dam_break.py -h                 # all options
```

The run prints L1/L2 errors of h and u against the exact solution plus a
mass-conservation check, and plots the comparison (`-o` sets the file name).

### Caveats

- Only **wet-bed** dam breaks are supported (both depths > 0).
- The end time must precede the moment a wave reaches the domain boundary
  (about 5.6 s for the default case); otherwise the program refuses to run
  and suggests adjusting `-t` or `-L`.
- CFL (default 1.0): stable up to about 1.3 for P=0 and about 3 for P≥1;
  the default leaves a safety margin.
- Without the limiter, depth ratios above roughly 2:1 destabilize the run;
  with the limiter (default on) any depth ratio is stable.

### Verification (Ne=100, t=4 s, against the exact solution)

| Configuration | L1 error (h) | Notes |
|---|---|---|
| P=0 (finite volume) | 1.52 | first-order scheme |
| P=1 + limiter | 0.33 | convergence rate ≈ 1.0 |
| P=2 + limiter (default) | 0.30 | rate ≈ 1.0, monotone, oscillation-free |
| P=3 + limiter | 0.29 | rate ≈ 1.0 |
| P=2 without limiter | 0.19 | sharper but visible Gibbs oscillations |

- With the limiter, depth ratios from 1.5:1 to 100:1 are all stable
  (without it, instability starts around 3:0.5).
- Total water mass is conserved to machine precision (~1e-13, including
  cases with boundary fluxes).
- On a smooth problem (linear advection operator test): P=2 achieves 3rd
  order and P=3 achieves 4th, i.e. the DG operator itself delivers order
  P+1. For the dam break the limiter reduces this to 1st order at the
  discontinuities (expected TVD behaviour); to see the higher orders run a
  smooth-initial-data case with `--no-limiter`.

---

## 2-D case: Fennema-Chaudhry partial dam break

`dam_break_2d.py` extends the same DG method to two dimensions and
reproduces the partial dam break benchmark of Fennema & Chaudhry (1990):
a 200 m × 200 m flat, frictionless channel; a 10-m-thick dam at
x ∈ [90, 100]; a 75-m-wide asymmetric breach at y ∈ [30, 105]; depths
10 m upstream and 5 m downstream; reflective walls all around; results
at t = 7.1 s.

![2-D partial dam break result](dam_break_2d.png)

- **Method**: tensor-product LGL nodal DG on quadrilateral cells; normal
  HLL fluxes at interfaces; cells occupied by the dam are frozen and their
  faces act as reflective walls; 2-D Legendre moment limiter + nodal
  clamping + Jameson artificial viscosity (κ=0.5, semi-discrete form of
  the paper's eqs. 27-30) + conservative wet/dry correction. SSPRK3 time
  integration, default CFL 0.5 in 2-D.
- **Usage**: `python dam_break_2d.py` (default 80×80 elements); `-n 200`
  runs the 1-m grid (about 26 minutes). Note: the cell width must divide
  90, 100, 30 and 105, otherwise the program refuses to run.
- **Results** (figure above, 80×80, t=7.1 s): qualitatively matching
  Fig. 5 of the paper — fan-shaped flood wave through the breach, corner
  depressions, recirculation eddies behind the dam segments, reflected
  rarefaction upstream. Total water mass conserved to machine precision.
- **Runtime reference**: 40×40 about 17 s, 80×80 about 68 s (CFL 0.5).
