"""一维浅水方程的不连续伽辽金（DG）求解器：平底溃坝问题（逐行注释版）

与 dam_break.py 逻辑完全一致，每一行都附有中文注释，供阅读学习。
原版代码注释在函数级，本版注释到行级。

运行方式与原版相同，例如：python dam_break_annotated.py
"""

import argparse                     # 命令行参数解析（argparse 是 Python 标准库）

import matplotlib.pyplot as plt     # 画图库，用于绘制结果对比图
import numpy as np                  # 数值计算库，全部的向量化数组运算都在这里

G = 9.81                            # 重力加速度 [m/s^2]，浅水方程的物理常数


# ------------------------------------------------------------------ 参考单元 [-1, 1]
def lgl_nodes_weights(P):
    """P 阶多项式对应的 P+1 个 Legendre-Gauss-Lobatto 节点 xi 及求积权重 w."""
    if P == 0:                      # P=0 时没有内部点，退化为有限体积法
        return np.zeros(1), np.full(1, 2.0)          # 单元中心 1 个点，权重 2
    coef = [0.0] * P + [1.0]        # P 阶勒让德多项式 L_P 的系数（numpy 的 legval 格式）
    interior = np.polynomial.legendre.legroots(np.polynomial.legendre.legder(coef))
                                    # LGL 内部点 = L_P 的导数的根（参考单元 [-1,1] 上）
    xi = np.concatenate(([-1.0], np.sort(interior), [1.0]))
                                    # 完整节点 = 左端点 -1 + 排好序的内部点 + 右端点 1
    w = 2.0 / (P * (P + 1)) / np.polynomial.legendre.legval(xi, coef) ** 2
                                    # LGL 权重的闭式公式，配对这套节点做数值积分
    return xi, w                    # 返回节点位置和积分权重


def diff_matrix(xi):
    """节点插值多项式的求导矩阵 D（du/dxi = D @ u），由重心权构造."""
    n = len(xi)                     # 节点个数 = P+1
    bary = np.array([1.0 / np.prod(xi[j] - np.delete(xi, j)) for j in range(n)])
                                    # 重心权 b_j：数值稳定的插值权重
    D = np.outer(1.0 / bary, bary) / (xi[:, None] - xi[None, :] + np.eye(n))
                                    # 求导矩阵的非对角元素（加单位阵避免除以 0）
    D[np.diag_indices(n)] = 0.0     # 先把对角线清零（上面用 eye 掩掉了）
    D[np.diag_indices(n)] = -D.sum(axis=1)           # 对角线 = 该行其余元素之和取负
    return D                        # 恒等性质：D 乘常数向量 = 0（常数导数为零）


# ------------------------------------------------------------------ 通量
def flux(U):
    """物理通量 F(U) = (q, q^2/h + g*h^2/2)."""
    h, q = U[..., 0], U[..., 1]     # 取出水深 h 和单宽流量 q（最后一维的两个分量）
    return np.stack((q, q * q / h + 0.5 * G * h * h), axis=-1)
                                    # 质量通量是 q；动量通量 = 动量输运 + 压力项


def hll_flux(UL, UR):
    """界面左右状态 UL、UR 之间的 HLL 数值通量（最后一维是 (h, q)）."""
    hL, qL = UL[..., 0], UL[..., 1]                  # 左状态的水深和流量
    hR, qR = UR[..., 0], UR[..., 1]                  # 右状态的水深和流量
    uL, uR = qL / hL, qR / hR                        # 左右流速 u = q/h
    cL, cR = np.sqrt(G * hL), np.sqrt(G * hR)        # 浅水波速 c = sqrt(g*h)
    FL, FR = flux(UL), flux(UR)                      # 左右状态的物理通量
    SL = np.minimum(uL - cL, uR - cR)                # 界面向左传播的最快波速估计
    SR = np.maximum(uL + cL, uR + cR)                # 界面向右传播的最快波速估计
    F = (SR[..., None] * FL - SL[..., None] * FR
         + (SL * SR)[..., None] * (UR - UL)) / (SR - SL)[..., None]
                                    # HLL 公式：两个波之间的中间扇区通量（守恒）
    F[SL >= 0] = FL[SL >= 0]        # 两个波都向右：界面完全是左状态，取 F(UL)
    F[SR <= 0] = FR[SR <= 0]        # 两个波都向左：界面完全是右状态，取 F(UR)
    return F                        # 返回每个界面的数值通量


# ------------------------------------------------------------------ DG 半离散格式
def rhs(U, D, w, dx):
    """半离散方程 dU/dt 的右端项，U 的形状为 (单元数, P+1, 2).

    弱形式（分部积分一次，J = dx/2 为雅可比）：
        J*w_k*dU_k/dt = sum_i w_i*D_ik*f_i - (右端面通量 - 左端面通量)
    """
    J = 0.5 * dx                    # 参考单元 [-1,1] 映射到物理单元的雅可比
    Fn = np.empty((U.shape[0] + 1, 2))               # 准备 Ne+1 个界面的通量数组
    Fn[1:-1] = hll_flux(U[:-1, -1], U[1:, 0])        # 内部界面：左单元末节点 vs 右单元首节点
    Fn[0] = flux(U[0, 0])           # 左边界（开边界）：直接用内部状态的外推通量
    Fn[-1] = flux(U[-1, -1])        # 右边界（开边界）：同上
    R = (D.T @ (w[:, None] * flux(U))) / (J * w)[None, :, None]      # 体积分项
                                    # 分部积分搬出来的 -D^T 项；除以 (J*w) 归到节点上
    R[:, 0] += Fn[:-1] / (J * w[0])                  # 左端面的通量提升（lifted flux）
    R[:, -1] -= Fn[1:] / (J * w[-1])                 # 右端面的通量提升（符号为减）
    return R                        # 返回 dU/dt，形状与 U 相同


def max_speed(U):
    """最大的特征速度 |u| + c，用于确定时间步长."""
    h, q = U[..., 0], U[..., 1]    # 取出水深和流量
    return np.max(np.abs(q / h) + np.sqrt(G * h))    # 全场最大的 |u| + c（含激波处）


# ------------------------------------------------------------------ 限制器
def legendre_basis(xi):
    """V[i, k] = L_k(xi_i). 节点值 u = V @ a 的 Legendre 系数 a 用 V 的逆求得."""
    V = np.column_stack([np.polynomial.legendre.legval(xi, [0.0] * k + [1.0])
                         for k in range(len(xi))])
                                    # V 矩阵：第 k 列是 L_k 在各节点上的取值
    return V, np.linalg.inv(V)      # 返回 V（系数->节点）和 V^{-1}（节点->系数）


def minmod(x, y):
    """同号时取绝对值较小的那个，异号时取 0."""
    return np.where(x * y > 0, np.sign(x) * np.minimum(np.abs(x), np.abs(y)), 0.0)
                                    # x、y 同号选小的（保守的斜率），异号说明有极值，置零


def limit(U, V, Vinv, w):
    """矩限制器：把每个单元的多项式写成 u = sum_k a_k*L_k，从最高阶开始做

        a_k <- minmod(a_k, (a_{k-1}^{右邻} - a_{k-1}^{左邻}) / (4k(2k-1)))

    某一阶不需要限制就停止（更低阶的系数原样保留），所以光滑区的线性部分不受影响。
    只改高阶系数，单元均值 a_0 不变，因此保持守恒、能抑制激波附近的振荡。"""
    a = np.einsum('eiv,ki->ekv', U, Vinv)            # 节点值 -> 勒让德系数（模态表示）
    for k in range(a.shape[1] - 1, 0, -1):           # 从最高阶 k=P 往低阶逐级检查
        d = np.empty_like(a[:, k - 1])               # 准备邻居差分（限制 a_k 的界）
        d[1:-1] = a[2:, k - 1] - a[:-2, k - 1]       # 内部单元：跨左右两邻的中心差分
        d[0] = 2.0 * (a[1, k - 1] - a[0, k - 1])     # 最左单元：单侧差分（放大 2 倍）
        d[-1] = 2.0 * (a[-1, k - 1] - a[-2, k - 1])  # 最右单元：单侧差分（放大 2 倍）
        new = minmod(a[:, k], d / (4.0 * k * (2.0 * k - 1)))
                                    # a_k 与邻居趋势比较：趋势里没有的起伏就削掉
        if np.all(new == a[:, k]):  # 本阶所有单元都不需要限制
            break                   # 更低阶更不会超，直接结束（省时间）
        a[:, k] = new               # 否则记下本阶的新系数，继续检查下一阶
    W = np.einsum('ekv,ik->eiv', a, V)               # 勒让德系数 -> 节点值

    # 节点值钳制：矩限制器只保证单元均值单调，强激波时节点值仍可能越过相邻
    # 单元均值的范围（激波前端的过冲、后端以及下游侧的欠冲甚至负水深）。
    # 这里要求节点值落在 [min(m,mL,mR), max(m,mL,mR)] 内，超出时把多项式向
    # 本单元均值收缩（均值不变，保持守恒），h 和 q 用同一个收缩系数。
    h = W[..., 0]                   # 取出限制后的节点水深
    m = (h * w).sum(axis=1) / w.sum()                # 每个单元的水深均值（LGL 求积）
    mL, mR = m.copy(), m.copy()     # 准备左右邻居的均值
    mL[1:], mR[:-1] = m[:-1], m[1:]                  # 错位一格得到 mL（左邻）、mR（右邻）
    lo = np.minimum(np.minimum(m, mL), mR)           # 节点值允许的下界（三均值的最小）
    hi = np.maximum(np.maximum(m, mL), mR)           # 节点值允许的上界（三均值的最大）
    tiny = 1e-14                    # 防止除零的小常数
    th_lo = np.where(h.min(axis=1) < lo, (m - lo) / np.maximum(m - h.min(axis=1), tiny), 1.0)
                                    # 节点最小值低于下界时：需要的收缩系数（<1）
    th_hi = np.where(h.max(axis=1) > hi, (hi - m) / np.maximum(h.max(axis=1) - m, tiny), 1.0)
                                    # 节点最大值高于上界时：同样收缩（两侧取更严的）
    theta = np.minimum(th_lo, th_hi)[:, None]        # 每单元一个收缩系数（广播到各节点）
    W[..., 0] = m[:, None] + theta * (h - m[:, None])   # 水深：均值不动，起伏收缩
    mq = (W[..., 1] * w).sum(axis=1) / w.sum()       # 流量均值（收缩后重算，保持守恒）
    W[..., 1] = mq[:, None] + theta * (W[..., 1] - mq[:, None])   # 流量：同系数收缩
    return W                        # 返回限制后的节点值


# ------------------------------------------------------------------ 时间推进
def solve(U, dx, D, w, cfl, t_end, limiter=None):
    """用 SSPRK3 把 U 从 t=0 推进到 t_end；limiter 是每个 RK 阶段之后作用的光滑化算子."""
    P = len(w) - 1                  # 多项式阶数（节点数减一）
    limiter = limiter or (lambda X: X)               # 没有限制器时用恒等算子
    t = 0.0                         # 当前时间从 0 开始
    while t < t_end:                # 时间主循环：直到算到 t_end
        dt = cfl * dx / ((P + 1) ** 2 * max_speed(U))    # CFL 时间步长（P 高则步长小）
        dt = min(dt, t_end - t)     # 最后一步正好落在 t_end 上
        k1 = rhs(U, D, w, dx)       # RK 第一阶段：当前状态的斜率
        k2 = rhs(limiter(U + dt * k1), D, w, dx)         # 第二阶段：欧拉预测后过限制器再算斜率
        k3 = rhs(limiter(U + 0.25 * dt * (k1 + k2)), D, w, dx)
                                    # 第三阶段：加权预测后过限制器再算斜率
        U = limiter(U + dt / 6.0 * (k1 + k2 + 4.0 * k3)) # 三斜率加权更新，再过一次限制器
        if not np.all(np.isfinite(U)):                   # 检查是否出现 NaN/Inf
            raise RuntimeError("解发散了：请减小 --cfl，或增加单元数")
                                    # 发散就明确报错，而不是悄悄输出垃圾结果
        t += dt                     # 时间前进一步
    return U                        # 返回终态


# ------------------------------------------------------------------ 溃坝问题
def dam_break_ic(x, hL, hR, xd):
    """初始条件：坝 x = xd 左侧水深 hL，右侧水深 hR，水体静止.

    界面上的节点每边各存一份，所以坝恰在单元边界上时（默认网格），间断可以
    精确落在界面上：左单元全部取 hL、右单元全部取 hR，初始数据镜像对称且无
    初始误差。坝落在单元内部时，该单元内按节点位置分段。
    """
    left_of_dam = x[:, -1:] <= xd   # 单元右边缘在坝左侧 → 整个单元取 hL
    right_of_dam = x[:, :1] >= xd   # 单元左边缘在坝右侧 → 整个单元取 hR
    h = np.where(left_of_dam, hL, np.where(right_of_dam, hR, np.where(x <= xd, hL, hR)))
                                    # 坝在单元内部时才按节点位置分段（保序：x<=xd 取 hL）
    return np.stack((h, np.zeros_like(h)), axis=-1)   # 流量初始为 0（静止水体）


def dam_break_star(hL, hR):
    """湿床溃坝的星区状态（Stoker 1957），返回 (h*, u*, c*, 激波速度 s).

    星区水深 h* 是两条关系的交点，用二分法求：
        稀疏波：u* = 2*(cL - c*)，其中 c* = sqrt(g*h*)
        激波：  u* = (h* - hR)*sqrt(g*(h* + hR)/(2*h*hR))
    """
    cL = np.sqrt(G * hL)            # 左侧未扰动区的波速
    lo, hi = min(hL, hR), max(hL, hR)                # 二分区间：h* 一定在两者之间
    for _ in range(100):            # 100 次二分，精度远超双精度需要
        hm = 0.5 * (lo + hi)        # 取中点
        u_rare = 2.0 * (cL - np.sqrt(G * hm))        # 稀疏波关系给出的星区流速
        u_shock = (hm - hR) * np.sqrt(G * (hm + hR) / (2.0 * hm * hR))
                                    # 激波 Rankine-Hugoniot 关系给出的星区流速
        if u_rare > u_shock:        # 两条曲线的相对位置决定往哪边收缩区间
            lo = hm                 # h* 在中点右侧
        else:
            hi = hm                 # h* 在中点左侧
    hs = 0.5 * (lo + hi)            # 收敛后的星区水深
    cs = np.sqrt(G * hs)            # 星区波速
    us = 2.0 * (cL - cs)            # 星区流速（由稀疏波关系）
    s = us * hs / (hs - hR) if hs != hR else 0.0     # 激波速度（Rankine-Hugoniot；hs=hR 时无激波）
    return hs, us, cs, s            # 返回星区状态和激波速度


def dam_break_exact(x, t, hL, hR, xd):
    """湿床溃坝精确解在时刻 t 的 (h, u).

    结构（hL > hR）：未扰动区(hL) | 左行稀疏波 | 星区(h*, u*) | 右行激波 | 未扰动区(hR)
    """
    if hL < hR:                     # 右侧水更深：解是镜像（x -> 2*xd - x，u -> -u）
        h, u = dam_break_exact(2.0 * xd - x, t, hR, hL, xd)   # 用镜像情形递归求解
        return h, -u                # 流速反号，水深不变
    cL = np.sqrt(G * hL)            # 左侧波速
    hs, us, cs, s = dam_break_star(hL, hR)           # 星区状态和激波速度

    xi = (x - xd) / t               # 自相似变量：解只依赖 (x-xd)/t
    c = (2.0 * cL - xi) / 3.0       # 稀疏波内部的水深对应的波速（自相似剖面）
    h = np.where(xi < -cL, hL,      # 稀疏波还没到：左侧未扰动区
                 np.where(xi < us - cs, c * c / G,          # 稀疏波内：抛物线剖面
                          np.where(xi < s, hs, hR)))        # 星区，激波之后回到 hR
    u = np.where(xi < -cL, 0.0,     # 左侧静止
                 np.where(xi < us - cs, 2.0 * (cL - c),     # 稀疏波内的流速剖面
                          np.where(xi < s, us, 0.0)))       # 星区均匀流速，右侧静止
    return h, u                     # 返回精确解


def main():
    ap = argparse.ArgumentParser(description="一维 DG 浅水方程求解器：溃坝问题")
                                    # 命令行解析器
    ap.add_argument("-p", "--order", type=int, default=2, help="多项式阶数 P（0 即有限体积法）")
    ap.add_argument("-n", "--elements", type=int, default=100, help="单元数")
    ap.add_argument("--cfl", type=float, default=1.0,
                    help="CFL 数：dt = CFL*dx/((P+1)^2*a_max)，P=0 时约 1.3 以下稳定，P>=1 时约 3 以下稳定")
    ap.add_argument("-t", "--t-end", type=float, default=4.0, help="终止时间 [s]")
    ap.add_argument("-L", "--length", type=float, default=50.0, help="计算域长度 [m]（坝在正中间）")
    ap.add_argument("--h-left", type=float, default=2.0, help="坝左侧初始水深 [m]")
    ap.add_argument("--h-right", type=float, default=1.0, help="坝右侧初始水深 [m]")
    ap.add_argument("-o", "--output", default="dam_break.png", help="输出图片文件名")
    ap.add_argument("--no-limiter", action="store_false", dest="limiter",
                    help="关闭限制器（纯 DG：间断更锐利但有 Gibbs 振荡；水深比超过约 2 时会不稳定）")
    args = ap.parse_args()          # 解析实际传入的参数

    L, xd = args.length, 0.5 * args.length           # 计算域 [0, L]，坝在正中间
    if args.h_left <= 0.0 or args.h_right <= 0.0:    # 只支持湿床
        ap.error("只支持湿床溃坝：两侧水深都必须大于 0")
    # 开边界不能正确处理波传出计算域的情况，所以终止时刻必须早于波到达边界的时刻
    _, _, _, s = dam_break_star(args.h_left, args.h_right)   # 星区状态（拿激波速度）
    v_left = max(np.sqrt(G * args.h_left), -s)       # 向左传播最快的波速（波速或激波反号）
    v_right = max(np.sqrt(G * args.h_right), s)      # 向右传播最快的波速
    t_edge = min(xd / v_left, (L - xd) / v_right)    # 最快的波到达最近边界的时刻
    if args.t_end > t_edge:         # 终止时刻超过波到达边界的时刻
        ap.error(f"t = {args.t_end:g} s 时波已到达计算域边界（最早 {t_edge:.2f} s），"
                 f"之后结果无效。请减小 -t，或增大 -L")

    P, Ne = args.order, args.elements                # 多项式阶数和单元数
    dx = L / Ne                     # 单元宽度
    xi, w = lgl_nodes_weights(P)    # 参考单元上的 LGL 节点和求积权重
    D = diff_matrix(xi)             # 求导矩阵
    x = dx * (np.arange(Ne)[:, None] + 0.5 * (xi + 1.0)[None, :])   # 节点物理坐标

    limiter = None                  # 先假设不用限制器
    if args.limiter:                # 限制器开启时（默认）
        V, Vinv = legendre_basis(xi)                 # 勒让德基（只需构造一次）
        limiter = lambda X: limit(X, V, Vinv, w)     # 包成单参数算子

    U0 = dam_break_ic(x, args.h_left, args.h_right, xd)      # 初始条件
    U = solve(U0, dx, D, w, args.cfl, args.t_end, limiter)   # 主计算：时间推进到 t_end
    h, u = U[..., 0], U[..., 1] / U[..., 0]                  # 从守恒变量还原原始变量

    # 误差范数（用求积权重做积分）和质量守恒检查
    he, ue = dam_break_exact(x, args.t_end, args.h_left, args.h_right, xd)
                                    # 精确解（在同样的节点上取值）
    Jw = 0.5 * dx * w[None, :]      # 每个节点的积分权重（物理坐标下）
    print(f"溃坝算例：t = {args.t_end} s，{Ne} 个单元，P = {P}，CFL = {args.cfl}，"
          f"限制器：{'开' if args.limiter else '关'}")
    for name, num, ex in (("h", h, he), ("u", u, ue)):        # 对水深和流速各算一遍
        err = np.abs(num - ex)      # 逐点误差绝对值
        print(f"  {name} 的误差：L1 = {np.sum(Jw * err):.3e}，L2 = {np.sqrt(np.sum(Jw * err**2)):.3e}")
                                    # L1 加权平均误差；L2 均方根型误差
    mass0, mass = np.sum(Jw * U0[..., 0]), np.sum(Jw * h)     # 初始和终态的总水量
    print(f"  总水量的相对变化（只有边界通量能改变它）：{(mass - mass0) / mass0:.2e}")

    # 画图
    xf = np.linspace(0.0, L, 4000)  # 画精确解用的细网格
    hf, uf = dam_break_exact(xf, args.t_end, args.h_left, args.h_right, xd)
                                    # 精确解（画连续曲线）
    label = f"DG, P = {P}, {Ne} elements" + (", limited" if args.limiter and P > 0 else "")
                                    # 图例文字
    fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)   # 上下两格：h 和 u
    for a, num, ex, ylabel in ((ax[0], h, hf, "water depth h [m]"), (ax[1], u, uf, "velocity u [m/s]")):
        a.plot(xf, ex, "k-", lw=1.5, label="Exact (Stoker)")  # 精确解：黑实线
        a.plot(x.ravel(), num.ravel(), "C0.-", lw=1, ms=3, label=label)   # 数值解：蓝点线
        a.set_ylabel(ylabel)        # 纵轴标签
        ymin, _ = a.get_ylim()      # 顶部留白给图例
        a.set_ylim(ymin, np.max(ex) + 0.35 * (np.max(ex) - ymin))
        a.grid(alpha=0.3)           # 淡网格线
        a.legend(loc="upper right") # 图例放右上角
    ax[1].set_xlabel("x [m]")       # 只有下格需要横轴标签（sharex 共享横轴）
    fig.suptitle(f"Dam break (hL = {args.h_left:g} m, hR = {args.h_right:g} m) at t = {args.t_end:g} s")
                                    # 总标题
    fig.tight_layout()              # 自动排版
    fig.savefig(args.output, dpi=150)               # 保存图片
    plt.show()                      # 弹出窗口显示（无界面环境下会警告但无害）


if __name__ == "__main__":          # 作为脚本运行时才执行 main
    main()                          # 程序入口
