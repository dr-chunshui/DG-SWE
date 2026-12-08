"""一维浅水方程的不连续伽辽金（DG）求解器：平底溃坝问题

控制方程（平底、无摩擦，守恒变量 U = (h, q)，q = h*u）：
    h_t + q_x = 0
    q_t + (q^2/h + g*h^2/2)_x = 0

空间离散：每个单元上用 P 阶多项式，配置在 Legendre-Gauss-Lobatto（LGL）
          节点上（节点 DG），界面用 HLL 数值通量，两端为开边界。
振荡控制：Legendre 矩限制器（minmod）加节点值钳制（h 和 q 都不得越过相邻
          单元均值的范围），抑制激波两侧的过冲/欠冲；--no-limiter 关闭。
时间离散：三步三阶强稳定保持 Runge-Kutta（SSPRK3），
          时间步长 dt = CFL*dx/((P+1)^2*a_max)，a_max = max(|u| + c)。
参考解：  湿床溃坝的精确解（Stoker 解：稀疏波 + 星区 + 激波），用于对比。

用法：
    python dam_break.py                      # 默认参数
    python dam_break.py -p 2 -n 200          # 2 阶多项式，200 个单元
    python dam_break.py -t 4 --cfl 1.0 -o out.png
    python dam_break.py --no-limiter         # 关闭限制器，看纯 DG 的表现
    python dam_break.py -h                    # 查看全部参数

注意：只支持湿床溃坝（两侧水深 > 0）；终止时刻必须早于波到达计算域边界的时刻
     （默认算例约为 5.6 s），否则程序会提示减小 -t 或增大 -L。

依赖：numpy、matplotlib
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

G = 9.81  # 重力加速度 [m/s^2]


# ------------------------------------------------------------------ 参考单元 [-1, 1]
def lgl_nodes_weights(P):
    """P 阶多项式对应的 P+1 个 Legendre-Gauss-Lobatto 节点 xi 及求积权重 w."""
    if P == 0:  # 退化为有限体积法：单元中心一个点
        return np.zeros(1), np.full(1, 2.0)
    coef = [0.0] * P + [1.0]  # P 阶 Legendre 多项式 L_P
    interior = np.polynomial.legendre.legroots(np.polynomial.legendre.legder(coef))
    xi = np.concatenate(([-1.0], np.sort(interior), [1.0]))
    w = 2.0 / (P * (P + 1)) / np.polynomial.legendre.legval(xi, coef) ** 2
    return xi, w


def diff_matrix(xi):
    """节点插值多项式的求导矩阵 D（du/dxi = D @ u），由重心权构造."""
    n = len(xi)
    bary = np.array([1.0 / np.prod(xi[j] - np.delete(xi, j)) for j in range(n)])
    D = np.outer(1.0 / bary, bary) / (xi[:, None] - xi[None, :] + np.eye(n))
    D[np.diag_indices(n)] = 0.0
    D[np.diag_indices(n)] = -D.sum(axis=1)  # 对角线：行和为零
    return D


# ------------------------------------------------------------------ 通量
def flux(U):
    """物理通量 F(U) = (q, q^2/h + g*h^2/2)."""
    h, q = U[..., 0], U[..., 1]
    return np.stack((q, q * q / h + 0.5 * G * h * h), axis=-1)


def hll_flux(UL, UR):
    """界面左右状态 UL、UR 之间的 HLL 数值通量（最后一维是 (h, q)）."""
    hL, qL = UL[..., 0], UL[..., 1]
    hR, qR = UR[..., 0], UR[..., 1]
    uL, uR = qL / hL, qR / hR
    cL, cR = np.sqrt(G * hL), np.sqrt(G * hR)  # 浅水波速 c = sqrt(g*h)
    FL, FR = flux(UL), flux(UR)
    SL = np.minimum(uL - cL, uR - cR)  # 左波速估计
    SR = np.maximum(uL + cL, uR + cR)  # 右波速估计
    F = (SR[..., None] * FL - SL[..., None] * FR
         + (SL * SR)[..., None] * (UR - UL)) / (SR - SL)[..., None]
    F[SL >= 0] = FL[SL >= 0]  # 两个波都向右：取左侧状态
    F[SR <= 0] = FR[SR <= 0]  # 两个波都向左：取右侧状态
    return F


# ------------------------------------------------------------------ DG 半离散格式
def rhs(U, D, w, dx):
    """半离散方程 dU/dt 的右端项，U 的形状为 (单元数, P+1, 2).

    弱形式（分部积分一次，J = dx/2 为雅可比）：
        J*w_k*dU_k/dt = sum_i w_i*D_ik*f_i - (右端面通量 - 左端面通量)
    """
    J = 0.5 * dx
    # 界面数值通量：内部界面用 HLL，两端直接用物理通量（开边界）
    Fn = np.empty((U.shape[0] + 1, 2))
    Fn[1:-1] = hll_flux(U[:-1, -1], U[1:, 0])
    Fn[0] = flux(U[0, 0])
    Fn[-1] = flux(U[-1, -1])
    R = (D.T @ (w[:, None] * flux(U))) / (J * w)[None, :, None]  # 体积分项
    R[:, 0] += Fn[:-1] / (J * w[0])  # 左端面
    R[:, -1] -= Fn[1:] / (J * w[-1])  # 右端面
    return R


def max_speed(U):
    """最大的特征速度 |u| + c，用于确定时间步长."""
    h, q = U[..., 0], U[..., 1]
    return np.max(np.abs(q / h) + np.sqrt(G * h))


# ------------------------------------------------------------------ 限制器
def legendre_basis(xi):
    """V[i, k] = L_k(xi_i). 节点值 u = V @ a 的 Legendre 系数 a 用 V 的逆求得."""
    V = np.column_stack([np.polynomial.legendre.legval(xi, [0.0] * k + [1.0])
                         for k in range(len(xi))])
    return V, np.linalg.inv(V)


def minmod(x, y):
    """同号时取绝对值较小的那个，异号时取 0."""
    return np.where(x * y > 0, np.sign(x) * np.minimum(np.abs(x), np.abs(y)), 0.0)


def limit(U, V, Vinv, w):
    """矩限制器：把每个单元的多项式写成 u = sum_k a_k*L_k，从最高阶开始做

        a_k <- minmod(a_k, (a_{k-1}^{右邻} - a_{k-1}^{左邻}) / (4k(2k-1)))

    某一阶不需要限制就停止（更低阶的系数原样保留），所以光滑区的线性部分不受影响。
    只改高阶系数，单元均值 a_0 不变，因此保持守恒、能抑制激波附近的振荡。"""
    a = np.einsum('eiv,ki->ekv', U, Vinv)  # 节点值 -> Legendre 系数
    for k in range(a.shape[1] - 1, 0, -1):
        d = np.empty_like(a[:, k - 1])
        d[1:-1] = a[2:, k - 1] - a[:-2, k - 1]  # 跨左右两个邻单元的中心差分
        d[0] = 2.0 * (a[1, k - 1] - a[0, k - 1])  # 计算域两端：单侧差分
        d[-1] = 2.0 * (a[-1, k - 1] - a[-2, k - 1])
        new = minmod(a[:, k], d / (4.0 * k * (2.0 * k - 1)))
        if np.all(new == a[:, k]):
            break
        a[:, k] = new
    W = np.einsum('ekv,ik->eiv', a, V)  # Legendre 系数 -> 节点值

    # 节点值钳制：矩限制器只保证单元均值单调，强激波时节点值仍可能越过相邻
    # 单元均值的范围（激波前端的过冲、后端以及下游侧的欠冲甚至负水深）。
    # 这里要求节点值落在 [min(m,mL,mR), max(m,mL,mR)] 内，超出时把多项式向
    # 本单元均值收缩（均值不变，保持守恒），h 和 q 用同一个收缩系数。
    h = W[..., 0]
    m = (h * w).sum(axis=1) / w.sum()
    mL, mR = m.copy(), m.copy()
    mL[1:], mR[:-1] = m[:-1], m[1:]
    lo = np.minimum(np.minimum(m, mL), mR)
    hi = np.maximum(np.maximum(m, mL), mR)
    tiny = 1e-14
    th_lo = np.where(h.min(axis=1) < lo, (m - lo) / np.maximum(m - h.min(axis=1), tiny), 1.0)
    th_hi = np.where(h.max(axis=1) > hi, (hi - m) / np.maximum(h.max(axis=1) - m, tiny), 1.0)
    theta = np.minimum(th_lo, th_hi)[:, None]
    W[..., 0] = m[:, None] + theta * (h - m[:, None])
    mq = (W[..., 1] * w).sum(axis=1) / w.sum()
    W[..., 1] = mq[:, None] + theta * (W[..., 1] - mq[:, None])
    return W


# ------------------------------------------------------------------ 时间推进
def solve(U, dx, D, w, cfl, t_end, limiter=None):
    """用 SSPRK3 把 U 从 t=0 推进到 t_end；limiter 是每个 RK 阶段之后作用的光滑化算子."""
    P = len(w) - 1
    limiter = limiter or (lambda X: X)
    t = 0.0
    while t < t_end:
        dt = cfl * dx / ((P + 1) ** 2 * max_speed(U))
        dt = min(dt, t_end - t)  # 最后一步正好落在 t_end 上
        k1 = rhs(U, D, w, dx)
        k2 = rhs(limiter(U + dt * k1), D, w, dx)
        k3 = rhs(limiter(U + 0.25 * dt * (k1 + k2)), D, w, dx)
        U = limiter(U + dt / 6.0 * (k1 + k2 + 4.0 * k3))
        if not np.all(np.isfinite(U)):
            raise RuntimeError("解发散了：请减小 --cfl，或增加单元数")
        t += dt
    return U


# ------------------------------------------------------------------ 溃坝问题
def dam_break_ic(x, hL, hR, xd):
    """初始条件：坝 x = xd 左侧水深 hL，右侧水深 hR，水体静止.

    界面上的节点每边各存一份，所以坝恰在单元边界上时（默认网格），间断可以
    精确落在界面上：左单元全部取 hL、右单元全部取 hR，初始数据镜像对称且无
    初始误差。坝落在单元内部时，该单元内按节点位置分段。
    """
    left_of_dam = x[:, -1:] <= xd  # 单元右边缘在坝左侧 → 整个单元取 hL
    right_of_dam = x[:, :1] >= xd  # 单元左边缘在坝右侧 → 整个单元取 hR
    h = np.where(left_of_dam, hL, np.where(right_of_dam, hR, np.where(x <= xd, hL, hR)))
    return np.stack((h, np.zeros_like(h)), axis=-1)
    return np.stack((h, np.zeros_like(h)), axis=-1)


def dam_break_star(hL, hR):
    """湿床溃坝的星区状态（Stoker 1957），返回 (h*, u*, c*, 激波速度 s).

    星区水深 h* 是两条关系的交点，用二分法求：
        稀疏波：u* = 2*(cL - c*)，其中 c* = sqrt(g*h*)
        激波：  u* = (h* - hR)*sqrt(g*(h* + hR)/(2*h*hR))
    """
    cL = np.sqrt(G * hL)
    lo, hi = min(hL, hR), max(hL, hR)
    for _ in range(100):
        hm = 0.5 * (lo + hi)
        u_rare = 2.0 * (cL - np.sqrt(G * hm))
        u_shock = (hm - hR) * np.sqrt(G * (hm + hR) / (2.0 * hm * hR))
        if u_rare > u_shock:
            lo = hm
        else:
            hi = hm
    hs = 0.5 * (lo + hi)
    cs = np.sqrt(G * hs)
    us = 2.0 * (cL - cs)
    s = us * hs / (hs - hR) if hs != hR else 0.0  # 激波速度（Rankine-Hugoniot）
    return hs, us, cs, s


def dam_break_exact(x, t, hL, hR, xd):
    """湿床溃坝精确解在时刻 t 的 (h, u).

    结构（hL > hR）：未扰动区(hL) | 左行稀疏波 | 星区(h*, u*) | 右行激波 | 未扰动区(hR)
    """
    if hL < hR:  # 右侧水更深：解是镜像（x -> 2*xd - x，u -> -u）
        h, u = dam_break_exact(2.0 * xd - x, t, hR, hL, xd)
        return h, -u
    cL = np.sqrt(G * hL)
    hs, us, cs, s = dam_break_star(hL, hR)

    xi = (x - xd) / t  # 相似变量
    c = (2.0 * cL - xi) / 3.0  # 稀疏波内的波速
    h = np.where(xi < -cL, hL,
                 np.where(xi < us - cs, c * c / G, np.where(xi < s, hs, hR)))
    u = np.where(xi < -cL, 0.0,
                 np.where(xi < us - cs, 2.0 * (cL - c), np.where(xi < s, us, 0.0)))
    return h, u


def main():
    ap = argparse.ArgumentParser(description="一维 DG 浅水方程求解器：溃坝问题")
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
                    help="关闭限制器（纯 DG：间断更锐利但有 Gibbs 振荡；水深比超过约 2 时"
                         "会不稳定，结果发散或失真）")
    args = ap.parse_args()

    L, xd = args.length, 0.5 * args.length  # 计算域 [0, L]，坝位于 xd
    if args.h_left <= 0.0 or args.h_right <= 0.0:
        ap.error("只支持湿床溃坝：两侧水深都必须大于 0")
    # 开边界不能正确处理波传出计算域的情况，所以终止时刻必须早于波到达边界的时刻
    _, _, _, s = dam_break_star(args.h_left, args.h_right)
    v_left = max(np.sqrt(G * args.h_left), -s)  # 向左最快的波速
    v_right = max(np.sqrt(G * args.h_right), s)  # 向右最快的波速
    t_edge = min(xd / v_left, (L - xd) / v_right)
    if args.t_end > t_edge:
        ap.error(f"t = {args.t_end:g} s 时波已到达计算域边界（最早 {t_edge:.2f} s），"
                 f"之后结果无效。请减小 -t，或增大 -L")

    P, Ne = args.order, args.elements
    dx = L / Ne
    xi, w = lgl_nodes_weights(P)
    D = diff_matrix(xi)
    x = dx * (np.arange(Ne)[:, None] + 0.5 * (xi + 1.0)[None, :])  # 节点物理坐标

    limiter = None
    if args.limiter:  # P = 0 时限制器不起作用
        V, Vinv = legendre_basis(xi)
        limiter = lambda X: limit(X, V, Vinv, w)

    U0 = dam_break_ic(x, args.h_left, args.h_right, xd)
    U = solve(U0, dx, D, w, args.cfl, args.t_end, limiter)
    h, u = U[..., 0], U[..., 1] / U[..., 0]

    # 误差范数（用求积权重做积分）和质量守恒检查
    he, ue = dam_break_exact(x, args.t_end, args.h_left, args.h_right, xd)
    Jw = 0.5 * dx * w[None, :]
    print(f"溃坝算例：t = {args.t_end} s，{Ne} 个单元，P = {P}，CFL = {args.cfl}，"
          f"限制器：{'开' if args.limiter else '关'}")
    for name, num, ex in (("h", h, he), ("u", u, ue)):
        err = np.abs(num - ex)
        print(f"  {name} 的误差：L1 = {np.sum(Jw * err):.3e}，L2 = {np.sqrt(np.sum(Jw * err**2)):.3e}")
    mass0, mass = np.sum(Jw * U0[..., 0]), np.sum(Jw * h)
    print(f"  总水量的相对变化（只有边界通量能改变它）：{(mass - mass0) / mass0:.2e}")

    # 画图
    xf = np.linspace(0.0, L, 4000)
    hf, uf = dam_break_exact(xf, args.t_end, args.h_left, args.h_right, xd)
    label = f"DG, P = {P}, {Ne} elements" + (", limited" if args.limiter and P > 0 else "")
    fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    for a, num, ex, ylabel in ((ax[0], h, hf, "water depth h [m]"), (ax[1], u, uf, "velocity u [m/s]")):
        a.plot(xf, ex, "k-", lw=1.5, label="Exact (Stoker)")
        a.plot(x.ravel(), num.ravel(), "C0.-", lw=1, ms=3, label=label)
        a.set_ylabel(ylabel)
        ymin, _ = a.get_ylim()
        a.set_ylim(ymin, np.max(ex) + 0.35 * (np.max(ex) - ymin))  # 顶部留白给图例
        a.grid(alpha=0.3)
        a.legend(loc="upper right")
    ax[1].set_xlabel("x [m]")
    fig.suptitle(f"Dam break (hL = {args.h_left:g} m, hR = {args.h_right:g} m) at t = {args.t_end:g} s")
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
