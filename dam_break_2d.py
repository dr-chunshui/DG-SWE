"""二维浅水方程的不连续伽辽金（DG）求解器：Fennema-Chaudhry 部分溃坝算例

算例出自 Fennema & Chaudhry (1990), "Explicit methods for 2-D transient
free-surface flows", J. Hydraulic Eng. 116(8)（Fig. 3）：200 m x 200 m
平底无摩擦渠道，厚 10 m 的坝位于 x ∈ [90, 100]，在 y ∈ [30, 105] 处开
75 m 宽的溃口（非对称），上游水深 10 m、下游 5 m，四周固壁反射，
结果取 t = 7.1 s（此时涌波已充分发展、波前到达对岸）。

数值方法（与一维版 dam_break.py 同族）：
    空间：四边形单元上的张量积 LGL 节点 DG（x、y 各用 P 阶多项式），
          单元界面用法向 HLL 数值通量；域边界与坝体表面为反射固壁，
          坝体占据的单元不演化、其表面按反射固壁处理。
    时间：SSPRK3，dt = CFL*min(dx,dy)/((P+1)^2*a_max)。
    限制器：二维勒让德矩限制器（minmod，x、y 两方向分别逐级做）+
            节点值钳制（保持单元均值，h 与动量用同一收缩系数）。

用法：
    python dam_break_2d.py                  # 默认 P=1，80x80 单元，t=7.1 s
    python dam_break_2d.py -p 2 -n 80       # 2 阶多项式
    python dam_break_2d.py --no-limiter     # 关闭限制器
    python dam_break_2d.py -h               # 全部参数

依赖：numpy、matplotlib，以及同目录的 dam_break.py（共用参考单元工具）。
注意：单元宽度必须能整除 90、100、30、105（例如 n=40, 80, 200 均可），
      否则坝体无法与网格对齐，程序会拒绝运行。
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from dam_break import diff_matrix, lgl_nodes_weights, minmod

G = 9.81                                # 重力加速度 [m/s^2]

# 算例几何（与论文 Fig. 3 一致）
DAM_X = (90.0, 100.0)                   # 坝体的 x 范围（厚 10 m）
OPEN_Y = (30.0, 105.0)                  # 溃口的 y 范围（宽 75 m，非对称）
H_UP, H_DOWN = 10.0, 5.0                # 上游、下游初始水深 [m]
H_FLOOR = 0.05                          # 节点水深的正性下限 [m]（防角部干化失稳）
V_CAP = 15.0                            # 均值速度上限 [m/s]（物理上限约 12）


# ------------------------------------------------------------------ 通量
def flux_x(U):
    """x 方向物理通量 F = (q, q^2/h + g h^2/2, q r/h)，U 的最后维是 (h, q, r)."""
    h, q, r = U[..., 0], U[..., 1], U[..., 2]
    return np.stack((q, q * q / h + 0.5 * G * h * h, q * r / h), axis=-1)


def flux_y(U):
    """y 方向物理通量 F = (r, q r/h, r^2/h + g h^2/2)."""
    h, q, r = U[..., 0], U[..., 1], U[..., 2]
    return np.stack((r, q * r / h, r * r / h + 0.5 * G * h * h), axis=-1)


def mirror(U, along_x):
    """固壁的虚拟状态：法向速度反号，切向速度保持（镜面反射）."""
    W = U.copy()
    W[..., 1 if along_x else 2] *= -1.0     # x 界面反 q，y 界面反 r
    return W


def hll_normal(UL, UR, along_x):
    """法向 HLL 数值通量。along_x=True 时界面法向为 +x，否则为 +y."""
    nx, ny = (1.0, 0.0) if along_x else (0.0, 1.0)
    hL, qL, rL = UL[..., 0], UL[..., 1], UL[..., 2]
    hR, qR, rR = UR[..., 0], UR[..., 1], UR[..., 2]
    uLn = (qL * nx + rL * ny) / hL          # 左状态的法向速度
    uRn = (qR * nx + rR * ny) / hR
    cL, cR = np.sqrt(G * hL), np.sqrt(G * hR)
    FL = np.stack((uLn * hL, uLn * qL + 0.5 * G * hL * hL * nx,
                   uLn * rL + 0.5 * G * hL * hL * ny), axis=-1)
    FR = np.stack((uRn * hR, uRn * qR + 0.5 * G * hR * hR * nx,
                   uRn * rR + 0.5 * G * hR * hR * ny), axis=-1)
    SL = np.minimum(uLn - cL, uRn - cR)     # 左行波速估计
    SR = np.maximum(uLn + cL, uRn + cR)     # 右行波速估计
    F = (SR[..., None] * FL - SL[..., None] * FR
         + (SL * SR)[..., None] * (UR - UL)) / (SR - SL)[..., None]
    F[SL >= 0] = FL[SL >= 0]
    F[SR <= 0] = FR[SR <= 0]
    return F


def face_flux(U, solid, along_x):
    """某一方向所有界面的数值通量（含外墙反射、流体-坝体反射、坝内零通量）.

    返回：along_x=True 时 (Ne_x+1, Ne_y, ny, 4)；否则 (Ne_x, Ne_y+1, nx, 4).
    """
    Nx, Ny = solid.shape
    nv = U.shape[-1]                         # 变量个数（h, q, r）
    if along_x:
        Un = np.moveaxis(U, 2, 0)                # (节点x, Nx, Ny, ny, 3)
        first, last = Un[0], Un[-1]              # xi=-1 与 xi=+1 上的状态
        fL = np.empty((Nx + 1, Ny, U.shape[3], nv))  # 界面左/右侧状态
        fR = np.empty_like(fL)
        fL[0], fR[0] = mirror(first[0], True), first[0]              # x=0 外墙
        fL[1:-1], fR[1:-1] = last[:-1], first[1:]                    # 内部界面
        fL[-1], fR[-1] = last[-1], mirror(last[-1], True)            # x=L 外墙
        sl = np.zeros((Nx + 1, Ny), dtype=bool)  # 界面左侧是坝体
        sr = np.zeros_like(sl)                   # 界面右侧是坝体
        sl[1:-1], sr[1:-1] = solid[:-1], solid[1:]
        fL[sr & ~sl] = mirror(fR[sr & ~sl], True)
        fR[sl & ~sr] = mirror(fL[sl & ~sr], True)
        F = hll_normal(fL, fR, True)
        F[sl & sr] = 0.0                         # 坝体内部界面：零通量
        return F
    Un = np.moveaxis(U, 3, 0)                    # (节点y, Nx, Ny, nx, 3)
    first, last = Un[0], Un[-1]                  # eta=-1 与 eta=+1 上的状态
    fL = np.empty((Nx, Ny + 1, U.shape[2], nv))
    fR = np.empty_like(fL)
    fL[:, 0], fR[:, 0] = mirror(first[:, 0], False), first[:, 0]  # y=0 外墙
    fL[:, 1:-1], fR[:, 1:-1] = last[:, :-1, :], first[:, 1:, :]   # 内部界面
    fL[:, -1], fR[:, -1] = last[:, -1, :], mirror(last[:, -1, :], False)
    sl = np.zeros((Nx, Ny + 1), dtype=bool)
    sr = np.zeros_like(sl)
    sl[:, 1:-1], sr[:, 1:-1] = solid[:, :-1], solid[:, 1:]
    m1 = sr & ~sl                            # 右侧是坝、左侧是流体
    fL[m1] = mirror(fR[m1], False)           # 镜像流体侧
    m2 = sl & ~sr                            # 左侧是坝、右侧是流体
    fR[m2] = mirror(fL[m2], False)
    F = hll_normal(fL, fR, False)
    F[sl & sr] = 0.0
    return F                                 # (Ne_x, Ne_y+1, nx, 4)


def rhs(U, Dw, w, dx, dy, solid):
    """半离散右端项 dU/dt。张量积弱形式：x、y 体积分 + 界面通量提升."""
    Jx, Jy = 0.5 * dx, 0.5 * dy
    Fx, Fy = flux_x(U), flux_y(U)
    # 体积分：测试节点 (p,q)，对通量节点的对应方向求和
    R = np.einsum('ap,EFabv->EFpbv', Dw, Fx) / (Jx * w[None, :, None, None] * w[None, None, :, None])
    R += np.einsum('bq,EFbpv->EFpqv', Dw, Fy) / (Jy * w[None, None, :, None])
    Fnx = face_flux(U, solid, True)          # (Ne_x+1, Ne_y, ny, 4)
    Fny = face_flux(U, solid, False)         # (Ne_x, Ne_y+1, nx, 4)
    R[:, :, 0, :] += Fnx[:-1] / (Jx * w[0] * w[None, None, :, None])    # xi=-1 端面
    R[:, :, -1, :] -= Fnx[1:] / (Jx * w[-1] * w[None, None, :, None])   # xi=+1 端面
    R[:, :, :, 0] += Fny[:, :-1] / (Jy * w[0] * w[None, None, :, None]) # eta=-1 端面
    R[:, :, :, -1] -= Fny[:, 1:] / (Jy * w[-1] * w[None, None, :, None])# eta=+1 端面
    R[solid] = 0.0                           # 坝体单元不演化
    return R


def max_speed(U):
    """全场最大特征速度 |u|+|v| + c，用于确定时间步长."""
    h, q, r = U[..., 0], U[..., 1], U[..., 2]
    return np.max((np.abs(q) + np.abs(r)) / h + np.sqrt(G * h))


# ------------------------------------------------------------------ 限制器
def limit(U, V, Vinv, w, solid):
    """二维矩限制器 + 节点值钳制。先在勒让德系数空间沿 x、y 分别逐级 minmod，
    再回节点空间做钳制（节点值不越过相邻单元均值范围）。单元均值始终不变。"""
    A = np.einsum('ka,lb,EFabv->EFklv', Vinv, Vinv, U)       # 节点值 -> 勒让德系数
    for k in range(A.shape[2] - 1, 0, -1):                   # x 方向，从最高阶开始
        b = np.empty_like(A[:, :, k - 1, :])
        b[1:-1] = A[2:, :, k - 1, :] - A[:-2, :, k - 1, :]
        b[0] = 2.0 * (A[1, :, k - 1, :] - A[0, :, k - 1, :])
        b[-1] = 2.0 * (A[-1, :, k - 1, :] - A[-2, :, k - 1, :])
        A[:, :, k, :] = minmod(A[:, :, k, :], b / (4.0 * k * (2.0 * k - 1)))
    for l in range(A.shape[3] - 1, 0, -1):                   # y 方向，同理
        b = np.empty_like(A[:, :, :, l - 1])
        b[:, 1:-1] = A[:, 2:, :, l - 1] - A[:, :-2, :, l - 1]
        b[:, 0] = 2.0 * (A[:, 1, :, l - 1] - A[:, 0, :, l - 1])
        b[:, -1] = 2.0 * (A[:, -1, :, l - 1] - A[:, -2, :, l - 1])
        A[:, :, :, l] = minmod(A[:, :, :, l], b / (4.0 * l * (2.0 * l - 1)))
    W = np.einsum('ik,EFklv,jl->EFijv', V, A, V)             # 系数 -> 节点值

    # 节点值钳制：h 不得越过本单元与相邻单元均值的范围（坝体邻居用自身均值代替）
    wq = w[:, None] * w[None, :]                             # 二维求积权重（总和 4）
    h = W[..., 0]
    m = (h * wq).sum(axis=(2, 3)) / wq.sum()                 # 单元均值
    mW, mE, mS, mN = m.copy(), m.copy(), m.copy(), m.copy()
    mW[1:], mE[:-1], mS[:, 1:], mN[:, :-1] = m[:-1], m[1:], m[:, :-1], m[:, 1:]
    nb = np.zeros_like(solid)                                # 左邻是坝的单元
    nb[1:] = solid[:-1] & ~solid[1:]; mW[nb] = m[nb]
    nb = np.zeros_like(solid)                                # 右邻是坝
    nb[:-1] = solid[1:] & ~solid[:-1]; mE[nb] = m[nb]
    nb = np.zeros_like(solid)                                # 下邻是坝
    nb[:, 1:] = solid[:, :-1] & ~solid[:, 1:]; mS[nb] = m[nb]
    nb = np.zeros_like(solid)                                # 上邻是坝
    nb[:, :-1] = solid[:, 1:] & ~solid[:, :-1]; mN[nb] = m[nb]
    stacked = np.stack((m, mW, mE, mS, mN))
    lo, hi = stacked.min(axis=0), stacked.max(axis=0)
    lo = np.maximum(lo, H_FLOOR)            # 正性保持：节点水深不得低于绝对下限
    tiny = 1e-14
    th_lo = np.where(h.min(axis=(2, 3)) < lo,
                     np.clip((m - lo) / np.maximum(m - h.min(axis=(2, 3)), tiny), 0.0, 1.0), 1.0)
    th_hi = np.where(h.max(axis=(2, 3)) > hi,
                     (hi - m) / np.maximum(h.max(axis=(2, 3)) - m, tiny), 1.0)
    theta = np.minimum(th_lo, th_hi)[..., None, None]
    W[..., 0] = m[..., None, None] + theta * (h - m[..., None, None])
    for v in (1, 2):                                         # 动量用同一收缩系数
        mv = (W[..., v] * wq).sum(axis=(2, 3)) / wq.sum()
        W[..., v] = mv[..., None, None] + theta * (W[..., v] - mv[..., None, None])
    return W


# ------------------------------------------------------------------ 时间推进
def _nb_solid(solid, di, dj):
    """单元 (i,j) 在 (di,dj) 方向上的邻居是否为坝体（出界视为是）."""
    Nx, Ny = solid.shape
    out = np.zeros_like(solid)
    dest = (slice(max(0, -di), Nx - max(0, di)), slice(max(0, -dj), Ny - max(0, dj)))
    ssrc = (slice(max(0, di), Nx - max(0, -di)), slice(max(0, dj), Ny - max(0, -dj)))
    out[dest] = solid[ssrc]
    return out


def fix_drying(U, solid, wq, floor):
    """湿/干与欠冲修正：流体单元均值低于绝对下限 H_FLOOR、或低于流体邻居均
    值的 1/2（剪切层锯齿欠冲）时，从最富的流体邻居做守恒重分配（全局水量
    严格不变），并把两个单元的节点值按新均值等比缩放（速度不变）。宽广的
    物理降水区不受影响（其邻居均值同样低，相对下限不起作用）。"""
    h = U[..., 0]
    m = (h * wq).sum(axis=(2, 3)) / wq.sum()
    # 流体邻居均值的最小值（固体/出界邻居用 +inf，不拖低下限）
    inf = np.full(m.shape, np.inf)
    mW = np.where(_nb_solid(solid, 1, 0), inf, np.roll(m, 1, 0)); mW[0] = np.inf
    mE = np.where(_nb_solid(solid, -1, 0), inf, np.roll(m, -1, 0)); mE[-1] = np.inf
    mS = np.where(_nb_solid(solid, 0, 1), inf, np.roll(m, 1, 1)); mS[:, 0] = np.inf
    mN = np.where(_nb_solid(solid, 0, -1), inf, np.roll(m, -1, 1)); mN[:, -1] = np.inf
    nb_min = np.minimum(np.minimum(mW, mE), np.minimum(mS, mN))
    floor_local = np.maximum(floor, 0.7 * nb_min)        # 相对下限：抗剪切层锯齿
    bad = np.argwhere((~solid) & (m < floor_local))
    for e, f in bad:
        need = floor_local[e, f] - m[e, f]
        best, best_m = None, floor_local[e, f]           # 找均值最高的流体邻居
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ee, ff = e + di, f + dj
            if 0 <= ee < m.shape[0] and 0 <= ff < m.shape[1] and not solid[ee, ff]:
                if m[ee, ff] > best_m and m[ee, ff] > floor:
                    best, best_m = (ee, ff), m[ee, ff]
        if best is None:
            continue
        give = min(need, m[best] - floor)
        if give <= 0 or m[e, f] <= 1e-12:
            continue
        s_dst = (m[e, f] + give) / m[e, f]     # 缺水单元：均值抬高
        s_src = (m[best] - give) / m[best]     # 富水单元：均值降低
        for (ii, jj), s in ((best, s_src), ((e, f), s_dst)):
            h_old = U[ii, jj, ..., 0]
            U[ii, jj, ..., 0] = h_old * s
            U[ii, jj, ..., 1] *= s             # 动量同缩 → 速度保持不变
            U[ii, jj, ..., 2] *= s
    # 速度钳制：均值速度超过 V_CAP 的单元按比例缩放动量。物理上本流场的速度
    # 不超过 ~12 m/s；射流边缘的大动量薄水单元若不限速，会持续抽干自身并
    # 使 a_max 爆炸。全局钳制切断这一恶性循环。
    m = (U[..., 0] * wq).sum(axis=(2, 3)) / wq.sum()
    mq = (U[..., 1] * wq).sum(axis=(2, 3)) / wq.sum()
    mr = (U[..., 2] * wq).sum(axis=(2, 3)) / wq.sum()
    um = np.hypot(mq, mr) / np.maximum(m, 1e-12)
    over = (~solid) & (um > V_CAP)
    if np.any(over):
        sc = np.ones_like(m)
        sc[over] = V_CAP / um[over]
        U[..., 1] *= sc[..., None, None]
        U[..., 2] *= sc[..., None, None]


# ------------------------------------------------------------------ 人工粘性
def artificial_viscosity(U, solid, wq, kappa, dt, dx, dy, amax):
    """Jameson 型人工粘性（论文 §Artificial Viscosity 的半离散等价形式）.

    基于单元均值的二阶差分耗散：传感器 nu = |h_{i+1}-2h_i+h_{i-1}| /
    (|h_{i+1}|+2|h_i|+|h_{i-1}|) 在光滑区接近 0、仅在间断附近非零，因此
    光滑区的解几乎不受影响，只在涌波和角部欠冲处提供耗散。每步增量按
    kappa * 局部CFL * 跨面差值 缩放（构造性稳定），跨面伸缩求和为零，
    全局水量严格守恒；与坝体相邻的面不加。"""
    Nx, Ny = solid.shape
    M = (U * wq[None, None, :, :, None]).sum(axis=(2, 3)) / wq.sum()   # 单元均值
    D = np.zeros_like(M)
    for axis in (0, 1):                      # x、y 两个方向分别做
        d = dx if axis == 0 else dy
        cfl_local = amax * dt / d            # 该方向的局部 CFL 数
        if axis == 0:
            num = np.abs(M[2:] - 2 * M[1:-1] + M[:-2]).max(axis=2)
            den = (np.abs(M[2:]) + 2 * np.abs(M[1:-1]) + np.abs(M[:-2])).max(axis=2) + 1e-12
            nu = np.zeros((Nx, Ny)); nu[1:-1] = num / den
            ef = np.zeros((Nx - 1, Ny)); sl = np.zeros((Nx - 1, Ny), dtype=bool)
            sl[:] = solid[:-1] | solid[1:]
            ef[:] = kappa * cfl_local * np.maximum(nu[:-1], nu[1:]); ef[sl] = 0.0
            inc = ef[..., None] * (M[1:] - M[:-1])
            D[:-1] += inc; D[1:] -= inc
        else:
            num = np.abs(M[:, 2:] - 2 * M[:, 1:-1] + M[:, :-2]).max(axis=2)
            den = (np.abs(M[:, 2:]) + 2 * np.abs(M[:, 1:-1]) + np.abs(M[:, :-2])).max(axis=2) + 1e-12
            nu = np.zeros((Nx, Ny)); nu[:, 1:-1] = num / den
            ef = np.zeros((Nx, Ny - 1)); sl = np.zeros((Nx, Ny - 1), dtype=bool)
            sl[:] = solid[:, :-1] | solid[:, 1:]
            ef[:] = kappa * cfl_local * np.maximum(nu[:, :-1], nu[:, 1:]); ef[sl] = 0.0
            inc = ef[..., None] * (M[:, 1:] - M[:, :-1])
            D[:, :-1] += inc; D[:, 1:] -= inc
    U += D[:, :, None, None, :]              # 同一增量加到单元所有节点（均值平移）


def solve(U, dx, dy, Dw, w, cfl, t_end, limiter, solid, U_solid, kappa):
    """SSPRK3 主循环；每阶段后过限制器与湿/干修正，每步末施加人工粘性."""
    P = w.size - 1
    wq = w[:, None] * w[None, :]
    t, steps = 0.0, 0
    while t < t_end:
        a = max_speed(U)
        dt = min(cfl * min(dx, dy) / ((P + 1) ** 2 * a), t_end - t)
        k1 = rhs(U, Dw, w, dx, dy, solid)
        U1 = limiter(U + dt * k1); U1[solid] = U_solid[solid]
        fix_drying(U1, solid, wq, H_FLOOR)
        k2 = rhs(U1, Dw, w, dx, dy, solid)
        U2 = limiter(U + 0.25 * dt * (k1 + k2)); U2[solid] = U_solid[solid]
        fix_drying(U2, solid, wq, H_FLOOR)
        k3 = rhs(U2, Dw, w, dx, dy, solid)
        U = limiter(U + dt / 6.0 * (k1 + k2 + 4.0 * k3)); U[solid] = U_solid[solid]
        artificial_viscosity(U, solid, wq, kappa, dt, dx, dy, a)
        fix_drying(U, solid, wq, H_FLOOR)
        if not np.all(np.isfinite(U)):
            raise RuntimeError("解发散了：请减小 --cfl 或降低阶数")
        t += dt; steps += 1
    return U, steps


# ------------------------------------------------------------------ 算例
def make_initial(L, n, p):
    """网格、坝体掩码和初始条件。返回求解所需的全部网格量."""
    d = L / n
    for c in (*DAM_X, *OPEN_Y):              # 坝体与溃口边界必须落在网格线上
        if abs(c / d - round(c / d)) > 1e-9:
            raise SystemExit(f"单元宽度 {d:g} m 无法对齐坐标 {c:g} m：请调整 -n")
    xi, w = lgl_nodes_weights(p)
    Dw = diff_matrix(xi) * w[:, None]
    cx = d * (np.arange(n) + 0.5)            # 单元中心坐标
    cy = d * (np.arange(n) + 0.5)
    in_dam_x = (cx > DAM_X[0]) & (cx < DAM_X[1])
    in_open_y = (cy >= OPEN_Y[0]) & (cy <= OPEN_Y[1])
    solid = in_dam_x[:, None] & ~in_open_y[None, :]
    # 初始水深：按单元赋值（以坝体中线 x=95 分界），保证初始间断落在单元
    # 界面上、单元内不带斜率，限制器对初始场是恒等的
    U0 = np.zeros((n, n, xi.size, xi.size, 3))
    U0[..., 0] = np.where(cx < 0.5 * (DAM_X[0] + DAM_X[1]), H_UP, H_DOWN)[:, None, None, None]
    return U0, U0.copy(), solid, xi, w, Dw, d, cx, cy


def plot(U, solid, cx, cy, d, t, outfile):
    """画水深云图+等值线和速度矢量场，与论文 Fig. 4-5 对照."""
    mean_h = U[..., 0].mean(axis=(2, 3))                     # 单元平均水深
    mean_h = np.where(solid, np.nan, mean_h)                 # 坝体留洞（同论文 Fig.4）
    mean_u = (U[..., 1] / U[..., 0]).mean(axis=(2, 3))
    mean_v = (U[..., 2] / U[..., 0]).mean(axis=(2, 3))
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 6.4))
    levels = np.arange(4.75, 10.51, 0.25)
    im = ax[0].contourf(cx, cy, mean_h.T, levels=levels, cmap="YlGnBu")
    fig.colorbar(im, ax=ax[0], label="water depth h [m]")
    ax[0].contour(cx, cy, mean_h.T, levels=levels[::2], colors="k", linewidths=0.4)
    step = max(1, cx.size // 30)
    ax[1].quiver(cx[::step], cy[::step],
                 mean_u.T[::step, ::step], mean_v.T[::step, ::step],
                 np.hypot(mean_u, mean_v).T[::step, ::step], cmap="plasma")
    for a in ax:
        for y0, y1 in ((0.0, OPEN_Y[0]), (OPEN_Y[1], 200.0)):    # 两段坝体
            a.add_patch(plt.Rectangle((DAM_X[0], y0), DAM_X[1] - DAM_X[0],
                                      y1 - y0, fc="0.4", ec="k"))
        a.set_xlabel("x [m]"); a.set_ylabel("y [m]"); a.set_aspect("equal")
    ax[0].set_title(f"water depth, t = {t:g} s")
    ax[1].set_title("velocity vectors")
    fig.suptitle("Fennema-Chaudhry (1990) partial dam break, 200 m x 200 m")
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)

    # 三维透视图（45 度方位角），模仿论文 Fig. 4-6 的水面透视图
    fig2 = plt.figure(figsize=(11, 8))
    ax3 = fig2.add_subplot(projection="3d")
    Xg, Yg = np.meshgrid(cx, cy)
    surf = ax3.plot_surface(Xg, Yg, mean_h.T, cmap="YlGnBu",
                            rcount=60, ccount=60, linewidth=0.3,
                            edgecolor=(0.3, 0.4, 0.5, 0.4))
    ax3.view_init(elev=32, azim=-45)
    ax3.set_xlabel("x [m]"); ax3.set_ylabel("y [m]"); ax3.set_zlabel("h [m]")
    ax3.set_zlim(4.0, 11.0)
    ax3.set_box_aspect((1, 1, 0.35))
    ax3.set_title(f"water surface, t = {t:g} s (45° view)")
    fig2.tight_layout()
    name, ext = outfile.rsplit(".", 1)
    fig2.savefig(name + "_3d." + ext, dpi=150)
    plt.show()


def main():
    ap = argparse.ArgumentParser(description="二维 DG 浅水方程求解器：部分溃坝（Fennema-Chaudhry 1990）")
    ap.add_argument("-p", "--order", type=int, default=1, help="多项式阶数 P")
    ap.add_argument("-n", "--elements", type=int, default=80, help="每方向单元数（须对齐坝体坐标）")
    ap.add_argument("--cfl", type=float, default=0.5, help="CFL 数（二维默认 0.5，强反射时更稳）")
    ap.add_argument("-t", "--t-end", type=float, default=7.1, help="终止时间 [s]")
    ap.add_argument("-L", "--length", type=float, default=200.0, help="计算域边长 [m]")
    ap.add_argument("-o", "--output", default="dam_break_2d.png", help="输出图片文件名")
    ap.add_argument("--no-limiter", action="store_false", dest="limiter",
                    help="关闭限制器（纯 DG，强间断处会振荡甚至失稳）")
    ap.add_argument("--kappa", type=float, default=0.5,
                    help="人工粘性系数（默认 0.5，论文式 27-30；设 0 关闭）")
    args = ap.parse_args()

    U0, U_solid, solid, xi, w, Dw, d, cx, cy = make_initial(args.length, args.elements, args.order)
    limiter = None
    if args.limiter:
        from dam_break import legendre_basis                 # 与一维版共用勒让德基
        V, Vinv = legendre_basis(xi)
        limiter = lambda X: limit(X, V, Vinv, w, solid)
    Jw = (0.5 * d) ** 2 * (w[:, None] * w[None, :])          # 二维求积权重（物理坐标）
    fluid = ~solid
    mass0 = (Jw[None, None] * U0[..., 0] * fluid[:, :, None, None]).sum()
    print(f"部分溃坝：t = {args.t_end} s，{args.elements}x{args.elements} 单元，P = {args.order}，"
          f"CFL = {args.cfl}，限制器：{'开' if args.limiter else '关'}")
    U, steps = solve(U0, d, d, Dw, w, args.cfl, args.t_end, limiter, solid, U_solid, args.kappa)
    mass = (Jw[None, None] * U[..., 0] * fluid[:, :, None, None]).sum()
    print(f"  时间步数 = {steps}，水深范围 = [{U[..., 0][fluid].min():.4f}, {U[..., 0][fluid].max():.4f}] m，"
          f"人工粘性 kappa = {args.kappa:g}")
    print(f"  总水量（流体区）的相对变化：{(mass - mass0) / mass0:.2e}")
    plot(U, solid, cx, cy, d, args.t_end, args.output)


if __name__ == "__main__":
    main()
