"""生成 dam_break.py 的程序流程图 (flowchart.png)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(11.5, 15))
ax.set_xlim(0, 10.5)
ax.set_ylim(2.6, 15.6)
ax.axis("off")

BOX = "#dbeafe"; DEC = "#fde68a"; DET = "#dcfce7"; EDGE = "#334155"

def box(cx, cy, w, h, text, fc=BOX, fs=10.5):
    ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                                boxstyle="round,pad=0.06", fc=fc, ec=EDGE, lw=1.2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, linespacing=1.45)

def diamond(cx, cy, w, h, text, fs=10.5):
    ax.add_patch(Polygon([(cx, cy + h/2), (cx + w/2, cy), (cx, cy - h/2), (cx - w/2, cy)],
                         closed=True, fc=DEC, ec=EDGE, lw=1.2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, linespacing=1.4)

def arrow(x1, y1, x2, y2, style="-|>", ls="-", color=EDGE):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=1.2, linestyle=ls,
                                shrinkA=0, shrinkB=0))

CX, W, H = 3.3, 5.4, 1.0

ax.text(5.25, 15.3, "dam_break.py 程序流程图", ha="center", fontsize=15, weight="bold")

box(CX, 14.4, W, H, "解析命令行参数\n(-p 阶数, -n 单元数, --cfl, -t, -L, --h-left/right)")
box(CX, 12.9, W, H, "守卫检查：两侧水深 > 0？\n-t 未超过波到达边界的时刻？\n（不满足 → 报错退出）")
box(CX, 11.4, W, H, "初始化网格与算子\nLGL 节点/权重 w、求导矩阵 D、\n物理坐标 x = 单元中心 + dx/2·ξ")
box(CX, 9.9, W, H, "构造限制器（默认开启）\n勒让德基 V 与 V⁻¹\n（--no-limiter 时跳过）")
box(CX, 8.4, W, H, "初始条件：按单元赋水深\n坝左侧 hL、右侧 hR，静止")
diamond(CX, 6.7, W, 1.25, "还有时间要推进吗？\n( t < t_end ? )", fs=10)
box(CX, 4.8, W, 1.5, "SSPRK3 推进一步\n① dt = CFL·dx/((P+1)²·a_max)\n"
                     "② k1, k2, k3 三个阶段\n③ 每阶段后过限制器，U 加权更新")

# 主干箭头
for y1, y2 in ((13.9, 13.4), (12.4, 11.9), (10.9, 10.4), (9.4, 8.9), (7.9, 7.33)):
    arrow(CX, y1, CX, y2)
arrow(CX, 6.07, CX, 5.55)
ax.text(CX + 0.12, 5.8, "是", fontsize=10, color="#166534")

# 循环回路（左侧）
arrow(0.6, 4.8, 0.25, 4.8, style="-", color="#166534")
arrow(0.25, 4.8, 0.25, 6.7, style="-", color="#166534")
arrow(0.25, 6.7, 0.55, 6.7, color="#166534")
ax.text(0.16, 5.75, "循环", fontsize=9.5, color="#166534", rotation=90, ha="center")

# 退出循环（右侧走廊）
arrow(6.0, 6.7, 6.32, 6.7, style="-", color="#7c2d12")
arrow(6.32, 6.7, 6.32, 3.2, style="-", color="#7c2d12")
arrow(6.32, 3.2, 6.02, 3.2, color="#7c2d12")
ax.text(6.14, 7.0, "否", fontsize=10, color="#7c2d12")

box(CX, 3.2, W, 1.0, "与 Stoker 精确解对比：L1/L2 误差、\n水量守恒检查；画图并保存")

# 右侧细节框
ax.text(8.55, 7.6, "细节", ha="center", fontsize=11, weight="bold", color="#475569")
box(8.55, 6.4, 3.6, 1.5, "rhs(U)：半离散右端项\n内部界面 HLL 数值通量\n体积分 + 两端面通量提升", DET, fs=9.5)
box(8.55, 4.4, 3.6, 1.9, "limit(U)：矩限制器\n节点值 → 勒让德系数\n从高阶到低阶逐级 minmod\n→ 回到节点值\n最后 h、q 逐节点钳制", DET, fs=9.5)
arrow(6.05, 5.5, 6.72, 6.15, style="-|>", ls=(0, (4, 3)), color="#94a3b8")
arrow(6.05, 4.4, 6.72, 4.4, style="-|>", ls=(0, (4, 3)), color="#94a3b8")

fig.savefig("flowchart.png", dpi=150, bbox_inches="tight", facecolor="white")
print("saved flowchart.png")
