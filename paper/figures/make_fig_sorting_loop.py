"""Fig.: NSGA-II generation loop (a) and non-dominated sorting with crowding truncation (b).
Points in (b) are illustrative; fronts, crowding distances and survivors are computed
with the project's own selection code."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

sys.path.insert(0, ".")
from src.selection.non_dominated_sort import fast_non_dominated_sort
from src.selection.crowding_distance import crowding_distance
from src.selection.environmental_selection import environmental_selection

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 7.5, "axes.linewidth": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42,
    "mathtext.fontset": "stix",
})

F = np.array([
    [0.10, 0.92], [0.22, 0.55], [0.42, 0.30], [0.78, 0.12],
    [0.16, 0.97], [0.25, 0.80], [0.33, 0.62], [0.50, 0.47], [0.62, 0.36], [0.88, 0.22],
    [0.30, 0.95], [0.45, 0.78], [0.58, 0.62], [0.70, 0.52], [0.80, 0.43], [0.95, 0.35],
])
N = 8
fronts = fast_non_dominated_sort(F)
survivors = set(int(i) for i in environmental_selection(F, N))
cd = {}
for f in fronts:
    for idx, d in zip(f, crowding_distance(F, f)):
        cd[int(idx)] = d

fig = plt.figure(figsize=(4.8, 2.55))
axA = fig.add_axes([0.0, 0.0, 0.52, 1.0]); axA.set_xlim(-1.6, 10.2); axA.set_ylim(0, 10.6); axA.axis("off")
axB = fig.add_axes([0.615, 0.15, 0.375, 0.76])

# ---------------- (a) generation loop ----------------
def box(x, y, w, h, text, fc="#ffffff", ec="#333333", bold=False):
    axA.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.25",
                                 fc=fc, ec=ec, lw=0.6))
    axA.text(x, y, text, ha="center", va="center", fontsize=6.0, weight="normal",
             linespacing=1.1)

def arrow(p, q, style="-|>", rad=0.0, ls="-"):
    axA.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=6, lw=0.6, color="#333333",
                                  connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=0, shrinkB=0))

blue, orange, grey = "#dbe8f6", "#fbe3cc", "#eeeeee"
W, H = 4.5, 1.1
xs = 2.3; xr = 7.75
box(xs, 9.55, W, H, "Population $P_t$ ($\\mu=40$)\n+ objectives $(f_1, f_2)$", blue, bold=False)
box(xs, 7.85, W, H, "Binary tournament\n(rank, then crowding)", blue)
box(xs, 6.15, W, H, "Uniform crossover ($p_c$),\nrandom-reset mutation ($p_m$)", blue)
box(xs, 4.45, W, H, "Proposal filter: validity,\nrepair, feasibility, cache", orange)
box(xs, 2.75, W, H, "Evaluate by lookup\n(budget $B=1000$)", orange)
box(xr, 2.75, 4.5, H, "Merge $R_t=P_t\\cup Q_t$\n($|R_t|=80$)", blue)
box(xr, 4.45, 4.5, H, "Non-dominated sort\n$F_1, F_2, \\dots$", blue, bold=True)
box(xr, 6.15, 4.5, H, "Crowding distance\nin each front", blue, bold=True)
box(xr, 7.85, 4.5, H, "Fill whole fronts; truncate\nthe last one by crowding", blue, bold=True)
box(xr, 9.55, 4.5, H, "Survivors $P_{t+1}$\n($\\mu=40$)", blue)
for y0, y1 in ((9.55, 7.85), (7.85, 6.15), (6.15, 4.45), (4.45, 2.75)):
    arrow((xs, y0 - H / 2), (xs, y1 + H / 2))
for y0, y1 in ((2.75, 4.45), (4.45, 6.15), (6.15, 7.85), (7.85, 9.55)):
    arrow((xr, y0 + H / 2), (xr, y1 - H / 2))
arrow((xs + W / 2, 2.75), (xr - 2.25, 2.75))
axA.text((xs + W / 2 + xr - 2.25) / 2, 2.95, "$Q_t$", ha="center", va="bottom", fontsize=6.2)
arrow((xr - 2.25, 9.55), (xs + W / 2, 9.55))
axA.text(5.02, 9.68, "$t{+}1$", ha="center", va="bottom", fontsize=5.6, color="#333333")
# reject loop
axA.add_patch(FancyArrowPatch((xs - W / 2, 4.45), (xs - W / 2, 6.15), arrowstyle="-|>", mutation_scale=6, lw=0.6,
                              color="#888888", connectionstyle="arc3,rad=-0.35", linestyle="--"))
axA.text(-1.6, 5.3, "reject,\nretry", ha="left", va="center", fontsize=5.2, color="#555555")
axA.text(4.3, 1.45, "Stop: $B$ unique evaluations, $G=24$ generations\nor 10,000 proposals",
         ha="center", va="center", fontsize=5.8, color="#333333")
axA.text(-1.5, 10.55, "(a)", fontsize=8, weight="bold", va="top")

# ---------------- (b) sorting and truncation ----------------
styles = {0: ("o", "#1f4e79"), 1: ("s", "#c55a11"), 2: ("^", "#7f7f7f")}
for k, f in enumerate(fronts):
    pts = F[np.argsort(F[f, 0])][:0]
    order = f[np.argsort(F[f, 0])]
    marker, color = styles[k]
    axB.plot(F[order, 0], F[order, 1], "-", color=color, lw=0.6, alpha=0.7, zorder=1)
    for i in order:
        kept = int(i) in survivors
        axB.scatter(F[i, 0], F[i, 1], marker=marker, s=20, zorder=3, linewidths=0.7,
                    facecolors=color if kept else "white", edgecolors=color)
    lab_x, lab_y = F[order[-1]]
    axB.text(lab_x + 0.02, lab_y - 0.035, f"$F_{k+1}$", color=color, fontsize=7.5, va="top")

# crowding cuboid for a kept point of F2
f2 = fronts[1][np.argsort(F[fronts[1], 0])]
pos = list(f2).index(6)
a, b = F[f2[pos - 1]], F[f2[pos + 1]]
axB.add_patch(Rectangle((a[0], b[1]), b[0] - a[0], a[1] - b[1], fill=False, ls="--", lw=0.6, ec="#c55a11"))
axB.annotate(f"crowding = {cd[6]:.2f}", xy=(F[6, 0], F[6, 1]), xytext=(0.47, 0.84), fontsize=6.3,
             arrowprops=dict(arrowstyle="-", lw=0.5, color="#555555"), color="#333333")
for i in (5, 7):
    axB.annotate(f"{cd[i]:.2f}\ndropped", xy=(F[i, 0], F[i, 1]), xytext=(F[i, 0] - (0.17 if i == 5 else -0.05),
                 F[i, 1] - (0.16 if i == 5 else 0.24)), fontsize=5.8, color="#c55a11",
                 arrowprops=dict(arrowstyle="-", lw=0.5, color="#c55a11"), ha="center")
axB.set_xlim(0, 1.05); axB.set_ylim(0, 1.08)
axB.set_xlabel("$f_1$: validation error (scaled)", fontsize=7)
axB.set_ylabel("$f_2$: FLOPs (scaled)", fontsize=7, labelpad=2)
axB.tick_params(labelsize=6, length=2, width=0.5)
for s in ("top", "right"):
    axB.spines[s].set_visible(False)
axB.scatter([], [], marker="o", s=14, c="#444444", label="kept in $P_{t+1}$")
axB.scatter([], [], marker="o", s=14, facecolors="white", edgecolors="#444444", label="discarded")
axB.legend(loc="upper right", fontsize=5.8, frameon=False, handletextpad=0.2, borderaxespad=0.1,
           bbox_to_anchor=(1.03, 1.1))
fig.text(0.555, 0.985, "(b)", fontsize=8, weight="bold", va="top")

out = sys.argv[1]
fig.savefig(out + ".pdf"); fig.savefig(out + ".svg"); fig.savefig(out + ".png", dpi=300)
print("ok")
