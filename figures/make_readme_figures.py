"""Figures for the README, drawn from the numbers reported in the README tables (see the results files named there)."""
import os
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
B, Y, R, G, GR = "#1f5fbf", "#f2c12e", "#d62728", "#7cc47c", "#9e9e9e"
def style(ax):
    for a in (ax if hasattr(ax, "__iter__") else [ax]):
        a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", alpha=0.3)


meth = ["Edit distance", "Character n-gram cosine", "Phonetic key + edit distance"]; col = [Y, G, B]
top1 = [(0.531, 0.520, 0.543), (0.558, 0.547, 0.569), (0.710, 0.698, 0.720)]
band = {"Edit distance": [0.677, 0.317, 0.159], "Character n-gram cosine": [0.745, 0.284, 0.076], "Phonetic key + edit distance": [0.828, 0.560, 0.328]}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
x = np.arange(3); v = [t[0] for t in top1]
ax[0].bar(x, v, color=col); ax[0].errorbar(x, v, yerr=[[a - b for a, b, _ in top1], [c - a for a, _, c in top1]], fmt="none", ecolor="black", capsize=4)
ax[0].set_xticks(x, [m.replace(" + ", "\n+ ") for m in meth], fontsize=8); ax[0].set_ylim(0, 1); ax[0].set_ylabel("top-1 accuracy (95% CI)")
ax[0].set_title("10,865 variant spellings, 5,211 candidates", fontsize=10)
w = 0.27
for i, (m, c) in enumerate(zip(meth, col)):
    ax[1].bar(x + (i - 1) * w, band[m], w, color=c, label=m)
ax[1].set_xticks(x, ["1 (6,863)", "2 (3,080)", "3+ (922)"]); ax[1].set_xlabel("edit distance to the common spelling (queries)")
ax[1].set_ylim(0, 1); ax[1].set_ylabel("top-1 accuracy"); ax[1].legend(frameon=False, fontsize=8)
ax[1].set_title("The phonetic key helps most on distant spellings", fontsize=10)
style(ax); fig.tight_layout(); fig.savefig("top1_by_distance.png", dpi=160)
