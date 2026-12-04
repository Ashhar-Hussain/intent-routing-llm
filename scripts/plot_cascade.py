"""Draw the cascade curves (typo test set) from results/gpu_results.json into assets/cascade_typos.png."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "gpu_results.json").read_text())

SERIES = [  # (cascade key, label, colour)
    ("modernbert_base_finetuned -> qwen2.5_7b_knn_8shot | test_typos",
     "ModernBERT, then Qwen2.5-7B (8 retrieved examples)", "#f47230"),
    ("bge_small_logreg -> qwen2.5_7b_knn_8shot | test_typos",
     "BGE-small, then Qwen2.5-7B (8 retrieved examples)", "#257de0"),
    ("bge_small_logreg -> qwen2.5_1.5b_qlora | test_typos", "BGE-small, then Qwen2.5-1.5B QLoRA", "#00b894"),
]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=200)
for key, label, colour in SERIES:
    pts = R["cascades"][key]
    x = [100 * p[0] for p in pts]
    y = [100 * p[1] for p in pts]
    ax.plot(x, y, color=colour, linewidth=2, solid_capstyle="round", label=label)
    best = max(range(len(y)), key=lambda i: y[i])
    ax.plot([x[best]], [y[best]], "o", markersize=8, color=colour, markeredgecolor="white", markeredgewidth=2)
    offset = (6, 8) if colour == "#f47230" else (8, -15)
    ax.annotate(f"{y[best]:.1f}% at {x[best]:.0f}%", (x[best], y[best]), xytext=offset, textcoords="offset points",
                fontsize=8.5, color=TEXT)

ax.set_xlim(0, 100)
leg = ax.legend(loc="lower right", frameon=False, fontsize=8.5)
for t in leg.get_texts():
    t.set_color(TEXT)
ax.set_xlabel("Share of messages sent to the stronger model (least confident first), %", color=MUTED, fontsize=9)
ax.set_ylabel("Accuracy on messages with typos, %", color=MUTED, fontsize=9)
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#bdbdbd")
ax.tick_params(colors=MUTED, labelsize=8.5)
ax.set_title("With typos, routing the least confident quarter of messages to an LLM beats either model alone",
             loc="left", fontsize=10.5, color=TEXT, pad=12)
fig.text(0.01, 0.01, "Banking77 test set (3,080 messages) with one keyboard typo in 15% of longer words. "
         "Left end: cheap model alone; right end: stronger model alone.", fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(ROOT / "assets" / "cascade_typos.png", facecolor="white")
print("saved")
