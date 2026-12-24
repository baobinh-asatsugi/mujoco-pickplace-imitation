"""Render comparison figures from results/*.json and checkpoints/*_log.json (static PNGs)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"random": "#9c9c9c", "expert": "#257de0", "bc": "#f47230", "bc_dagger": "#00b894"}
LABELS = {"random": "Random", "expert": "Scripted expert", "bc": "BC (200 demos)",
          "bc_dagger": "BC + DAgger (25 demos + 3×25 rollouts)"}
COND = {"nominal": "Nominal\n(200 eps)", "obs_noise_5mm": "Obs. noise σ=5 mm\n(100 eps)",
        "obs_noise_10mm": "Obs. noise σ=10 mm\n(100 eps)", "object_shift_5cm": "Block shifted 5 cm\n(100 eps)"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                     "axes.spines.top": False, "axes.spines.right": False})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# 1. success rate per condition
m = json.load(open("results/metrics.json"))["results"]
pols = list(COLORS)
fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
w, x = 0.2, np.arange(len(COND))
for i, p in enumerate(pols):
    sr = np.array([m[c][p]["success_rate"] for c in COND])
    ci = np.array([m[c][p]["success_ci95"] for c in COND])
    xs = x + (i - 1.5) * w
    ax.bar(xs, sr * 100, w - 0.02, color=COLORS[p], label=LABELS[p])
    ax.errorbar(xs, sr * 100, yerr=np.clip([(sr - ci[:, 0]) * 100, (ci[:, 1] - sr) * 100], 0, None), fmt="none",
                ecolor=TEXT2, lw=0.8, capsize=2)
    for xi, v, hi in zip(xs, sr, ci[:, 1]):
        ax.text(xi, hi * 100 + 1.5, f"{v * 100:.0f}", ha="center", fontsize=7.5, color=TEXT)
ax.set_xticks(x, COND.values())
ax.set_ylabel("Success rate (%)")
ax.set_ylim(0, 108)
ax.set_title("FetchPickAndPlace-v4, unseen test seeds (95% Wilson CI)", loc="left", fontsize=11)
style(ax)
ax.legend(ncol=4, frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17))
fig.tight_layout()
fig.savefig("results/success_by_condition.png")

# 2. data efficiency (validation seeds)
rows = json.load(open("results/data_efficiency_val.json"))
ns = sorted({r["n_demos"] for r in rows})
vals = np.array([[r["val_success"] for r in rows if r["n_demos"] == n] for n in ns]) * 100
dag = json.load(open("checkpoints/bc_dagger_log.json"))
fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
ax.fill_between(ns, vals.min(1), vals.max(1), color=COLORS["bc"], alpha=0.15, lw=0)
ax.plot(ns, vals.mean(1), "-o", color=COLORS["bc"], lw=2, ms=6, label="BC, expert demos only (mean, min–max of 3 seeds)")
ax.plot([d["labelled_episodes"] for d in dag], [d["val_success"] * 100 for d in dag], "-s", color=COLORS["bc_dagger"],
        lw=2, ms=6, label="DAgger from 25 demos (+25 learner rollouts / iter)")
ax.set_xscale("log")
ax.set_xticks(ns, [str(n) for n in ns])
ax.minorticks_off()
ax.set_xlabel("Expert-labelled episodes (50 steps each)")
ax.set_ylabel("Success rate (%), 100 validation seeds")
ax.set_ylim(0, 105)
ax.set_title("Data efficiency of behaviour cloning", loc="left", fontsize=11)
style(ax)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
fig.tight_layout()
fig.savefig("results/data_efficiency.png")

# 3. BC training curves
h = json.load(open("checkpoints/bc_log.json"))["history"]
fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
e = [r["epoch"] for r in h]
ax.plot(e, [r["train_mse"] for r in h], color=COLORS["expert"], lw=2)
ax.plot(e, [r["val_mse"] for r in h], color=COLORS["bc"], lw=2)
ax.text(e[-1] + 1, h[-1]["train_mse"], "train", va="center", fontsize=9)
ax.text(e[-1] + 1, h[-1]["val_mse"], "validation", va="center", fontsize=9)
ax.set_yscale("log")
ax.set_xlim(0, e[-1] + 12)
ax.set_xlabel("Epoch")
ax.set_ylabel("Action MSE")
ax.set_title("BC (200 demos): action regression loss", loc="left", fontsize=11)
style(ax)
fig.tight_layout()
fig.savefig("results/bc_training_loss.png")
print("figures written")
