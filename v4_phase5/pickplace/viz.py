"""Shared bar chart, outcome chart and side-by-side video."""
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})


def bars(S, conds, arms, title, out):
    """conds: {key: tick label}; arms: {key: (label, colour)}."""
    fig, ax = plt.subplots(figsize=(1.6 + 1.9 * len(conds), 4.7), dpi=150)
    x, w = np.arange(len(conds)), 0.84 / len(arms)
    for i, (a, (lab, col)) in enumerate(arms.items()):
        d = [S["policies"][c][a] for c in conds]
        v = np.array([q["grasp_transport_success"] for q in d]) * 100
        ci = np.array([q["ci95"] for q in d]).T * 100
        xs = x + (i - (len(arms) - 1) / 2) * w
        ax.bar(xs, v, w - 0.02, color=col, label=lab)
        ax.errorbar(xs, v, yerr=np.clip([v - ci[0], ci[1] - v], 0, None), fmt="none", ecolor=TEXT2, lw=0.8, capsize=2)
        for xi, vi, hi in zip(xs, v, ci[1]):
            ax.text(xi, max(hi, vi) + 1.5, f"{vi:.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, conds.values())
    ax.set_ylim(0, 109)
    ax.set_ylabel("Grasp-transport success (%)")
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(ncol=len(arms) if len(conds) > 3 else 3, frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


OUT = {"grasp_transport_success": ("Success", "#257de0"), "held_not_at_goal": ("Held, not at goal", "#f47230"),
       "dropped": ("Dropped", "#00b894"), "never_grasped": ("Never grasped", "#f2a600"),
       "success_without_grasp": ("At goal, no grasp", "#ee7fac")}


def outcomes(S, cond, arms, title, out):
    fig, ax = plt.subplots(figsize=(8.5, 1.5 + 0.5 * len(arms)), dpi=150)
    left = np.zeros(len(arms))
    for k, (lab, col) in OUT.items():
        v = np.array([100 * S["policies"][cond][a]["outcomes"].get(k, 0) /
                      sum(S["policies"][cond][a]["outcomes"].get(j, 0) for j in OUT) for a in arms])
        ax.barh(list(arms.values()), v, left=left, color=col, label=lab, height=0.62, edgecolor="white", lw=1.5)
        for i, vi in enumerate(v):
            if vi >= 6:
                ax.text(left[i] + vi / 2, i, f"{vi:.0f}", ha="center", va="center", fontsize=8)
        left += v
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of episodes not already at goal (%)")
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.legend(ncol=5, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.2 - 0.25 / len(arms)))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _font(n):
    return ImageFont.truetype(matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf", n)


def video(run, clips, out):
    """run(policy_key, seed, clip) -> (frames, result). clips: [(seed, caption, {key: title}, clip)]."""
    P, frames = 320, []
    for seed, cap, pols, clip in clips:
        runs = [(t, *run(k, seed, clip)) for k, t in pols.items()]
        n = len(runs[0][1])
        for t in range(n + 15):
            row = []
            for title, fr, r in runs:
                im = Image.fromarray(fr[min(t, n - 1)]).resize((P, P), Image.LANCZOS)
                d = ImageDraw.Draw(im)
                d.rectangle([0, 0, P, 40], fill="white")
                d.text((8, 3), title, fill=TEXT, font=_font(14))
                d.text((8, 23), f"{cap} · seed {seed}", fill=TEXT2, font=_font(10))
                if t >= n - 1:
                    ok = r["grasp_transport_success"]
                    d.rectangle([0, P - 24, P, P], fill="#007a14" if ok else "#c62828")
                    d.text((8, P - 20), ("SUCCESS" if ok else "FAIL: " + r["outcome"].replace("_", " ")) +
                           f" · {100 * r['final_goal_dist']:.1f} cm", fill="white", font=_font(12))
                row.append(np.asarray(im))
            frames.append(np.concatenate(row, 1))
    imageio.mimsave(out, frames, fps=20, codec="libx264", quality=7, macro_block_size=16)
    print("CELL", out, len(frames), "frames")


def demo_seeds(env, block, n):
    """Fixed rule: first n seeds whose goal is in the air and not already reached."""
    out = []
    for s in block:
        o, _ = env.reset(seed=s)
        if o["desired_goal"][2] > o["observation"][5] + 0.1 and np.linalg.norm(o["desired_goal"] - o["achieved_goal"]) > 0.05:
            out.append(s)
        if len(out) == n:
            return out
