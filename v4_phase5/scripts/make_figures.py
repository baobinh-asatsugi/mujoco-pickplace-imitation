import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

T2, GRID = "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": T2, "text.color": "#191919", "axes.spines.top": False, "axes.spines.right": False})
ARMS = {"expert_filtered": ("Filtered expert", "#9c9c9c", "D"), "expert_size_aware": ("Filtered expert, told block size", "#257de0", "s"),
        "clean": ("BC clean", "#f47230", "^"), "v2": ("V2", "#00b894", "o")}
SC = {"reference": "Unchanged", "edge_30mm": "Block 30 mm", "edge_40mm": "Block 40 mm", "edge_60mm": "Block 60 mm", "edge_70mm": "Block 70 mm",
      "edge_80mm": "Block 80 mm", "mass_0.2kg": "Block 0.2 kg", "mass_8kg": "Block 8 kg", "goal_wide": "Goal further out", "goal_high": "Goal higher"}
S = json.load(open("results/scenes_metrics.json"))["policies"]
fig, axs = plt.subplots(1, 2, figsize=(12, 7.6), dpi=150, sharey=True)
for ax, g, t in zip(axs, ("original", "245N"), ("Original grip (~730 N per finger)", "Grip capped at 245 N per finger")):
    for i, (a, (lab, col, mk)) in enumerate(ARMS.items()):
        d = [S[f"{s}|{g}"][a] for s in SC]
        v = np.array([x["grasp_transport_success"] for x in d]) * 100
        ci = np.array([x["ci95"] for x in d]).T * 100
        ax.errorbar(v, np.arange(len(SC)) + (i - 1.5) * .19, xerr=np.clip([v - ci[0], ci[1] - v], 0, None), fmt=mk, color=col, ms=6.5, lw=1.2,
                    label=lab, mec="white", mew=.8, clip_on=False)
    for k in range(1, len(SC)):
        ax.axhline(k - .5, color=GRID, lw=.8)
    ax.set_yticks(range(len(SC)), SC.values()); ax.set_ylim(len(SC) - .5, -.5); ax.set_xlim(-2, 102)
    ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True); ax.set_xlabel("Grasp-transport success (%), 95% interval"); ax.set_title(t, loc="left", fontsize=10.5)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, frameon=False, fontsize=9, loc="lower center"); fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig("results/scenes.png")

OUT = {"grasp_transport_success": ("Success", "#257de0"), "held_not_at_goal": ("Held, not at goal", "#f47230"), "dropped": ("Dropped", "#00b894"),
       "never_grasped": ("Never grasped", "#f2a600"), "success_without_grasp": ("At goal, no firm grasp", "#ee7fac")}
fig, axs = plt.subplots(2, 2, figsize=(12, 7.8), dpi=150, sharex=True, sharey=True)
for r, g in enumerate(("original", "245N")):
    for c, a in enumerate(("clean", "v2")):
        ax, left = axs[r, c], np.zeros(len(SC))
        for k, (lab, col) in OUT.items():
            d = [S[f"{s}|{g}"][a] for s in SC]
            v = np.array([100 * x["outcomes"].get(k, 0) / x["nontrivial_episodes"] / 1 for x in d])
            ax.barh(list(SC.values()), v, left=left, color=col, label=lab, height=.7, edgecolor="white", lw=1)
            for i, q in enumerate(v):
                if q >= 7:
                    ax.text(left[i] + q / 2, i, f"{q:.0f}", ha="center", va="center", fontsize=7.5)
            left += v
        ax.set_xlim(0, 100); ax.set_title(f"{ARMS[a][0]}, {'original grip' if g == 'original' else '245 N cap'}", loc="left", fontsize=10)
axs[0, 0].invert_yaxis()
for ax in axs[1]:
    ax.set_xlabel("Share of episodes not already at goal (%)")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, ncol=5, frameon=False, fontsize=9, loc="lower center"); fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig("results/failures.png")

D = json.load(open("results/diagnosis_validation.json")); I = json.load(open("results/interventions_validation.json"))
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), dpi=150)
sens = {"nominal": "None", "bias_5mm": "Bias", "drift_10mm": "Drift", "delay_1": "Delay", "combined_low": "All three"}
for i, (g, lab, col) in enumerate((("original", "Original grip", "#257de0"), ("245N cap + light fingers", "245 N cap", "#f47230"))):
    P = np.array([[x["success"] for x in D if (x["grip"], x["sensors"]) == (g, s)] for s in sens]) * 100
    axs[0].bar(np.arange(5) + (i - .5) * .38, P.mean(1), .36, color=col, label=lab)
    axs[0].plot(np.repeat(np.arange(5) + (i - .5) * .38, 3), P.ravel(), "o", color="#191919", ms=3)
axs[0].set_xticks(range(5), sens.values()); axs[0].set_xlabel("Sensor fault"); axs[0].legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right", bbox_to_anchor=(1, 1.17))
axs[0].set_title("Grip × fault", loc="left", fontsize=10.5)
nm = {"none": "No change", "delay_all": "Delay whole state", "delay_fingers_only": "Delay fingers only", "delay_all_but_fingers": "Delay all but fingers", "wait_for_contact": "Arm waits for contact"}
P = np.array([[x["success"] for x in I if (x["intervention"], x["force"]) == (h, 245)] for h in nm]) * 100
axs[1].barh(list(nm.values()), P.mean(1), color="#f47230", height=.6); axs[1].plot(P.ravel(), np.repeat(np.arange(5), 3), "o", color="#191919", ms=3)
axs[1].invert_yaxis(); axs[1].set_title("Interventions at 245 N (new validation seeds)", loc="left", fontsize=10.5); axs[1].set_xlabel("Clean BC success (%)")
axs[0].set_ylabel("Clean BC success (%)"); axs[0].set_ylim(0, 105); axs[1].set_xlim(0, 105)
fig.text(.01, .01, "Dots: individual training seeds.", fontsize=8, color=T2); fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig("results/diagnosis.png")
print("CELL figures")
