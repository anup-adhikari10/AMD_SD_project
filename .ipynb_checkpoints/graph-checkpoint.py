import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

log_files = [
    ("Baseline U-Net", "training_log.csv", "gray"),
    ("Model 1", "model1_training_log.csv", "tab:olive"),
    ("Model 2", "training_log_model2.csv", "tab:blue"),
    ("Model 3", "model3_training_log.csv", "tab:green"),
    ("Model 4", "model4_pretrained_training_log.csv", "tab:red"),
    ("Model 5", "model5_msmamba_base_training_log.csv", "tab:purple"),
]

# 1. Validation curves figure
plt.figure(figsize=(7.5, 4.5))
best_rows = []

for label, fname, color in log_files:
    df = pd.read_csv(fname)
    plt.plot(df["epoch"], df["mean_dice"], label=label, color=color, linewidth=2)
    best = df.loc[df["mean_dice"].idxmax()]
    best_rows.append((label, fname, best))

plt.axhline(78.55, color="black", linestyle=":", linewidth=1.5, label="AMD-SD U-Net (78.55)")
plt.xlabel("Epoch")
plt.ylabel("Validation mean Dice (%)")
plt.ylim(0, 90)
plt.xlim(1, 40)
plt.legend(loc="lower right", frameon=True, fontsize=9)
plt.grid(True, linestyle="--", alpha=0.35)
plt.tight_layout()
plt.savefig("figs/fig_val_curves.pdf")
plt.close()

# 2. Model comparison bar chart (Mean Dice & Mean IoU)
models = [r[0] for r in best_rows]
dices = [float(r[2]["mean_dice"]) for r in best_rows]
ious = [float(r[2]["mean_iou"]) for r in best_rows]

x = np.arange(len(models))
width = 0.36

fig, ax = plt.subplots(figsize=(8.5, 4.5))
rects1 = ax.bar(x - width / 2, dices, width, label="Best Mean Dice (%)", color="#2b6cb0")
rects2 = ax.bar(x + width / 2, ious, width, label="Best Mean IoU (%)", color="#2c7a7b")

ax.axhline(78.55, color="#c53030", linestyle="--", linewidth=1.2, label="AMD-SD U-Net Dice (78.55%)")
ax.axhline(79.81, color="#744210", linestyle="-.", linewidth=1.2, label="AMD-SD ResUNet Dice (79.81%)")

ax.set_ylabel("Score (%)")
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=15, ha="right")
ax.set_ylim(0, 95)
ax.legend(loc="upper right", fontsize=8.5)
ax.grid(axis="y", linestyle="--", alpha=0.35)

for rect in rects1:
    h = rect.get_height()
    ax.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
for rect in rects2:
    h = rect.get_height()
    ax.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig("figs/fig_model_comparison_bar.pdf")
plt.close()

# 3. Generate results_table.tex from best epochs in logs
max_dice = max(dices)
max_iou = max(ious)
max_srf = max(float(r[2]["SRF_dice"]) for r in best_rows)
max_irf = max(float(r[2]["IRF_dice"]) for r in best_rows)
max_ped = max(float(r[2]["PED_dice"]) for r in best_rows)
max_shrm = max(float(r[2]["SHRM_dice"]) for r in best_rows)
max_isos = max(float(r[2]["IS_OS_dice"]) for r in best_rows)

def fmt_cell(val, best_val, tol=1e-6):
    s = f"{val:.2f}"
    return f"\\textbf{{{s}}}" if abs(val - best_val) <= tol else s

lines = [
    r"\begin{tabular}{lcccccccc}",
    r"\toprule",
    r"\textbf{Model} & \textbf{Best Ep.} & \textbf{Dice} & \textbf{IoU} & \textbf{SRF} & \textbf{IRF} & \textbf{PED} & \textbf{SHRM} & \textbf{IS/OS} \\",
    r"\midrule",
    r"AMD-SD U-Net (paper) & -- & 78.55 & 64.48 & 78.65 & 78.66 & 79.62 & 72.04 & 83.76 \\",
    r"AMD-SD ResUNet (paper) & -- & 79.81 & 66.58 & 78.86 & 81.16 & 81.88 & 72.97 & 84.19 \\",
    r"\midrule",
]

for label, _, b in best_rows:
    lines.append(
        f"{label} & {int(b['epoch'])} & "
        f"{fmt_cell(float(b['mean_dice']), max_dice)} & "
        f"{fmt_cell(float(b['mean_iou']), max_iou)} & "
        f"{fmt_cell(float(b['SRF_dice']), max_srf)} & "
        f"{fmt_cell(float(b['IRF_dice']), max_irf)} & "
        f"{fmt_cell(float(b['PED_dice']), max_ped)} & "
        f"{fmt_cell(float(b['SHRM_dice']), max_shrm)} & "
        f"{fmt_cell(float(b['IS_OS_dice']), max_isos)} \\\\"
    )

lines += [r"\bottomrule", r"\end{tabular}"]
with open("figs/results_table.tex", "w") as f:
    f.write("\n".join(lines) + "\n")
print("Saved figs/fig_val_curves.pdf, figs/fig_model_comparison_bar.pdf, and figs/results_table.tex")