import os
import sys
import json
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

g2_repo = "/content/g2main/GSAS-II"
if g2_repo not in sys.path:
    sys.path.insert(0, g2_repo)

from GSASII import GSASIIscriptable as G2sc

clean_dir = "/content/gsas2_rietveld_clean"
json_out_dir = "/content/gpx_clean_extracted_json"
plot_dir = "/content/Rietveld_Clean_Plots_600DPI"
summary_csv = "/content/GSASII_Rietveld_Clean_Summary.csv"
excel_path = "/content/OriginPro_Rietveld_Clean_All_Samples.xlsx"

os.makedirs(json_out_dir, exist_ok=True)
os.makedirs(plot_dir, exist_ok=True)

SAMPLES = [
    "LaCoO3",
    "Ce0.5La0.5CoO3",
    "Ce0.4Sr0.1La0.5CoO3",
    "Ce0.3Sr0.2La0.5CoO3",
    "Ce0.2Sr0.3La0.5CoO3",
    "Ce0.1Sr0.4La0.5CoO3",
    "Sr0.5La0.5CoO3",
]

for sname in SAMPLES:
    gpath = os.path.join(clean_dir, f"{sname}_clean.gpx")
    if not os.path.exists(gpath):
        continue
    gpx = G2sc.G2Project(gpath)
    hist = list(gpx.histograms())[0]

    tt = np.asarray(hist.getdata("X"), dtype=float)
    yobs = np.asarray(hist.getdata("Yobs"), dtype=float)
    ycalc = np.asarray(hist.getdata("Ycalc"), dtype=float)
    ybkg = np.asarray(hist.getdata("Background"), dtype=float)
    ydiff = yobs - ycalc
    rwp = float(hist.get_wR())

    bragg_ticks = {}
    for ph in gpx.phases():
        h_dict = ph.data.get("Histograms", {}).get(hist.name, {})
        ref_list = h_dict.get("Reflection Lists", None)
        pos_list = []
        if ref_list is not None:
            arr = np.asarray(ref_list, dtype=float)
            if arr.ndim == 2 and arr.shape[1] >= 6:
                pos_list = [float(x) for x in arr[:, 5]]
        bragg_ticks[ph.name] = sorted(
            list(set(round(p, 4) for p in pos_list if tt.min() <= p <= tt.max()))
        )

    payload = {
        "sample": sname,
        "rwp": rwp,
        "two_theta": tt.tolist(),
        "y_obs": yobs.tolist(),
        "y_calc": ycalc.tolist(),
        "y_bkg": ybkg.tolist(),
        "y_diff": ydiff.tolist(),
        "bragg_ticks": bragg_ticks,
    }
    with open(os.path.join(json_out_dir, f"{sname}.json"), "w") as f:
        json.dump(payload, f)

df_summary = pd.read_csv(summary_csv)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.linewidth": 1.25,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 1.15,
    "ytick.major.width": 1.15,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
})

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    df_summary.to_excel(writer, sheet_name="Rietveld_Clean_Summary", index=False)

    for sname in SAMPLES:
        jpath = os.path.join(json_out_dir, f"{sname}.json")
        if not os.path.exists(jpath):
            continue
        with open(jpath, "r") as f:
            data = json.load(f)

        tt = np.array(data["two_theta"])
        yobs = np.array(data["y_obs"])
        ycalc = np.array(data["y_calc"])
        ybkg = np.array(data["y_bkg"])
        ydiff = np.array(data["y_diff"])
        rwp = data["rwp"]
        ticks_dict = data["bragg_ticks"]

        df_prof = pd.DataFrame({
            "2Theta_deg": tt,
            "Y_obs": yobs,
            "Y_calc": ycalc,
            "Y_bkg": ybkg,
            "Y_diff": ydiff,
        })
        for ph_name, t_list in ticks_dict.items():
            padded = list(t_list) + [np.nan] * max(0, len(df_prof) - len(t_list))
            df_prof[f"Bragg_{ph_name}_2Theta"] = padded[:len(df_prof)]
        df_prof.to_excel(writer, sheet_name=sname[:31], index=False)

        fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=600)
        ymax = float(np.max(yobs))
        ymin_diff = float(np.min(ydiff))
        ymax_diff = float(np.max(ydiff))
        tick_step = 0.055 * ymax
        diff_offset = -(len(ticks_dict) + 0.65) * tick_step - ymax_diff

        ax.scatter(
            tt, yobs, s=11, facecolors="none", edgecolors="#1f1f1f",
            linewidths=0.65, label=r"$Y_{\mathrm{obs}}$", zorder=2
        )
        ax.plot(tt, ycalc, color="#d62728", linewidth=1.2, label=r"$Y_{\mathrm{calc}}$", zorder=3)
        ax.plot(tt, ybkg, color="#7f7f7f", linestyle="--", linewidth=0.95, label="Background", zorder=1)
        ax.plot(tt, ydiff + diff_offset, color="#1f77b4", linewidth=0.95, label=r"$Y_{\mathrm{obs}} - Y_{\mathrm{calc}}$", zorder=2)

        tick_colors = ["#008080", "#d95f02"]
        for idx, (ph_name, t_list) in enumerate(ticks_dict.items()):
            y_tick = -(idx + 0.75) * tick_step
            t_arr = np.array([t for t in t_list if tt.min() <= t <= tt.max()])
            if len(t_arr) > 0:
                ax.vlines(
                    t_arr,
                    ymin=y_tick - 0.32 * tick_step,
                    ymax=y_tick + 0.32 * tick_step,
                    colors=tick_colors[idx % len(tick_colors)],
                    linewidth=0.95,
                    label=f"Bragg ({ph_name})",
                    zorder=4,
                )

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.25)

        ax.set_xlim(tt.min(), tt.max())
        ax.set_ylim(diff_offset + ymin_diff - 0.05 * ymax, ymax * 1.15)
        ax.set_xlabel(r"$2\theta$ (degrees, Cu K$\alpha$)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Intensity (a.u.)", fontsize=11, fontweight="bold")

        row_info = df_summary[df_summary["Sample"] == sname].iloc[0]
        info_text = (
            f"{sname} ({row_info['SpaceGroup']})\n"
            rf"$R_{{wp}} = {rwp:.2f}\%$" 
            f"\nPerovskite: {row_info['Pv_wt_pct']:.1f} wt%"
            + (f" | $\mathrm{CeO_2}$: {row_info['CeO2_wt_pct']:.1f} wt%" if row_info["CeO2_wt_pct"] > 0 else "")
            + f"\nMean Co–O: {row_info['Mean_Co_O_A']:.4f} Å"
        )
        ax.text(
            0.03, 0.95, info_text, transform=ax.transAxes, va="top", ha="left",
            fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.94),
        )
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, f"{sname}_Clean_Rietveld_600DPI.png"), dpi=600)
        plt.close(fig)

fig_all, ax_all = plt.subplots(figsize=(8.0, 9.5), dpi=600)
palette = ["#1f2937", "#b91c1c", "#0369a1", "#0f766e", "#6d28d9", "#c2410c", "#15803d"]

for i, sname in enumerate(SAMPLES):
    jpath = os.path.join(json_out_dir, f"{sname}.json")
    if not os.path.exists(jpath):
        continue
    with open(jpath, "r") as f:
        data = json.load(f)

    tt = np.array(data["two_theta"])
    yobs = np.array(data["y_obs"])
    ycalc = np.array(data["y_calc"])
    rwp = data["rwp"]

    yn_obs = (yobs - yobs.min()) / (yobs.max() - yobs.min())
    yn_calc = (ycalc - yobs.min()) / (yobs.max() - yobs.min())
    offset = i * 1.15

    ax_all.scatter(
        tt, yn_obs + offset, s=5, facecolors="none",
        edgecolors=palette[i % len(palette)], linewidths=0.45, alpha=0.75
    )
    ax_all.plot(tt, yn_calc + offset, color="#111111", linewidth=0.85)
    ax_all.text(
        tt.max() - 1.0, offset + 0.42,
        rf"{sname} ($R_{{wp}}={rwp:.2f}\%$)",
        ha="right", va="bottom", fontsize=8.5, fontweight="bold",
        color=palette[i % len(palette)],
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85),
    )

for spine in ax_all.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(1.25)

ax_all.set_xlim(tt.min(), tt.max())
ax_all.set_ylim(-0.15, len(SAMPLES) * 1.15 + 0.15)
ax_all.set_yticks([])
ax_all.set_xlabel(r"$2\theta$ (degrees, Cu K$\alpha$)", fontsize=11, fontweight="bold")
ax_all.set_ylabel("Normalized Intensity (a.u.)", fontsize=11, fontweight="bold")
fig_all.tight_layout()
fig_all.savefig(os.path.join(plot_dir, "All_7_Samples_Clean_Rietveld_Stacked_600DPI.png"), dpi=600)
plt.close(fig_all)
print("Exported OriginPro Excel and 600-DPI Rietveld plots.")
