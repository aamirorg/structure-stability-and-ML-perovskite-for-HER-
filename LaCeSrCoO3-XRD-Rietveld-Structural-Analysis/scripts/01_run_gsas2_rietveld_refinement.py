import os
import sys
import csv
import glob
import numpy as np

g2_repo = "/content/g2main/GSAS-II"
if g2_repo not in sys.path:
    sys.path.insert(0, g2_repo)

from GSASII import GSASIIscriptable as G2sc

work_dir = "/content/gsas2_rietveld_clean"
la_cif = "/content/gsas2_rietveld_clean/cif/LaCoO3_R3c.cif"
ce_cif = "/content/gsas2_rietveld_clean/cif/CeO2_Fm3m.cif"
instprm = "/content/gsas2_rietveld_clean/bruker_cu_ka.instprm"

all_files = glob.glob(os.path.join(work_dir, "**", "*"), recursive=True)

# (sample_name, space_group, la_frac, ce_frac, sr_frac)
SAMPLE_SPECS = [
    ("LaCoO3",             "R-3c",  1.0, 0.0, 0.0),
    ("Ce0.5La0.5CoO3",     "Pm-3m", 0.5, 0.5, 0.0),
    ("Ce0.4Sr0.1La0.5CoO3", "Pm-3m", 0.5, 0.4, 0.1),
    ("Ce0.3Sr0.2La0.5CoO3", "Pm-3m", 0.5, 0.3, 0.2),
    ("Ce0.2Sr0.3La0.5CoO3", "Pm-3m", 0.5, 0.2, 0.3),
    ("Ce0.1Sr0.4La0.5CoO3", "Pm-3m", 0.5, 0.1, 0.4),
    ("Sr0.5La0.5CoO3",     "Pm-3m", 0.5, 0.0, 0.5),
]


def build_pm3m_cif(out_path, la_f, ce_f, sr_f):
    atom_lines = []
    if la_f > 0:
        atom_lines.append(f"  La1  La+3  0.00000  0.00000  0.00000  {la_f:.4f}  0.0080")
    if ce_f > 0:
        atom_lines.append(f"  Ce1  Ce+4  0.00000  0.00000  0.00000  {ce_f:.4f}  0.0080")
    if sr_f > 0:
        atom_lines.append(f"  Sr1  Sr+2  0.00000  0.00000  0.00000  {sr_f:.4f}  0.0080")
    atom_lines.append("  Co1  Co+3  0.50000  0.50000  0.50000  1.0000  0.0060")
    atom_lines.append("  O1   O-2   0.50000  0.50000  0.00000  1.0000  0.0120")

    cif_text = (
        "data_perovskite_pm3m\n"
        "_symmetry_space_group_name_H-M   'P m -3 m'\n"
        "_symmetry_Int_Tables_number      221\n"
        "_cell_length_a                   3.8800\n"
        "_cell_length_b                   3.8800\n"
        "_cell_length_c                   3.8800\n"
        "_cell_angle_alpha                90.000\n"
        "_cell_angle_beta                 90.000\n"
        "_cell_angle_gamma                90.000\n"
        "loop_\n"
        "  _atom_site_label\n"
        "  _atom_site_type_symbol\n"
        "  _atom_site_fract_x\n"
        "  _atom_site_fract_y\n"
        "  _atom_site_fract_z\n"
        "  _atom_site_occupancy\n"
        "  _atom_site_U_iso_or_equiv\n"
        + "\n".join(atom_lines)
        + "\n"
    )
    with open(out_path, "w") as f:
        f.write(cif_text)
    return out_path


def apply_positive_uiso(phase):
    for at in phase.atoms():
        el = str(at.data[1]).strip().lower()
        lbl = str(at.data[0]).strip().lower()
        if el.startswith("o") or lbl.startswith("o"):
            at.uiso = 0.012
        elif el.startswith("co") or lbl.startswith("co"):
            at.uiso = 0.006
        else:
            at.uiso = 0.008


def calc_mean_co_o(phase, cell_dict, sg_name):
    if sg_name == "Pm-3m":
        return float(cell_dict["length_a"]) / 2.0

    atoms = list(phase.atoms())
    co_coords, o_coords = [], []
    for at in atoms:
        lbl = str(at.data[0]).strip().lower()
        typ = str(at.data[1]).strip().lower()
        xyz = np.array([float(at.data[3]), float(at.data[4]), float(at.data[5])], dtype=float)
        if typ.startswith("co") or lbl.startswith("co"):
            co_coords.append(xyz)
        elif typ.startswith("o") or lbl.startswith("o"):
            o_coords.append(xyz)
    if not co_coords or not o_coords:
        return np.nan

    a, c = cell_dict["length_a"], cell_dict["length_c"]
    m = np.array([
        [a, -0.5 * a, 0.0],
        [0.0, a * np.sqrt(3.0) / 2.0, 0.0],
        [0.0, 0.0, c],
    ], dtype=float)
    r_centers = [
        np.array([0.0, 0.0, 0.0]),
        np.array([2.0/3.0, 1.0/3.0, 1.0/3.0]),
        np.array([1.0/3.0, 2.0/3.0, 2.0/3.0]),
    ]
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=float)

    dists = []
    for f_co in co_coords:
        for f_o0 in o_coords:
            x0, y0, z0 = f_o0
            equivs = [
                np.array([x0, y0, z0]),
                np.array([-y0, x0 - y0, z0]),
                np.array([-x0 + y0, -x0, z0]),
                np.array([y0, x0, 0.5 - z0]),
                np.array([x0 - y0, -y0, 0.5 - z0]),
                np.array([-x0, -x0 + y0, 0.5 - z0]),
                np.array([-x0, -y0, -z0]),
                np.array([y0, -x0 + y0, -z0]),
                np.array([x0 - y0, x0, -z0]),
                np.array([-y0, -x0, 0.5 + z0]),
                np.array([-x0 + y0, y0, 0.5 + z0]),
                np.array([x0, x0 - y0, 0.5 + z0]),
            ]
            for eq in equivs:
                for rc in r_centers:
                    f_site = (eq + rc) % 1.0
                    diff_cart = ((f_site[None, :] + shifts) - f_co[None, :]) @ m.T
                    d_vec = np.linalg.norm(diff_cart, axis=1)
                    shell = d_vec[(d_vec > 1.5) & (d_vec < 2.4)]
                    if len(shell) > 0:
                        dists.append(float(np.min(shell)))
    return float(np.mean(dists)) if dists else np.nan


rows = []
for sname, sg_name, la_f, ce_f, sr_f in SAMPLE_SPECS:
    xy_file = [f for f in all_files if os.path.basename(f) == f"{sname}.xy"][0]
    gpx_path = os.path.join(work_dir, f"{sname}_clean.gpx")
    if os.path.exists(gpx_path):
        os.remove(gpx_path)

    gpx = G2sc.G2Project(newgpx=gpx_path)
    hist = gpx.add_powder_histogram(xy_file, instprm, fmthint="xy")

    if sg_name == "R-3c":
        pv_cif = la_cif
    else:
        pv_cif = build_pm3m_cif(os.path.join(work_dir, f"{sname}_pv.cif"), la_f, ce_f, sr_f)

    phases = [gpx.add_phase(pv_cif, phasename="Perovskite", histograms=[hist], fmthint="CIF")]
    has_ce = ce_f > 0.0
    if has_ce:
        phases.append(gpx.add_phase(ce_cif, phasename="CeO2", histograms=[hist], fmthint="CIF"))

    for ph in phases:
        apply_positive_uiso(ph)

    hist.set_refinements({"Background": {"type": "chebyschev-1", "no. coeffs": 6, "refine": True}})
    gpx.do_refinements([{}])

    for ph in phases:
        ph.set_refinements({"Cell": True})
    if len(phases) > 1:
        hist.clear_refinements({"Sample Parameters": ["Scale"]})
        for ph in phases:
            ph.data["Histograms"][hist.name]["Scale"][1] = True
    gpx.do_refinements([{}])

    hist.set_refinements({"Instrument Parameters": ["W", "X", "Y"]})
    gpx.do_refinements([{}])

    pv_phase = phases[0]
    if sg_name == "R-3c":
        try:
            pv_phase.set_refinements({"Atoms": {"all": "X"}})
            gpx.do_refinements([{}])
            s4_note = "Refined (X), Uiso fixed"
        except Exception as e:
            s4_note = f"Fixed Uiso ({type(e).__name__})"
    else:
        s4_note = "Fixed Uiso (Pm-3m symmetry)"

    rwp = hist.get_wR()
    pv_cell = pv_phase.get_cell()
    co_o = calc_mean_co_o(pv_phase, pv_cell, sg_name)

    p_weights = [
        max(0.0, ph.data["Histograms"][hist.name]["Scale"][0] * ph.data["General"]["Mass"])
        for ph in phases
    ]
    tot_w = sum(p_weights) if sum(p_weights) > 0 else 1.0
    pv_wt = (p_weights[0] / tot_w) * 100.0
    ce_wt = (p_weights[1] / tot_w) * 100.0 if len(phases) > 1 else 0.0
    ce_a = phases[1].get_cell()["length_a"] if (has_ce and ce_wt > 0.05) else np.nan

    rows.append({
        "Sample": sname,
        "SpaceGroup": sg_name,
        "Rwp_pct": round(rwp, 3),
        "Pv_a_A": round(pv_cell["length_a"], 5),
        "Pv_c_A": round(pv_cell["length_c"], 5),
        "Pv_Vol_A3": round(pv_cell["volume"], 3),
        "Pv_wt_pct": round(pv_wt, 2),
        "CeO2_a_A": round(ce_a, 5) if (has_ce and not np.isnan(ce_a)) else np.nan,
        "CeO2_wt_pct": round(ce_wt, 2),
        "Mean_Co_O_A": round(co_o, 4) if not np.isnan(co_o) else np.nan,
        "Stage4_Status": s4_note,
    })

out_clean = "/content/GSASII_Rietveld_Clean_Summary.csv"
with open(out_clean, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("Saved:", out_clean)
