import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull

g2_repo = "/content/g2main/GSAS-II"
if g2_repo not in sys.path:
    sys.path.insert(0, g2_repo)

from GSASII import GSASIIscriptable as G2sc

clean_dir = "/content/gsas2_rietveld_clean"
cif_dir = "/content/Refined_Crystal_CIFs"
fig_dir = "/content/Crystal_Structures_600DPI"
summary_csv = "/content/GSASII_Rietveld_Clean_Summary.csv"

os.makedirs(cif_dir, exist_ok=True)
os.makedirs(fig_dir, exist_ok=True)

SAMPLES = [
    "LaCoO3",
    "Ce0.5La0.5CoO3",
    "Ce0.4Sr0.1La0.5CoO3",
    "Ce0.3Sr0.2La0.5CoO3",
    "Ce0.2Sr0.3La0.5CoO3",
    "Ce0.1Sr0.4La0.5CoO3",
    "Sr0.5La0.5CoO3",
]

df_sum = pd.read_csv(summary_csv).set_index("Sample")
structs = {}

for sname in SAMPLES:
    gpath = os.path.join(clean_dir, f"{sname}_clean.gpx")
    if not os.path.exists(gpath):
        continue
    gpx = G2sc.G2Project(gpath)
    pv = gpx.phases()[0]
    cell = pv.get_cell()
    atoms_out = []
    for at in pv.atoms():
        d = at.data
        atoms_out.append({
            "label": str(d[0]).strip(),
            "type": str(d[1]).strip(),
            "xyz": [float(d[3]), float(d[4]), float(d[5])],
            "frac": float(d[6]),
            "uiso": float(at.uiso),
        })
    structs[sname] = {
        "space_group": "R-3c" if sname == "LaCoO3" else "Pm-3m",
        "cell": {k: float(v) for k, v in cell.items() if isinstance(v, (int, float, np.floating))},
        "atoms": atoms_out,
    }

for sname, sdata in structs.items():
    c = sdata["cell"]
    sg = sdata["space_group"]
    hm = "'R -3 c'" if sg == "R-3c" else "'P m -3 m'"
    it_num = 167 if sg == "R-3c" else 221
    lines = [
        f"data_{sname}_refined",
        f"_symmetry_space_group_name_H-M   {hm}",
        f"_symmetry_Int_Tables_number      {it_num}",
        f"_cell_length_a                   {c['length_a']:.5f}",
        f"_cell_length_b                   {c['length_b']:.5f}",
        f"_cell_length_c                   {c['length_c']:.5f}",
        f"_cell_angle_alpha                {c['angle_alpha']:.3f}",
        f"_cell_angle_beta                 {c['angle_beta']:.3f}",
        f"_cell_angle_gamma                {c['angle_gamma']:.3f}",
        "loop_",
        "  _atom_site_label",
        "  _atom_site_type_symbol",
        "  _atom_site_fract_x",
        "  _atom_site_fract_y",
        "  _atom_site_fract_z",
        "  _atom_site_occupancy",
        "  _atom_site_U_iso_or_equiv",
    ]
    for at in sdata["atoms"]:
        x, y, z = at["xyz"]
        lines.append(
            f"  {at['label']:<5} {at['type']:<5} {x:9.5f} {y:9.5f} {z:9.5f} {at['frac']:7.4f} {at['uiso']:7.4f}"
        )
    with open(os.path.join(cif_dir, f"{sname}_refined.cif"), "w") as f:
        f.write("\n".join(lines) + "\n")


def frac_to_cart_matrix(a, b, c, alpha_deg, beta_deg, gamma_deg):
    ar, br, gr = np.radians([alpha_deg, beta_deg, gamma_deg])
    ca, cb, cg = np.cos(ar), np.cos(br), np.cos(gr)
    sg = np.sin(gr)
    vol = np.sqrt(max(1e-12, 1.0 - ca**2 - cb**2 - cg**2 + 2.0 * ca * cb * cg))
    return np.array([
        [a, b * cg, c * cb],
        [0.0, b * sg, c * (ca - cb * cg) / sg],
        [0.0, 0.0, (a * b * c * vol) / (b * sg)],
    ], dtype=float)


def expand_r3c_sites(xyz):
    x0, y0, z0 = xyz
    base = [
        [x0, y0, z0], [-y0, x0 - y0, z0], [-x0 + y0, -x0, z0],
        [y0, x0, 0.5 - z0], [x0 - y0, -y0, 0.5 - z0], [-x0, -x0 + y0, 0.5 - z0],
        [-x0, -y0, -z0], [y0, -x0 + y0, -z0], [x0 - y0, x0, -z0],
        [-y0, -x0, 0.5 + z0], [-x0 + y0, y0, 0.5 + z0], [x0, x0 - y0, 0.5 + z0],
    ]
    centers = [[0.0, 0.0, 0.0], [2.0/3.0, 1.0/3.0, 1.0/3.0], [1.0/3.0, 2.0/3.0, 2.0/3.0]]
    pts = []
    for b in base:
        for rc in centers:
            f = (np.array(b) + np.array(rc)) % 1.0
            for dx in (0.0, 1.0):
                for dy in (0.0, 1.0):
                    for dz in (0.0, 1.0):
                        fc = f + np.array([dx, dy, dz])
                        if np.all((fc >= -1e-4) & (fc <= 1.0 + 1e-4)):
                            pts.append(np.round(fc, 5))
    return np.unique(np.array(pts), axis=0)


def expand_pm3m_sites(xyz):
    pts = []
    f = np.array(xyz) % 1.0
    for dx in (0.0, 1.0):
        for dy in (0.0, 1.0):
            for dz in (0.0, 1.0):
                fc = f + np.array([dx, dy, dz])
                if np.all((fc >= -1e-4) & (fc <= 1.0 + 1e-4)):
                    pts.append(np.round(fc, 5))
    return np.unique(np.array(pts), axis=0)


def draw_unit_cell_box(ax, M):
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float) @ M.T
    edges = [
        (0,1),(0,2),(0,4),(1,3),(1,5),(2,3),(2,6),(3,7),(4,5),(4,6),(5,7),(6,7)
    ]
    for i, j in edges:
        ax.plot(
            [corners[i,0], corners[j,0]],
            [corners[i,1], corners[j,1]],
            [corners[i,2], corners[j,2]],
            color="#334155", linewidth=1.1, linestyle="-", alpha=0.85
        )


def render_structure_on_ax(ax, sname, sdata, title_override=None):
    c = sdata["cell"]
    sg = sdata["space_group"]
    M = frac_to_cart_matrix(
        c["length_a"], c["length_b"], c["length_c"],
        c["angle_alpha"], c["angle_beta"], c["angle_gamma"]
    )
    expand_fn = expand_r3c_sites if sg == "R-3c" else expand_pm3m_sites

    a_pts, co_pts, o_pts = [], [], []
    for at in sdata["atoms"]:
        t = at["type"].lower()
        expanded = expand_fn(at["xyz"]) @ M.T
        if t.startswith("co"):
            co_pts.append(expanded)
        elif t.startswith("o"):
            o_pts.append(expanded)
        else:
            a_pts.append(expanded)

    a_cart = np.unique(np.vstack(a_pts), axis=0) if a_pts else np.zeros((0, 3))
    co_cart = np.unique(np.vstack(co_pts), axis=0) if co_pts else np.zeros((0, 3))
    o_cart = np.unique(np.vstack(o_pts), axis=0) if o_pts else np.zeros((0, 3))

    o_ext = []
    for at in sdata["atoms"]:
        if at["type"].lower().startswith("o"):
            base_o = expand_fn(at["xyz"])
            for ix in (-1, 0, 1):
                for iy in (-1, 0, 1):
                    for iz in (-1, 0, 1):
                        o_ext.append((base_o + np.array([ix, iy, iz])) @ M.T)
    o_ext = np.unique(np.vstack(o_ext), axis=0)

    draw_unit_cell_box(ax, M)

    for co_p in co_cart:
        dists = np.linalg.norm(o_ext - co_p[None, :], axis=1)
        ligands = o_ext[(dists > 1.5) & (dists < 2.35)]
        for op in ligands:
            ax.plot(
                [co_p[0], op[0]], [co_p[1], op[1]], [co_p[2], op[2]],
                color="#475569", linewidth=1.35, zorder=3
            )
        if len(ligands) >= 4:
            try:
                hull = ConvexHull(ligands)
                faces = [ligands[simplex] for simplex in hull.simplices]
                poly = Poly3DCollection(
                    faces, facecolors="#3b82f6", edgecolors="#1d4ed8",
                    linewidths=0.45, alpha=0.22
                )
                ax.add_collection3d(poly)
            except Exception:
                pass

    if len(a_cart) > 0:
        ax.scatter(
            a_cart[:,0], a_cart[:,1], a_cart[:,2],
            s=155, color="#10b981", edgecolors="#064e3b", linewidths=0.9,
            label="A-site (La/Ce/Sr)", depthshade=True, zorder=5
        )
    if len(co_cart) > 0:
        ax.scatter(
            co_cart[:,0], co_cart[:,1], co_cart[:,2],
            s=115, color="#2563eb", edgecolors="#1e3a8a", linewidths=0.9,
            label="Co (B-site)", depthshade=True, zorder=6
        )
    if len(o_cart) > 0:
        ax.scatter(
            o_cart[:,0], o_cart[:,1], o_cart[:,2],
            s=55, color="#ef4444", edgecolors="#7f1d1d", linewidths=0.7,
            label="O²⁻", depthshade=True, zorder=4
        )

    all_box = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float) @ M.T
    mins, maxs = all_box.min(axis=0), all_box.max(axis=0)
    spans = maxs - mins
    max_span = float(np.max(spans))
    centers = 0.5 * (mins + maxs)
    ax.set_xlim(centers[0] - 0.58 * max_span, centers[0] + 0.58 * max_span)
    ax.set_ylim(centers[1] - 0.58 * max_span, centers[1] + 0.58 * max_span)
    ax.set_zlim(centers[2] - 0.58 * max_span, centers[2] + 0.58 * max_span)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=18, azim=28)
    ax.set_axis_off()

    row = df_sum.loc[sname]
    lbl = title_override if title_override else (
        f"{sname} ({sg})\n"
        f"a = {row['Pv_a_A']:.4f} Å"
        + (f", c = {row['Pv_c_A']:.4f} Å" if sg == "R-3c" else "")
        + f"\nCo–O = {row['Mean_Co_O_A']:.4f} Å | Pv: {row['Pv_wt_pct']:.1f} wt%"
    )
    ax.set_title(lbl, fontsize=9.5, fontweight="bold", pad=4)


for sname in SAMPLES:
    if sname not in structs:
        continue
    fig = plt.figure(figsize=(5.2, 5.2), dpi=600)
    ax = fig.add_subplot(111, projection="3d")
    render_structure_on_ax(ax, sname, structs[sname])
    ax.legend(loc="lower center", ncol=3, fontsize=7.8, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{sname}_Crystal_Structure_600DPI.png"), dpi=600)
    plt.close(fig)

fig_comp = plt.figure(figsize=(10.5, 9.5), dpi=600)
panel_specs = [
    ("LaCoO3", "(a) LaCoO3 (R-3c)\nTilted CoO6 Octahedra | Co–O = 1.9715 Å"),
    ("Ce0.5La0.5CoO3", "(b) Ce0.5La0.5CoO3 (Pm-3m)\nCubic Perovskite | a = 3.9957 Å | Co–O = 1.9979 Å"),
    ("Ce0.2Sr0.3La0.5CoO3", "(c) Ce0.2Sr0.3La0.5CoO3 (Pm-3m)\nContracted Cubic | a = 3.8674 Å | Co–O = 1.9337 Å"),
    ("Sr0.5La0.5CoO3", "(d) Sr0.5La0.5CoO3 (Pm-3m)\nSingle-Phase Cubic | a = 4.0952 Å | Co–O = 2.0476 Å"),
]
for idx, (sname, ptitle) in enumerate(panel_specs, start=1):
    if sname not in structs:
        continue
    axp = fig_comp.add_subplot(2, 2, idx, projection="3d")
    render_structure_on_ax(axp, sname, structs[sname], title_override=ptitle)
    if idx == 1:
        axp.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cbd5e1")

fig_comp.tight_layout()
fig_comp.savefig(os.path.join(fig_dir, "Comparative_Perovskite_Crystal_Structures_600DPI.png"), dpi=600)
plt.close(fig_comp)
print("Exported refined CIFs and 600-DPI crystal structure renders.")
