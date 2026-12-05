from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.patches import Wedge, PathPatch
from matplotlib.path import Path as MplPath

plt.rcParams["font.family"] = ["Times New Roman", "SimSun", "DejaVu Sans"]
plt.rcParams.update({"axes.unicode_minus": False, "mathtext.fontset": "stix"})

INPUT_FILE = "case_story_results_initial_once_fast.xlsx"
INDIVIDUAL_SHEET = "opt1_adjusted_individuals"

OUTPUT_DIR = "opt1_adjusted_outputs"
OUTPUT_FIG = "fig_opt1_adjusted_RA.svg"
OUTPUT_XLSX = "opt1_adjusted_ra_outputs.xlsx"

ALT_PREFIXES = ["VCF0424", "VCF0425", "VCF0426", "VCF0427", "VCF0428", "VCF0429"]
PREFIX = "opt1_adjusted"

SHOW_TOP_LABELS = 4
LABEL_FONT_SIZE = 14
DPI = 300


def build_ra_pattern_tables_from_individual_df(df, alt_prefixes, prefix):
    rank_cols = [f"{prefix}_{a}_rank" for a in alt_prefixes]
    approve_cols = [f"{prefix}_{a}_approve" for a in alt_prefixes]
    missing = [c for c in rank_cols + approve_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{INDIVIDUAL_SHEET} 缺少列: {missing}")

    rows = []
    for _, row in df.iterrows():
        rows.append({
            "rank_pattern": tuple(int(row[c]) for c in rank_cols),
            "approve_pattern": tuple(int(row[c]) for c in approve_cols),
        })
    tmp = pd.DataFrame(rows)

    links = tmp.groupby(["rank_pattern", "approve_pattern"]).size().reset_index(name="count")
    rank_counts = links.groupby("rank_pattern")["count"].sum().sort_values(ascending=False).reset_index()
    rank_counts.columns = ["rank_pattern", "count"]
    rank_counts["node_id"] = [f"R{i+1}" for i in range(len(rank_counts))]

    approve_counts = links.groupby("approve_pattern")["count"].sum().sort_values(ascending=False).reset_index()
    approve_counts.columns = ["approve_pattern", "count"]
    approve_counts["node_id"] = [f"A{i+1}" for i in range(len(approve_counts))]

    rank_map = dict(zip(rank_counts["rank_pattern"], rank_counts["node_id"]))
    approve_map = dict(zip(approve_counts["approve_pattern"], approve_counts["node_id"]))
    links["rank_id"] = links["rank_pattern"].map(rank_map)
    links["approve_id"] = links["approve_pattern"].map(approve_map)
    return rank_counts, approve_counts, links


def allocate_angles(count_df, start_deg=90.0, total_deg=360.0, gap_deg=1.0):
    n = len(count_df)
    if n == 0:
        return count_df.copy()
    usable_deg = total_deg - n * gap_deg
    total_count = float(count_df["count"].sum())
    starts, ends, mids = [], [], []
    current = start_deg
    for cnt in count_df["count"]:
        span = usable_deg * float(cnt) / total_count if total_count > 0 else 0
        s = current
        e = current - span
        m = (s + e) / 2.0
        starts.append(s)
        ends.append(e)
        mids.append(m)
        current = e - gap_deg
    out = count_df.copy()
    out["start_deg"] = starts
    out["end_deg"] = ends
    out["mid_deg"] = mids
    return out


def polar_to_cart(theta_deg, r):
    theta = np.deg2rad(theta_deg)
    return np.array([r * np.cos(theta), r * np.sin(theta)])


def draw_arc(ax, start_deg, end_deg, r, width, color, ec="white", lw=0.7, alpha=1.0):
    ax.add_patch(Wedge((0, 0), r, end_deg, start_deg, width=width,
                       facecolor=color, edgecolor=ec, linewidth=lw, alpha=alpha))


def draw_center_label(ax, angle_deg, r, text, fontsize=12):
    x, y = polar_to_cart(angle_deg, r)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize)


def draw_link(ax, ang1, ang2, r1, r2, value, max_value, color="#999999"):
    p0 = polar_to_cart(ang1, r1)
    p3 = polar_to_cart(ang2, r2)
    c1 = polar_to_cart(ang1, r1 * 0.35)
    c2 = polar_to_cart(ang2, r2 * 0.35)
    path = MplPath([p0, c1, c2, p3], [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    lw = 0.4 + 8.0 * float(value) / float(max_value)
    patch = PathPatch(path, facecolor="none", edgecolor=color, lw=lw,
                      alpha=min(0.85, 0.16 + 0.55 * float(value) / float(max_value)),
                      capstyle="round")
    ax.add_patch(patch)


def draw_ra_circle(rank_counts, approve_counts, links, output_png, title):
    rank_counts = allocate_angles(rank_counts, gap_deg=1.0)
    approve_counts = allocate_angles(approve_counts, gap_deg=1.0)

    rank_angle = dict(zip(rank_counts["node_id"], rank_counts["mid_deg"]))
    approve_angle = dict(zip(approve_counts["node_id"], approve_counts["mid_deg"]))

    rank_cmap = cm.get_cmap("tab20", max(len(rank_counts), 20))
    approve_cmap = cm.get_cmap("Set3", max(len(approve_counts), 12))

    rank_color = {row["node_id"]: mcolors.to_hex(rank_cmap(i % rank_cmap.N))
                  for i, (_, row) in enumerate(rank_counts.iterrows())}
    approve_color = {row["node_id"]: mcolors.to_hex(approve_cmap(i % approve_cmap.N))
                     for i, (_, row) in enumerate(approve_counts.iterrows())}

    fig, ax = plt.subplots(figsize=(14, 14))
    ax.set_aspect("equal")
    ax.axis("off")

    outer_r = 1.0
    outer_width = 0.10
    inner_r = 0.76
    inner_width = 0.10
    outer_label_r = outer_r - outer_width / 2
    inner_label_r = inner_r - inner_width / 2

    for i, (_, row) in enumerate(rank_counts.iterrows()):
        draw_arc(ax, row["start_deg"], row["end_deg"], outer_r, outer_width, rank_color[row["node_id"]])
        if i < SHOW_TOP_LABELS:
            draw_center_label(ax, row["mid_deg"], outer_label_r, row["node_id"], fontsize=LABEL_FONT_SIZE)
        elif i == SHOW_TOP_LABELS:
            draw_center_label(ax, row["mid_deg"], outer_label_r, "...", fontsize=LABEL_FONT_SIZE)

    for i, (_, row) in enumerate(approve_counts.iterrows()):
        draw_arc(ax, row["start_deg"], row["end_deg"], inner_r, inner_width, approve_color[row["node_id"]])
        if i < SHOW_TOP_LABELS:
            draw_center_label(ax, row["mid_deg"], inner_label_r, row["node_id"], fontsize=LABEL_FONT_SIZE)
        elif i == SHOW_TOP_LABELS:
            draw_center_label(ax, row["mid_deg"], inner_label_r, "...", fontsize=LABEL_FONT_SIZE)

    if not links.empty:
        max_link = float(links["count"].max())
        for _, row in links.iterrows():
            draw_link(ax, rank_angle[row["rank_id"]], approve_angle[row["approve_id"]],
                      outer_r - outer_width, inner_r - inner_width,
                      row["count"], max_link, color=rank_color[row["rank_id"]])

    lim = 1.28
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    plt.tight_layout()
    plt.savefig(output_png, dpi=DPI, bbox_inches="tight", format="svg")
    plt.close()

    rank_out = rank_counts.copy()
    approve_out = approve_counts.copy()
    links_out = links.copy()
    rank_out["pattern_str"] = rank_out["rank_pattern"].astype(str)
    approve_out["pattern_str"] = approve_out["approve_pattern"].astype(str)
    links_out["rank_pattern"] = links_out["rank_pattern"].astype(str)
    links_out["approve_pattern"] = links_out["approve_pattern"].astype(str)
    return rank_out, approve_out, links_out


def main():
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(INPUT_FILE, sheet_name=INDIVIDUAL_SHEET)
    rank_counts, approve_counts, links = build_ra_pattern_tables_from_individual_df(df, ALT_PREFIXES, PREFIX)

    fig_path = out_dir / OUTPUT_FIG
    rank_nodes, approve_nodes, link_table = draw_ra_circle(
        rank_counts, approve_counts, links, fig_path, title="Opt1 Adjusted R-A Structure"
    )

    with pd.ExcelWriter(out_dir / OUTPUT_XLSX, engine="openpyxl") as writer:
        rank_nodes.to_excel(writer, sheet_name="ra_rank_nodes", index=False)
        approve_nodes.to_excel(writer, sheet_name="ra_approve_nodes", index=False)
        link_table.to_excel(writer, sheet_name="ra_links", index=False)

    print(f"Saved: {fig_path}")
    print(f"Saved: {out_dir / OUTPUT_XLSX}")


if __name__ == "__main__":
    main()
