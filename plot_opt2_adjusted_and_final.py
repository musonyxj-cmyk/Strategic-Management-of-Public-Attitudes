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
OPT2_ADJUSTED_SHEET = "opt2_adjusted_individuals"
OPT2_FINAL_PAS_SHEET = "opt2_final_pas_counts"

OUTPUT_DIR = "opt2_outputs"
OUTPUT_RA = "fig_opt2_adjusted_RA.svg"
OUTPUT_RING = "fig_opt2_final_pas_ring.svg"
OUTPUT_BAR = "fig_opt2_final_pas_bar.svg"
OUTPUT_XLSX = "opt2_plot_tables.xlsx"

ALT_PREFIXES = ["VCF0424", "VCF0425", "VCF0426", "VCF0427", "VCF0428", "VCF0429"]
ADJUSTED_PREFIX = "opt2_adjusted"

SHOW_TOP_LABELS = 4
LABEL_FONT_SIZE = 14
RING_SHOW_TOP_LABELS = 10
RING_LABEL_FONT_SIZE = 16
DPI = 300


def build_ra_pattern_tables_from_individual_df(df, alt_prefixes, prefix):
    rank_cols = [f"{prefix}_{a}_rank" for a in alt_prefixes]
    approve_cols = [f"{prefix}_{a}_approve" for a in alt_prefixes]
    missing = [c for c in rank_cols + approve_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{OPT2_ADJUSTED_SHEET} 缺少列: {missing}")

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


def draw_single_ring(count_df, output_file, title):
    counts = count_df.copy().reset_index(drop=True)
    total = counts["count"].sum()
    gap_deg = 0.5
    usable_deg = 360 - len(counts) * gap_deg
    current = 90.0

    if len(counts) <= 20:
        cmap = cm.get_cmap("tab20", max(20, len(counts)))
    else:
        cmap = cm.get_cmap("gist_ncar", len(counts))

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.set_aspect("equal")
    ax.axis("off")

    angle_info = []
    for i, row in counts.iterrows():
        span = usable_deg * float(row["count"]) / float(total)
        start_deg = current
        end_deg = current - span
        current = end_deg - gap_deg

        color = mcolors.to_hex(cmap(i % cmap.N))
        wedge = Wedge((0, 0), 1.0, end_deg, start_deg, width=0.22,
                      facecolor=color, edgecolor="white", linewidth=0.5)
        ax.add_patch(wedge)

        mid_deg = (start_deg + end_deg) / 2
        angle_info.append((i, row["PAS_id"], mid_deg))

    label_r = 1.0 - 0.22 / 2
    for i, pas_id, mid_deg in angle_info[:RING_SHOW_TOP_LABELS]:
        theta = np.deg2rad(mid_deg)
        x = label_r * np.cos(theta)
        y = label_r * np.sin(theta)
        rotation = mid_deg - 90
        if 90 < (mid_deg % 360) < 270:
            rotation += 180
        ax.text(x, y, pas_id, fontsize=RING_LABEL_FONT_SIZE,
                ha="center", va="center", rotation=rotation, rotation_mode="anchor")

    if len(angle_info) > RING_SHOW_TOP_LABELS:
        _, _, mid_deg = angle_info[RING_SHOW_TOP_LABELS]
        theta = np.deg2rad(mid_deg)
        x = label_r * np.cos(theta)
        y = label_r * np.sin(theta)
        rotation = mid_deg - 90
        if 90 < (mid_deg % 360) < 270:
            rotation += 180
        ax.text(x, y, "...", fontsize=RING_LABEL_FONT_SIZE,
                ha="center", va="center", rotation=rotation, rotation_mode="anchor")

    ax.text(0, 0, title, ha="center", va="center", fontsize=16, fontweight="bold")
    ax.set_xlim(-1.28, 1.28)
    ax.set_ylim(-1.28, 1.28)
    plt.tight_layout()
    plt.savefig(output_file, dpi=DPI, bbox_inches="tight", format="svg")
    plt.close()


def plot_bar(count_df, output_file):
    n_show = max(2, min(8, len(count_df)))
    top = count_df.head(n_show).copy()

    labels = top["PAS_id"].tolist()
    yvals = top["count"].tolist()

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(n_show)
    ax.bar(x, yvals, color="#4E79A7", width=0.55)
    ax.set_title("Opt2 Final PAS", fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=14)
    ax.tick_params(axis="y", labelsize=14)
    ax.set_xlabel("PAS类", fontsize=14)
    ax.set_ylabel("数量", fontsize=14)

    ymax = max(max(yvals), 1)
    for i, v in enumerate(yvals):
        ax.text(i, v + ymax * 0.02, str(v), ha="center", va="bottom", fontsize=12)

    ax.set_ylim(0, ymax * 1.18)
    plt.tight_layout()
    plt.savefig(output_file, dpi=DPI, bbox_inches="tight", format="svg")
    plt.close()


def main():
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    adjusted_df = pd.read_excel(INPUT_FILE, sheet_name=OPT2_ADJUSTED_SHEET)
    final_pas_df = pd.read_excel(INPUT_FILE, sheet_name=OPT2_FINAL_PAS_SHEET)

    rank_counts, approve_counts, links = build_ra_pattern_tables_from_individual_df(
        adjusted_df, ALT_PREFIXES, ADJUSTED_PREFIX
    )

    fig_ra = out_dir / OUTPUT_RA
    rank_nodes, approve_nodes, link_table = draw_ra_circle(
        rank_counts, approve_counts, links, fig_ra, title="Opt2 Adjusted R-A Structure"
    )

    fig_ring = out_dir / OUTPUT_RING
    draw_single_ring(final_pas_df, fig_ring, title="Opt2 Final PAS")

    fig_bar = out_dir / OUTPUT_BAR
    plot_bar(final_pas_df, fig_bar)

    with pd.ExcelWriter(out_dir / OUTPUT_XLSX, engine="openpyxl") as writer:
        rank_nodes.to_excel(writer, sheet_name="ra_rank_nodes", index=False)
        approve_nodes.to_excel(writer, sheet_name="ra_approve_nodes", index=False)
        link_table.to_excel(writer, sheet_name="ra_links", index=False)
        final_pas_df.to_excel(writer, sheet_name="opt2_final_pas_counts", index=False)

    print(f"Saved: {fig_ra}")
    print(f"Saved: {fig_ring}")
    print(f"Saved: {fig_bar}")
    print(f"Saved: {out_dir / OUTPUT_XLSX}")


if __name__ == "__main__":
    main()
