# -*- coding: utf-8 -*-
"""
story_baseline_natural_evolution_circle.py

只运行“不优化、不微调”的 baseline 自然演化，并直接绘制自然演化后的 R-A 圈圈图。

运行前请确保本文件与以下文件在同一目录：
1. DATA_processed_strict_ties.xlsx
2. o4_budget_repair.py
3. Preference_Approval.py 以及其依赖文件

运行：
python story_baseline_natural_evolution_circle.py

输出：
baseline_natural_outputs/
  fig_baseline_evolved_RA.png
  baseline_natural_evolution_results.xlsx
  baseline_group_pas.txt
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.patches import Wedge, PathPatch
from matplotlib.path import Path as MplPath

try:
    import o4_budget_repair as o4
except ImportError as exc:
    raise ImportError(
        "Cannot import o4_budget_repair.py. 请把本脚本与 o4_budget_repair.py 放在同一目录。"
    ) from exc


# =========================
# 1. 参数设置
# =========================

INPUT_FILE = "DATA_processed_strict_ties.xlsx"
INPUT_SHEET = "processed"
OUTPUT_DIR = "baseline_natural_outputs"
OUTPUT_XLSX = "baseline_natural_evolution_results.xlsx"
OUTPUT_FIG = "fig_baseline_evolved_RA.svg"
OUTPUT_TXT = "baseline_group_pas.txt"

ID_COL_CANDIDATES = ["VCF0006a", "VCF0006"]
ALT_PREFIXES = ["VCF0424", "VCF0425", "VCF0426", "VCF0427", "VCF0428", "VCF0429"]

# 目标 PAS 只用于计算 baseline 到目标的距离，不参与任何优化或微调
TARGET_RANK = [5, 3, 1, 2, 4, 6]
TARGET_APPROVE = [0, 0, 1, 1, 0, 0]

EPS = 0.3
ALPHA_DYN = 0.7
BETA_DYN = 0.3
ALPHA_COST = 0.7
BETA_COST = 0.3
NETWORK_TYPE = "er"
NETWORK_PARAMS = {"er": 0.3}
MAX_ITER_REBUILD = 60

# 是否保存 1676 行个体明细。默认 False 更快。
SAVE_INDIVIDUALS = False

# 圈圈图显示设置
SHOW_TOP_LABELS = 4
LABEL_FONT_SIZE = 14
DPI = 300

plt.rcParams["font.family"] = ["Times New Roman", "SimSun", "DejaVu Sans"]
plt.rcParams.update({"axes.unicode_minus": False, "mathtext.fontset": "stix"})


# =========================
# 2. 数据读取与转换
# =========================

def load_case_data_to_PI(file_path, sheet_name, alt_prefixes, id_col_candidates):
    df = pd.read_excel(file_path, sheet_name=sheet_name)

    id_col = None
    for col in id_col_candidates:
        if col in df.columns:
            id_col = col
            break

    if id_col is None:
        df = df.copy()
        df["case_id"] = [f"P{i + 1}" for i in range(len(df))]
        id_col = "case_id"

    rank_cols = [f"{a}_rank" for a in alt_prefixes]
    approve_cols = [f"{a}_approve" for a in alt_prefixes]
    missing = [c for c in rank_cols + approve_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    use_cols = [id_col] + [c for c in alt_prefixes if c in df.columns] + rank_cols + approve_cols
    data = df[use_cols].dropna(subset=rank_cols + approve_cols).reset_index(drop=True).copy()

    n = len(data)
    p = 1
    m = len(alt_prefixes)

    PI = np.empty((n, p, m, 2), dtype=object)
    for i in range(n):
        for k, alt in enumerate(alt_prefixes):
            PI[i, 0, k, 0] = int(data.loc[i, f"{alt}_rank"])
            PI[i, 0, k, 1] = int(data.loc[i, f"{alt}_approve"])

    V = list(range(n))
    B = [0]
    X = alt_prefixes.copy()
    W = np.ones(n) / n
    U = np.ones(p) / p
    ids = data[id_col].astype(str).tolist()

    return data, ids, id_col, PI, V, B, X, W, U


def collective_to_df(Pc, alt_prefixes, label):
    rank_list, approve_list = Pc
    return pd.DataFrame({
        "alternative": alt_prefixes,
        f"{label}_rank": [int(x) for x in rank_list],
        f"{label}_approve": [int(x) for x in approve_list],
    })


def pi_to_individual_df(PI, ids, alt_prefixes, prefix):
    rows = []
    for i in range(PI.shape[0]):
        row = {"id": ids[i], "individual_index": i}
        for k, alt in enumerate(alt_prefixes):
            row[f"{prefix}_{alt}_rank"] = int(PI[i, 0, k, 0])
            row[f"{prefix}_{alt}_approve"] = int(PI[i, 0, k, 1])
        rows.append(row)
    return pd.DataFrame(rows)


def build_pas_counts_df(PI, ids, alt_prefixes, prefix):
    ind_df = pi_to_individual_df(PI, ids, alt_prefixes, prefix)
    rank_cols = [f"{prefix}_{a}_rank" for a in alt_prefixes]
    approve_cols = [f"{prefix}_{a}_approve" for a in alt_prefixes]

    def row_to_pas(row):
        rank_tuple = tuple(int(row[c]) for c in rank_cols)
        approve_tuple = tuple(int(row[c]) for c in approve_cols)
        return f"R{rank_tuple}|A{approve_tuple}"

    pas_series = ind_df.apply(row_to_pas, axis=1)
    counts = pas_series.value_counts().reset_index()
    counts.columns = ["PAS_class", "count"]
    counts = counts.sort_values("count", ascending=False).reset_index(drop=True)
    counts["PAS_id"] = [f"PAS{i + 1}" for i in range(len(counts))]
    counts["percentage"] = counts["count"] / counts["count"].sum()
    counts["percentage_text"] = (counts["percentage"] * 100).round(2).astype(str) + "%"
    return counts


# =========================
# 3. R-A 圈圈图数据构建
# =========================

def build_ra_pattern_tables(PI, alt_prefixes):
    """
    统计自然演化后：
    - 外圈 R 类型数量
    - 内圈 A 类型数量
    - R 类型与 A 类型之间的连接数量
    """
    ranks = PI[:, 0, :, 0].astype(int)
    approves = PI[:, 0, :, 1].astype(int)

    rows = []
    for r, a in zip(ranks, approves):
        rows.append({
            "rank_pattern": tuple(int(x) for x in r),
            "approve_pattern": tuple(int(x) for x in a),
        })
    df = pd.DataFrame(rows)

    links = df.groupby(["rank_pattern", "approve_pattern"]).size().reset_index(name="count")

    rank_counts = links.groupby("rank_pattern")["count"].sum().sort_values(ascending=False).reset_index()
    rank_counts.columns = ["rank_pattern", "count"]
    rank_counts["node_id"] = [f"R{i + 1}" for i in range(len(rank_counts))]

    approve_counts = links.groupby("approve_pattern")["count"].sum().sort_values(ascending=False).reset_index()
    approve_counts.columns = ["approve_pattern", "count"]
    approve_counts["node_id"] = [f"A{i + 1}" for i in range(len(approve_counts))]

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


def draw_ra_circle(rank_counts, approve_counts, links, output_png, title="Baseline Natural Evolution R-A"):
    rank_counts = allocate_angles(rank_counts, gap_deg=1.0)
    approve_counts = allocate_angles(approve_counts, gap_deg=1.0)

    rank_angle: Dict[str, float] = dict(zip(rank_counts["node_id"], rank_counts["mid_deg"]))
    approve_angle: Dict[str, float] = dict(zip(approve_counts["node_id"], approve_counts["mid_deg"]))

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
            draw_link(
                ax,
                rank_angle[row["rank_id"]],
                approve_angle[row["approve_id"]],
                outer_r - outer_width,
                inner_r - inner_width,
                row["count"],
                max_link,
                color=rank_color[row["rank_id"]],
            )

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


# =========================
# 4. 主程序：只跑自然演化
# =========================

def main():
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    data, ids, id_col, PI0, V, B, X, W, U = load_case_data_to_PI(
        INPUT_FILE, INPUT_SHEET, ALT_PREFIXES, ID_COL_CANDIDATES
    )

    print(f"n = {len(V)}, m = {len(X)}, p = {len(B)}")

    Pc_star = (TARGET_RANK, TARGET_APPROVE)
    Pc_initial = o4.compute_collective_structure(PI0, W, U)
    d_initial = o4.PA_distance(Pc_initial, Pc_star, alpha=ALPHA_COST, beta=BETA_COST, normalize=True)

    print("Running baseline natural evolution only...")
    PI_evolved = o4.evolve_until_stable(
        V, B, X, PI0,
        eps=EPS,
        alpha_dyn=ALPHA_DYN,
        beta_dyn=BETA_DYN,
        max_iter=MAX_ITER_REBUILD,
        network_type=NETWORK_TYPE,
        network_params=NETWORK_PARAMS,
    )

    Pc_evolved = o4.compute_collective_structure(PI_evolved, W, U)
    d_evolved = o4.PA_distance(Pc_evolved, Pc_star, alpha=ALPHA_COST, beta=BETA_COST, normalize=True)

    pas_counts = build_pas_counts_df(PI_evolved, ids, ALT_PREFIXES, "baseline_evolved")
    rank_counts, approve_counts, links = build_ra_pattern_tables(PI_evolved, ALT_PREFIXES)

    fig_path = out_dir / OUTPUT_FIG
    print("Drawing R-A circle...")
    rank_nodes, approve_nodes, link_table = draw_ra_circle(
        rank_counts,
        approve_counts,
        links,
        fig_path,
        title="Baseline Natural Evolution R-A Structure",
    )

    run_config = pd.DataFrame([
        {"key": "INPUT_FILE", "value": INPUT_FILE},
        {"key": "INPUT_SHEET", "value": INPUT_SHEET},
        {"key": "n", "value": len(V)},
        {"key": "m", "value": len(X)},
        {"key": "p", "value": len(B)},
        {"key": "EPS", "value": EPS},
        {"key": "ALPHA_DYN", "value": ALPHA_DYN},
        {"key": "BETA_DYN", "value": BETA_DYN},
        {"key": "ALPHA_COST", "value": ALPHA_COST},
        {"key": "BETA_COST", "value": BETA_COST},
        {"key": "NETWORK_TYPE", "value": NETWORK_TYPE},
        {"key": "NETWORK_PARAMS", "value": json.dumps(NETWORK_PARAMS, ensure_ascii=False)},
        {"key": "MAX_ITER_REBUILD", "value": MAX_ITER_REBUILD},
        {"key": "TARGET_RANK", "value": str(TARGET_RANK)},
        {"key": "TARGET_APPROVE", "value": str(TARGET_APPROVE)},
        {"key": "note", "value": "Only baseline natural evolution is run. No opt1, no opt2, no intervention."},
    ])

    summary = pd.DataFrame([
        {
            "scenario": "baseline_natural_evolution_only",
            "distance_to_target_initial": d_initial,
            "distance_to_target_after_evolution": d_evolved,
            "collective_rank_initial": str(Pc_initial[0]),
            "collective_approve_initial": str(Pc_initial[1]),
            "collective_rank_after_evolution": str(Pc_evolved[0]),
            "collective_approve_after_evolution": str(Pc_evolved[1]),
            "pas_class_count_after_evolution": int(len(pas_counts)),
            "rank_pattern_count_after_evolution": int(len(rank_counts)),
            "approve_pattern_count_after_evolution": int(len(approve_counts)),
            "ra_link_count_after_evolution": int(len(links)),
        }
    ])

    xlsx_path = out_dir / OUTPUT_XLSX
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        run_config.to_excel(writer, sheet_name="run_config", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
        collective_to_df(Pc_initial, ALT_PREFIXES, "baseline_initial").to_excel(
            writer, sheet_name="baseline_initial_collective", index=False
        )
        collective_to_df(Pc_evolved, ALT_PREFIXES, "baseline_evolved").to_excel(
            writer, sheet_name="baseline_evolved_collective", index=False
        )
        collective_to_df(Pc_star, ALT_PREFIXES, "target").to_excel(
            writer, sheet_name="target_collective", index=False
        )
        pas_counts.to_excel(writer, sheet_name="baseline_evolved_pas_counts", index=False)
        rank_nodes.to_excel(writer, sheet_name="ra_rank_nodes", index=False)
        approve_nodes.to_excel(writer, sheet_name="ra_approve_nodes", index=False)
        link_table.to_excel(writer, sheet_name="ra_links", index=False)
        if SAVE_INDIVIDUALS:
            pi_to_individual_df(PI_evolved, ids, ALT_PREFIXES, "baseline_evolved").to_excel(
                writer, sheet_name="baseline_evolved_individuals", index=False
            )

    txt_path = out_dir / OUTPUT_TXT
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Baseline natural evolution only\n")
        f.write(f"Initial collective PAS: R={Pc_initial[0]}, A={Pc_initial[1]}\n")
        f.write(f"Evolved collective PAS: R={Pc_evolved[0]}, A={Pc_evolved[1]}\n")
        f.write(f"Initial distance to target = {d_initial:.6f}\n")
        f.write(f"Evolved distance to target = {d_evolved:.6f}\n")
        f.write(f"PAS type count after evolution = {len(pas_counts)}\n")
        f.write(f"Rank pattern count after evolution = {len(rank_counts)}\n")
        f.write(f"Approve pattern count after evolution = {len(approve_counts)}\n")

    print("Done.")
    print(f"Figure saved to: {fig_path}")
    print(f"Excel saved to: {xlsx_path}")
    print(f"Text saved to: {txt_path}")
    print(f"Initial collective PAS: R={Pc_initial[0]}, A={Pc_initial[1]}")
    print(f"Evolved collective PAS: R={Pc_evolved[0]}, A={Pc_evolved[1]}")
    print(f"Initial distance to target = {d_initial:.6f}")
    print(f"Evolved distance to target = {d_evolved:.6f}")
    print(f"PAS type count after evolution = {len(pas_counts)}")


if __name__ == "__main__":
    main()
