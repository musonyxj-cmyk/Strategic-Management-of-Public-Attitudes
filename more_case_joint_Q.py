from __future__ import annotations

import argparse
import gc
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import o4_budget_repair_initial_once as o4
from Preference_Approval import aggregation, PI_evolution_attributes


# ============================================================
# 1. 基本配置
# ============================================================

INPUT_FILE = "five_attrs_ra_outputs/DATA_5attrs_rank_approve_ra.xlsx"
INPUT_SHEET = "processed"
OUTPUT_FILE = "five_attribute_story2_results_713.xlsx"

ID_COL_CANDIDATES = ["VCF0006a", "VCF0006", "case_id"]

CANDIDATE_ORDER = [
    "DPRES",
    "RPRES",
    "RVP",
    "DVP",
    "USPRES",
    "USVP",
]

CANDIDATE_LABELS = {
    "DPRES": "Democratic Presidential Candidate",
    "RPRES": "Republican Presidential Candidate",
    "RVP": "Republican Vice President",
    "DVP": "Democratic Vice President",
    "USPRES": "US President",
    "USVP": "US Vice President",
}

ATTRIBUTES = [
    "Aid_to_Blacks",
    "Government_Health_Insurance",
    "Government_Services_Spending",
    "Guaranteed_Jobs_and_Living",
    "Liberal_Conservative",
]

# 与 story2.py 保持一致的目标结构
# 顺序对应 CANDIDATE_ORDER
TARGET_RANK = [5, 3, 1, 2, 4, 6]
TARGET_APPROVE = [0, 0, 1, 1, 0, 0]

# 与 story2.py 保持一致的参数
EPS = 0.3
ALPHA_DYN = 0.7
BETA_DYN = 0.3
ALPHA_COST = 0.7
BETA_COST = 0.3

NETWORK_TYPE = "er"
NETWORK_PARAMS = {"er": 0.3}

BUDGET_Q_TOTAL = 5000.0

OPT1_SWARM_SIZE = 8
OPT1_MAX_GEN = 5

OPT2_SWARM_SIZE = 8
OPT2_MAX_GEN = 5

MAX_ITER_SIM = 15
MAX_ITER_REBUILD = 20

RANDOM_SEED = 42


# ============================================================
# 2. 工具函数
# ============================================================

def find_id_col(df: pd.DataFrame) -> str:
    for col in ID_COL_CANDIDATES:
        if col in df.columns:
            return col

    df["case_id"] = [f"P{i + 1}" for i in range(len(df))]
    return "case_id"


def rank_cols_for_attr(attr: str) -> list[str]:
    return [f"{cand}_{attr}_rank" for cand in CANDIDATE_ORDER]


def approve_cols_for_attr(attr: str) -> list[str]:
    return [f"{cand}_{attr}_approve" for cand in CANDIDATE_ORDER]


def validate_pi_rows(data: pd.DataFrame, rank_cols: list[str], approve_cols: list[str], attr: str) -> None:
    expected_rank = list(range(1, len(CANDIDATE_ORDER) + 1))

    bad_rank = data[
        data[rank_cols].apply(
            lambda row: sorted(row.astype(int).tolist()) != expected_rank,
            axis=1,
        )
    ]

    if not bad_rank.empty:
        raise ValueError(
            f"{attr} 中发现 {len(bad_rank)} 行 rank 不是 1-6 的排列。"
        )

    bad_approve = data[
        ~data[approve_cols].isin([0, 1]).all(axis=1)
    ]

    if not bad_approve.empty:
        raise ValueError(
            f"{attr} 中发现 {len(bad_approve)} 行 approve 不是 0/1。"
        )


def load_one_attribute_to_PI(
    df: pd.DataFrame,
    attr: str,
    id_col: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[int], list[int], list[str], np.ndarray, np.ndarray]:
    """
    对一个属性构造 PI。

    PI 形状：
    n 个体 × 1 个属性 × 6 个备选方案 × 2 个信息维度

    最后一维：
    0 = rank
    1 = approve
    """
    rank_cols = rank_cols_for_attr(attr)
    approve_cols = approve_cols_for_attr(attr)

    missing = [c for c in rank_cols + approve_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{attr} 缺少列：{missing}")

    use_cols = [id_col] + rank_cols + approve_cols
    data = df[use_cols].dropna(subset=rank_cols + approve_cols).reset_index(drop=True).copy()

    for col in rank_cols + approve_cols:
        data[col] = pd.to_numeric(data[col], errors="raise").astype(int)

    validate_pi_rows(data, rank_cols, approve_cols, attr)

    ids = data[id_col].astype(str).to_numpy()

    ranks = data[rank_cols].to_numpy(dtype=int)
    approves = data[approve_cols].to_numpy(dtype=int)

    n = len(data)
    m = len(CANDIDATE_ORDER)

    PI = np.empty((n, 1, m, 2), dtype=int)
    PI[:, 0, :, 0] = ranks
    PI[:, 0, :, 1] = approves

    V = list(range(n))
    B = [0]
    X = CANDIDATE_ORDER.copy()

    # 个体权重
    W = np.ones(n) / n

    # 每次只做一个属性，所以属性权重为 1
    U = np.array([1.0])

    return data, ids, PI, V, B, X, W, U


def compute_collective_with_two_aggregation(PI: np.ndarray, W: np.ndarray, U: np.ndarray):
    """
    显式调用 Preference_Approval.py 中的两个集结函数：

    1. aggregation(W, PI)：个体集结
    2. PI_evolution_attributes(U, PI_a)：属性集结

    返回：
    PI_a: 每个属性经过个体集结后的结构
    Pc: 最终属性集结后的集体结构
    """
    PI_a = aggregation(W, PI)
    Pc_list = PI_evolution_attributes(U, PI_a)
    Pc = Pc_list[0]
    return PI_a, Pc


def collective_to_rows(
    attr: str,
    stage: str,
    PI_a,
    Pc,
) -> list[dict]:
    """
    保存个体集结结果和属性集结结果。
    因为这里每次只处理一个属性，所以 PI_a[0] 和 Pc 往往一致。
    但仍然保留两层结果，方便论文里写清楚个体集结和属性集结。
    """
    individual_rank = np.asarray(PI_a[0][0], dtype=int)
    individual_approve = np.asarray(PI_a[0][1], dtype=int)

    collective_rank = np.asarray(Pc[0], dtype=int)
    collective_approve = np.asarray(Pc[1], dtype=int)

    rows = []
    for k, cand in enumerate(CANDIDATE_ORDER):
        rows.append({
            "attribute": attr,
            "stage": stage,
            "alternative": cand,
            "alternative_label": CANDIDATE_LABELS[cand],
            "individual_aggregation_rank": int(individual_rank[k]),
            "individual_aggregation_approve": int(individual_approve[k]),
            "attribute_aggregation_rank": int(collective_rank[k]),
            "attribute_aggregation_approve": int(collective_approve[k]),
        })

    return rows


def pi_distribution_df(PI: np.ndarray, attr: str, stage: str) -> pd.DataFrame:
    """
    自然演化的数据分布表。

    每个个体的一行结构：
    rank_pattern + approve_pattern + ra_pattern

    这里只用于自然演化，不用于两个优化。
    """
    ranks = PI[:, 0, :, 0].astype(int)
    approves = PI[:, 0, :, 1].astype(int)

    rows = []
    for rr, aa in zip(ranks, approves):
        rank_pattern = "-".join(map(str, rr.tolist()))
        approve_pattern = "".join(map(str, aa.tolist()))
        ra_pattern = approve_pattern + "|" + rank_pattern
        rows.append((rank_pattern, approve_pattern, ra_pattern))

    counter = Counter(rows)
    total = len(rows)

    out = []
    for i, ((rank_pattern, approve_pattern, ra_pattern), count) in enumerate(counter.most_common(), start=1):
        out.append({
            "attribute": attr,
            "stage": stage,
            "PAS_id": f"PAS{i}",
            "rank_pattern": rank_pattern,
            "approve_pattern": approve_pattern,
            "ra_pattern": ra_pattern,
            "count": int(count),
            "share": count / total if total > 0 else np.nan,
        })

    return pd.DataFrame(out)


def pi_to_individual_df(
    PI: np.ndarray,
    ids: np.ndarray,
    attr: str,
    prefix: str,
) -> pd.DataFrame:
    """
    只用于自然演化结果。
    两个优化不保存个体级分布。
    """
    ranks = PI[:, 0, :, 0].astype(int)
    approves = PI[:, 0, :, 1].astype(int)

    data = {
        "attribute": attr,
        "id": ids,
        "individual_index": np.arange(len(ids), dtype=int),
    }

    for k, cand in enumerate(CANDIDATE_ORDER):
        data[f"{prefix}_{cand}_rank"] = ranks[:, k]
        data[f"{prefix}_{cand}_approve"] = approves[:, k]

    return pd.DataFrame(data)


def compare_pi_change_summary(PI_before: np.ndarray, PI_after: np.ndarray) -> dict:
    r0 = PI_before[:, :, :, 0].astype(int)
    r1 = PI_after[:, :, :, 0].astype(int)
    a0 = PI_before[:, :, :, 1].astype(int)
    a1 = PI_after[:, :, :, 1].astype(int)

    rank_abs = np.abs(r1 - r0)
    approve_abs = np.abs(a1 - a0)

    rank_changed_cells = int((rank_abs > 0).sum())
    approve_changed_cells = int((approve_abs > 0).sum())

    per_individual_changed = (
        (rank_abs.sum(axis=(1, 2)) + approve_abs.sum(axis=(1, 2))) > 0
    )

    return {
        "changed_individuals": int(per_individual_changed.sum()),
        "rank_abs_amount": int(rank_abs.sum()),
        "approve_abs_amount": int(approve_abs.sum()),
        "rank_changed_cells": rank_changed_cells,
        "approve_changed_cells": approve_changed_cells,
        "total_changed_cells": rank_changed_cells + approve_changed_cells,
        "delta_P1_total": float(
            ALPHA_COST * rank_abs.sum() + BETA_COST * approve_abs.sum()
        ),
    }


def individual_cost_to_target_summary(PI0: np.ndarray, Pc_star) -> dict:
    target_rank = np.asarray(Pc_star[0], dtype=int)
    target_approve = np.asarray(Pc_star[1], dtype=int)

    r0 = PI0[:, :, :, 0].astype(int)
    a0 = PI0[:, :, :, 1].astype(int)

    rank_abs = np.abs(r0 - target_rank[None, None, :]).sum(axis=(1, 2))
    approve_abs = np.abs(a0 - target_approve[None, None, :]).sum(axis=(1, 2))

    costs = ALPHA_COST * rank_abs + BETA_COST * approve_abs

    return {
        "Q_max": float(costs.sum()),
        "mean_individual_cost_to_target": float(costs.mean()),
        "median_individual_cost_to_target": float(np.median(costs)),
        "min_individual_cost_to_target": float(costs.min()),
        "max_individual_cost_to_target": float(costs.max()),
    }


def rebuild_opt1_from_o4_position(
    PI0: np.ndarray,
    V: list[int],
    B: list[int],
    X: list[str],
    W: np.ndarray,
    U: np.ndarray,
    Pc_star,
    best_pos,
):
    """
    优化1：
    按 best_pos 选中个体，一次性调整到目标结构，然后自然演化到稳定。
    """
    tune_vec = np.asarray(best_pos, dtype=float).reshape(len(V))
    chosen = np.where(tune_vec > 0.5)[0]

    if len(chosen) > 0:
        PI_adjusted = o4.apply_full_alignment_to_target(PI0, chosen, Pc_star, len(B))
        intervention_cost = float(
            o4.delta_P1(PI0, PI_adjusted, alpha=ALPHA_COST, beta=BETA_COST)
        )
    else:
        PI_adjusted = PI0.copy()
        intervention_cost = 0.0

    PI_final = o4.evolve_until_stable(
        V,
        B,
        X,
        PI_adjusted,
        eps=EPS,
        alpha_dyn=ALPHA_DYN,
        beta_dyn=BETA_DYN,
        max_iter=MAX_ITER_REBUILD,
        network_type=NETWORK_TYPE,
        network_params=NETWORK_PARAMS,
    )

    PI_a_adjusted, Pc_adjusted = compute_collective_with_two_aggregation(PI_adjusted, W, U)
    PI_a_final, Pc_final = compute_collective_with_two_aggregation(PI_final, W, U)

    d_final = o4.PA_distance(
        Pc_final,
        Pc_star,
        alpha=ALPHA_COST,
        beta=BETA_COST,
        normalize=True,
    )

    return {
        "PI_adjusted": PI_adjusted,
        "PI_final": PI_final,
        "PI_a_adjusted": PI_a_adjusted,
        "PI_a_final": PI_a_final,
        "Pc_adjusted": Pc_adjusted,
        "Pc_final": Pc_final,
        "d_final": float(d_final),
        "intervention_cost": float(intervention_cost),
        "chosen": chosen,
    }


def rebuild_opt2_from_o4_position(
    PI0: np.ndarray,
    V: list[int],
    B: list[int],
    X: list[str],
    W: np.ndarray,
    U: np.ndarray,
    Pc_star,
    best_pos,
):
    """
    优化2：
    在预算 BUDGET_Q 内选择个体，一次性调整到目标结构，然后自然演化到稳定。
    """
    tune_vec = np.asarray(best_pos, dtype=float).reshape(len(V))

    precomputed_costs = o4.precompute_individual_alignment_costs(
        PI0,
        Pc_star,
        alpha_cost=ALPHA_COST,
        beta_cost=BETA_COST,
    )

    chosen = o4.select_under_budget_by_priority_precomputed(
        precomputed_costs,
        tune_vec,
        BUDGET_Q_TOTAL,
        threshold=0.5,
    )

    if len(chosen) > 0:
        PI_adjusted = o4.apply_full_alignment_to_target(PI0, chosen, Pc_star, len(B))
        intervention_cost = float(
            o4.delta_P1(PI0, PI_adjusted, alpha=ALPHA_COST, beta=BETA_COST)
        )
    else:
        PI_adjusted = PI0.copy()
        intervention_cost = 0.0

    if intervention_cost > BUDGET_Q_TOTAL + 1e-9:
        raise ValueError(
            f"优化2超过预算：cost={intervention_cost}, budget={BUDGET_Q_TOTAL}"
        )

    PI_final = o4.evolve_until_stable(
        V,
        B,
        X,
        PI_adjusted,
        eps=EPS,
        alpha_dyn=ALPHA_DYN,
        beta_dyn=BETA_DYN,
        max_iter=MAX_ITER_REBUILD,
        network_type=NETWORK_TYPE,
        network_params=NETWORK_PARAMS,
    )

    PI_a_adjusted, Pc_adjusted = compute_collective_with_two_aggregation(PI_adjusted, W, U)
    PI_a_final, Pc_final = compute_collective_with_two_aggregation(PI_final, W, U)

    d_final = o4.PA_distance(
        Pc_final,
        Pc_star,
        alpha=ALPHA_COST,
        beta=BETA_COST,
        normalize=True,
    )

    return {
        "PI_adjusted": PI_adjusted,
        "PI_final": PI_final,
        "PI_a_adjusted": PI_a_adjusted,
        "PI_a_final": PI_a_final,
        "Pc_adjusted": Pc_adjusted,
        "Pc_final": Pc_final,
        "d_final": float(d_final),
        "intervention_cost": float(intervention_cost),
        "chosen": chosen,
    }


def selected_ids_df(
    attr: str,
    scenario: str,
    chosen: np.ndarray,
    ids: np.ndarray,
    PI0: np.ndarray,
    PI_adjusted: np.ndarray,
) -> pd.DataFrame:
    rows = []

    for idx in np.asarray(chosen, dtype=int):
        single_before = PI0[[idx], :, :, :]
        single_after = PI_adjusted[[idx], :, :, :]

        cost = float(
            o4.delta_P1(
                single_before,
                single_after,
                alpha=ALPHA_COST,
                beta=BETA_COST,
            )
        )

        rows.append({
            "attribute": attr,
            "scenario": scenario,
            "id": ids[int(idx)],
            "individual_index": int(idx),
            "intervention_cost": cost,
        })

    return pd.DataFrame(rows)


# ============================================================
# 3. 单个属性实验：自然演化 + 优化1
# ============================================================

def run_one_attribute_natural_and_opt1(
    df: pd.DataFrame,
    attr: str,
    id_col: str,
    random_seed: int,
) -> dict:
    print(f"\n=== Running attribute natural + opt1: {attr} ===")

    data, ids, PI0, V, B, X, W, U = load_one_attribute_to_PI(df, attr, id_col)
    Pc_star = (TARGET_RANK, TARGET_APPROVE)

    case = {
        "attr": attr,
        "data": data,
        "ids": ids,
        "PI0": PI0,
        "V": V,
        "B": B,
        "X": X,
        "W": W,
        "U": U,
    }

    # 初始集体结构
    PI_a0, Pc0 = compute_collective_with_two_aggregation(PI0, W, U)

    d0 = o4.PA_distance(
        Pc0,
        Pc_star,
        alpha=ALPHA_COST,
        beta=BETA_COST,
        normalize=True,
    )

    # --------------------------------------------------------
    # 自然演化
    # --------------------------------------------------------
    PI_baseline_evolved = o4.evolve_until_stable(
        V,
        B,
        X,
        PI0,
        eps=EPS,
        alpha_dyn=ALPHA_DYN,
        beta_dyn=BETA_DYN,
        max_iter=MAX_ITER_REBUILD,
        network_type=NETWORK_TYPE,
        network_params=NETWORK_PARAMS,
    )

    PI_a_baseline_evolved, Pc_baseline_evolved = compute_collective_with_two_aggregation(
        PI_baseline_evolved,
        W,
        U,
    )

    d_baseline_evolved = o4.PA_distance(
        Pc_baseline_evolved,
        Pc_star,
        alpha=ALPHA_COST,
        beta=BETA_COST,
        normalize=True,
    )

    baseline_change_summary = compare_pi_change_summary(PI0, PI_baseline_evolved)

    natural_distribution_initial = pi_distribution_df(
        PI0,
        attr=attr,
        stage="natural_initial",
    )

    natural_distribution_evolved = pi_distribution_df(
        PI_baseline_evolved,
        attr=attr,
        stage="natural_after_evolution",
    )

    natural_individual_initial = pi_to_individual_df(
        PI0,
        ids,
        attr=attr,
        prefix="natural_initial",
    )

    natural_individual_evolved = pi_to_individual_df(
        PI_baseline_evolved,
        ids,
        attr=attr,
        prefix="natural_evolved",
    )

    # --------------------------------------------------------
    # 优化1：最小成本靠近目标
    # --------------------------------------------------------
    best_cost_1, best_dist_1, best_pos_1 = o4.pso_min_cost_to_achieve_target(
        PI0,
        V,
        B,
        X,
        W,
        U,
        Pc_star,
        eps=EPS,
        alpha_dyn=ALPHA_DYN,
        beta_dyn=BETA_DYN,
        alpha_cost=ALPHA_COST,
        beta_cost=BETA_COST,
        network_type=NETWORK_TYPE,
        network_params=NETWORK_PARAMS,
        max_iter_sim=MAX_ITER_SIM,
        swarm_size=OPT1_SWARM_SIZE,
        max_gen=OPT1_MAX_GEN,
        random_seed=random_seed,
    )

    if best_pos_1 is None:
        best_pos_1 = np.zeros(len(V), dtype=float)

    opt1 = rebuild_opt1_from_o4_position(
        PI0,
        V,
        B,
        X,
        W,
        U,
        Pc_star,
        best_pos_1,
    )

    opt1_change_summary = compare_pi_change_summary(PI0, opt1["PI_final"])

    # --------------------------------------------------------
    # 预算与目标成本概况
    # --------------------------------------------------------
    cost_summary = individual_cost_to_target_summary(PI0, Pc_star)
    q_max = cost_summary["Q_max"]

    # --------------------------------------------------------
    # 汇总结果：这里只生成自然演化和优化1，优化2由五属性联合优化统一生成
    # --------------------------------------------------------
    summary_rows = []

    summary_rows.append({
        "attribute": attr,
        "scenario": "baseline_natural_evolution",
        "n_individuals": len(V),
        "n_alternatives": len(X),
        "network_type": NETWORK_TYPE,
        "network_params": json.dumps(NETWORK_PARAMS, ensure_ascii=False),
        "budget_Q": np.nan,
        "Q_max": q_max,
        "budget_ratio_Q_over_Qmax": np.nan,
        "intervention_cost": 0.0,
        "distance_to_target_initial": d0,
        "distance_to_target_final": d_baseline_evolved,
        "distance_improvement": d0 - d_baseline_evolved,
        "changed_individuals": baseline_change_summary["changed_individuals"],
        "rank_abs_amount": baseline_change_summary["rank_abs_amount"],
        "approve_abs_amount": baseline_change_summary["approve_abs_amount"],
        "rank_changed_cells": baseline_change_summary["rank_changed_cells"],
        "approve_changed_cells": baseline_change_summary["approve_changed_cells"],
        "total_changed_cells": baseline_change_summary["total_changed_cells"],
        "collective_rank_initial": str(list(map(int, Pc0[0]))),
        "collective_approve_initial": str(list(map(int, Pc0[1]))),
        "collective_rank_final": str(list(map(int, Pc_baseline_evolved[0]))),
        "collective_approve_final": str(list(map(int, Pc_baseline_evolved[1]))),
        "target_rank": str(TARGET_RANK),
        "target_approve": str(TARGET_APPROVE),
    })

    summary_rows.append({
        "attribute": attr,
        "scenario": "opt1_min_cost_to_target",
        "n_individuals": len(V),
        "n_alternatives": len(X),
        "network_type": NETWORK_TYPE,
        "network_params": json.dumps(NETWORK_PARAMS, ensure_ascii=False),
        "budget_Q": np.nan,
        "Q_max": q_max,
        "budget_ratio_Q_over_Qmax": np.nan,
        "pso_reported_cost": best_cost_1,
        "pso_reported_distance": best_dist_1,
        "intervention_cost": opt1["intervention_cost"],
        "distance_to_target_initial": d0,
        "distance_to_target_final": opt1["d_final"],
        "distance_improvement": d0 - opt1["d_final"],
        "changed_individuals": opt1_change_summary["changed_individuals"],
        "selected_individuals": int(len(opt1["chosen"])),
        "rank_abs_amount": opt1_change_summary["rank_abs_amount"],
        "approve_abs_amount": opt1_change_summary["approve_abs_amount"],
        "rank_changed_cells": opt1_change_summary["rank_changed_cells"],
        "approve_changed_cells": opt1_change_summary["approve_changed_cells"],
        "total_changed_cells": opt1_change_summary["total_changed_cells"],
        "collective_rank_adjusted": str(list(map(int, opt1["Pc_adjusted"][0]))),
        "collective_approve_adjusted": str(list(map(int, opt1["Pc_adjusted"][1]))),
        "collective_rank_final": str(list(map(int, opt1["Pc_final"][0]))),
        "collective_approve_final": str(list(map(int, opt1["Pc_final"][1]))),
        "target_rank": str(TARGET_RANK),
        "target_approve": str(TARGET_APPROVE),
    })

    summary_df = pd.DataFrame(summary_rows)

    aggregation_rows = []
    aggregation_rows += collective_to_rows(attr, "target", [(TARGET_RANK, TARGET_APPROVE)], Pc_star)
    aggregation_rows += collective_to_rows(attr, "natural_initial", PI_a0, Pc0)
    aggregation_rows += collective_to_rows(attr, "natural_after_evolution", PI_a_baseline_evolved, Pc_baseline_evolved)
    aggregation_rows += collective_to_rows(attr, "opt1_adjusted", opt1["PI_a_adjusted"], opt1["Pc_adjusted"])
    aggregation_rows += collective_to_rows(attr, "opt1_final", opt1["PI_a_final"], opt1["Pc_final"])

    aggregation_df = pd.DataFrame(aggregation_rows)

    selected_df = selected_ids_df(
        attr,
        "opt1_min_cost_to_target",
        opt1["chosen"],
        ids,
        PI0,
        opt1["PI_adjusted"],
    )

    natural_distribution_df = pd.concat(
        [
            natural_distribution_initial,
            natural_distribution_evolved,
        ],
        ignore_index=True,
    )

    natural_individual_df = pd.concat(
        [
            natural_individual_initial,
            natural_individual_evolved,
        ],
        ignore_index=True,
    )

    print(summary_df[["attribute", "scenario", "distance_to_target_final", "intervention_cost"]].to_string(index=False))

    return {
        "case": case,
        "summary": summary_df,
        "aggregation": aggregation_df,
        "natural_distribution": natural_distribution_df,
        "natural_individual": natural_individual_df,
        "selected": selected_df,
        "initial_distance": float(d0),
    }


# ============================================================
# 3B. 五属性联合优化2：五个 S 共同竞争一个总 Q
# ============================================================

def split_joint_position_by_case(cases: list[dict], joint_position: np.ndarray) -> list[np.ndarray]:
    parts = []
    offset = 0
    for case in cases:
        n = len(case["V"])
        parts.append(np.asarray(joint_position[offset: offset + n], dtype=float))
        offset += n
    return parts


def select_joint_under_budget(
    cases: list[dict],
    Pc_star,
    joint_priority: np.ndarray,
    total_budget: float,
    threshold: float = 0.5,
) -> dict:
    """
    五个属性共同使用一个 Q 总预算。

    joint_priority 的长度为 sum(n_s)，每一段对应一个属性下所有个体的优先级。
    预算选择规则：
    1. 先保留 priority > threshold 的候选干预对象；
    2. 对每个候选对象计算把该个体调整到目标结构的成本；
    3. 按 priority / cost 从高到低放入总候选池；
    4. 在 total_budget 内选取候选对象。

    PSO 会通过更新 priority 学习哪些 attribute-individual 组合更值得花钱。
    """
    candidates = []
    offset = 0

    for attr_idx, case in enumerate(cases):
        PI0 = case["PI0"]
        n = len(case["V"])

        priority_vec = np.asarray(joint_priority[offset: offset + n], dtype=float)
        offset += n

        costs = o4.precompute_individual_alignment_costs(
            PI0,
            Pc_star,
            alpha_cost=ALPHA_COST,
            beta_cost=BETA_COST,
        )

        for i in range(n):
            priority = float(priority_vec[i])
            cost = float(costs[i])

            if priority > threshold and cost > 0:
                candidates.append({
                    "attr_idx": attr_idx,
                    "individual_index": i,
                    "priority": priority,
                    "cost": cost,
                    "score": priority / cost,
                })

    candidates.sort(key=lambda item: item["score"], reverse=True)

    selected_by_attr = {attr_idx: [] for attr_idx in range(len(cases))}
    used_budget = 0.0

    for cand in candidates:
        next_cost = used_budget + cand["cost"]
        if next_cost <= total_budget + 1e-9:
            selected_by_attr[cand["attr_idx"]].append(cand["individual_index"])
            used_budget = next_cost

    selected_by_attr = {
        attr_idx: np.asarray(indices, dtype=int)
        for attr_idx, indices in selected_by_attr.items()
    }

    return {
        "selected_by_attr": selected_by_attr,
        "used_budget": float(used_budget),
    }


def evaluate_joint_opt2_position(
    cases: list[dict],
    Pc_star,
    joint_position: np.ndarray,
    total_budget: float,
) -> tuple[float, float, dict]:
    """
    评价一个联合 PSO 粒子。

    目标函数：五个属性最终距离之和，越小越好。
    约束：五个属性总 intervention_cost <= total_budget。
    """
    selection = select_joint_under_budget(
        cases=cases,
        Pc_star=Pc_star,
        joint_priority=joint_position,
        total_budget=total_budget,
        threshold=0.5,
    )

    selected_by_attr = selection["selected_by_attr"]
    used_budget = selection["used_budget"]

    total_distance = 0.0
    details = {}

    for attr_idx, case in enumerate(cases):
        attr = case["attr"]
        PI0 = case["PI0"]
        V = case["V"]
        B = case["B"]
        X = case["X"]
        W = case["W"]
        U = case["U"]

        chosen = selected_by_attr[attr_idx]

        if len(chosen) > 0:
            PI_adjusted = o4.apply_full_alignment_to_target(
                PI0,
                chosen,
                Pc_star,
                len(B),
            )
        else:
            PI_adjusted = PI0.copy()

        intervention_cost = float(
            o4.delta_P1(
                PI0,
                PI_adjusted,
                alpha=ALPHA_COST,
                beta=BETA_COST,
            )
        )

        PI_final = o4.evolve_until_stable(
            V,
            B,
            X,
            PI_adjusted,
            eps=EPS,
            alpha_dyn=ALPHA_DYN,
            beta_dyn=BETA_DYN,
            max_iter=MAX_ITER_REBUILD,
            network_type=NETWORK_TYPE,
            network_params=NETWORK_PARAMS,
        )

        PI_a_adjusted, Pc_adjusted = compute_collective_with_two_aggregation(
            PI_adjusted,
            W,
            U,
        )

        PI_a_final, Pc_final = compute_collective_with_two_aggregation(
            PI_final,
            W,
            U,
        )

        d_final = o4.PA_distance(
            Pc_final,
            Pc_star,
            alpha=ALPHA_COST,
            beta=BETA_COST,
            normalize=True,
        )

        total_distance += float(d_final)

        details[attr] = {
            "attr_idx": attr_idx,
            "PI_adjusted": PI_adjusted,
            "PI_final": PI_final,
            "PI_a_adjusted": PI_a_adjusted,
            "PI_a_final": PI_a_final,
            "Pc_adjusted": Pc_adjusted,
            "Pc_final": Pc_final,
            "d_final": float(d_final),
            "chosen": chosen,
            "intervention_cost": intervention_cost,
        }

    return float(total_distance), float(used_budget), details


def pso_joint_opt2_budget(
    cases: list[dict],
    Pc_star,
    total_budget: float,
    swarm_size: int,
    max_gen: int,
    random_seed: int,
) -> tuple[float, float, np.ndarray, dict]:
    """
    五属性联合优化2。

    粒子维度 = 五个属性的个体数量之和。
    每个维度是一个 attribute-individual 干预优先级。
    """
    rng = np.random.default_rng(random_seed)

    dim = sum(len(case["V"]) for case in cases)

    positions = rng.random((swarm_size, dim))
    velocities = rng.normal(0.0, 0.1, size=(swarm_size, dim))

    personal_best_pos = positions.copy()
    personal_best_obj = np.full(swarm_size, np.inf)

    global_best_pos = positions[0].copy()
    global_best_obj = np.inf
    global_best_budget = 0.0
    global_best_details = None

    w = 0.7
    c1 = 1.5
    c2 = 1.5

    for gen in range(max_gen):
        print(f"Joint opt2 PSO generation {gen + 1}/{max_gen}")

        for s in range(swarm_size):
            obj, used_budget, details = evaluate_joint_opt2_position(
                cases=cases,
                Pc_star=Pc_star,
                joint_position=positions[s],
                total_budget=total_budget,
            )

            if obj < personal_best_obj[s]:
                personal_best_obj[s] = obj
                personal_best_pos[s] = positions[s].copy()

            if obj < global_best_obj:
                global_best_obj = obj
                global_best_pos = positions[s].copy()
                global_best_budget = used_budget
                global_best_details = details

        r1 = rng.random((swarm_size, dim))
        r2 = rng.random((swarm_size, dim))

        velocities = (
            w * velocities
            + c1 * r1 * (personal_best_pos - positions)
            + c2 * r2 * (global_best_pos[None, :] - positions)
        )

        positions = np.clip(positions + velocities, 0.0, 1.0)

        print(
            f"  best_total_distance={global_best_obj:.6f}, "
            f"used_budget={global_best_budget:.6f}/{total_budget:.6f}"
        )

    if global_best_details is None:
        global_best_obj, global_best_budget, global_best_details = evaluate_joint_opt2_position(
            cases=cases,
            Pc_star=Pc_star,
            joint_position=global_best_pos,
            total_budget=total_budget,
        )

    return (
        float(global_best_obj),
        float(global_best_budget),
        global_best_pos,
        global_best_details,
    )


def build_joint_opt2_outputs(
    cases: list[dict],
    initial_distance_by_attr: dict[str, float],
    best_total_distance: float,
    used_budget_total: float,
    best_details: dict,
) -> dict:
    Pc_star = (TARGET_RANK, TARGET_APPROVE)

    summary_rows = []
    aggregation_rows = []
    selected_frames = []

    for case in cases:
        attr = case["attr"]
        ids = case["ids"]
        PI0 = case["PI0"]
        V = case["V"]
        X = case["X"]
        W = case["W"]
        U = case["U"]

        detail = best_details[attr]
        chosen = detail["chosen"]
        q_max = individual_cost_to_target_summary(PI0, Pc_star)["Q_max"]
        change_summary = compare_pi_change_summary(PI0, detail["PI_final"])

        summary_rows.append({
            "attribute": attr,
            "scenario": "opt2_joint_budget_min_distance",
            "n_individuals": len(V),
            "n_alternatives": len(X),
            "network_type": NETWORK_TYPE,
            "network_params": json.dumps(NETWORK_PARAMS, ensure_ascii=False),
            "budget_Q": BUDGET_Q_TOTAL,
            "Q_max": q_max,
            "budget_ratio_Q_over_Qmax": BUDGET_Q_TOTAL / q_max if q_max > 0 else np.nan,
            "joint_used_budget_total": used_budget_total,
            "joint_total_distance": best_total_distance,
            "intervention_cost": detail["intervention_cost"],
            "distance_to_target_initial": initial_distance_by_attr[attr],
            "distance_to_target_final": detail["d_final"],
            "distance_improvement": initial_distance_by_attr[attr] - detail["d_final"],
            "changed_individuals": change_summary["changed_individuals"],
            "selected_individuals": int(len(chosen)),
            "rank_abs_amount": change_summary["rank_abs_amount"],
            "approve_abs_amount": change_summary["approve_abs_amount"],
            "rank_changed_cells": change_summary["rank_changed_cells"],
            "approve_changed_cells": change_summary["approve_changed_cells"],
            "total_changed_cells": change_summary["total_changed_cells"],
            "collective_rank_adjusted": str(list(map(int, detail["Pc_adjusted"][0]))),
            "collective_approve_adjusted": str(list(map(int, detail["Pc_adjusted"][1]))),
            "collective_rank_final": str(list(map(int, detail["Pc_final"][0]))),
            "collective_approve_final": str(list(map(int, detail["Pc_final"][1]))),
            "target_rank": str(TARGET_RANK),
            "target_approve": str(TARGET_APPROVE),
        })

        aggregation_rows += collective_to_rows(
            attr,
            "opt2_joint_adjusted",
            detail["PI_a_adjusted"],
            detail["Pc_adjusted"],
        )
        aggregation_rows += collective_to_rows(
            attr,
            "opt2_joint_final",
            detail["PI_a_final"],
            detail["Pc_final"],
        )

        selected_frames.append(
            selected_ids_df(
                attr,
                "opt2_joint_budget_min_distance",
                chosen,
                ids,
                PI0,
                detail["PI_adjusted"],
            )
        )

    selected_df = pd.concat(selected_frames, ignore_index=True) if selected_frames else pd.DataFrame(
        columns=["attribute", "scenario", "id", "individual_index", "intervention_cost"]
    )

    return {
        "summary": pd.DataFrame(summary_rows),
        "aggregation": pd.DataFrame(aggregation_rows),
        "selected": selected_df,
    }

# ============================================================
# 4. 主程序
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="五属性实验：自然演化和优化1按属性计算，优化2使用五个属性共享的全局 Q 预算。"
    )
    parser.add_argument(
        "--input",
        default=INPUT_FILE,
        help="输入 Excel 文件路径",
    )
    parser.add_argument(
        "--sheet",
        default=INPUT_SHEET,
        help="输入工作表名称",
    )
    parser.add_argument(
        "--output",
        default=OUTPUT_FILE,
        help="输出 Excel 文件路径",
    )
    parser.add_argument(
        "--skip-opt",
        action="store_true",
        help="调试用：跳过优化1和联合优化2，只跑自然演化。当前版本保留参数，但不建议正式实验使用。",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"找不到输入文件：{input_path}")

    df = pd.read_excel(input_path, sheet_name=args.sheet)

    id_col = find_id_col(df)

    all_cases = []
    initial_distance_by_attr = {}

    all_summary = []
    all_aggregation = []
    all_natural_distribution = []
    all_natural_individual = []
    all_selected = []

    run_config_df = pd.DataFrame([
        {"key": "INPUT_FILE", "value": str(input_path)},
        {"key": "INPUT_SHEET", "value": args.sheet},
        {"key": "OUTPUT_FILE", "value": str(output_path)},
        {"key": "ID_COL", "value": id_col},
        {"key": "N_rows_raw", "value": len(df)},
        {"key": "ATTRIBUTES", "value": json.dumps(ATTRIBUTES, ensure_ascii=False)},
        {"key": "CANDIDATE_ORDER", "value": json.dumps(CANDIDATE_ORDER, ensure_ascii=False)},
        {"key": "TARGET_RANK", "value": str(TARGET_RANK)},
        {"key": "TARGET_APPROVE", "value": str(TARGET_APPROVE)},
        {"key": "EPS", "value": EPS},
        {"key": "ALPHA_DYN", "value": ALPHA_DYN},
        {"key": "BETA_DYN", "value": BETA_DYN},
        {"key": "ALPHA_COST", "value": ALPHA_COST},
        {"key": "BETA_COST", "value": BETA_COST},
        {"key": "NETWORK_TYPE", "value": NETWORK_TYPE},
        {"key": "NETWORK_PARAMS", "value": json.dumps(NETWORK_PARAMS, ensure_ascii=False)},
        {"key": "BUDGET_Q_TOTAL", "value": BUDGET_Q_TOTAL},
        {"key": "budget_rule", "value": "Optimization 2 uses one global Q budget shared by all five attributes."},
        {"key": "OPT1_SWARM_SIZE", "value": OPT1_SWARM_SIZE},
        {"key": "OPT1_MAX_GEN", "value": OPT1_MAX_GEN},
        {"key": "OPT2_SWARM_SIZE", "value": OPT2_SWARM_SIZE},
        {"key": "OPT2_MAX_GEN", "value": OPT2_MAX_GEN},
        {"key": "MAX_ITER_SIM", "value": MAX_ITER_SIM},
        {"key": "MAX_ITER_REBUILD", "value": MAX_ITER_REBUILD},
        {"key": "RANDOM_SEED", "value": RANDOM_SEED},
        {"key": "note", "value": "自然演化和优化1按属性保存；优化2是五属性联合 PSO，总 intervention_cost 不超过 BUDGET_Q_TOTAL。"},
    ])

    if args.skip_opt:
        raise NotImplementedError(
            "当前完整代码包含优化1和联合优化2。若只跑自然演化，请另外注释优化部分。"
        )

    # --------------------------------------------------------
    # 自然演化和优化1：仍然逐属性计算
    # --------------------------------------------------------
    for attr_index, attr in enumerate(ATTRIBUTES):
        result = run_one_attribute_natural_and_opt1(
            df=df,
            attr=attr,
            id_col=id_col,
            random_seed=RANDOM_SEED + attr_index,
        )

        all_cases.append(result["case"])
        initial_distance_by_attr[attr] = result["initial_distance"]

        all_summary.append(result["summary"])
        all_aggregation.append(result["aggregation"])
        all_natural_distribution.append(result["natural_distribution"])
        all_natural_individual.append(result["natural_individual"])

        if not result["selected"].empty:
            all_selected.append(result["selected"])

        gc.collect()

    # --------------------------------------------------------
    # 优化2：五个属性一起进入一个 PSO，共享 BUDGET_Q_TOTAL
    # --------------------------------------------------------
    print("\n=== Running joint opt2 with shared Q budget ===")
    Pc_star = (TARGET_RANK, TARGET_APPROVE)

    best_total_distance, used_budget_total, best_pos_joint, best_details_joint = pso_joint_opt2_budget(
        cases=all_cases,
        Pc_star=Pc_star,
        total_budget=BUDGET_Q_TOTAL,
        swarm_size=OPT2_SWARM_SIZE,
        max_gen=OPT2_MAX_GEN,
        random_seed=RANDOM_SEED + 10_000,
    )

    joint_outputs = build_joint_opt2_outputs(
        cases=all_cases,
        initial_distance_by_attr=initial_distance_by_attr,
        best_total_distance=best_total_distance,
        used_budget_total=used_budget_total,
        best_details=best_details_joint,
    )

    all_summary.append(joint_outputs["summary"])
    all_aggregation.append(joint_outputs["aggregation"])

    if not joint_outputs["selected"].empty:
        all_selected.append(joint_outputs["selected"])

    summary_df = pd.concat(all_summary, ignore_index=True)
    aggregation_df = pd.concat(all_aggregation, ignore_index=True)
    natural_distribution_df = pd.concat(all_natural_distribution, ignore_index=True)
    natural_individual_df = pd.concat(all_natural_individual, ignore_index=True)

    if all_selected:
        selected_df = pd.concat(all_selected, ignore_index=True)
    else:
        selected_df = pd.DataFrame(
            columns=["attribute", "scenario", "id", "individual_index", "intervention_cost"]
        )

    # 单独拆出三个实验结果，便于论文表格引用
    opt1_results_df = summary_df[summary_df["scenario"] == "opt1_min_cost_to_target"].reset_index(drop=True)
    opt2_results_df = summary_df[summary_df["scenario"] == "opt2_joint_budget_min_distance"].reset_index(drop=True)
    natural_results_df = summary_df[summary_df["scenario"] == "baseline_natural_evolution"].reset_index(drop=True)

    joint_budget_summary_df = pd.DataFrame([
        {
            "scenario": "opt2_joint_budget_min_distance",
            "BUDGET_Q_TOTAL": BUDGET_Q_TOTAL,
            "joint_used_budget_total": used_budget_total,
            "joint_remaining_budget": BUDGET_Q_TOTAL - used_budget_total,
            "joint_total_distance": best_total_distance,
            "sum_attribute_intervention_cost": opt2_results_df["intervention_cost"].sum(),
            "sum_attribute_final_distance": opt2_results_df["distance_to_target_final"].sum(),
        }
    ])

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        run_config_df.to_excel(writer, sheet_name="run_config", index=False)

        # 总汇总：每个属性 3 行，自然演化 + 优化1 + 联合优化2
        summary_df.to_excel(writer, sheet_name="summary_all", index=False)

        # 三个实验拆开
        natural_results_df.to_excel(writer, sheet_name="natural_results", index=False)
        opt1_results_df.to_excel(writer, sheet_name="opt1_results", index=False)
        opt2_results_df.to_excel(writer, sheet_name="opt2_joint_results", index=False)
        joint_budget_summary_df.to_excel(writer, sheet_name="opt2_joint_budget", index=False)

        # 个体集结和属性集结结果
        aggregation_df.to_excel(writer, sheet_name="aggregation_results", index=False)

        # 只保留自然演化的数据分布
        natural_distribution_df.to_excel(writer, sheet_name="natural_distribution", index=False)

        # 自然演化个体级数据，保留初始和演化后
        natural_individual_df.to_excel(writer, sheet_name="natural_individuals", index=False)

        # 优化只保存结果，不保存 PAS 分布
        selected_df.to_excel(writer, sheet_name="optimization_selected_ids", index=False)

    print("\n=== ALL DONE ===")
    print(f"Saved to: {output_path}")
    print("Sheets:")
    print("  run_config")
    print("  summary_all")
    print("  natural_results")
    print("  opt1_results")
    print("  opt2_joint_results")
    print("  opt2_joint_budget")
    print("  aggregation_results")
    print("  natural_distribution")
    print("  natural_individuals")
    print("  optimization_selected_ids")
    print(f"Joint opt2 used budget: {used_budget_total:.6f}/{BUDGET_Q_TOTAL:.6f}")
    print(f"Joint opt2 total distance: {best_total_distance:.6f}")


if __name__ == "__main__":
    main()
