import json

import numpy as np
import pandas as pd
import o4_budget_repair_initial_once as o4

INPUT_FILE = "DATA_processed_strict_ties.xlsx"
INPUT_SHEET = "processed"
OUTPUT_FILE = "case_story_results_initial_once_fast.xlsx"

ID_COL_CANDIDATES = ["VCF0006a", "VCF0006"]
ALT_PREFIXES = ["VCF0424", "VCF0425", "VCF0426", "VCF0427", "VCF0428", "VCF0429"]

TARGET_RANK = [5, 3, 1, 2, 4, 6]
TARGET_APPROVE = [0, 0, 1, 1, 0, 0]

EPS = 0.3
ALPHA_DYN = 0.7
BETA_DYN = 0.3
ALPHA_COST = 0.7
BETA_COST = 0.3
NETWORK_TYPE = "er"
NETWORK_PARAMS = {"er": 0.3}

BUDGET_Q = 1000.0

OPT1_SWARM_SIZE = 18
OPT1_MAX_GEN = 30
OPT2_SWARM_SIZE = 18
OPT2_MAX_GEN = 30
MAX_ITER_SIM = 25
MAX_ITER_REBUILD = 60
RANDOM_SEED = 42


def load_case_data_to_PI(file_path, sheet_name, alt_prefixes, id_col_candidates):
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    id_col = next((col for col in id_col_candidates if col in df.columns), None)
    if id_col is None:
        df = df.copy()
        df["case_id"] = [f"P{i+1}" for i in range(len(df))]
        id_col = "case_id"

    rank_cols = [f"{a}_rank" for a in alt_prefixes]
    approve_cols = [f"{a}_approve" for a in alt_prefixes]
    missing = [c for c in rank_cols + approve_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    use_cols = [id_col] + [c for c in alt_prefixes if c in df.columns] + rank_cols + approve_cols
    data = df[use_cols].dropna(subset=rank_cols + approve_cols).reset_index(drop=True).copy()

    ids = data[id_col].astype(str).to_numpy()
    ranks = data[rank_cols].to_numpy(dtype=int)
    approves = data[approve_cols].to_numpy(dtype=int)

    n = len(data)
    m = len(alt_prefixes)
    PI = np.empty((n, 1, m, 2), dtype=int)
    PI[:, 0, :, 0] = ranks
    PI[:, 0, :, 1] = approves

    V = list(range(n))
    B = [0]
    X = alt_prefixes.copy()
    W = np.ones(n) / n
    U = np.array([1.0])
    return data, id_col, ids, PI, V, B, X, W, U


def collective_to_df(Pc, alt_prefixes, label):
    return pd.DataFrame({
        "alternative": alt_prefixes,
        f"{label}_rank": np.asarray(Pc[0], dtype=int),
        f"{label}_approve": np.asarray(Pc[1], dtype=int),
    })


def pi_to_individual_df(PI, ids, alt_prefixes, prefix):
    rank_arr = PI[:, 0, :, 0].astype(int)
    app_arr = PI[:, 0, :, 1].astype(int)
    data = {"id": ids, "individual_index": np.arange(len(ids), dtype=int)}
    for k, alt in enumerate(alt_prefixes):
        data[f"{prefix}_{alt}_rank"] = rank_arr[:, k]
        data[f"{prefix}_{alt}_approve"] = app_arr[:, k]
    return pd.DataFrame(data)


def compare_pi_changes(PI_before, PI_after, ids, alt_prefixes):
    r0 = PI_before[:, 0, :, 0].astype(int)
    r1 = PI_after[:, 0, :, 0].astype(int)
    a0 = PI_before[:, 0, :, 1].astype(int)
    a1 = PI_after[:, 0, :, 1].astype(int)

    rd = np.abs(r1 - r0)
    ad = np.abs(a1 - a0)
    rc = (rd > 0).astype(int)
    ac = (ad > 0).astype(int)

    data = {"id": ids, "individual_index": np.arange(len(ids), dtype=int)}
    for k, alt in enumerate(alt_prefixes):
        data[f"{alt}_rank_before"] = r0[:, k]
        data[f"{alt}_rank_after"] = r1[:, k]
        data[f"{alt}_rank_abs_diff"] = rd[:, k]
        data[f"{alt}_rank_changed"] = rc[:, k]
        data[f"{alt}_approve_before"] = a0[:, k]
        data[f"{alt}_approve_after"] = a1[:, k]
        data[f"{alt}_approve_abs_diff"] = ad[:, k]
        data[f"{alt}_approve_changed"] = ac[:, k]

    rank_abs_amount = rd.sum(axis=1)
    approve_abs_amount = ad.sum(axis=1)
    rank_changed_cells = rc.sum(axis=1)
    approve_changed_cells = ac.sum(axis=1)
    total_changed_cells = rank_changed_cells + approve_changed_cells

    data["rank_abs_amount"] = rank_abs_amount
    data["approve_abs_amount"] = approve_abs_amount
    data["rank_changed_cells"] = rank_changed_cells
    data["approve_changed_cells"] = approve_changed_cells
    data["total_changed_cells"] = total_changed_cells
    data["individual_changed"] = (total_changed_cells > 0).astype(int)
    data["delta_P1_individual"] = ALPHA_COST * rank_abs_amount + BETA_COST * approve_abs_amount
    return pd.DataFrame(data)


def individual_cost_to_target_df(PI0, ids, alt_prefixes, Pc_star):
    r0 = PI0[:, 0, :, 0].astype(int)
    a0 = PI0[:, 0, :, 1].astype(int)
    target_rank = np.asarray(Pc_star[0], dtype=int)
    target_approve = np.asarray(Pc_star[1], dtype=int)

    rd = np.abs(r0 - target_rank[None, :])
    ad = np.abs(a0 - target_approve[None, :])

    data = {"id": ids, "individual_index": np.arange(len(ids), dtype=int)}
    for k, alt in enumerate(alt_prefixes):
        data[f"{alt}_rank_original"] = r0[:, k]
        data[f"{alt}_rank_target"] = np.full(len(ids), target_rank[k], dtype=int)
        data[f"{alt}_rank_to_target_abs_diff"] = rd[:, k]
        data[f"{alt}_approve_original"] = a0[:, k]
        data[f"{alt}_approve_target"] = np.full(len(ids), target_approve[k], dtype=int)
        data[f"{alt}_approve_to_target_abs_diff"] = ad[:, k]

    rank_abs_amount = rd.sum(axis=1)
    approve_abs_amount = ad.sum(axis=1)
    data["rank_abs_amount_to_target"] = rank_abs_amount
    data["approve_abs_amount_to_target"] = approve_abs_amount
    data["delta_P1_to_target"] = ALPHA_COST * rank_abs_amount + BETA_COST * approve_abs_amount
    return pd.DataFrame(data)


def build_pas_counts_df(PI):
    r = PI[:, 0, :, 0].astype(int)
    a = PI[:, 0, :, 1].astype(int)
    tuples = [(tuple(rr.tolist()), tuple(aa.tolist())) for rr, aa in zip(r, a)]
    from collections import Counter
    c = Counter(tuples)
    rows = [(f"R{k[0]}|A{k[1]}", v) for k, v in c.items()]
    counts = pd.DataFrame(rows, columns=["PAS_class", "count"]).sort_values("count", ascending=False).reset_index(drop=True)
    counts["PAS_id"] = [f"PAS{i+1}" for i in range(len(counts))]
    return counts


def rebuild_opt1_from_o4_position(PI0, V, B, X, W, U, Pc_star, best_pos):
    tune_vec = np.array(best_pos, dtype=float).reshape(len(V))
    chosen = np.where(tune_vec > 0.5)[0]

    if len(chosen) > 0:
        PI_adjusted = o4.apply_full_alignment_to_target(PI0, chosen, Pc_star, len(B))
        intervention_cost = float(o4.delta_P1(PI0, PI_adjusted, alpha=ALPHA_COST, beta=BETA_COST))
    else:
        PI_adjusted = PI0.copy()
        intervention_cost = 0.0

    PI_final = o4.evolve_until_stable(
        V, B, X, PI_adjusted,
        eps=EPS,
        alpha_dyn=ALPHA_DYN,
        beta_dyn=BETA_DYN,
        max_iter=MAX_ITER_REBUILD,
        network_type=NETWORK_TYPE,
        network_params=NETWORK_PARAMS,
    )
    Pc_adjusted = o4.compute_collective_structure(PI_adjusted, W, U)
    Pc_final = o4.compute_collective_structure(PI_final, W, U)
    d_final = o4.PA_distance(Pc_final, Pc_star, alpha=ALPHA_COST, beta=BETA_COST, normalize=True)
    return PI_adjusted, PI_final, Pc_adjusted, Pc_final, float(d_final), intervention_cost, chosen


def rebuild_opt2_initial_once(PI0, V, B, X, W, U, Pc_star, best_pos):
    tune_vec = np.array(best_pos, dtype=float).reshape(len(V))
    precomputed_costs = o4.precompute_individual_alignment_costs(PI0, Pc_star, alpha_cost=ALPHA_COST, beta_cost=BETA_COST)
    chosen = o4.select_under_budget_by_priority_precomputed(
        precomputed_costs,
        tune_vec,
        BUDGET_Q,
        threshold=0.5,
    )

    if len(chosen) > 0:
        PI_adjusted = o4.apply_full_alignment_to_target(PI0, chosen, Pc_star, len(B))
        intervention_cost = float(o4.delta_P1(PI0, PI_adjusted, alpha=ALPHA_COST, beta=BETA_COST))
    else:
        PI_adjusted = PI0.copy()
        intervention_cost = 0.0

    if intervention_cost > BUDGET_Q + 1e-9:
        raise ValueError(f"Opt2 one-shot cost exceeds budget: {intervention_cost} > {BUDGET_Q}")

    PI_final = o4.evolve_until_stable(
        V, B, X, PI_adjusted,
        eps=EPS,
        alpha_dyn=ALPHA_DYN,
        beta_dyn=BETA_DYN,
        max_iter=MAX_ITER_REBUILD,
        network_type=NETWORK_TYPE,
        network_params=NETWORK_PARAMS,
    )
    Pc_adjusted = o4.compute_collective_structure(PI_adjusted, W, U)
    Pc_final = o4.compute_collective_structure(PI_final, W, U)
    d_final = o4.PA_distance(Pc_final, Pc_star, alpha=ALPHA_COST, beta=BETA_COST, normalize=True)
    return PI_adjusted, PI_final, Pc_adjusted, Pc_final, float(d_final), intervention_cost, chosen


def make_selected_ids_df(chosen, ids, PI0, PI_adjusted, Pc_star):
    rows = []
    for idx in np.asarray(chosen, dtype=int):
        single_before = PI0[[idx], :, :, :]
        single_after = PI_adjusted[[idx], :, :, :]
        cost = float(o4.delta_P1(single_before, single_after, alpha=ALPHA_COST, beta=BETA_COST))
        rows.append({
            "id": ids[int(idx)],
            "individual_index": int(idx),
            "intervention_cost": cost,
            "target_rank": str(Pc_star[0]),
            "target_approve": str(Pc_star[1]),
        })
    return pd.DataFrame(rows)


def main():
    data, id_col, ids, PI0, V, B, X, W, U = load_case_data_to_PI(INPUT_FILE, INPUT_SHEET, ALT_PREFIXES, ID_COL_CANDIDATES)
    Pc_star = (TARGET_RANK, TARGET_APPROVE)

    Pc0 = o4.compute_collective_structure(PI0, W, U)
    d0 = o4.PA_distance(Pc0, Pc_star, alpha=ALPHA_COST, beta=BETA_COST, normalize=True)

    PI_baseline_evolved = o4.evolve_until_stable(
        V, B, X, PI0,
        eps=EPS,
        alpha_dyn=ALPHA_DYN,
        beta_dyn=BETA_DYN,
        max_iter=MAX_ITER_REBUILD,
        network_type=NETWORK_TYPE,
        network_params=NETWORK_PARAMS,
    )
    Pc_baseline_evolved = o4.compute_collective_structure(PI_baseline_evolved, W, U)
    d_baseline_evolved = o4.PA_distance(Pc_baseline_evolved, Pc_star, alpha=ALPHA_COST, beta=BETA_COST, normalize=True)

    best_cost_1, best_dist_1, best_pos_1 = o4.pso_min_cost_to_achieve_target(
        PI0, V, B, X, W, U, Pc_star,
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
        random_seed=RANDOM_SEED,
    )
    if best_pos_1 is None:
        best_pos_1 = np.zeros(len(V), dtype=float)

    PI1_adjusted, PI1_final, Pc1_adjusted, Pc1_final, d1_final, cost1_real, chosen1 = rebuild_opt1_from_o4_position(
        PI0, V, B, X, W, U, Pc_star, best_pos_1
    )

    best_dist_2, best_cost_2, best_pos_2 = o4.pso_odpas_min_distance_with_budget(
        PI0, V, B, X, W, U, Pc_star, BUDGET_Q,
        eps=EPS,
        alpha_dyn=ALPHA_DYN,
        beta_dyn=BETA_DYN,
        alpha_cost=ALPHA_COST,
        beta_cost=BETA_COST,
        network_type=NETWORK_TYPE,
        network_params=NETWORK_PARAMS,
        T_control=3,
        max_iter_sim=MAX_ITER_SIM,
        swarm_size=OPT2_SWARM_SIZE,
        max_gen=OPT2_MAX_GEN,
        random_seed=RANDOM_SEED,
    )
    if best_pos_2 is None:
        best_pos_2 = np.zeros(len(V), dtype=float)

    PI2_adjusted, PI2_final, Pc2_adjusted, Pc2_final, d2_final, cost2_real, chosen2 = rebuild_opt2_initial_once(
        PI0, V, B, X, W, U, Pc_star, best_pos_2
    )

    change1_df = compare_pi_changes(PI0, PI1_final, ids, ALT_PREFIXES)
    change2_df = compare_pi_changes(PI0, PI2_final, ids, ALT_PREFIXES)

    final_delta1 = float(o4.delta_P1(PI0, PI1_final, alpha=ALPHA_COST, beta=BETA_COST))
    final_delta2 = float(o4.delta_P1(PI0, PI2_final, alpha=ALPHA_COST, beta=BETA_COST))

    individual_costs_df = individual_cost_to_target_df(PI0, ids, ALT_PREFIXES, Pc_star)
    q_max = float(individual_costs_df["delta_P1_to_target"].sum())
    budget_ratio = (BUDGET_Q / q_max) if q_max > 0 else np.nan

    baseline_evolved_pas_counts_df = build_pas_counts_df(PI_baseline_evolved)
    opt1_adjusted_pas_counts_df = build_pas_counts_df(PI1_adjusted)
    opt2_adjusted_pas_counts_df = build_pas_counts_df(PI2_adjusted)
    opt2_final_pas_counts_df = build_pas_counts_df(PI2_final)

    summary_df = pd.DataFrame([
        {
            "scenario": "baseline_natural_evolution",
            "network_type": NETWORK_TYPE,
            "network_params": json.dumps(NETWORK_PARAMS, ensure_ascii=False),
            "budget_Q": np.nan,
            "intervention_cost": 0.0,
            "distance_to_target_initial": d0,
            "distance_to_target_after_evolution": d_baseline_evolved,
            "collective_rank_initial": str(Pc0[0]),
            "collective_approve_initial": str(Pc0[1]),
            "collective_rank_after_evolution": str(Pc_baseline_evolved[0]),
            "collective_approve_after_evolution": str(Pc_baseline_evolved[1]),
            "pas_class_count_after_evolution": int(len(baseline_evolved_pas_counts_df)),
        },
        {
            "scenario": "opt1_min_cost_to_target",
            "network_type": NETWORK_TYPE,
            "network_params": json.dumps(NETWORK_PARAMS, ensure_ascii=False),
            "budget_Q": np.nan,
            "intervention_cost": cost1_real,
            "distance_to_target_final": d1_final,
            "distance_improvement": d0 - d1_final,
            "changed_individuals": int(change1_df["individual_changed"].sum()),
            "rank_abs_amount": int(change1_df["rank_abs_amount"].sum()),
            "approve_abs_amount": int(change1_df["approve_abs_amount"].sum()),
            "collective_rank_adjusted": str(Pc1_adjusted[0]),
            "collective_approve_adjusted": str(Pc1_adjusted[1]),
            "collective_rank_final": str(Pc1_final[0]),
            "collective_approve_final": str(Pc1_final[1]),
            "pas_class_count_after_adjustment": int(len(opt1_adjusted_pas_counts_df)),
            "target_rank": str(TARGET_RANK),
            "target_approve": str(TARGET_APPROVE),
        },
        {
            "scenario": "opt2_budget_min_distance_initial_once",
            "network_type": NETWORK_TYPE,
            "network_params": json.dumps(NETWORK_PARAMS, ensure_ascii=False),
            "budget_Q": BUDGET_Q,
            "budget_ratio_Q_over_Qmax": budget_ratio,
            "Q_max": q_max,
            "intervention_cost": cost2_real,
            "distance_to_target_final": d2_final,
            "distance_improvement": d0 - d2_final,
            "changed_individuals": int(change2_df["individual_changed"].sum()),
            "rank_abs_amount": int(change2_df["rank_abs_amount"].sum()),
            "approve_abs_amount": int(change2_df["approve_abs_amount"].sum()),
            "collective_rank_adjusted": str(Pc2_adjusted[0]),
            "collective_approve_adjusted": str(Pc2_adjusted[1]),
            "collective_rank_final": str(Pc2_final[0]),
            "collective_approve_final": str(Pc2_final[1]),
            "pas_class_count_after_adjustment": int(len(opt2_adjusted_pas_counts_df)),
            "pas_class_count_after_evolution": int(len(opt2_final_pas_counts_df)),
            "target_rank": str(TARGET_RANK),
            "target_approve": str(TARGET_APPROVE),
        },
    ])

    run_config_df = pd.DataFrame([
        {"key": "INPUT_FILE", "value": INPUT_FILE},
        {"key": "INPUT_SHEET", "value": INPUT_SHEET},
        {"key": "OUTPUT_FILE", "value": OUTPUT_FILE},
        {"key": "N_individuals", "value": len(V)},
        {"key": "N_alternatives", "value": len(X)},
        {"key": "TARGET_RANK", "value": str(TARGET_RANK)},
        {"key": "TARGET_APPROVE", "value": str(TARGET_APPROVE)},
        {"key": "EPS", "value": EPS},
        {"key": "ALPHA_DYN", "value": ALPHA_DYN},
        {"key": "BETA_DYN", "value": BETA_DYN},
        {"key": "ALPHA_COST", "value": ALPHA_COST},
        {"key": "BETA_COST", "value": BETA_COST},
        {"key": "NETWORK_TYPE", "value": NETWORK_TYPE},
        {"key": "NETWORK_PARAMS", "value": json.dumps(NETWORK_PARAMS, ensure_ascii=False)},
        {"key": "BUDGET_Q", "value": BUDGET_Q},
        {"key": "OPT1_SWARM_SIZE", "value": OPT1_SWARM_SIZE},
        {"key": "OPT1_MAX_GEN", "value": OPT1_MAX_GEN},
        {"key": "OPT2_SWARM_SIZE", "value": OPT2_SWARM_SIZE},
        {"key": "OPT2_MAX_GEN", "value": OPT2_MAX_GEN},
        {"key": "MAX_ITER_SIM", "value": MAX_ITER_SIM},
        {"key": "MAX_ITER_REBUILD", "value": MAX_ITER_REBUILD},
        {"key": "RANDOM_SEED", "value": RANDOM_SEED},
        {"key": "note", "value": "Fast version: vectorized data building + cached PSO evaluations."},
    ])

    selected1_df = make_selected_ids_df(chosen1, ids, PI0, PI1_adjusted, Pc_star)
    selected2_df = make_selected_ids_df(chosen2, ids, PI0, PI2_adjusted, Pc_star)

    baseline_collective_initial_df = collective_to_df(Pc0, ALT_PREFIXES, "baseline_initial")
    baseline_collective_evolved_df = collective_to_df(Pc_baseline_evolved, ALT_PREFIXES, "baseline_evolved")
    target_collective_df = collective_to_df(Pc_star, ALT_PREFIXES, "target")
    opt1_adjusted_collective_df = collective_to_df(Pc1_adjusted, ALT_PREFIXES, "opt1_adjusted")
    opt1_final_collective_df = collective_to_df(Pc1_final, ALT_PREFIXES, "opt1_final")
    opt2_adjusted_collective_df = collective_to_df(Pc2_adjusted, ALT_PREFIXES, "opt2_adjusted")
    opt2_final_collective_df = collective_to_df(Pc2_final, ALT_PREFIXES, "opt2_final")

    baseline_initial_individual_df = pi_to_individual_df(PI0, ids, ALT_PREFIXES, "baseline")
    baseline_evolved_individual_df = pi_to_individual_df(PI_baseline_evolved, ids, ALT_PREFIXES, "baseline_evolved")
    opt1_adjusted_individual_df = pi_to_individual_df(PI1_adjusted, ids, ALT_PREFIXES, "opt1_adjusted")
    opt1_final_individual_df = pi_to_individual_df(PI1_final, ids, ALT_PREFIXES, "opt1_final")
    opt2_adjusted_individual_df = pi_to_individual_df(PI2_adjusted, ids, ALT_PREFIXES, "opt2_adjusted")
    opt2_final_individual_df = pi_to_individual_df(PI2_final, ids, ALT_PREFIXES, "opt2_final")

    with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
        run_config_df.to_excel(writer, sheet_name='run_config', index=False)
        summary_df.to_excel(writer, sheet_name='summary', index=False)
        data.to_excel(writer, sheet_name='input_case_data', index=False)
        individual_costs_df.to_excel(writer, sheet_name='individual_costs', index=False)

        baseline_collective_initial_df.to_excel(writer, sheet_name='baseline_collective_initial', index=False)
        baseline_collective_evolved_df.to_excel(writer, sheet_name='baseline_collective_evolved', index=False)
        target_collective_df.to_excel(writer, sheet_name='target_collective', index=False)
        opt1_adjusted_collective_df.to_excel(writer, sheet_name='opt1_adjusted_collective', index=False)
        opt1_final_collective_df.to_excel(writer, sheet_name='opt1_final_collective', index=False)
        opt2_adjusted_collective_df.to_excel(writer, sheet_name='opt2_adjusted_collective', index=False)
        opt2_final_collective_df.to_excel(writer, sheet_name='opt2_final_collective', index=False)

        baseline_initial_individual_df.to_excel(writer, sheet_name='baseline_initial_individuals', index=False)
        baseline_evolved_individual_df.to_excel(writer, sheet_name='baseline_evolved_individuals', index=False)
        opt1_adjusted_individual_df.to_excel(writer, sheet_name='opt1_adjusted_individuals', index=False)
        opt1_final_individual_df.to_excel(writer, sheet_name='opt1_final_individuals', index=False)
        opt2_adjusted_individual_df.to_excel(writer, sheet_name='opt2_adjusted_individuals', index=False)
        opt2_final_individual_df.to_excel(writer, sheet_name='opt2_final_individuals', index=False)

        baseline_evolved_pas_counts_df.to_excel(writer, sheet_name='baseline_evolved_pas_counts', index=False)
        opt1_adjusted_pas_counts_df.to_excel(writer, sheet_name='opt1_adjusted_pas_counts', index=False)
        opt2_adjusted_pas_counts_df.to_excel(writer, sheet_name='opt2_adjusted_pas_counts', index=False)
        opt2_final_pas_counts_df.to_excel(writer, sheet_name='opt2_final_pas_counts', index=False)

        compare_pi_changes(PI0, PI_baseline_evolved, ids, ALT_PREFIXES).to_excel(writer, sheet_name='baseline_evolved_changes', index=False)
        change1_df.to_excel(writer, sheet_name='opt1_changes', index=False)
        change2_df.to_excel(writer, sheet_name='opt2_changes', index=False)

        selected1_df.to_excel(writer, sheet_name='opt1_adjusted_ids', index=False)
        selected2_df.to_excel(writer, sheet_name='opt2_adjusted_ids', index=False)

    print(f'Saved to: {OUTPUT_FILE}')


if __name__ == '__main__':
    main()
