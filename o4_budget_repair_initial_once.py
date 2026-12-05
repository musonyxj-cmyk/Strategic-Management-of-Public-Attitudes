import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline

from Preference_Approval import (
    Preference_Approval,
    aggregation,
    PI_evolution_attributes,
    dataset,
)

plt.rcParams['font.family'] = ['Times New Roman', 'SimSun']
plt.rcParams.update(
    {
        'axes.unicode_minus': False,
        'mathtext.fontset': 'stix',
    }
)


def compute_collective_structure(PI, W, U):
    PI_a = aggregation(W, PI)
    Pc_list = PI_evolution_attributes(U, PI_a)
    return Pc_list[0]


def delta_P1(PI_original, PI_modified, alpha=0.5, beta=0.5):
    r0 = PI_original[:, :, :, 0].astype(int)
    r1 = PI_modified[:, :, :, 0].astype(int)
    a0 = PI_original[:, :, :, 1].astype(int)
    a1 = PI_modified[:, :, :, 1].astype(int)
    return alpha * np.abs(r1 - r0).sum() + beta * np.abs(a1 - a0).sum()


def max_axiomatic_distance(m, alpha=0.5, beta=0.5):
    if m % 2 == 0:
        dR_max = (m * m) / 2.0
    else:
        dR_max = (m * m - 1) / 2.0
    dA_max = m
    return alpha * dR_max + beta * dA_max


def PA_distance(P1, P2, alpha=0.5, beta=0.5, normalize=True):
    r1, a1 = np.array(P1[0], dtype=int), np.array(P1[1], dtype=int)
    r2, a2 = np.array(P2[0], dtype=int), np.array(P2[1], dtype=int)
    dR = np.abs(r1 - r2).sum()
    dA = np.abs(a1 - a2).sum()
    d = alpha * dR + beta * dA
    if normalize:
        d /= max_axiomatic_distance(len(r1), alpha, beta)
    return d


def structures_equal(P1, P2):
    return np.array_equal(np.array(P1[0]), np.array(P2[0])) and np.array_equal(np.array(P1[1]), np.array(P2[1]))


def apply_full_alignment_to_target(PI, individuals, Pc_star, p):
    new_PI = PI.copy()
    if len(individuals) == 0:
        return new_PI

    target_rank = np.array(Pc_star[0], dtype=int)
    target_app = np.array(Pc_star[1], dtype=int)
    individuals = np.asarray(individuals, dtype=int)

    new_PI[individuals, :, :, 0] = target_rank[None, None, :]
    new_PI[individuals, :, :, 1] = target_app[None, None, :]
    return new_PI


def evolve_until_stable(V, B, X, PI_start,
                        eps=0.3, alpha_dyn=0.5, beta_dyn=0.5,
                        max_iter=100,
                        network_type='complete',
                        network_params=None):
    model = Preference_Approval(V, B, X, PI_start.copy(),
                                network_type=network_type,
                                network_params=network_params,
                                max_history=2)
    prev = model.get_PI_now().copy()
    for _ in range(max_iter):
        model.Params_analysis_evolution(eps=eps, alpha=alpha_dyn, beta=beta_dyn)
        now = model.get_PI_now()
        if np.array_equal(prev, now):
            break
        prev = now.copy()
    return model.get_PI_now()


def precompute_individual_alignment_costs(PI0, Pc_star,
                                          alpha_cost=0.5,
                                          beta_cost=0.5):
    target_rank = np.array(Pc_star[0], dtype=int)
    target_app = np.array(Pc_star[1], dtype=int)

    r = PI0[:, :, :, 0].astype(int)
    a = PI0[:, :, :, 1].astype(int)

    rank_cost = np.abs(r - target_rank[None, None, :]).sum(axis=(1, 2))
    app_cost = np.abs(a - target_app[None, None, :]).sum(axis=(1, 2))
    return alpha_cost * rank_cost + beta_cost * app_cost


def build_greedy_cache(PI0, Pc_star, alpha_cost=0.5, beta_cost=0.5):
    indiv_costs = precompute_individual_alignment_costs(
        PI0, Pc_star,
        alpha_cost=alpha_cost,
        beta_cost=beta_cost
    )
    order = np.argsort(indiv_costs)
    prefix_costs = np.cumsum(indiv_costs[order])
    return indiv_costs, order, prefix_costs


def select_under_budget_by_priority_precomputed(indiv_costs, scores, remaining_Q, threshold=0.5):
    if remaining_Q <= 1e-9:
        return np.array([], dtype=int)

    scores = np.asarray(scores, dtype=float).reshape(-1)
    candidates = np.where(scores > threshold)[0]
    if len(candidates) == 0:
        return np.array([], dtype=int)

    order = candidates[np.argsort(-scores[candidates])]
    chosen = []
    used = 0.0
    for idx in order:
        c = float(indiv_costs[idx])
        if c <= 1e-12:
            continue
        if used + c <= remaining_Q + 1e-9:
            chosen.append(int(idx))
            used += c
    return np.array(chosen, dtype=int)


def individual_alignment_costs_from_current(PI_current, Pc_star,
                                            alpha_cost=0.5,
                                            beta_cost=0.5):
    target_rank = np.array(Pc_star[0], dtype=int)
    target_app = np.array(Pc_star[1], dtype=int)

    r = PI_current[:, :, :, 0].astype(int)
    a = PI_current[:, :, :, 1].astype(int)

    rank_cost = np.abs(r - target_rank[None, None, :]).sum(axis=(1, 2))
    app_cost = np.abs(a - target_app[None, None, :]).sum(axis=(1, 2))
    return alpha_cost * rank_cost + beta_cost * app_cost


def select_under_budget_by_priority(PI_current, scores, Pc_star, remaining_Q,
                                    alpha_cost=0.5, beta_cost=0.5,
                                    threshold=0.5):
    indiv_costs = individual_alignment_costs_from_current(
        PI_current, Pc_star,
        alpha_cost=alpha_cost,
        beta_cost=beta_cost
    )
    return select_under_budget_by_priority_precomputed(indiv_costs, scores, remaining_Q, threshold=threshold)


def _indices_key(indices):
    if indices is None:
        return ()
    arr = np.asarray(indices, dtype=int)
    if arr.size == 0:
        return ()
    return tuple(arr.tolist())


# 优化1：初始一次性调整，然后演化到稳定

def simulate_odpas_once_then_evolve(PI0, V, B, X, W, U, Pc_star,
                                    tune_vec,
                                    eps=0.3,
                                    alpha_dyn=0.5,
                                    beta_dyn=0.5,
                                    alpha_cost=0.5,
                                    beta_cost=0.5,
                                    network_type='complete',
                                    network_params=None,
                                    max_iter=60,
                                    _cache=None):
    n = len(V)
    p = len(B)

    tune_vec = np.array(tune_vec, dtype=float).reshape(n)
    to_tune = np.where(tune_vec > 0.5)[0]
    key = _indices_key(to_tune)

    if _cache is not None and key in _cache:
        return _cache[key]

    PI_before = PI0.copy()
    if len(to_tune) > 0:
        PI_after = apply_full_alignment_to_target(PI_before, to_tune, Pc_star, p)
        cost = delta_P1(PI_before, PI_after, alpha=alpha_cost, beta=beta_cost)
    else:
        PI_after = PI_before
        cost = 0.0

    PI_final = evolve_until_stable(V, B, X, PI_after,
                                   eps=eps,
                                   alpha_dyn=alpha_dyn,
                                   beta_dyn=beta_dyn,
                                   max_iter=max_iter,
                                   network_type=network_type,
                                   network_params=network_params)

    Pc_final = compute_collective_structure(PI_final, W, U)
    d_final = PA_distance(Pc_final, Pc_star,
                          alpha=alpha_cost,
                          beta=beta_cost,
                          normalize=True)
    result = (float(d_final), float(cost))
    if _cache is not None:
        _cache[key] = result
    return result


# 优化2：初始一次性、严格预算内调整，然后演化到稳定

def simulate_odpas_with_budget_once_then_evolve(PI0, V, B, X, W, U, Pc_star,
                                                tune_vec,
                                                Q,
                                                eps=0.3,
                                                alpha_dyn=0.5,
                                                beta_dyn=0.5,
                                                alpha_cost=0.5,
                                                beta_cost=0.5,
                                                network_type='complete',
                                                network_params=None,
                                                max_iter=60,
                                                threshold=0.5,
                                                precomputed_indiv_costs=None,
                                                _cache=None):
    n = len(V)
    p = len(B)

    tune_vec = np.array(tune_vec, dtype=float).reshape(n)
    if precomputed_indiv_costs is None:
        precomputed_indiv_costs = precompute_individual_alignment_costs(
            PI0, Pc_star, alpha_cost=alpha_cost, beta_cost=beta_cost
        )
    to_tune = select_under_budget_by_priority_precomputed(
        precomputed_indiv_costs, tune_vec, Q, threshold=threshold
    )
    key = _indices_key(to_tune)

    if _cache is not None and key in _cache:
        return _cache[key]

    PI_before = PI0.copy()
    if len(to_tune) > 0:
        PI_after = apply_full_alignment_to_target(PI_before, to_tune, Pc_star, p)
        cost = float(delta_P1(PI_before, PI_after, alpha=alpha_cost, beta=beta_cost))
    else:
        PI_after = PI_before
        cost = 0.0

    if cost > Q + 1e-9:
        result = (np.inf, float(cost))
        if _cache is not None:
            _cache[key] = result
        return result

    PI_final = evolve_until_stable(V, B, X, PI_after,
                                   eps=eps,
                                   alpha_dyn=alpha_dyn,
                                   beta_dyn=beta_dyn,
                                   max_iter=max_iter,
                                   network_type=network_type,
                                   network_params=network_params)

    Pc_final = compute_collective_structure(PI_final, W, U)
    d_final = PA_distance(Pc_final, Pc_star,
                          alpha=alpha_cost,
                          beta=beta_cost,
                          normalize=True)
    result = (float(d_final), float(cost))
    if _cache is not None:
        _cache[key] = result
    return result


def min_cost_to_achieve_target_static(PI0, V, B, X, W, U,
                                      Pc_star,
                                      alpha_cost=0.5, beta_cost=0.5):
    n = len(V)

    Pc0 = compute_collective_structure(PI0, W, U)
    if structures_equal(Pc0, Pc_star):
        return 0.0

    indiv_costs = precompute_individual_alignment_costs(
        PI0, Pc_star,
        alpha_cost=alpha_cost,
        beta_cost=beta_cost
    )
    order = np.argsort(indiv_costs)

    best_cost = np.inf
    for t in range(1, n + 1):
        chosen = order[:t]
        PI_new = apply_full_alignment_to_target(PI0, chosen, Pc_star, len(B))
        Pc_new = compute_collective_structure(PI_new, W, U)
        if structures_equal(Pc_new, Pc_star):
            cost = delta_P1(PI0, PI_new, alpha=alpha_cost, beta=beta_cost)
            best_cost = min(best_cost, cost)
            break

    if best_cost == np.inf:
        return np.nan
    return float(best_cost)


def pso_min_cost_to_achieve_target(PI0, V, B, X, W, U,
                                   Pc_star,
                                   eps=0.3,
                                   alpha_dyn=0.5,
                                   beta_dyn=0.5,
                                   alpha_cost=0.5,
                                   beta_cost=0.5,
                                   network_type='complete',
                                   network_params=None,
                                   max_iter_sim=30,
                                   swarm_size=24,
                                   max_gen=40,
                                   w_inertia=0.9,
                                   c1=2.0,
                                   c2=2.0,
                                   penalty_weight=10.0,
                                   random_seed=None):
    rng = np.random.default_rng(random_seed)
    n = len(V)
    dim = n

    indiv_costs = precompute_individual_alignment_costs(
        PI0, Pc_star,
        alpha_cost=alpha_cost,
        beta_cost=beta_cost
    )
    Q_max = float(indiv_costs.sum())

    if Q_max == 0:
        return 0.0, 0.0, np.zeros(dim)

    pos = rng.uniform(0.0, 1.0, size=(swarm_size, dim))
    vel = np.zeros_like(pos)

    pbest_pos = pos.copy()
    pbest_fit = np.full(swarm_size, np.inf)

    gbest_pos = None
    gbest_fit = np.inf
    gbest_cost = None
    gbest_dist = None

    w_max = w_inertia
    w_min = 0.4
    sim_cache = {}

    for gen in range(max_gen):
        w = w_max - (w_max - w_min) * (gen / max(1, max_gen - 1))

        for i in range(swarm_size):
            d_final, cost = simulate_odpas_once_then_evolve(
                PI0, V, B, X, W, U, Pc_star,
                tune_vec=pos[i],
                eps=eps,
                alpha_dyn=alpha_dyn,
                beta_dyn=beta_dyn,
                alpha_cost=alpha_cost,
                beta_cost=beta_cost,
                network_type=network_type,
                network_params=network_params,
                max_iter=max_iter_sim,
                _cache=sim_cache,
            )

            fitness = cost + penalty_weight * Q_max * d_final

            if fitness < pbest_fit[i]:
                pbest_fit[i] = fitness
                pbest_pos[i] = pos[i].copy()

            if fitness < gbest_fit:
                gbest_fit = fitness
                gbest_pos = pos[i].copy()
                gbest_cost = cost
                gbest_dist = d_final

        if gbest_pos is None:
            continue

        for i in range(swarm_size):
            r1 = rng.uniform(0.0, 1.0, size=dim)
            r2 = rng.uniform(0.0, 1.0, size=dim)
            vel[i] = (w * vel[i]
                      + c1 * r1 * (pbest_pos[i] - pos[i])
                      + c2 * r2 * (gbest_pos - pos[i]))
            pos[i] = pos[i] + vel[i]
            pos[i] = np.clip(pos[i], 0.0, 1.0)

    if gbest_pos is None:
        return np.nan, np.inf, None

    return float(gbest_cost), float(gbest_dist), gbest_pos


def min_cost_to_achieve_target(PI0, V, B, X, W, U,
                               Pc_star,
                               eps=0.3,
                               alpha_dyn=0.5,
                               beta_dyn=0.5,
                               alpha_cost=0.5,
                               beta_cost=0.5,
                               with_evolution=False,
                               network_type='complete',
                               network_params=None):
    if not with_evolution:
        return min_cost_to_achieve_target_static(
            PI0, V, B, X, W, U, Pc_star,
            alpha_cost=alpha_cost,
            beta_cost=beta_cost,
        )

    PI_evo0 = evolve_until_stable(V, B, X, PI0,
                                  eps=eps,
                                  alpha_dyn=alpha_dyn,
                                  beta_dyn=beta_dyn,
                                  network_type=network_type,
                                  network_params=network_params)
    Pc_evo0 = compute_collective_structure(PI_evo0, W, U)
    if structures_equal(Pc_evo0, Pc_star):
        return 0.0

    best_cost, best_dist, _ = pso_min_cost_to_achieve_target(
        PI0, V, B, X, W, U, Pc_star,
        eps=eps,
        alpha_dyn=alpha_dyn,
        beta_dyn=beta_dyn,
        alpha_cost=alpha_cost,
        beta_cost=beta_cost,
        network_type=network_type,
        network_params=network_params,
    )

    if best_dist is None or best_dist > 1e-8 or np.isnan(best_cost):
        return np.nan
    return float(best_cost)


def greedy_min_distance_with_budget(PI0, V, B, X, W, U,
                                    Pc_star,
                                    Q,
                                    eps=0.3,
                                    alpha_dyn=0.5,
                                    beta_dyn=0.5,
                                    alpha_cost=0.5,
                                    beta_cost=0.5,
                                    with_evolution=False,
                                    network_type='complete',
                                    network_params=None,
                                    greedy_cache=None):
    if greedy_cache is None:
        indiv_costs, order, prefix_costs = build_greedy_cache(
            PI0, Pc_star,
            alpha_cost=alpha_cost,
            beta_cost=beta_cost
        )
    else:
        indiv_costs, order, prefix_costs = greedy_cache

    if len(prefix_costs) == 0:
        chosen = np.array([], dtype=int)
        used = 0.0
    else:
        k = np.searchsorted(prefix_costs, Q, side='right')
        chosen = order[:k]
        used = 0.0 if k == 0 else float(prefix_costs[k - 1])

    PI_new = apply_full_alignment_to_target(PI0, chosen, Pc_star, len(B))

    if with_evolution:
        PI_stable = evolve_until_stable(V, B, X, PI_new,
                                        eps=eps,
                                        alpha_dyn=alpha_dyn,
                                        beta_dyn=beta_dyn,
                                        network_type=network_type,
                                        network_params=network_params)
    else:
        PI_stable = PI_new

    Pc_new = compute_collective_structure(PI_stable, W, U)
    d = PA_distance(Pc_new, Pc_star,
                    alpha=alpha_cost,
                    beta=beta_cost,
                    normalize=True)
    return float(d), float(used), chosen


def pso_odpas_min_distance_with_budget(PI0, V, B, X, W, U,
                                       Pc_star,
                                       Q,
                                       eps=0.3,
                                       alpha_dyn=0.5,
                                       beta_dyn=0.5,
                                       alpha_cost=0.5,
                                       beta_cost=0.5,
                                       network_type='complete',
                                       network_params=None,
                                       T_control=3,
                                       max_iter_sim=25,
                                       swarm_size=20,
                                       max_gen=40,
                                       w_inertia=0.9,
                                       c1=2.0,
                                       c2=2.0,
                                       penalty_weight=10.0,
                                       random_seed=None):
    rng = np.random.default_rng(random_seed)
    n = len(V)
    dim = n

    pos = rng.uniform(0.0, 1.0, size=(swarm_size, dim))
    vel = np.zeros_like(pos)

    pbest_pos = pos.copy()
    pbest_fit = np.full(swarm_size, np.inf)

    gbest_pos = None
    gbest_fit = np.inf
    gbest_dist = None
    gbest_cost = None

    w_max = w_inertia
    w_min = 0.4
    indiv_costs = precompute_individual_alignment_costs(
        PI0, Pc_star,
        alpha_cost=alpha_cost,
        beta_cost=beta_cost
    )
    sim_cache = {}

    for gen in range(max_gen):
        w = w_max - (w_max - w_min) * (gen / max(1, max_gen - 1))

        for i in range(swarm_size):
            d_final, cost = simulate_odpas_with_budget_once_then_evolve(
                PI0, V, B, X, W, U, Pc_star,
                tune_vec=pos[i],
                Q=Q,
                eps=eps,
                alpha_dyn=alpha_dyn,
                beta_dyn=beta_dyn,
                alpha_cost=alpha_cost,
                beta_cost=beta_cost,
                network_type=network_type,
                network_params=network_params,
                max_iter=max_iter_sim,
                threshold=0.5,
                precomputed_indiv_costs=indiv_costs,
                _cache=sim_cache,
            )

            if cost > Q + 1e-9:
                fit = np.inf
            else:
                cost_tiebreaker = 1e-6 * (cost / max(float(Q), 1e-9))
                fit = d_final + cost_tiebreaker

            if fit < pbest_fit[i]:
                pbest_fit[i] = fit
                pbest_pos[i] = pos[i].copy()

            if fit < gbest_fit:
                gbest_fit = fit
                gbest_pos = pos[i].copy()
                gbest_dist = d_final
                gbest_cost = cost

        if gbest_pos is None:
            continue

        for i in range(swarm_size):
            r1 = rng.uniform(0.0, 1.0, size=dim)
            r2 = rng.uniform(0.0, 1.0, size=dim)
            vel[i] = (w * vel[i]
                      + c1 * r1 * (pbest_pos[i] - pos[i])
                      + c2 * r2 * (gbest_pos - pos[i]))
            pos[i] = pos[i] + vel[i]
            pos[i] = np.clip(pos[i], 0.0, 1.0)

    if gbest_pos is None:
        zero_vec = np.zeros(dim, dtype=float)
        d_base, cost_base = simulate_odpas_with_budget_once_then_evolve(
            PI0, V, B, X, W, U, Pc_star,
            tune_vec=zero_vec,
            Q=Q,
            eps=eps,
            alpha_dyn=alpha_dyn,
            beta_dyn=beta_dyn,
            alpha_cost=alpha_cost,
            beta_cost=beta_cost,
            network_type=network_type,
            network_params=network_params,
            max_iter=max_iter_sim,
            threshold=0.5,
            precomputed_indiv_costs=indiv_costs,
            _cache=sim_cache,
        )
        return float(d_base), float(cost_base), zero_vec

    return float(gbest_dist), float(gbest_cost), gbest_pos


# optional plotting helper kept for compatibility

def experiment_opt2_Q_curve(Pc_star=None,
                            n=20, m=5, p=3,
                            alpha_cost=0.5, beta_cost=0.5,
                            eps=0.3,
                            alpha_dyn=0.5, beta_dyn=0.5,
                            network_type='complete',
                            network_params=None,
                            random_seed=456,
                            num_Q=8,
                            num_rep=10,
                            T_control=3,
                            max_iter_sim=25,
                            swarm_size=20,
                            max_gen=40,
                            smooth_plot=True):
    base_seed = 0 if random_seed is None else int(random_seed)
    if Pc_star is None:
        rank_star = list(np.arange(1, m + 1))
        appr_star = [1 if k < m // 2 else 0 for k in range(m)]
        Pc_star = (rank_star, appr_star)

    np.random.seed(base_seed)
    PI0 = np.empty((n, p, m, 2), dtype=object)
    PI0, V, B, X = dataset(PI0)
    W = np.ones(n) / n
    U = np.ones(p) / p

    greedy_cache = build_greedy_cache(PI0, Pc_star, alpha_cost=alpha_cost, beta_cost=beta_cost)
    indiv_costs, order, prefix_costs = greedy_cache
    Q_max = float(indiv_costs.sum())
    Q_list = np.linspace(0, Q_max, num_Q)

    Pc_baseline = compute_collective_structure(PI0, W, U)
    d_baseline = PA_distance(Pc_baseline, Pc_star, alpha=alpha_cost, beta=beta_cost, normalize=True)

    dist_no_evo_mean = np.zeros(num_Q)
    for idx, Q in enumerate(Q_list):
        d1, _, _ = greedy_min_distance_with_budget(
            PI0, V, B, X, W, U, Pc_star,
            Q,
            eps=eps,
            alpha_dyn=alpha_dyn,
            beta_dyn=beta_dyn,
            alpha_cost=alpha_cost,
            beta_cost=beta_cost,
            with_evolution=False,
            network_type=network_type,
            network_params=network_params,
            greedy_cache=greedy_cache,
        )
        dist_no_evo_mean[idx] = d1

    dist_with_evo_sum = np.zeros(num_Q)
    for rep in range(num_rep):
        rep_seed = base_seed + rep
        for idx, Q in enumerate(Q_list):
            d2, _, _ = pso_odpas_min_distance_with_budget(
                PI0, V, B, X, W, U, Pc_star,
                Q,
                eps=eps,
                alpha_dyn=alpha_dyn,
                beta_dyn=beta_dyn,
                alpha_cost=alpha_cost,
                beta_cost=beta_cost,
                network_type=network_type,
                network_params=network_params,
                T_control=T_control,
                max_iter_sim=max_iter_sim,
                swarm_size=swarm_size,
                max_gen=max_gen,
                penalty_weight=10.0,
                random_seed=rep_seed * 1000 + idx,
            )
            dist_with_evo_sum[idx] += d2

    dist_with_evo_mean = dist_with_evo_sum / num_rep

    x = np.array(Q_list)
    y1 = np.array(dist_no_evo_mean)
    y2 = np.array(dist_with_evo_mean)
    sort_idx = np.argsort(x)
    x = x[sort_idx]
    y1 = y1[sort_idx]
    y2 = y2[sort_idx]

    fig, ax = plt.subplots()
    if smooth_plot and len(x) >= 3:
        k = min(3, len(x) - 1)
        x_smooth = np.linspace(x.min(), x.max(), 300)
        y1_smooth = make_interp_spline(x, y1, k=k)(x_smooth)
        y2_smooth = make_interp_spline(x, y2, k=k)(x_smooth)
        ax.plot(x_smooth, y1_smooth, label='C-PAS', linewidth=3)
        ax.plot(x_smooth, y2_smooth, label='OD-PAS', linewidth=3)
        ax.scatter(x, y1, s=35)
        ax.scatter(x, y2, s=35)
    else:
        ax.plot(x, y1, label='C-PAS', linewidth=3)
        ax.plot(x, y2, label='OD-PAS', linewidth=3)
        ax.scatter(x, y1, s=35)
        ax.scatter(x, y2, s=35)
    plt.xlabel('Q', fontsize=20)
    plt.ylabel(r'$\Delta P_2$', fontsize=20)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    ax.legend(loc='upper right', fontsize=14)
    plt.tight_layout()
    plt.show()
    return Q_list, dist_no_evo_mean, dist_with_evo_mean, d_baseline
