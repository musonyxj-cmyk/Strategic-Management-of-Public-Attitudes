"""
Call o4_budget_repair_initial_once.py to reproduce the two figures in o4.py
and save them as SVG files.

Usage:
    python draw_o4_svg_with_budget_repair.py

Optional quick test:
    python draw_o4_svg_with_budget_repair.py --quick

Outputs by default:
    o4_opt1_barplot.svg
    o4_opt2_Q_curve.svg

Put this file in the same directory as:
    o4_budget_repair_initial_once.py
    Preference_Approval.py
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline


THIS_DIR = Path(__file__).resolve().parent
MODULE_FILE = THIS_DIR / "o4_budget_repair_initial_once.py"


plt.rcParams["font.family"] = ["Times New Roman", "serif"]
plt.rcParams.update({
    "axes.unicode_minus": False,
    "mathtext.fontset": "stix",
    "svg.fonttype": "none",
})

def import_budget_module(module_path: Path = MODULE_FILE) -> Any:
    """Import o4_budget_repair_initial_once.py by path."""
    if not module_path.exists():
        raise FileNotFoundError(f"Cannot find module: {module_path}")

    spec = importlib.util.spec_from_file_location("o4_budget_repair_initial_once", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from: {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_targets(num_targets: int, m: int) -> list[tuple[list[int], list[int]]]:
    """Same target-generation rule as experiment_opt1_barplot in o4.py."""
    targets: list[tuple[list[int], list[int]]] = []
    base_rank = np.arange(1, m + 1)
    base_approval = np.zeros(m, dtype=int)
    base_approval[: max(1, m // 2)] = 1

    for j in range(num_targets):
        rank_star = np.roll(base_rank, -j).tolist()
        appr_star = np.roll(base_approval, -j).tolist()
        targets.append((rank_star, appr_star))

    return targets


def compute_opt1_bar_data(
    odpas: Any,
    num_targets: int = 3,
    n: int = 20,
    m: int = 7,
    p: int = 3,
    alpha_cost: float = 0.5,
    beta_cost: float = 0.5,
    eps: float = 0.7,
    alpha_dyn: float = 0.5,
    beta_dyn: float = 0.5,
    network_type: str = "complete",
    network_params: dict[str, Any] | None = None,
) -> tuple[list[tuple[list[int], list[int]]], np.ndarray, np.ndarray]:
    """
    Compute the bar-plot data using functions from o4_budget_repair_initial_once.py.
    This reproduces o4.py's experiment_opt1_barplot logic.
    """
    PI0 = np.empty((n, p, m, 2), dtype=object)
    PI0, V, B, X = odpas.dataset(PI0)

    W = np.ones(n) / n
    U = np.ones(p) / p
    targets = make_targets(num_targets, m)

    costs_no_evo: list[float] = []
    costs_with_evo: list[float] = []

    for Pc_star in targets:
        c_pas_cost = odpas.min_cost_to_achieve_target(
            PI0, V, B, X, W, U, Pc_star,
            eps=eps,
            alpha_dyn=alpha_dyn,
            beta_dyn=beta_dyn,
            alpha_cost=alpha_cost,
            beta_cost=beta_cost,
            with_evolution=False,
            network_type=network_type,
            network_params=network_params,
        )
        od_pas_cost = odpas.min_cost_to_achieve_target(
            PI0, V, B, X, W, U, Pc_star,
            eps=eps,
            alpha_dyn=alpha_dyn,
            beta_dyn=beta_dyn,
            alpha_cost=alpha_cost,
            beta_cost=beta_cost,
            with_evolution=True,
            network_type=network_type,
            network_params=network_params,
        )
        costs_no_evo.append(float(c_pas_cost))
        costs_with_evo.append(float(od_pas_cost))

    return targets, np.array(costs_no_evo, dtype=float), np.array(costs_with_evo, dtype=float)


def save_opt1_barplot(
    targets: Sequence[tuple[list[int], list[int]]],
    costs_no_evo: Sequence[float],
    costs_with_evo: Sequence[float],
    output_svg: Path,
) -> None:
    """Save optimization-model-1 grouped bar chart as SVG."""
    costs_no_evo = np.asarray(costs_no_evo, dtype=float)
    costs_with_evo = np.asarray(costs_with_evo, dtype=float)

    x = np.arange(len(targets))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.bar(x - width / 2, costs_no_evo, width, label="C-PAS", alpha=0.7)
    ax.bar(x + width / 2, costs_with_evo, width, label="OD-PAS", alpha=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels([str(i + 1) for i in x], fontsize=16)
    ax.legend(loc="upper right", fontsize=14)
    ax.set_xlabel(r"P$_c^{\#,*}($X$)$", fontsize=20)
    ax.set_ylabel(r"$\Delta$ P$_1$", fontsize=20)
    ax.tick_params(axis="y", labelsize=16)
    fig.tight_layout()
    fig.savefig(output_svg, format="svg", bbox_inches="tight")
    plt.close(fig)


def compute_opt2_line_data(
    odpas: Any,
    n: int = 20,
    m: int = 7,
    p: int = 3,
    alpha_cost: float = 0.5,
    beta_cost: float = 0.5,
    eps: float = 0.7,
    alpha_dyn: float = 0.5,
    beta_dyn: float = 0.5,
    network_type: str = "complete",
    network_params: dict[str, Any] | None = None,
    random_seed: int = 456,
    num_Q: int = 8,
    num_rep: int = 10,
    T_control: int = 3,
    max_iter_sim: int = 25,
    swarm_size: int = 20,
    max_gen: int = 40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Compute the line-plot data by calling experiment_opt2_Q_curve from
    o4_budget_repair_initial_once.py. The imported function draws internally,
    so we close its figure and then save our own SVG figure.
    """
    Q_list, d_no_evo, d_evo, d_base = odpas.experiment_opt2_Q_curve(
        n=n,
        m=m,
        p=p,
        alpha_cost=alpha_cost,
        beta_cost=beta_cost,
        eps=eps,
        alpha_dyn=alpha_dyn,
        beta_dyn=beta_dyn,
        network_type=network_type,
        network_params=network_params,
        random_seed=random_seed,
        num_Q=num_Q,
        num_rep=num_rep,
        T_control=T_control,
        max_iter_sim=max_iter_sim,
        swarm_size=swarm_size,
        max_gen=max_gen,
        smooth_plot=False,
    )
    plt.close("all")
    return (
        np.asarray(Q_list, dtype=float),
        np.asarray(d_no_evo, dtype=float),
        np.asarray(d_evo, dtype=float),
        float(d_base),
    )


def save_opt2_lineplot(
    Q_list: Sequence[float],
    d_no_evo: Sequence[float],
    d_evo: Sequence[float],
    output_svg: Path,
    smooth_plot: bool = True,
) -> None:
    """Save optimization-model-2 Q curve as SVG."""
    x = np.asarray(Q_list, dtype=float)
    y1 = np.asarray(d_no_evo, dtype=float)
    y2 = np.asarray(d_evo, dtype=float)

    sort_idx = np.argsort(x)
    x = x[sort_idx]
    y1 = y1[sort_idx]
    y2 = y2[sort_idx]

    fig, ax = plt.subplots(figsize=(6.4, 4.8))

    if smooth_plot and len(x) >= 3:
        k = min(3, len(x) - 1)
        x_smooth = np.linspace(x.min(), x.max(), 300)
        y1_smooth = make_interp_spline(x, y1, k=k)(x_smooth)
        y2_smooth = make_interp_spline(x, y2, k=k)(x_smooth)
        ax.plot(x_smooth, y1_smooth, label="C-PAS", linewidth=3)
        ax.plot(x_smooth, y2_smooth, label="OD-PAS", linewidth=3)
        ax.scatter(x, y1, s=35)
        ax.scatter(x, y2, s=35)
    else:
        ax.plot(x, y1, label="C-PAS", linewidth=3)
        ax.plot(x, y2, label="OD-PAS", linewidth=3)
        ax.scatter(x, y1, s=35)
        ax.scatter(x, y2, s=35)

    ax.set_xlabel("Q", fontsize=20)
    ax.set_ylabel(r"$\Delta$ P$_2$", fontsize=20)
    ax.tick_params(axis="both", labelsize=16)
    ax.legend(loc="upper right", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_svg, format="svg", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Call o4_budget_repair_initial_once.py and save o4-style figures as SVG."
    )
    parser.add_argument("--module", type=Path, default=MODULE_FILE,
                        help="Path to o4_budget_repair_initial_once.py")
    parser.add_argument("--out-dir", type=Path, default=THIS_DIR,
                        help="Directory for SVG output files")
    parser.add_argument("--bar-svg", default="o4_opt1_barplot.svg",
                        help="Output filename for the bar chart")
    parser.add_argument("--line-svg", default="o4_opt2_Q_curve.svg",
                        help="Output filename for the Q-curve line chart")
    parser.add_argument("--quick", action="store_true",
                        help="Use smaller PSO parameters for a fast smoke test")
    parser.add_argument("--no-smooth", action="store_true",
                        help="Do not smooth the Q-curve line plot")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    odpas = import_budget_module(args.module)

    # Same main-figure settings as o4.py.
    opt1_params = dict(
        num_targets=3,
        n=20,
        m=7,
        p=3,
        alpha_cost=0.5,
        beta_cost=0.5,
        eps=0.7,
        alpha_dyn=0.5,
        beta_dyn=0.5,
        network_type="complete",
    )
    opt2_params = dict(
        n=20,
        m=7,
        p=3,
        alpha_cost=0.5,
        beta_cost=0.5,
        eps=0.7,
        alpha_dyn=0.5,
        beta_dyn=0.5,
        network_type="complete",
        num_Q=8,
        num_rep=10,
        T_control=3,
        max_iter_sim=25,
        swarm_size=20,
        max_gen=40,
    )

    if args.quick:
        opt2_params.update(num_rep=2, swarm_size=8, max_gen=8, max_iter_sim=12)

    bar_svg = args.out_dir / args.bar_svg
    line_svg = args.out_dir / args.line_svg

    targets, c_no_evo, c_evo = compute_opt1_bar_data(odpas, **opt1_params)
    save_opt1_barplot(targets, c_no_evo, c_evo, bar_svg)

    Q_list, d_no_evo, d_evo, d_base = compute_opt2_line_data(odpas, **opt2_params)
    save_opt2_lineplot(Q_list, d_no_evo, d_evo, line_svg, smooth_plot=not args.no_smooth)

    print(f"Saved bar chart: {bar_svg}")
    print(f"Saved line chart: {line_svg}")
    print("Opt1 C-PAS costs:", c_no_evo)
    print("Opt1 OD-PAS costs:", c_evo)
    print("Q_list:", Q_list)
    print("d_no_evo:", d_no_evo)
    print("d_evo:", d_evo)
    print("d_base:", d_base)


if __name__ == "__main__":
    main()
