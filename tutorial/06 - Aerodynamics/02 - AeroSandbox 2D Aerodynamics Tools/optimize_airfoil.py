"""NeuralFoil-based airfoil shape optimization.

Uses AeroSandbox's KulfanAirfoil + NeuralFoil to design a custom airfoil
that minimises drag at multiple CL operating points, subject to structural
thickness, pitching-moment, and manufacturability constraints.

The optimizer varies the Kulfan (CST) weights that define the upper and
lower surface shapes, plus the leading-edge weight.  IPOPT finds the
minimum-drag shape via gradient-based optimization of the NeuralFoil
surrogate model.

All configuration lives in the OptConfig dataclass.
No CLI arguments, no module-level globals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import aerosandbox as asb
import aerosandbox.numpy as np
import pandas as pd


# ── Configuration ───────────────────────────────────────────────────────

@dataclass
class OptConfig:
    """All parameters for the airfoil shape optimization."""

    # ── Operating conditions ────────────────────────────────────────────
    # Multipoint CL targets — the optimizer will find the alpha that
    # achieves each CL, then minimise the weighted-mean drag.
    cl_targets: np.ndarray = field(
        default_factory=lambda: np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2]),
    )
    cl_weights: np.ndarray = field(
        default_factory=lambda: np.array([3, 5, 8, 10, 8, 5]),
    )

    # Reynolds number at each CL point (constant or variable).
    # If a scalar is given it is broadcast to all points.
    reynolds: float = 1_500_000
    mach: float = 0.15

    # ── Initial guess ───────────────────────────────────────────────────
    initial_guess_name: str = "naca0018"

    # ── Structural / manufacturability constraints ──────────────────────
    min_thickness_at_33pct: float = 0.12    # t/c at x/c = 0.33
    min_thickness_at_90pct: float = 0.012   # t/c at x/c = 0.90
    min_te_angle_deg: float = 6.0           # trailing-edge included angle [deg]
    max_cm: float = -0.10                   # Cm must stay above this value (negative = nose-down)
    min_analysis_confidence: float = 0.90

    # ── NeuralFoil settings ─────────────────────────────────────────────
    neuralfoil_model_size: str = "large"

    # ── Post-optimization evaluation ────────────────────────────────────
    eval_alpha_sweep_deg: np.ndarray = field(
        default_factory=lambda: np.linspace(-4.0, 14.0, 37),
    )

    # ── Output paths ────────────────────────────────────────────────────
    output_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent,
    )

    @property
    def results_dir(self) -> Path:
        return self.output_dir / "optimized_airfoil"


# ── Wiggliness metric (smoothness constraint) ──────────────────────────

def _wiggliness(af: asb.KulfanAirfoil) -> float:
    return sum(
        np.sum(np.diff(np.diff(array)) ** 2)
        for array in [af.lower_weights, af.upper_weights]
    )


# ── Optimization ────────────────────────────────────────────────────────

def run_optimization(cfg: OptConfig) -> tuple[asb.KulfanAirfoil, dict]:
    """Run the NeuralFoil-based airfoil optimization and return the
    optimized KulfanAirfoil and its aero dict at the design points."""

    initial_af = asb.KulfanAirfoil(cfg.initial_guess_name)
    initial_af.name = f"Initial Guess ({cfg.initial_guess_name})"

    opti = asb.Opti()

    opt_af = asb.KulfanAirfoil(
        name="PlanF Optimized",
        lower_weights=opti.variable(
            init_guess=initial_af.lower_weights,
            lower_bound=-0.5,
            upper_bound=0.25,
        ),
        upper_weights=opti.variable(
            init_guess=initial_af.upper_weights,
            lower_bound=-0.25,
            upper_bound=0.5,
        ),
        leading_edge_weight=opti.variable(
            init_guess=initial_af.leading_edge_weight,
            lower_bound=-1,
            upper_bound=1,
        ),
        TE_thickness=0,
    )

    alpha = opti.variable(
        init_guess=np.degrees(cfg.cl_targets / (2 * np.pi)),
        lower_bound=-5,
        upper_bound=18,
    )

    aero = opt_af.get_aero_from_neuralfoil(
        alpha=alpha,
        Re=cfg.reynolds,
        mach=cfg.mach,
        model_size=cfg.neuralfoil_model_size,
    )

    # ── Constraints ─────────────────────────────────────────────────────
    opti.subject_to([
        # Aerodynamic
        aero["CL"] == cfg.cl_targets,
        aero["analysis_confidence"] > cfg.min_analysis_confidence,
        aero["CM"] >= cfg.max_cm,
        np.diff(alpha) > 0,

        # Structural thickness
        opt_af.local_thickness(x_over_c=0.33) >= cfg.min_thickness_at_33pct,
        opt_af.local_thickness(x_over_c=0.90) >= cfg.min_thickness_at_90pct,

        # Manufacturability
        opt_af.TE_angle() >= cfg.min_te_angle_deg,
        opt_af.local_thickness() > 0,
        opt_af.lower_weights[0] < -0.05,
        opt_af.upper_weights[0] > 0.05,
    ])

    # Smoothness: don't allow more wiggliness than 2× the initial guess
    opti.subject_to(
        _wiggliness(opt_af) < 2 * _wiggliness(initial_af)
    )

    # ── Objective ───────────────────────────────────────────────────────
    opti.minimize(np.mean(aero["CD"] * cfg.cl_weights))

    # ── Solve ───────────────────────────────────────────────────────────
    print(
        f"Optimizing airfoil shape  "
        f"(Re={cfg.reynolds:.0f}, M={cfg.mach}, "
        f"CL targets={list(cfg.cl_targets)})\n"
        f"  Initial guess: {cfg.initial_guess_name}\n"
        f"  Thickness constraints: "
        f"t(0.33) ≥ {cfg.min_thickness_at_33pct}, "
        f"t(0.90) ≥ {cfg.min_thickness_at_90pct}\n"
        f"  Cm ≥ {cfg.max_cm},  TE angle ≥ {cfg.min_te_angle_deg}°",
        flush=True,
    )

    sol = opti.solve(
        behavior_on_failure="return_last",
        options={
            "ipopt.mu_strategy": "monotone",
            "ipopt.start_with_resto": "yes",
        },
    )

    opt_af = sol(opt_af)
    aero = sol(aero)

    return opt_af, aero


# ── Post-processing ────────────────────────────────────────────────────

def save_results(
    opt_af: asb.KulfanAirfoil,
    design_aero: dict,
    cfg: OptConfig,
) -> None:
    """Save the optimized airfoil shape, coordinates, polars, and summary."""
    out = cfg.results_dir
    out.mkdir(parents=True, exist_ok=True)

    # ── 1. Coordinates .dat file ────────────────────────────────────────
    coord_af = opt_af.to_airfoil()
    coords = coord_af.coordinates
    dat_path = out / "optimized_airfoil.dat"
    with open(dat_path, "w") as f:
        f.write(f"{opt_af.name}\n")
        for x, y in coords:
            f.write(f"  {x: .6f}  {y: .6f}\n")
    print(f"  Wrote {dat_path}", flush=True)

    # ── 2. Kulfan parameters ───────────────────────────────────────────
    params = {
        "upper_weights": list(float(w) for w in opt_af.upper_weights),
        "lower_weights": list(float(w) for w in opt_af.lower_weights),
        "leading_edge_weight": float(opt_af.leading_edge_weight),
        "TE_thickness": float(opt_af.TE_thickness),
    }
    params_path = out / "kulfan_parameters.csv"
    pd.DataFrame([params]).to_csv(params_path, index=False)
    print(f"  Wrote {params_path}", flush=True)

    # ── 3. Design-point summary ─────────────────────────────────────────
    design_df = pd.DataFrame({
        "CL_target [-]": cfg.cl_targets,
        "CL [-]": np.array(design_aero["CL"]),
        "CD [-]": np.array(design_aero["CD"]),
        "CM [-]": np.array(design_aero["CM"]),
        "L/D [-]": np.array(design_aero["CL"]) / np.array(design_aero["CD"]),
        "confidence [-]": np.array(design_aero["analysis_confidence"]),
    })
    design_path = out / "design_point_summary.csv"
    design_df.to_csv(design_path, index=False)
    print(f"  Wrote {design_path}", flush=True)
    print("\n── Design-point performance ──")
    print(design_df.to_string(index=False))

    # ── 4. Full alpha-sweep evaluation ──────────────────────────────────
    sweep_aero = coord_af.get_aero_from_neuralfoil(
        alpha=cfg.eval_alpha_sweep_deg,
        Re=cfg.reynolds,
        mach=cfg.mach,
        model_size=cfg.neuralfoil_model_size,
    )
    sweep_df = pd.DataFrame({
        "alpha [deg]": cfg.eval_alpha_sweep_deg,
        "CL [-]": np.array(sweep_aero["CL"]),
        "CD [-]": np.array(sweep_aero["CD"]),
        "CM [-]": np.array(sweep_aero["CM"]),
        "L/D [-]": (
            np.array(sweep_aero["CL"])
            / np.where(np.abs(sweep_aero["CD"]) > 1e-12, sweep_aero["CD"], np.nan)
        ),
    })
    sweep_path = out / "alpha_sweep.csv"
    sweep_df.to_csv(sweep_path, index=False)

    # ── 5. Comparison with initial guess ────────────────────────────────
    init_af = asb.Airfoil(cfg.initial_guess_name)
    init_aero = init_af.get_aero_from_neuralfoil(
        alpha=cfg.eval_alpha_sweep_deg,
        Re=cfg.reynolds,
        mach=cfg.mach,
        model_size=cfg.neuralfoil_model_size,
    )

    # ── 6. Plots ────────────────────────────────────────────────────────
    # Shape comparison
    fig, ax = plt.subplots(figsize=(10, 3))
    init_coords = init_af.coordinates
    if init_coords is not None:
        ax.plot(init_coords[:, 0], init_coords[:, 1], "k--",
                linewidth=0.8, label=cfg.initial_guess_name)
    ax.plot(coords[:, 0], coords[:, 1], "b-",
            linewidth=1.2, label="Optimized")
    ax.set_aspect("equal")
    ax.set_xlabel("x/c [-]")
    ax.set_ylabel("y/c [-]")
    ax.set_title("Airfoil Shape Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "shape_comparison.png", dpi=150)
    plt.close("all")

    # Polar comparison (3 panels)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    a = cfg.eval_alpha_sweep_deg

    for label, aero_data, style in [
        (cfg.initial_guess_name, init_aero, "k--"),
        ("Optimized", sweep_aero, "b-"),
    ]:
        cl = np.array(aero_data["CL"])
        cd = np.array(aero_data["CD"])
        cm = np.array(aero_data["CM"])
        ld = cl / np.where(np.abs(cd) > 1e-12, cd, np.nan)

        axs[0].plot(a, cl, style, label=label, linewidth=1.0)
        axs[1].plot(cd, cl, style, label=label, linewidth=1.0)
        axs[2].plot(a, ld, style, label=label, linewidth=1.0)

    axs[0].set_xlabel("α [deg]")
    axs[0].set_ylabel("$C_L$ [-]")
    axs[0].set_title("$C_L$(α)")
    axs[0].legend(fontsize=8)
    axs[0].grid(True, alpha=0.3)

    axs[1].set_xlabel("$C_D$ [-]")
    axs[1].set_ylabel("$C_L$ [-]")
    axs[1].set_title("Drag Polar")
    axs[1].legend(fontsize=8)
    axs[1].grid(True, alpha=0.3)

    axs[2].set_xlabel("α [deg]")
    axs[2].set_ylabel("L/D [-]")
    axs[2].set_title("L/D(α)")
    axs[2].legend(fontsize=8)
    axs[2].grid(True, alpha=0.3)

    fig.suptitle(
        f"Optimized vs {cfg.initial_guess_name}   "
        f"Re={cfg.reynolds:.0f}   M={cfg.mach}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out / "polar_comparison.png", dpi=150)
    plt.close("all")

    print(f"\n  All outputs in {out}/")


# ── Entry point ─────────────────────────────────────────────────────────

def main() -> None:
    cfg = OptConfig()

    opt_af, design_aero = run_optimization(cfg)
    save_results(opt_af, design_aero, cfg)

    print("\nDone.")


if __name__ == "__main__":
    main()
