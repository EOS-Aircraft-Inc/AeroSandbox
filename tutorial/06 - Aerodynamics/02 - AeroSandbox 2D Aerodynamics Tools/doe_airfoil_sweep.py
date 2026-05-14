"""2-D symmetric-airfoil DOE using NeuralFoil.

Sweeps thickness-to-chord ratio and camber (via Kulfan upper weights)
across a range of operating CL targets, at a fixed Reynolds number and
Mach number.  Evaluates each candidate with NeuralFoil and ranks by
minimum weighted drag.

All configuration lives in the AirfoilDOEConfig dataclass.
No CLI arguments, no module-level globals.
"""

from __future__ import annotations

import itertools
import time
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
class AirfoilDOEConfig:
    """All parameters for the 2-D airfoil DOE."""

    # Operating conditions
    reynolds: float = 1_500_000          # chord-based Reynolds number
    mach: float = 0.15                   # freestream Mach number
    alpha_sweep_deg: np.ndarray = field(
        default_factory=lambda: np.linspace(-4.0, 12.0, 33),
    )

    # NACA 4-digit symmetric (baseline shapes, vary t/c only)
    naca_tc_list: list[float] = field(default_factory=lambda: [
        0.10, 0.12, 0.15, 0.18, 0.21, 0.24,
    ])

    # Named airfoils from the AeroSandbox UIUC .dat collection.
    # Organised by family so the DOE covers a range of design
    # philosophies (conventional, laminar-flow, high-lift, etc.).
    named_airfoils: list[str] = field(default_factory=lambda: [
        # ── NACA 1-series (thin, low-drag) ──
        "naca1408",
        "naca1412",
        # ── NACA 16-series (high-speed sections) ──
        "naca16012",
        "naca16015",
        "naca16018",
        # ── NACA 4-digit cambered ──
        "naca2412",
        "naca2415",
        "naca4412",
        "naca4415",
        # ── NACA 5-digit (forward-loaded camber) ──
        "naca23012",
        "naca23015",
        "naca23018",
        # ── NACA 63-series (laminar flow) ──
        "naca63206",
        "naca63209",
        "naca633018",
        "naca633218",
        # ── NACA 64-series (laminar flow) ──
        "naca64a010",
        "naca64206",
        "naca64210",
        "naca642215",
        "naca643218",
        # ── NACA 65-series (laminar flow) ──
        "naca65210",
        "naca651212",
        "naca652215",
        "naca653218",
        # ── NACA 66-series (extended laminar flow) ──
        "naca66-018",
        "naca66210",
        "naca661212",
        "naca662215",
        "naca663218",
    ])

    # NeuralFoil model size ("xxsmall", "xsmall", "small", "medium",
    # "large", "xlarge", "xxlarge", "xxxlarge")
    neuralfoil_model_size: str = "large"

    # Output
    output_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent,
    )

    @property
    def output_csv(self) -> Path:
        return self.output_dir / "doe_airfoil_results.csv"

    @property
    def polar_dir(self) -> Path:
        return self.output_dir / "doe_airfoil_polars"


# ── Helpers ─────────────────────────────────────────────────────────────

def _make_naca_sym(tc: float) -> asb.Airfoil:
    """NACA 4-digit symmetric airfoil from t/c."""
    pct = max(1, min(40, int(round(100 * tc))))
    return asb.Airfoil(f"naca00{pct:02d}")


def _analyze_airfoil(
    airfoil: asb.Airfoil,
    alpha_deg: np.ndarray,
    cfg: AirfoilDOEConfig,
) -> dict[str, np.ndarray]:
    """Run NeuralFoil over an alpha sweep and return aero dict."""
    return airfoil.get_aero_from_neuralfoil(
        alpha=alpha_deg,
        Re=cfg.reynolds,
        mach=cfg.mach,
        model_size=cfg.neuralfoil_model_size,
    )


def _scalar(v) -> float:
    return float(np.array(v).reshape(-1)[0])


def _summarize_polar(
    aero: dict[str, np.ndarray],
    alphas: np.ndarray,
) -> dict:
    """Extract scalar summary metrics from an alpha sweep."""
    cl = np.array(aero["CL"])
    cd = np.array(aero["CD"])
    cm = np.array(aero["CM"])
    ld = cl / np.where(np.abs(cd) > 1e-12, cd, np.nan)

    best_idx = int(np.nanargmax(ld))

    return {
        "CL_max [-]": float(np.max(cl)),
        "CD_min [-]": float(np.min(cd[cd > 0])) if np.any(cd > 0) else float("nan"),
        "L/D_max [-]": float(ld[best_idx]),
        "alpha_L/D_max [deg]": float(alphas[best_idx]),
        "CL_at_L/D_max [-]": float(cl[best_idx]),
        "CD_at_L/D_max [-]": float(cd[best_idx]),
        "Cm_at_L/D_max [-]": float(cm[best_idx]),
    }


def _save_polar_plot(
    airfoil_name: str,
    alphas: np.ndarray,
    aero: dict[str, np.ndarray],
    out_dir: Path,
    cfg: AirfoilDOEConfig,
) -> None:
    """Save a 3-panel polar plot (CL-alpha, CD-CL, Cm-alpha)."""
    cl = np.array(aero["CL"])
    cd = np.array(aero["CD"])
    cm = np.array(aero["CM"])

    fig, axs = plt.subplots(1, 3, figsize=(14, 4))

    axs[0].plot(alphas, cl, marker=".")
    axs[0].set_xlabel("α [deg]")
    axs[0].set_ylabel("$C_L$ [-]")
    axs[0].set_title("$C_L$(α)")
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(cd, cl, marker=".")
    axs[1].set_xlabel("$C_D$ [-]")
    axs[1].set_ylabel("$C_L$ [-]")
    axs[1].set_title("Drag polar")
    axs[1].grid(True, alpha=0.3)

    axs[2].plot(alphas, cm, marker=".", color="tab:red")
    axs[2].set_xlabel("α [deg]")
    axs[2].set_ylabel("$C_m$ [-]")
    axs[2].set_title("$C_m$(α)")
    axs[2].grid(True, alpha=0.3)

    fig.suptitle(
        f"{airfoil_name}   Re={cfg.reynolds:.0f}   M={cfg.mach}",
        fontsize=10,
    )
    fig.tight_layout()
    safe_name = airfoil_name.replace("/", "_").replace(" ", "_")
    fig.savefig(out_dir / f"{safe_name}_polar.png", dpi=130)
    plt.close("all")


def _save_airfoil_shape(
    airfoil: asb.Airfoil,
    out_dir: Path,
) -> None:
    """Save a simple airfoil shape plot."""
    coords = airfoil.coordinates
    if coords is None or len(coords) == 0:
        return
    fig, ax = plt.subplots(figsize=(8, 2.5))
    ax.plot(coords[:, 0], coords[:, 1], "k-", linewidth=1.2)
    ax.set_aspect("equal")
    ax.set_xlabel("x/c [-]")
    ax.set_ylabel("y/c [-]")
    ax.set_title(airfoil.name)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    safe_name = airfoil.name.replace("/", "_").replace(" ", "_")
    fig.savefig(out_dir / f"{safe_name}_shape.png", dpi=130)
    plt.close("all")


# ── Main sweep ──────────────────────────────────────────────────────────

def main() -> pd.DataFrame:
    cfg = AirfoilDOEConfig()

    # Build candidate list
    candidates: list[asb.Airfoil] = []

    for tc in cfg.naca_tc_list:
        candidates.append(_make_naca_sym(tc))

    for name in cfg.named_airfoils:
        candidates.append(asb.Airfoil(name))

    n = len(candidates)
    print(
        f"Running NeuralFoil DOE: {n} airfoils, "
        f"α = [{cfg.alpha_sweep_deg[0]:.1f}° … {cfg.alpha_sweep_deg[-1]:.1f}°] "
        f"({len(cfg.alpha_sweep_deg)} pts), "
        f"Re = {cfg.reynolds:.0f}, M = {cfg.mach}",
        flush=True,
    )

    cfg.polar_dir.mkdir(parents=True, exist_ok=True)

    # CSV columns
    columns = [
        "airfoil",
        "t/c_max [-]",
        "CL_max [-]",
        "CD_min [-]",
        "L/D_max [-]",
        "alpha_L/D_max [deg]",
        "CL_at_L/D_max [-]",
        "CD_at_L/D_max [-]",
        "Cm_at_L/D_max [-]",
    ]

    with open(cfg.output_csv, "w", newline="") as f:
        f.write(",".join(columns) + "\n")

    t0 = time.perf_counter()

    for i, af in enumerate(candidates):
        aero = _analyze_airfoil(af, cfg.alpha_sweep_deg, cfg)
        summary = _summarize_polar(aero, cfg.alpha_sweep_deg)

        tc_max = float(af.max_thickness())

        row = {
            "airfoil": af.name,
            "t/c_max [-]": f"{tc_max:.4f}",
            **summary,
        }

        with open(cfg.output_csv, "a", newline="") as f:
            f.write(",".join(str(row[c]) for c in columns) + "\n")

        _save_polar_plot(af.name, cfg.alpha_sweep_deg, aero, cfg.polar_dir, cfg)
        _save_airfoil_shape(af, cfg.polar_dir)

        # Also save per-airfoil alpha sweep CSV
        sweep_df = pd.DataFrame({
            "alpha [deg]": cfg.alpha_sweep_deg,
            "CL [-]": np.array(aero["CL"]),
            "CD [-]": np.array(aero["CD"]),
            "CM [-]": np.array(aero["CM"]),
        })
        safe = af.name.replace("/", "_").replace(" ", "_")
        sweep_df.to_csv(cfg.polar_dir / f"{safe}_sweep.csv", index=False)

        elapsed = time.perf_counter() - t0
        print(
            f"  {i + 1}/{n}  {af.name:<20s}  "
            f"t/c={tc_max:.3f}  L/D_max={summary['L/D_max [-]']:.1f}  "
            f"({elapsed:.1f} s)",
            flush=True,
        )

    df = pd.read_csv(cfg.output_csv)
    print(f"\nWrote {cfg.output_csv}  ({len(df)} rows)")

    print("\n── Ranked by L/D_max [-] ──")
    print(
        df.sort_values("L/D_max [-]", ascending=False)
        .to_string(index=False)
    )

    # Overlay plot: all drag polars on one figure
    _save_overlay_plot(candidates, cfg)

    return df


def _save_overlay_plot(
    candidates: list[asb.Airfoil],
    cfg: AirfoilDOEConfig,
) -> None:
    """All drag polars overlaid on one figure for easy comparison."""
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    for af in candidates:
        aero = _analyze_airfoil(af, cfg.alpha_sweep_deg, cfg)
        cl = np.array(aero["CL"])
        cd = np.array(aero["CD"])
        ld = cl / np.where(np.abs(cd) > 1e-12, cd, np.nan)

        axs[0].plot(cd, cl, label=af.name, linewidth=1.0)
        axs[1].plot(cfg.alpha_sweep_deg, ld, label=af.name, linewidth=1.0)

    axs[0].set_xlabel("$C_D$ [-]")
    axs[0].set_ylabel("$C_L$ [-]")
    axs[0].set_title("Drag Polars")
    axs[0].grid(True, alpha=0.3)
    axs[0].legend(fontsize=7, ncol=2)

    axs[1].set_xlabel("α [deg]")
    axs[1].set_ylabel("L/D [-]")
    axs[1].set_title("L/D vs α")
    axs[1].grid(True, alpha=0.3)
    axs[1].legend(fontsize=7, ncol=2)

    fig.suptitle(
        f"Airfoil DOE Comparison   Re={cfg.reynolds:.0f}   M={cfg.mach}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(cfg.output_dir / "doe_airfoil_overlay.png", dpi=150)
    plt.close("all")


if __name__ == "__main__":
    main()
