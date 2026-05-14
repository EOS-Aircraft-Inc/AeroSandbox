"""Two-step wing DOE on PlanF-style geometry.

Sweeps twist, chord (taper), sweep angle, and t/c distributions for a
given wing area and aspect ratio.

Step 1:
- Run AeroBuildup for all DOE cases and rank by L/D.

Step 2:
- For the top-ranked cases, run VLM to generate:
  * spanwise load distribution plots/CSVs
  * CL(alpha) and Cm(alpha) curve plots/CSVs

All configuration is defined inside a DOEConfig dataclass — no CLI
arguments and no module-level global state.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from pathlib import Path
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import aerosandbox as asb
import aerosandbox.numpy as np
import pandas as pd


# ── Configuration ───────────────────────────────────────────────────────

@dataclass
class DOEConfig:
    """All tunable parameters for the wing DOE in one place."""

    # Wing sizing
    wing_area_in2: float = 133488.0       # total wing area (full wing, both sides)
    aspect_ratio: float = 14.46           # AR = b² / S

    # Flight condition
    velocity_mps: float = 126             # freestream velocity
    altitude_m: float = 10_000.0          # geometric altitude MSL
    alpha_deg: float = 3.0                # angle of attack for the DOE sweep point

    # PlanF baseline station geometry (six stations each)
    station_eta: list[float] = field(default_factory=lambda: [
        0.0, 50.0 / 699.0, 176.5 / 699.0, 356.0 / 699.0, 664.0 / 699.0, 1.0,
    ])
    base_chords: list[float] = field(default_factory=lambda: [
        138.901, 138.901, 120.999, 95.585, 52.0, 20.0,
    ])
    base_sweeps: list[float] = field(default_factory=lambda: [
        0.0, 0.0, 4.854, 4.854, 4.854, 48.0,
    ])
    base_dihedral: list[float] = field(default_factory=lambda: [
        0.0, 0.0, 6.7, 4.39, 4.39, 22.2,
    ])
    base_twists: list[float] = field(default_factory=lambda: [
        2.117, 2.117, 2.125, 1.744, 0.223, 0.144,
    ])
    base_tc: list[float] = field(default_factory=lambda: [
        0.177507, 0.177507, 0.177507, 0.177507, 0.177507, 0.177507,
    ])

    # DOE variant dictionaries (name → per-station values)
    chord_variants: dict[str, list[float]] = field(default_factory=lambda: {
        "planf":       [1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
        "fuller_tip":  [0.95, 0.97, 1.00, 1.05, 1.15, 1.35],
        "more_taper":  [1.08, 1.05, 1.00, 0.92, 0.82, 0.70],
    })
    twist_variants: dict[str, list[float]] = field(default_factory=lambda: {
        "planf":         [2.117, 2.117, 2.125, 1.744, 0.223, 0.144],
        "more_washout":  [2.117, 2.117, 1.7, 0.8, -1.0, -2.0],
        "less_washout":  [1.5, 1.5, 1.3, 0.9, 0.5, 0.2],
    })
    sweep_variants: dict[str, list[float]] = field(default_factory=lambda: {
        "planf":             [0.0, 0.0, 4.854, 4.854, 4.854, 48.0],
        "less_tip_sweep":    [0.0, 0.0, 4.854, 4.854, 4.854, 35.0],
        "more_outer_sweep":  [0.0, 0.0, 7.5, 7.5, 12.0, 48.0],
    })
    tc_variants: dict[str, list[float]] = field(default_factory=lambda: {
        "planf":       [0.177507, 0.177507, 0.177507, 0.177507, 0.177507, 0.177507],
        "thinner_tip": [0.177507, 0.177507, 0.165, 0.150, 0.125, 0.100],
        "thicker_tip": [0.177507, 0.177507, 0.180, 0.180, 0.170, 0.150],
    })

    # Output paths (relative to this script)
    output_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent)

    # Step-2 settings
    top_n_solutions: int = 5
    alpha_sweep_deg: np.ndarray = field(default_factory=lambda: np.linspace(-4.0, 12.0, 17))
    vlm_spanwise_resolution: int = 12
    vlm_chordwise_resolution: int = 8

    # Derived paths (computed once, not user-supplied)
    @property
    def output_csv(self) -> Path:
        return self.output_dir / "doe_wing_results.csv"

    @property
    def image_dir(self) -> Path:
        return self.output_dir / "doe_wing_images"

    @property
    def top_output_dir(self) -> Path:
        return self.output_dir / "doe_top_solutions"

    @property
    def spanwise_dir(self) -> Path:
        return self.top_output_dir / "spanwise_loads"

    @property
    def curves_dir(self) -> Path:
        return self.top_output_dir / "cl_cm_alpha"


# ── Case descriptor ────────────────────────────────────────────────────

@dataclass
class DOECase:
    chord_variant: str
    twist_variant: str
    sweep_variant: str
    tc_variant: str


# ── Geometry helpers ────────────────────────────────────────────────────

def _naca_symmetric(tc: float) -> asb.Airfoil:
    pct = max(1, min(40, int(round(100 * tc))))
    return asb.Airfoil(f"naca00{pct:02d}")


def scaled_chords_for_area(
    chord_multipliers: list[float],
    semi_span: float,
    cfg: DOEConfig,
) -> list[float]:
    raw_chords = np.array([
        chord * multiplier
        for chord, multiplier in zip(cfg.base_chords, chord_multipliers)
    ])
    y_stations = np.array([eta * semi_span for eta in cfg.station_eta])
    half_area = sum(
        0.5 * (raw_chords[i] + raw_chords[i - 1]) * (y_stations[i] - y_stations[i - 1])
        for i in range(1, len(raw_chords))
    )
    return list(raw_chords * cfg.wing_area_in2 / (2 * half_area))


def build_wing(case: DOECase, cfg: DOEConfig) -> asb.Wing:
    """Build a 6-station symmetric wing preserving PlanF spanwise layout."""
    span = np.sqrt(cfg.aspect_ratio * cfg.wing_area_in2)
    semi_span = span / 2.0
    chords = scaled_chords_for_area(cfg.chord_variants[case.chord_variant], semi_span, cfg)
    twists = cfg.twist_variants[case.twist_variant]
    sweeps = cfg.sweep_variants[case.sweep_variant]
    tcs = cfg.tc_variants[case.tc_variant]

    xsecs = []
    cumulative_dx = 0.0
    cumulative_dy = 0.0
    cumulative_dz = 0.0

    for i, eta in enumerate(cfg.station_eta):
        if i > 0:
            dy = (cfg.station_eta[i] - cfg.station_eta[i - 1]) * semi_span
            dx = dy * np.tand(sweeps[i])
            dz = dy * np.tand(cfg.base_dihedral[i])
            cumulative_dx += dx
            cumulative_dy += dy
            cumulative_dz += dz

        xsecs.append(
            asb.WingXSec(
                xyz_le=[cumulative_dx, cumulative_dy, cumulative_dz],
                chord=chords[i],
                twist=twists[i],
                airfoil=_naca_symmetric(tcs[i]),
            )
        )

    return asb.Wing(name="DOE Wing", symmetric=True, xsecs=xsecs)


# ── Utility helpers ─────────────────────────────────────────────────────

def as_scalar(value) -> float:
    """Convert scalar-like AeroSandbox output to a Python float."""
    return float(np.array(value).reshape(-1)[0])


def case_label(case: DOECase) -> str:
    return (
        f"chord-{case.chord_variant}"
        f"_twist-{case.twist_variant}"
        f"_sweep-{case.sweep_variant}"
        f"_tc-{case.tc_variant}"
    )


def diagnostic_tag(rank: int, case: DOECase) -> str:
    """Short filename-safe tag to avoid Windows path-length issues."""
    full_label = case_label(case)
    digest = hashlib.md5(full_label.encode("utf-8")).hexdigest()[:8]
    return f"rank{rank:02d}_{digest}"


def save_wing_image(wing: asb.Wing, case: DOECase, out_dir: Path) -> None:
    airplane = asb.Airplane(
        name="DOE Wing Only",
        xyz_ref=[0.0, 0.0, 0.0],
        wings=[wing],
    )
    airplane.draw_three_view(show=False)
    title = (
        f"chord={case.chord_variant}  "
        f"twist={case.twist_variant}  "
        f"sweep={case.sweep_variant}  "
        f"t/c={case.tc_variant}"
    )
    plt.suptitle(title, fontsize=10, y=0.98)
    fname = out_dir / f"{case_label(case)}.png"
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.close("all")


# ── Aero solvers (thin wrappers) ────────────────────────────────────────

def make_airplane(wing: asb.Wing) -> asb.Airplane:
    return asb.Airplane(
        name="DOE Wing Only",
        xyz_ref=[0.0, 0.0, 0.0],
        wings=[wing],
    )


def make_op_point(alpha_deg: float, cfg: DOEConfig) -> asb.OperatingPoint:
    return asb.OperatingPoint(
        atmosphere=asb.Atmosphere(altitude=cfg.altitude_m),
        velocity=cfg.velocity_mps,
        alpha=alpha_deg,
    )


def run_aerobuildup(
    wing: asb.Wing, alpha_deg: float, cfg: DOEConfig,
) -> tuple[dict, float]:
    airplane = make_airplane(wing)
    op = make_op_point(alpha_deg, cfg)
    aero = asb.AeroBuildup(airplane=airplane, op_point=op).run()
    qS = op.dynamic_pressure() * airplane.s_ref
    return aero, qS


def run_vlm(
    wing: asb.Wing, alpha_deg: float, cfg: DOEConfig,
) -> tuple[asb.VortexLatticeMethod, dict]:
    airplane = make_airplane(wing)
    op = make_op_point(alpha_deg, cfg)
    vlm = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=op,
        spanwise_resolution=cfg.vlm_spanwise_resolution,
        chordwise_resolution=cfg.vlm_chordwise_resolution,
    )
    aero = vlm.run()
    return vlm, aero


# ── Post-processing ────────────────────────────────────────────────────

def get_spanwise_loads(
    vlm: asb.VortexLatticeMethod, cfg: DOEConfig,
) -> pd.DataFrame:
    """Compute strip-wise sectional lift coefficient from VLM panel forces."""
    forces_g = vlm.forces_geometry
    fx_b, fy_b, fz_b = vlm.op_point.convert_axes(
        forces_g[:, 0], forces_g[:, 1], forces_g[:, 2],
        from_axes="geometry", to_axes="body",
    )
    _, _, fz_w = vlm.op_point.convert_axes(
        fx_b, fy_b, fz_b,
        from_axes="body", to_axes="wind",
    )

    lift_per_panel = -np.array(fz_w)
    area_per_panel = np.array(vlm.areas)
    y_per_panel = np.abs(vlm.vortex_centers[:, 1])
    q = as_scalar(vlm.op_point.dynamic_pressure())

    n_chord = cfg.vlm_chordwise_resolution
    n_panels = len(lift_per_panel)
    if n_panels % n_chord != 0:
        raise ValueError(
            f"Expected panel count ({n_panels}) to be divisible by "
            f"chordwise_resolution ({n_chord})."
        )

    lift_strips = lift_per_panel.reshape((-1, n_chord)).sum(axis=1)
    area_strips = area_per_panel.reshape((-1, n_chord)).sum(axis=1)
    y_strips = y_per_panel.reshape((-1, n_chord)).mean(axis=1)
    cl_strips = lift_strips / (q * area_strips)

    strip_df = pd.DataFrame({
        "y_bin_in": np.round(y_strips, 6),
        "y_in": y_strips,
        "lift_strip_N": lift_strips,
        "area_strip_in2": area_strips,
        "cl_section": cl_strips,
    })

    dist = (
        strip_df.groupby("y_bin_in", as_index=False)
        .agg(
            y_in=("y_in", "mean"),
            lift_strip_N=("lift_strip_N", "sum"),
            area_strip_in2=("area_strip_in2", "sum"),
            cl_section=("cl_section", "mean"),
        )
        .sort_values("y_in")
        .reset_index(drop=True)
    )
    return dist


def save_spanwise_outputs(
    wing: asb.Wing, tag: str, cfg: DOEConfig,
) -> None:
    cfg.spanwise_dir.mkdir(parents=True, exist_ok=True)
    vlm, _ = run_vlm(wing=wing, alpha_deg=cfg.alpha_deg, cfg=cfg)
    dist = get_spanwise_loads(vlm, cfg)

    dist.to_csv(cfg.spanwise_dir / f"{tag}_spanwise_loads.csv", index=False)

    plt.figure(figsize=(7, 4))
    plt.plot(dist["y_in"], dist["cl_section"], marker="o")
    plt.xlabel("|y| [in]")
    plt.ylabel("Sectional lift coefficient $c_\\ell$ [-]")
    plt.title(f"Spanwise $c_\\ell$ at α = {cfg.alpha_deg:g}°\n{tag}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(cfg.spanwise_dir / f"{tag}_spanwise_loads.png", dpi=130)
    plt.close("all")


def save_alpha_curves(
    wing: asb.Wing, tag: str, cfg: DOEConfig,
) -> None:
    cfg.curves_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for alpha in cfg.alpha_sweep_deg:
        aero, _ = run_aerobuildup(wing=wing, alpha_deg=float(alpha), cfg=cfg)
        rows.append({
            "alpha_deg": float(alpha),
            "CL [-]": as_scalar(aero["CL"]),
            "Cm [-]": as_scalar(aero["Cm"]),
            "CD [-]": as_scalar(aero["CD"]),
        })
    curve_df = pd.DataFrame(rows)
    curve_df.to_csv(cfg.curves_dir / f"{tag}_cl_cm_alpha.csv", index=False)

    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].plot(curve_df["alpha_deg"], curve_df["CL [-]"], marker="o")
    axs[0].set_xlabel("α [deg]")
    axs[0].set_ylabel("$C_L$ [-]")
    axs[0].set_title("$C_L$(α)")
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(curve_df["alpha_deg"], curve_df["Cm [-]"], marker="o", color="tab:red")
    axs[1].set_xlabel("α [deg]")
    axs[1].set_ylabel("$C_m$ [-]")
    axs[1].set_title("$C_m$(α)")
    axs[1].grid(True, alpha=0.3)

    fig.suptitle(tag)
    fig.tight_layout()
    fig.savefig(cfg.curves_dir / f"{tag}_cl_cm_alpha.png", dpi=130)
    plt.close("all")


# ── Step 2: top-solution diagnostics ────────────────────────────────────

def run_step2_top_solution_diagnostics(
    df: pd.DataFrame, cfg: DOEConfig,
) -> None:
    cfg.top_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.spanwise_dir.mkdir(parents=True, exist_ok=True)
    cfg.curves_dir.mkdir(parents=True, exist_ok=True)

    top_df = df.nlargest(cfg.top_n_solutions, "L/D [-]").reset_index(drop=True)
    top_df["diagnostic_tag"] = ""
    top_df["diagnostic_case_label"] = ""
    top_df.to_csv(cfg.top_output_dir / "top_solutions.csv", index=False)

    print(f"\nRunning Step 2 diagnostics for top {len(top_df)} solutions...", flush=True)
    for i, row in top_df.iterrows():
        case = DOECase(
            chord_variant=row["chord_variant"],
            twist_variant=row["twist_variant"],
            sweep_variant=row["sweep_variant"],
            tc_variant=row["tc_variant"],
        )
        wing = build_wing(case, cfg)
        tag = diagnostic_tag(rank=i + 1, case=case)
        full_label = case_label(case)
        top_df.loc[i, "diagnostic_tag"] = tag
        top_df.loc[i, "diagnostic_case_label"] = full_label
        save_spanwise_outputs(wing, tag, cfg)
        save_alpha_curves(wing, tag, cfg)
        print(f"  completed {i + 1}/{len(top_df)}: {tag} ({full_label})", flush=True)

    top_df.to_csv(cfg.top_output_dir / "top_solutions.csv", index=False)


# ── Main sweep ──────────────────────────────────────────────────────────

def main() -> pd.DataFrame:
    cfg = DOEConfig()

    cases = [
        DOECase(*combo)
        for combo in itertools.product(
            cfg.chord_variants,
            cfg.twist_variants,
            cfg.sweep_variants,
            cfg.tc_variants,
        )
    ]
    print(
        f"Running {len(cases)} AeroBuildup cases  "
        f"(AR={cfg.aspect_ratio}, S={cfg.wing_area_in2} in², "
        f"V={cfg.velocity_mps} m/s, alt={cfg.altitude_m} m, α={cfg.alpha_deg}°)",
        flush=True,
    )

    cfg.image_dir.mkdir(parents=True, exist_ok=True)

    columns = [
        "chord_variant", "twist_variant", "sweep_variant", "tc_variant",
        "root_chord [in]", "tip_chord [in]", "root_twist [deg]", "tip_twist [deg]",
        "root_tc [-]", "tip_tc [-]", "CL [-]",
        "CD [-]", "L/D [-]", "Cm [-]",
        "D_profile [N]", "D_induced [N]", "CD_profile [-]", "CD_induced [-]",
    ]
    with open(cfg.output_csv, "w", newline="") as f:
        f.write(",".join(columns) + "\n")

    t0 = time.perf_counter()

    for i, case in enumerate(cases):
        wing = build_wing(case, cfg)
        save_wing_image(wing, case, cfg.image_dir)
        aero, qS = run_aerobuildup(wing=wing, alpha_deg=cfg.alpha_deg, cfg=cfg)

        CL = as_scalar(aero["CL"])
        CD = as_scalar(aero["CD"])
        LD = CL / CD if abs(CD) > 1e-12 else float("nan")
        Cm = as_scalar(aero["Cm"])

        D_profile = as_scalar(aero.get("D_profile", float("nan")))
        D_induced = as_scalar(aero.get("D_induced", float("nan")))
        CD_profile = D_profile / qS if abs(qS) > 1e-12 else float("nan")
        CD_induced = D_induced / qS if abs(qS) > 1e-12 else float("nan")

        row = {
            "chord_variant": case.chord_variant,
            "twist_variant": case.twist_variant,
            "sweep_variant": case.sweep_variant,
            "tc_variant": case.tc_variant,
            "root_chord [in]": wing.xsecs[0].chord,
            "tip_chord [in]": wing.xsecs[-1].chord,
            "root_twist [deg]": wing.xsecs[0].twist,
            "tip_twist [deg]": wing.xsecs[-1].twist,
            "root_tc [-]": cfg.tc_variants[case.tc_variant][0],
            "tip_tc [-]": cfg.tc_variants[case.tc_variant][-1],
            "CL [-]": CL,
            "CD [-]": CD,
            "L/D [-]": LD,
            "Cm [-]": Cm,
            "D_profile [N]": D_profile,
            "D_induced [N]": D_induced,
            "CD_profile [-]": CD_profile,
            "CD_induced [-]": CD_induced,
        }

        with open(cfg.output_csv, "a", newline="") as f:
            f.write(",".join(str(row[c]) for c in columns) + "\n")

        if (i + 1) % 10 == 0 or (i + 1) == len(cases):
            elapsed = time.perf_counter() - t0
            print(f"  {i + 1}/{len(cases)}  ({elapsed:.1f}s)", flush=True)

    df = pd.read_csv(cfg.output_csv)
    print(f"\nWrote {cfg.output_csv}  ({len(df)} rows)")

    print("\n── Top 10 by L/D [-] ──")
    print(df.nlargest(10, "L/D [-]").to_string(index=False))

    run_step2_top_solution_diagnostics(df, cfg)

    return df


if __name__ == "__main__":
    main()
