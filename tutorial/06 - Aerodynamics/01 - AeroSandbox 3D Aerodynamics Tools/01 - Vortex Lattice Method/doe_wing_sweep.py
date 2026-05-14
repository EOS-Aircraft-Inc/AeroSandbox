"""Two-step wing DOE on PlanF-style geometry.

Parameterization:
  - Stations 1–4 have fixed physical y-positions (nacelle / prop constraints).
  - Stations 5–6 (outer kink and tip) scale with span.
  - Stations 1–4 share a constant chord ("straight" inner section).
  - A kink at station 4 introduces sweep to the outer section.

DOE variables (full-factorial):
  1. Inner chord multiplier  – 5 levels, ±20 % of nominal (120 in)
  2. Twist multiplier        – 5 levels, ±20 % of nominal distribution
  3. Kink sweep angle [deg]  – 5 levels from 0° to 20°

Step 1 – AeroBuildup sweep for all cases, ranked by L/D.
Step 2 – For the top-N cases: VLM spanwise loads + AeroBuildup
         CL(α) and Cm(α) curves.

All configuration lives in the DOEConfig dataclass – no module-level
globals and no CLI arguments.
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
    """All tunable parameters for the wing DOE."""

    # Nominal wing sizing (determines the fixed span)
    nominal_wing_area_in2: float = 133488.0   # reference area used to set span
    nominal_aspect_ratio: float = 14.46       # AR = b² / S

    # Flight condition
    velocity_mps: float = 126
    altitude_m: float = 10_000.0
    alpha_deg: float = 3.0

    # Fixed physical y-positions [in] for stations 1–4
    # (root, root stub, inboard nacelle, outboard nacelle)
    inner_y_in: list[float] = field(default_factory=lambda: [
        0.0, 50.0, 176.5, 356.0,
    ])

    # Stations 5–6 positions as eta (fraction of semi-span); scale with span
    outer_eta: list[float] = field(default_factory=lambda: [
        664.0 / 699.0,   # outer kink
        1.0,              # tip
    ])

    # Dihedral per station [deg] (fixed)
    dihedral_deg: list[float] = field(default_factory=lambda: [
        0.0, 0.0, 6.7, 4.39, 4.39, 22.2,
    ])

    # Nominal constant chord [in] for the straight inner section (stations 1–4).
    # ~120 in is the area-equivalent of the original tapered PlanF inner section.
    nominal_inner_chord_in: float = 120.0

    # Outer station baseline chords [in] (stations 5 and 6)
    outer_chords_in: list[float] = field(default_factory=lambda: [52.0, 20.0])

    # Baseline twist distribution [deg] (all 6 stations)
    nominal_twists_deg: list[float] = field(default_factory=lambda: [
        2.117, 2.117, 2.125, 1.744, 0.223, 0.144,
    ])

    # Tip sweep [deg] (station 5 → 6, fixed at baseline raked-tip value)
    tip_sweep_deg: float = 48.0

    # t/c ratio (uniform, fixed)
    nominal_tc: float = 0.177507

    # ── DOE levels ──────────────────────────────────────────────────────
    chord_multipliers: list[float] = field(
        default_factory=lambda: [0.80, 0.90, 1.00, 1.10, 1.20],
    )
    twist_multipliers: list[float] = field(
        default_factory=lambda: [0.80, 0.90, 1.00, 1.10, 1.20],
    )
    kink_sweep_levels_deg: list[float] = field(
        default_factory=lambda: [0.0, 5.0, 10.0, 15.0, 20.0],
    )

    # ── Output paths ────────────────────────────────────────────────────
    output_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent,
    )

    # ── Step-2 settings ─────────────────────────────────────────────────
    top_n_solutions: int = 5
    alpha_sweep_deg: np.ndarray = field(
        default_factory=lambda: np.linspace(-4.0, 12.0, 17),
    )
    vlm_spanwise_resolution: int = 12
    vlm_chordwise_resolution: int = 8

    # ── Derived properties ──────────────────────────────────────────────

    @property
    def semi_span_in(self) -> float:
        return np.sqrt(self.nominal_aspect_ratio * self.nominal_wing_area_in2) / 2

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
    chord_multiplier: float
    twist_multiplier: float
    kink_sweep_deg: float


# ── Geometry helpers ────────────────────────────────────────────────────

def _naca_symmetric(tc: float) -> asb.Airfoil:
    pct = max(1, min(40, int(round(100 * tc))))
    return asb.Airfoil(f"naca00{pct:02d}")


def build_wing(case: DOECase, cfg: DOEConfig) -> asb.Wing:
    """Build a 6-station symmetric wing.

    Stations 1–4: constant chord, zero sweep (straight inner section).
    Station 4→5:  kink sweep (DOE variable).
    Station 5→6:  tip sweep  (fixed).
    """
    semi = cfg.semi_span_in
    inner_chord = cfg.nominal_inner_chord_in * case.chord_multiplier

    y_all = list(cfg.inner_y_in) + [eta * semi for eta in cfg.outer_eta]
    chords = [inner_chord] * 4 + list(cfg.outer_chords_in)
    twists = [t * case.twist_multiplier for t in cfg.nominal_twists_deg]
    sweeps = [0.0] * 4 + [case.kink_sweep_deg, cfg.tip_sweep_deg]
    tcs = [cfg.nominal_tc] * 6

    xsecs: list[asb.WingXSec] = []
    cum_dx = cum_dy = cum_dz = 0.0

    for i in range(6):
        if i > 0:
            dy = y_all[i] - y_all[i - 1]
            dx = dy * np.tand(sweeps[i])
            dz = dy * np.tand(cfg.dihedral_deg[i])
            cum_dx += dx
            cum_dy += dy
            cum_dz += dz

        xsecs.append(
            asb.WingXSec(
                xyz_le=[cum_dx, cum_dy, cum_dz],
                chord=chords[i],
                twist=twists[i],
                airfoil=_naca_symmetric(tcs[i]),
            )
        )

    return asb.Wing(name="DOE Wing", symmetric=True, xsecs=xsecs)


def compute_actual_wing_area_in2(cfg: DOEConfig, chords: list[float]) -> float:
    """Trapezoidal half-wing area × 2 (symmetric wing)."""
    semi = cfg.semi_span_in
    y_all = list(cfg.inner_y_in) + [eta * semi for eta in cfg.outer_eta]
    half = sum(
        0.5 * (chords[i] + chords[i - 1]) * (y_all[i] - y_all[i - 1])
        for i in range(1, len(chords))
    )
    return 2 * half


# ── Utility helpers ─────────────────────────────────────────────────────

def as_scalar(value) -> float:
    return float(np.array(value).reshape(-1)[0])


def case_label(case: DOECase) -> str:
    return (
        f"chord{case.chord_multiplier:.2f}"
        f"_twist{case.twist_multiplier:.2f}"
        f"_ksweep{case.kink_sweep_deg:.1f}"
    )


def diagnostic_tag(rank: int, case: DOECase) -> str:
    full_label = case_label(case)
    digest = hashlib.md5(full_label.encode("utf-8")).hexdigest()[:8]
    return f"rank{rank:02d}_{digest}"


def save_wing_image(wing: asb.Wing, case: DOECase, out_dir: Path) -> None:
    airplane = asb.Airplane(
        name="DOE Wing Only", xyz_ref=[0, 0, 0], wings=[wing],
    )
    airplane.draw_three_view(show=False)
    title = (
        f"chord×{case.chord_multiplier:.2f}  "
        f"twist×{case.twist_multiplier:.2f}  "
        f"kink sweep {case.kink_sweep_deg:.1f}°"
    )
    plt.suptitle(title, fontsize=10, y=0.98)
    plt.savefig(out_dir / f"{case_label(case)}.png", dpi=120, bbox_inches="tight")
    plt.close("all")


# ── Aero solvers ────────────────────────────────────────────────────────

def make_airplane(wing: asb.Wing) -> asb.Airplane:
    return asb.Airplane(name="DOE Wing Only", xyz_ref=[0, 0, 0], wings=[wing])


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


# ── Spanwise loads ──────────────────────────────────────────────────────

def get_spanwise_loads(
    vlm: asb.VortexLatticeMethod, cfg: DOEConfig,
) -> pd.DataFrame:
    """Sectional lift coefficient from VLM panel forces."""
    forces_g = vlm.forces_geometry
    fx_b, fy_b, fz_b = vlm.op_point.convert_axes(
        forces_g[:, 0], forces_g[:, 1], forces_g[:, 2],
        from_axes="geometry", to_axes="body",
    )
    _, _, fz_w = vlm.op_point.convert_axes(
        fx_b, fy_b, fz_b,
        from_axes="body", to_axes="wind",
    )

    lift = -np.array(fz_w)
    area = np.array(vlm.areas)
    y_abs = np.abs(vlm.vortex_centers[:, 1])
    q = as_scalar(vlm.op_point.dynamic_pressure())

    nc = cfg.vlm_chordwise_resolution
    if len(lift) % nc != 0:
        raise ValueError(
            f"Panel count ({len(lift)}) not divisible by "
            f"chordwise resolution ({nc})."
        )

    lift_s = lift.reshape((-1, nc)).sum(axis=1)
    area_s = area.reshape((-1, nc)).sum(axis=1)
    y_s = y_abs.reshape((-1, nc)).mean(axis=1)

    strip_df = pd.DataFrame({
        "y_bin_in": np.round(y_s, 6),
        "y_in": y_s,
        "lift_strip_N": lift_s,
        "area_strip_in2": area_s,
        "cl_section [-]": lift_s / (q * area_s),
    })

    return (
        strip_df.groupby("y_bin_in", as_index=False)
        .agg(
            **{"y_in": ("y_in", "mean"),
               "lift_strip_N": ("lift_strip_N", "sum"),
               "area_strip_in2": ("area_strip_in2", "sum"),
               "cl_section [-]": ("cl_section [-]", "mean")},
        )
        .sort_values("y_in")
        .reset_index(drop=True)
    )


def save_spanwise_outputs(
    wing: asb.Wing, tag: str, cfg: DOEConfig,
) -> None:
    cfg.spanwise_dir.mkdir(parents=True, exist_ok=True)
    vlm, _ = run_vlm(wing, cfg.alpha_deg, cfg)
    dist = get_spanwise_loads(vlm, cfg)

    dist.to_csv(cfg.spanwise_dir / f"{tag}_spanwise_loads.csv", index=False)

    plt.figure(figsize=(7, 4))
    plt.plot(dist["y_in"], dist["cl_section [-]"], marker="o")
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
        aero, _ = run_aerobuildup(wing, float(alpha), cfg)
        rows.append({
            "alpha [deg]": float(alpha),
            "CL [-]": as_scalar(aero["CL"]),
            "Cm [-]": as_scalar(aero["Cm"]),
            "CD [-]": as_scalar(aero["CD"]),
        })
    curve_df = pd.DataFrame(rows)
    curve_df.to_csv(cfg.curves_dir / f"{tag}_cl_cm_alpha.csv", index=False)

    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].plot(curve_df["alpha [deg]"], curve_df["CL [-]"], marker="o")
    axs[0].set_xlabel("α [deg]")
    axs[0].set_ylabel("$C_L$ [-]")
    axs[0].set_title("$C_L$(α)")
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(curve_df["alpha [deg]"], curve_df["Cm [-]"], marker="o", color="tab:red")
    axs[1].set_xlabel("α [deg]")
    axs[1].set_ylabel("$C_m$ [-]")
    axs[1].set_title("$C_m$(α)")
    axs[1].grid(True, alpha=0.3)

    fig.suptitle(tag)
    fig.tight_layout()
    fig.savefig(cfg.curves_dir / f"{tag}_cl_cm_alpha.png", dpi=130)
    plt.close("all")


# ── Step 2: top-solution diagnostics ────────────────────────────────────

def run_step2_diagnostics(df: pd.DataFrame, cfg: DOEConfig) -> None:
    cfg.top_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.spanwise_dir.mkdir(parents=True, exist_ok=True)
    cfg.curves_dir.mkdir(parents=True, exist_ok=True)

    top_df = df.nlargest(cfg.top_n_solutions, "L/D [-]").reset_index(drop=True)
    top_df["diagnostic_tag"] = ""
    top_df["diagnostic_case_label"] = ""

    print(
        f"\nStep 2: diagnostics for top {len(top_df)} solutions...",
        flush=True,
    )
    for i, row in top_df.iterrows():
        case = DOECase(
            chord_multiplier=row["chord_mult [-]"],
            twist_multiplier=row["twist_mult [-]"],
            kink_sweep_deg=row["kink_sweep [deg]"],
        )
        wing = build_wing(case, cfg)
        tag = diagnostic_tag(rank=i + 1, case=case)
        top_df.loc[i, "diagnostic_tag"] = tag
        top_df.loc[i, "diagnostic_case_label"] = case_label(case)
        save_spanwise_outputs(wing, tag, cfg)
        save_alpha_curves(wing, tag, cfg)
        print(
            f"  {i + 1}/{len(top_df)}: {tag} ({case_label(case)})",
            flush=True,
        )

    top_df.to_csv(cfg.top_output_dir / "top_solutions.csv", index=False)


# ── Main sweep ──────────────────────────────────────────────────────────

def main() -> pd.DataFrame:
    cfg = DOEConfig()

    cases = [
        DOECase(chord_multiplier=cm, twist_multiplier=tm, kink_sweep_deg=ks)
        for cm, tm, ks in itertools.product(
            cfg.chord_multipliers,
            cfg.twist_multipliers,
            cfg.kink_sweep_levels_deg,
        )
    ]

    print(
        f"Running {len(cases)} AeroBuildup cases\n"
        f"  span        = {2 * cfg.semi_span_in:.1f} in  "
        f"(from nominal AR={cfg.nominal_aspect_ratio}, "
        f"S={cfg.nominal_wing_area_in2} in²)\n"
        f"  inner chord = {cfg.nominal_inner_chord_in} in  "
        f"× [{cfg.chord_multipliers[0]:.2f} … {cfg.chord_multipliers[-1]:.2f}]\n"
        f"  twist mult  = [{cfg.twist_multipliers[0]:.2f} … "
        f"{cfg.twist_multipliers[-1]:.2f}]\n"
        f"  kink sweep  = {cfg.kink_sweep_levels_deg} deg\n"
        f"  V={cfg.velocity_mps} m/s, alt={cfg.altitude_m} m, "
        f"α={cfg.alpha_deg}°",
        flush=True,
    )

    cfg.image_dir.mkdir(parents=True, exist_ok=True)

    columns = [
        "chord_mult [-]", "twist_mult [-]", "kink_sweep [deg]",
        "inner_chord [in]", "c5 [in]", "tip_chord [in]",
        "wing_area [in²]", "actual_AR [-]",
        "root_twist [deg]", "tip_twist [deg]",
        "CL [-]", "CD [-]", "L/D [-]", "Cm [-]",
        "D_profile [N]", "D_induced [N]",
        "CD_profile [-]", "CD_induced [-]",
    ]

    with open(cfg.output_csv, "w", newline="") as f:
        f.write(",".join(columns) + "\n")

    t0 = time.perf_counter()
    semi = cfg.semi_span_in

    for i, case in enumerate(cases):
        wing = build_wing(case, cfg)
        save_wing_image(wing, case, cfg.image_dir)

        inner_chord = cfg.nominal_inner_chord_in * case.chord_multiplier
        chords = [inner_chord] * 4 + list(cfg.outer_chords_in)
        w_area = compute_actual_wing_area_in2(cfg, chords)
        span = 2 * semi
        actual_ar = span ** 2 / w_area if w_area > 0 else float("nan")

        aero, qS = run_aerobuildup(wing, cfg.alpha_deg, cfg)
        CL = as_scalar(aero["CL"])
        CD = as_scalar(aero["CD"])
        LD = CL / CD if abs(CD) > 1e-12 else float("nan")
        Cm = as_scalar(aero["Cm"])
        D_profile = as_scalar(aero.get("D_profile", float("nan")))
        D_induced = as_scalar(aero.get("D_induced", float("nan")))
        CD_profile = D_profile / qS if abs(qS) > 1e-12 else float("nan")
        CD_induced = D_induced / qS if abs(qS) > 1e-12 else float("nan")

        twists = [t * case.twist_multiplier for t in cfg.nominal_twists_deg]

        row = {
            "chord_mult [-]": case.chord_multiplier,
            "twist_mult [-]": case.twist_multiplier,
            "kink_sweep [deg]": case.kink_sweep_deg,
            "inner_chord [in]": inner_chord,
            "c5 [in]": cfg.outer_chords_in[0],
            "tip_chord [in]": cfg.outer_chords_in[1],
            "wing_area [in²]": w_area,
            "actual_AR [-]": actual_ar,
            "root_twist [deg]": twists[0],
            "tip_twist [deg]": twists[-1],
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
            print(f"  {i + 1}/{len(cases)}  ({elapsed:.1f} s)", flush=True)

    df = pd.read_csv(cfg.output_csv)
    print(f"\nWrote {cfg.output_csv}  ({len(df)} rows)")

    print("\n── Top 10 by L/D [-] ──")
    print(df.nlargest(10, "L/D [-]").to_string(index=False))

    run_step2_diagnostics(df, cfg)

    return df


if __name__ == "__main__":
    main()
