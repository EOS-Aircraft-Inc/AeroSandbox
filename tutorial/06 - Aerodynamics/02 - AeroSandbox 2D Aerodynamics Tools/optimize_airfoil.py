"""Compact NeuralFoil airfoil optimizer.

Minimal inputs:
- MTOM
- Wing loading
- Taper ratio
- Electric + hybrid cruise altitude/speed

Everything else is derived (area, AR, root/tip chord, MAC, CL, Re, Mach).
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import aerosandbox as asb
import aerosandbox.numpy as np
import pandas as pd


G0 = 9.80665
FT_TO_M = 0.3048
FT2_TO_M2 = 0.09290304
KT_TO_MPS = 1852.0 / 3600.0
LBF_TO_N = 4.4482216152605
LBM_TO_KG = 0.45359237


def speed_to_tas_mps(speed_kt, speed_kind, altitude_ft):
    if speed_kind.upper() == "KTAS":
        return speed_kt * KT_TO_MPS
    if speed_kind.upper() != "KEAS":
        raise ValueError("speed_kind must be KTAS or KEAS")
    atm_h = asb.Atmosphere(altitude=altitude_ft * FT_TO_M)
    atm_sl = asb.Atmosphere(altitude=0.0)
    return speed_kt * KT_TO_MPS * np.sqrt(atm_sl.density() / atm_h.density())


def derive_cruise_point(name, altitude_ft, speed_kt, speed_kind, weight_n, area_m2, mac_m):
    atm = asb.Atmosphere(altitude=altitude_ft * FT_TO_M)
    rho = float(atm.density())
    mu = float(atm.dynamic_viscosity())
    a = float(atm.speed_of_sound())
    v = float(speed_to_tas_mps(speed_kt, speed_kind, altitude_ft))
    q = 0.5 * rho * v**2
    cl = weight_n / (q * area_m2)
    re = rho * v * mac_m / mu
    mach = v / a
    return {
        "mode": name,
        "altitude [ft MSL]": altitude_ft,
        "speed [kt]": speed_kt,
        "speed kind": speed_kind.upper(),
        "rho [kg/m^3]": rho,
        "V [m/s]": v,
        "q [Pa]": q,
        "CL_cruise [-]": cl,
        "Re [-]": re,
        "M [-]": mach,
    }


def wiggliness(af):
    return (
        np.sum(np.diff(np.diff(af.lower_weights)) ** 2)
        + np.sum(np.diff(np.diff(af.upper_weights)) ** 2)
    )


def main():
    # ---------------- User inputs ----------------
    mtom_lbm = 86_000.0
    wing_loading_psf = 92.7
    taper = 0.356

    electric_altitude_ft = 12_000.0
    electric_speed_kt = 245.0
    electric_speed_kind = "KTAS"  # or KEAS

    hybrid_altitude_ft = 25_000.0
    hybrid_speed_kt = 260.0
    hybrid_speed_kind = "KTAS"  # or KEAS

    span_plan_ft = 116.0
    span_trap_ft = 116.0

    initial_guess_name = "naca0018"
    neuralfoil_model_size = "large"
    n_cl_points = 6
    min_thickness_33 = 0.12
    min_thickness_90 = 0.012
    min_te_angle_deg = 6.0
    max_cm = -0.10
    min_confidence = 0.90
    alpha_eval = np.linspace(-4.0, 14.0, 37)

    out_dir = Path(__file__).resolve().parent / "optimized_airfoil"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- Derived geometry ----------------
    weight_n = mtom_lbm * LBM_TO_KG * G0
    weight_lbf = weight_n / LBF_TO_N
    area_plan_ft2 = weight_lbf / wing_loading_psf
    area_trap_ft2 = area_plan_ft2

    # Requested equations
    ar_plan = span_plan_ft**2 / area_plan_ft2
    ar_trap = span_trap_ft**2 / area_trap_ft2
    c_root_ft = 2.0 * (span_trap_ft / ar_trap) / (1.0 + taper)
    c_tip_ft = c_root_ft * taper
    mac_ft = (2.0 / 3.0) * c_root_ft * (1.0 + taper + taper**2) / (1.0 + taper)

    area_m2 = area_plan_ft2 * FT2_TO_M2
    mac_m = mac_ft * FT_TO_M

    elec = derive_cruise_point(
        "electric", electric_altitude_ft, electric_speed_kt, electric_speed_kind, weight_n, area_m2, mac_m
    )
    hyb = derive_cruise_point(
        "hybrid", hybrid_altitude_ft, hybrid_speed_kt, hybrid_speed_kind, weight_n, area_m2, mac_m
    )

    # Build CL ladder that ALWAYS includes both exact cruise CL points.
    cl_e = float(elec["CL_cruise [-]"])
    cl_h = float(hyb["CL_cruise [-]"])
    cl_min = min(cl_e, cl_h)
    cl_max = max(cl_e, cl_h)
    if n_cl_points < 2:
        n_cl_points = 2

    cl_targets = np.linspace(cl_min, cl_max, n_cl_points)
    cl_targets[0] = cl_min
    cl_targets[-1] = cl_max

    # Per-point flow state + weight. Endpoints are explicitly electric/hybrid.
    re_targets, mach_targets, cl_weights, mode_targets = [], [], [], []
    for i, cl in enumerate(cl_targets):
        if i == 0:
            p = elec if cl_e <= cl_h else hyb
            mode = "electric" if cl_e <= cl_h else "hybrid"
        elif i == len(cl_targets) - 1:
            p = hyb if cl_h >= cl_e else elec
            mode = "hybrid" if cl_h >= cl_e else "electric"
        else:
            use_e = abs(cl - cl_e) <= abs(cl - cl_h)
            p = elec if use_e else hyb
            mode = "electric" if use_e else "hybrid"

        re_targets.append(p["Re [-]"])
        mach_targets.append(p["M [-]"])
        mode_targets.append(mode)

        we = float(np.exp(-8.0 * (cl - cl_e) ** 2))
        wh = float(np.exp(-8.0 * (cl - cl_h) ** 2))
        cl_weights.append(1.0 + 9.0 * we + 9.0 * wh)

    re_targets = np.array(re_targets)
    mach_targets = np.array(mach_targets)
    cl_weights = np.array(cl_weights)

    pd.DataFrame([elec, hyb]).to_csv(out_dir / "mission_cruise_points.csv", index=False)
    pd.DataFrame([{
        "MTOM [lbm]": mtom_lbm,
        "weight [N]": weight_n,
        "wing_loading [lbf/ft^2]": wing_loading_psf,
        "area_plan [ft^2]": area_plan_ft2,
        "area_plan [m^2]": area_m2,
        "span_plan [ft]": span_plan_ft,
        "span_trap [ft]": span_trap_ft,
        "taper [-]": taper,
        "AR_plan [-]": ar_plan,
        "AR_trap [-]": ar_trap,
        "c_root [ft]": c_root_ft,
        "c_tip [ft]": c_tip_ft,
        "MAC [ft]": mac_ft,
        "MAC [m]": mac_m,
    }]).to_csv(out_dir / "mission_geometry_reference.csv", index=False)

    # ---------------- Optimization ----------------
    initial_af = asb.KulfanAirfoil(initial_guess_name)
    opti = asb.Opti()
    opt_af = asb.KulfanAirfoil(
        name="Mission Optimized",
        lower_weights=opti.variable(init_guess=initial_af.lower_weights, lower_bound=-0.5, upper_bound=0.25),
        upper_weights=opti.variable(init_guess=initial_af.upper_weights, lower_bound=-0.25, upper_bound=0.5),
        leading_edge_weight=opti.variable(init_guess=initial_af.leading_edge_weight, lower_bound=-1.0, upper_bound=1.0),
        TE_thickness=0.0,
    )
    alpha = opti.variable(init_guess=np.degrees(cl_targets / (2 * np.pi)), lower_bound=-5, upper_bound=18)
    aero = opt_af.get_aero_from_neuralfoil(alpha=alpha, Re=re_targets, mach=mach_targets, model_size=neuralfoil_model_size)

    opti.subject_to([
        aero["CL"] == cl_targets,
        aero["analysis_confidence"] > min_confidence,
        aero["CM"] >= max_cm,
        np.diff(alpha) > 0,
        opt_af.local_thickness(x_over_c=0.33) >= min_thickness_33,
        opt_af.local_thickness(x_over_c=0.90) >= min_thickness_90,
        opt_af.TE_angle() >= min_te_angle_deg,
        opt_af.local_thickness() > 0,
        opt_af.lower_weights[0] < -0.05,
        opt_af.upper_weights[0] > 0.05,
        wiggliness(opt_af) < 2 * wiggliness(initial_af),
    ])
    opti.minimize(np.mean(aero["CD"] * cl_weights))

    sol = opti.solve(
        behavior_on_failure="return_last",
        options={"ipopt.mu_strategy": "monotone", "ipopt.start_with_resto": "yes"},
    )

    opt_af = sol(opt_af)
    aero = sol(aero)
    opt_coord = opt_af.to_airfoil()

    # ---------------- Outputs ----------------
    with open(out_dir / "optimized_airfoil.dat", "w") as f:
        f.write(f"{opt_af.name}\n")
        for x, y in opt_coord.coordinates:
            f.write(f"  {x: .6f}  {y: .6f}\n")

    design_df = pd.DataFrame({
        "mode_target": mode_targets,
        "CL_target [-]": cl_targets,
        "Re [-]": re_targets,
        "M [-]": mach_targets,
        "CL [-]": np.array(aero["CL"]),
        "CD [-]": np.array(aero["CD"]),
        "CM [-]": np.array(aero["CM"]),
        "L/D [-]": np.array(aero["CL"]) / np.array(aero["CD"]),
        "confidence [-]": np.array(aero["analysis_confidence"]),
    })
    design_df.to_csv(out_dir / "design_point_summary.csv", index=False)
    print(design_df.to_string(index=False))

    # One shape plot
    init_coords = asb.Airfoil(initial_guess_name).coordinates
    fig, ax = plt.subplots(figsize=(10, 3))
    if init_coords is not None:
        ax.plot(init_coords[:, 0], init_coords[:, 1], "k--", linewidth=0.9, label=initial_guess_name)
    ax.plot(opt_coord.coordinates[:, 0], opt_coord.coordinates[:, 1], "b-", linewidth=1.2, label="optimized")
    ax.set_aspect("equal")
    ax.set_xlabel("x/c [-]")
    ax.set_ylabel("y/c [-]")
    ax.set_title("Airfoil shape comparison")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "shape_comparison.png", dpi=150)
    plt.close("all")

    # Polar comparisons at electric/hybrid cruise
    for label, p in [("electric", elec), ("hybrid", hyb)]:
        ao = opt_coord.get_aero_from_neuralfoil(alpha=alpha_eval, Re=p["Re [-]"], mach=p["M [-]"], model_size=neuralfoil_model_size)
        ai = asb.Airfoil(initial_guess_name).get_aero_from_neuralfoil(alpha=alpha_eval, Re=p["Re [-]"], mach=p["M [-]"], model_size=neuralfoil_model_size)
        pd.DataFrame({
            "alpha [deg]": alpha_eval,
            "CL [-]": np.array(ao["CL"]),
            "CD [-]": np.array(ao["CD"]),
            "CM [-]": np.array(ao["CM"]),
            "L/D [-]": np.array(ao["CL"]) / np.where(np.abs(ao["CD"]) > 1e-12, ao["CD"], np.nan),
        }).to_csv(out_dir / f"alpha_sweep_{label}.csv", index=False)

        fig, axs = plt.subplots(2, 2, figsize=(11, 8))
        for name, ares, style in [(initial_guess_name, ai, "k--"), ("optimized", ao, "b-")]:
            cl = np.array(ares["CL"])
            cd = np.array(ares["CD"])
            cm = np.array(ares["CM"])
            ld = cl / np.where(np.abs(cd) > 1e-12, cd, np.nan)
            axs[0, 0].plot(alpha_eval, cl, style, label=name, linewidth=1.0)
            axs[0, 1].plot(cd, cl, style, label=name, linewidth=1.0)
            axs[1, 0].plot(alpha_eval, ld, style, label=name, linewidth=1.0)
            axs[1, 1].plot(alpha_eval, cm, style, label=name, linewidth=1.0)

        axs[0, 0].set_xlabel("α [deg]")
        axs[0, 0].set_ylabel("$C_L$ [-]")
        axs[0, 0].set_title("$C_L$(α)")
        axs[0, 0].grid(True, alpha=0.3)
        axs[0, 0].legend(fontsize=8)
        axs[0, 1].set_xlabel("$C_D$ [-]")
        axs[0, 1].set_ylabel("$C_L$ [-]")
        axs[0, 1].set_title("Drag polar")
        axs[0, 1].grid(True, alpha=0.3)
        axs[0, 1].legend(fontsize=8)
        axs[1, 0].set_xlabel("α [deg]")
        axs[1, 0].set_ylabel("L/D [-]")
        axs[1, 0].set_title("L/D(α)")
        axs[1, 0].grid(True, alpha=0.3)
        axs[1, 0].legend(fontsize=8)
        axs[1, 1].set_xlabel("α [deg]")
        axs[1, 1].set_ylabel("$C_m$ [-] (about c/4)")
        axs[1, 1].set_title("$C_m$(α)")
        axs[1, 1].axhline(max_cm, color="r", linestyle=":", linewidth=1.0, label=f"opt bound ({max_cm})")
        axs[1, 1].grid(True, alpha=0.3)
        axs[1, 1].legend(fontsize=8)
        fig.suptitle(f"{label.capitalize()} cruise polar: Re={p['Re [-]']:.2e}, M={p['M [-]']:.3f}")
        fig.tight_layout()
        fig.savefig(out_dir / f"polar_comparison_{label}.png", dpi=150)
        plt.close("all")

    print(f"\nDone. Outputs in: {out_dir}")


if __name__ == "__main__":
    main()

