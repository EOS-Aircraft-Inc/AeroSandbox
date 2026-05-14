"""Standalone Plan-F wing+nacelles parametric geometry builder.

This script creates only the main wing and the two nacelles.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from build_planf_parametric import (
    DEFAULT_OUTPUT,
    INBOARD_NACELLE_SECTIONS,
    OUTBOARD_NACELLE_SECTIONS,
    PlanFParameters,
    WingPlanform,
    add_body,
    add_wing,
    apply_assignment,
    apply_reference_xsec_details,
    vsp,
)


DEFAULT_WING_NACELLES_OUTPUT = DEFAULT_OUTPUT.parent / "PlanF_wing_nacelles_parametric.vsp3"


def set_geom_parm(geom_id: str, name: str, group: str, value: float) -> None:
    vsp.SetParmVal(geom_id, name, group, value)


def apply_naca4_airfoil(wing_id: str, xsec_index: int, naca4_code: str) -> None:
    code = naca4_code.upper().replace("NACA", "").strip()
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"Expected 4-digit NACA code, got {naca4_code!r}")
    camber = int(code[0]) / 100.0
    camber_loc = int(code[1]) / 10.0
    thick_chord = int(code[2:]) / 100.0
    group = f"XSecCurve_{xsec_index}"
    set_geom_parm(wing_id, "Camber", group, camber)
    set_geom_parm(wing_id, "CamberLoc", group, camber_loc)
    set_geom_parm(wing_id, "ThickChord", group, thick_chord)


def build_planf_wing_nacelles(params: PlanFParameters) -> dict[str, str]:
    vsp.VSPRenew()

    geoms = {
        "main_wing": add_wing("Wing(W4b2_w3)", params.wing),
        "inboard_nacelle": add_body(
            "IB_Nacelle (NI4a)",
            params.inboard_nacelle_length,
            (params.inboard_nacelle_x, params.inboard_nacelle_y, params.inboard_nacelle_z),
            INBOARD_NACELLE_SECTIONS,
            sym=2.0,
        ),
        "outboard_nacelle": add_body(
            "OB_Nacelle (NOra)",
            params.outboard_nacelle_length,
            (params.outboard_nacelle_x, params.outboard_nacelle_y, params.outboard_nacelle_z),
            OUTBOARD_NACELLE_SECTIONS,
            sym=2.0,
        ),
    }

    apply_reference_xsec_details(geoms)
    vsp.Update()
    return geoms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_WING_NACELLES_OUTPUT)
    parser.add_argument(
        "--set",
        dest="assignments",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Override a parameter, e.g. --set wing.outer_panel_sweep=0",
    )
    parser.add_argument(
        "--set-airfoil",
        dest="airfoil_assignments",
        action="append",
        default=[],
        metavar="SECTION=NACA4",
        help="Override wing xsec curve by section index, e.g. --set-airfoil 3=2412",
    )
    args = parser.parse_args()

    params = PlanFParameters(output=args.output)
    for assignment in args.assignments:
        apply_assignment(params, assignment)

    geoms = build_planf_wing_nacelles(params)
    main_wing = geoms["main_wing"]
    for assignment in args.airfoil_assignments:
        if "=" not in assignment:
            raise ValueError(f"Expected SECTION=NACA4, got {assignment!r}")
        raw_section, code = assignment.split("=", 1)
        apply_naca4_airfoil(main_wing, int(raw_section), code)

    vsp.Update()
    vsp.WriteVSPFile(str(params.output))
    print(f"Wrote {params.output}")


if __name__ == "__main__":
    main()
