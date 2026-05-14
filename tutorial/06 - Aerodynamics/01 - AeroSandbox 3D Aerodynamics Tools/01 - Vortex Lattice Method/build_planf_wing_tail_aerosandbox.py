"""Build a PlanF wing-only geometry with AeroSandbox.

This reconstructs the main wing from PlanF-style station data, while
intentionally omitting fuselage, nacelles, and tail surfaces.

Outputs:
- Optional OpenVSP script (`*.vspscript`) for File -> Run Script in OpenVSP.
- Optional quick AeroSandbox draw call for visual sanity checks.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_VSPSCRIPT_OUTPUT = PROJECT_ROOT / "PlanF_wing_aerosandbox.vspscript"


@dataclass
class WingStation:
    y: float
    chord: float
    sweep: float
    dihedral: float
    twist: float
    thick_chord: float


@dataclass
class WingPlanform:
    x: float
    y: float
    z: float
    x_rot: float = 0.0
    sym: float = 2.0
    root_chord: float = 138.901
    root_twist: float = 2.117
    root_thick_chord: float = 0.177507
    root_stub_span: float = 50.0
    inboard_nacelle_y: float = 176.5
    outboard_nacelle_y: float = 356.0
    outer_kink_y: float = 664.0
    semi_span: float = 699.0
    inboard_chord: float = 120.999
    outboard_chord: float = 95.585
    outer_kink_chord: float = 52.0
    tip_chord: float = 20.0
    root_stub_sweep: float = 0.0
    inner_panel_sweep: float = 4.854
    nacelle_panel_sweep: float = 4.854
    outer_panel_sweep: float = 4.854
    tip_panel_sweep: float = 48.0
    inboard_dihedral: float = 6.7
    outboard_dihedral: float = 4.39
    tip_dihedral: float = 22.2
    inboard_twist: float = 2.125
    outboard_twist: float = 1.744
    outer_kink_twist: float = 0.223
    tip_twist: float = 0.144
    thick_chord: float = 0.177507

    def stations(self) -> list[WingStation]:
        return [
            WingStation(
                y=0.0,
                chord=self.root_chord,
                sweep=0.0,
                dihedral=0.0,
                twist=self.root_twist,
                thick_chord=self.root_thick_chord,
            ),
            WingStation(
                y=self.root_stub_span,
                chord=self.root_chord,
                sweep=self.root_stub_sweep,
                dihedral=0.0,
                twist=self.root_twist,
                thick_chord=self.thick_chord,
            ),
            WingStation(
                y=self.inboard_nacelle_y,
                chord=self.inboard_chord,
                sweep=self.inner_panel_sweep,
                dihedral=self.inboard_dihedral,
                twist=self.inboard_twist,
                thick_chord=self.thick_chord,
            ),
            WingStation(
                y=self.outboard_nacelle_y,
                chord=self.outboard_chord,
                sweep=self.nacelle_panel_sweep,
                dihedral=self.outboard_dihedral,
                twist=self.outboard_twist,
                thick_chord=self.thick_chord,
            ),
            WingStation(
                y=self.outer_kink_y,
                chord=self.outer_kink_chord,
                sweep=self.outer_panel_sweep,
                dihedral=self.outboard_dihedral,
                twist=self.outer_kink_twist,
                thick_chord=self.thick_chord,
            ),
            WingStation(
                y=self.semi_span,
                chord=self.tip_chord,
                sweep=self.tip_panel_sweep,
                dihedral=self.tip_dihedral,
                twist=self.tip_twist,
                thick_chord=self.thick_chord,
            ),
        ]


@dataclass
class PlanFParameters:
    wing: WingPlanform = field(
        default_factory=lambda: WingPlanform(x=934.717333, y=0.0, z=76.757)
    )
    vertical_tail: WingPlanform = field(
        default_factory=lambda: WingPlanform(
            x=1173.057,
            y=0.0,
            z=164.75,
            x_rot=90.0,
            sym=0.0,
            root_chord=381.443,
            root_twist=0.0,
            root_thick_chord=0.061187,
            root_stub_span=52.24,
            inboard_nacelle_y=66.044,
            outboard_nacelle_y=169.0,
            outer_kink_y=169.0,
            semi_span=169.0,
            inboard_chord=157.582,
            outboard_chord=99.741,
            outer_kink_chord=99.741,
            tip_chord=99.741,
            root_stub_sweep=77.0,
            inner_panel_sweep=77.0,
            nacelle_panel_sweep=58.2,
            outer_panel_sweep=43.086,
            tip_panel_sweep=43.086,
            inboard_dihedral=0.0,
            outboard_dihedral=0.0,
            tip_dihedral=0.0,
            inboard_twist=0.0,
            outboard_twist=0.0,
            outer_kink_twist=0.0,
            tip_twist=0.0,
            thick_chord=0.119964,
        )
    )
    horizontal_tail: WingPlanform = field(
        default_factory=lambda: WingPlanform(
            x=1518.333333,
            y=0.0,
            z=328.0,
            root_chord=55.5,
            root_twist=0.0,
            root_thick_chord=0.216,
            root_stub_span=27.101,
            inboard_nacelle_y=188.0,
            outboard_nacelle_y=188.0,
            outer_kink_y=188.0,
            semi_span=188.0,
            inboard_chord=62.792,
            outboard_chord=62.792,
            outer_kink_chord=62.792,
            tip_chord=62.792,
            root_stub_sweep=6.94,
            inner_panel_sweep=6.94,
            nacelle_panel_sweep=6.94,
            outer_panel_sweep=6.94,
            tip_panel_sweep=6.94,
            inboard_dihedral=0.0,
            outboard_dihedral=0.0,
            tip_dihedral=0.0,
            inboard_twist=0.0,
            outboard_twist=0.0,
            outer_kink_twist=0.0,
            tip_twist=0.0,
            thick_chord=0.119965,
        )
    )


VERTICAL_TAIL_STATIONS = [
    WingStation(0.0, 381.443, 0.0, 0.0, 0.0, 0.061187),
    WingStation(52.24, 174.678, 77.0, 0.0, 0.0, 0.113522),
    WingStation(66.044, 157.582, 58.2, 0.0, 0.0, 0.119964),
    WingStation(169.0, 99.741, 43.086, 0.0, 0.0, 0.117323),
]

HORIZONTAL_TAIL_STATIONS = [
    WingStation(0.0, 55.5, 0.0, 0.0, 0.0, 0.216),
    WingStation(27.101, 94.636, 6.94, 0.0, 0.0, 0.119965),
    WingStation(188.0, 62.792, 6.94, 0.0, 0.0, 0.119965),
]


def apply_assignment(params: PlanFParameters, assignment: str) -> None:
    if "=" not in assignment:
        raise ValueError(f"Expected NAME=VALUE, got {assignment!r}")
    dotted_name, raw_value = assignment.split("=", 1)
    target: object = params
    parts = dotted_name.split(".")
    for part in parts[:-1]:
        target = getattr(target, part)
    field_name = parts[-1]
    current_value = getattr(target, field_name)
    if isinstance(current_value, bool):
        value = raw_value.lower() in {"1", "true", "yes", "on"}
    else:
        value = float(raw_value)
    setattr(target, field_name, value)


def naca_from_thickness(t_over_c: float) -> asb.Airfoil:
    """Maps thickness ratio to a symmetric NACA 00XX airfoil."""
    thickness_percent = int(round(100 * t_over_c))
    thickness_percent = max(1, min(thickness_percent, 40))
    return asb.Airfoil(f"naca00{thickness_percent:02d}")


def station_xyzs(
    stations: list[WingStation],
    location: tuple[float, float, float],
    x_rot_deg: float = 0.0,
) -> list[list[float]]:
    """Compute global LE coordinates from span stations + section sweep/dihedral."""
    xyz_local = [[0.0, 0.0, 0.0]]
    for i in range(1, len(stations)):
        dy = stations[i].y - stations[i - 1].y
        dx = dy * np.tand(stations[i].sweep)
        dz = dy * np.tand(stations[i].dihedral)
        prev = xyz_local[-1]
        xyz_local.append([prev[0] + dx, prev[1] + dy, prev[2] + dz])

    c = np.cosd(x_rot_deg)
    s = np.sind(x_rot_deg)
    xyz_global = []
    for x, y, z in xyz_local:
        y_rot = y * c - z * s
        z_rot = y * s + z * c
        xyz_global.append(
            [x + location[0], y_rot + location[1], z_rot + location[2]]
        )
    return xyz_global


def wing_from_planform(
    name: str,
    planform: WingPlanform,
    stations: list[WingStation] | None = None,
) -> asb.Wing:
    stations = stations if stations is not None else planform.stations()
    xyzs = station_xyzs(
        stations=stations,
        location=(planform.x, planform.y, planform.z),
        x_rot_deg=planform.x_rot,
    )

    return asb.Wing(
        name=name,
        symmetric=planform.sym > 1.0,
        xsecs=[
            asb.WingXSec(
                xyz_le=xyz,
                chord=station.chord,
                twist=station.twist,
                airfoil=naca_from_thickness(station.thick_chord),
            )
            for xyz, station in zip(xyzs, stations)
        ],
    )


def make_planf_wing_airplane(params: PlanFParameters) -> asb.Airplane:
    main_wing = wing_from_planform(
        name="Wing(W4b2_w3)",
        planform=params.wing,
    )

    return asb.Airplane(
        name="PlanF Wing Only (AeroSandbox)",
        xyz_ref=[0.0, 0.0, 0.0],
        wings=[main_wing],
    )


def make_planf_wing_tail_airplane(params: PlanFParameters) -> asb.Airplane:
    """Backward-compatible alias; now returns wing-only geometry."""
    return make_planf_wing_airplane(params)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--set",
        dest="assignments",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Override a parameter, e.g. --set wing.outer_panel_sweep=35",
    )
    parser.add_argument(
        "--output-vspscript",
        type=Path,
        default=DEFAULT_VSPSCRIPT_OUTPUT,
        help="Path to export OpenVSP script (*.vspscript).",
    )
    parser.add_argument(
        "--no-export-vspscript",
        action="store_true",
        help="Skip writing the OpenVSP script.",
    )
    parser.add_argument(
        "--draw",
        action="store_true",
        help="Draw the AeroSandbox geometry for quick visual inspection.",
    )
    args = parser.parse_args()

    params = PlanFParameters()
    for assignment in args.assignments:
        apply_assignment(params, assignment)

    airplane = make_planf_wing_airplane(params)

    if not args.no_export_vspscript:
        airplane.export_OpenVSP_vspscript(args.output_vspscript)
        print(f"Wrote {args.output_vspscript}")

    if args.draw:
        airplane.draw()


if __name__ == "__main__":
    main()
