"""Standalone parametric Plan-F / EVIo geometry builder.

This file does not read Plan-F.vsp3.  It creates the aircraft component by
component using the OpenVSP API, with Plan-F-derived defaults exposed as Python
parameters.  The main wing layout is intentionally expressed in aircraft terms:
root station, inboard nacelle station, outboard nacelle station, and tip.

Examples:

    python build_planf_parametric.py
    python build_planf_parametric.py --set wing.nacelle_panel_sweep=0
    python build_planf_parametric.py --set wing.outer_panel_sweep=35 --run-vspaero
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OPENVSP_ROOT = Path(
    r"C:\Users\AlexanderAmos\Documents\OpenVSP\OpenVSP\OpenVSP-3.49.0-win64"
)
OPENVSP_ROOT = Path(os.environ.get("OPENVSP_ROOT", DEFAULT_OPENVSP_ROOT))
OPENVSP_PYTHON_ROOT = Path(os.environ.get("OPENVSP_PYTHON_ROOT", OPENVSP_ROOT / "python"))
OPENVSP_MODELS_DIR = Path(os.environ.get("OPENVSP_MODELS_DIR", OPENVSP_ROOT / "models"))
DEFAULT_OUTPUT = OPENVSP_MODELS_DIR / "PlanF_parametric.vsp3"
PLANF_XSEC_DETAILS = PROJECT_ROOT / "planf_xsec_details.json"


def _add_bundled_openvsp_to_path() -> None:
    """Make this script work from the unpacked OpenVSP distribution."""
    package_dirs = (
        "vsp_airfoils",
        "utilities",
        "degen_geom",
        "openvsp_config",
        "openvsp",
        "CHARM",
        "AvlPy",
        "pyPMARC",
    )
    for package_dir in package_dirs:
        path = str(OPENVSP_PYTHON_ROOT / package_dir)
        if path not in sys.path:
            sys.path.insert(0, path)


_add_bundled_openvsp_to_path()
import openvsp as vsp  # noqa: E402


@dataclass
class BodySection:
    x: float
    z: float
    width: float
    height: float
    shape: str = "general"


@dataclass
class StackSection:
    dx: float
    dz: float
    width: float
    height: float
    shape: str = "general"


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
    output: Path = DEFAULT_OUTPUT
    fuselage_length: float = 1169.043
    fuselage_x: float = 386.0
    fuselage_z: float = 104.75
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
    inboard_nacelle_x: float = 823.703
    inboard_nacelle_y: float = 176.5
    inboard_nacelle_z: float = 114.575
    inboard_nacelle_length: float = 328.6
    outboard_nacelle_x: float = 835.644
    outboard_nacelle_y: float = 356.0
    outboard_nacelle_z: float = 126.375
    outboard_nacelle_length: float = 329.35


FUSELAGE_SECTIONS = [
    BodySection(0.0, 0.0, 0.0, 0.0, "point"),
    BodySection(0.043839, 0.009058, 76.644, 66.0),
    BodySection(0.087679, 0.01803, 103.102, 91.189),
    BodySection(0.131518, 0.022901, 116.532, 106.633),
    BodySection(0.175357, 0.024952, 122.0, 111.942),
    BodySection(0.751897, 0.024952, 122.0, 111.942),
    BodySection(0.826636, 0.026704, 104.49, 102.752),
    BodySection(0.901376, 0.028712, 74.8, 86.6),
    BodySection(0.974046, 0.037069, 17.5, 44.9),
    BodySection(0.98463, 0.038257, 10.692, 38.13),
    BodySection(0.99253, 0.041444, 6.6, 27.842),
    BodySection(0.998151, 0.047329, 3.31, 12.142),
    BodySection(1.0, 0.048758, 1.676, 6.313),
]

FAIRING_SECTIONS = [
    StackSection(0.0, 0.0, 79.472, 58.169),
    StackSection(49.325, -3.88, 101.046, 65.938),
    StackSection(61.351, -1.58, 112.0, 69.384),
    StackSection(51.35, 0.0, 112.0, 69.384),
    StackSection(51.35, 0.0, 112.0, 69.384),
    StackSection(41.5, -0.14, 112.0, 69.384),
    StackSection(41.5, 0.0, 112.0, 69.384),
    StackSection(46.258, 1.7, 103.726, 65.99),
    StackSection(34.23, 3.446, 87.656, 59.11),
]

INBOARD_NACELLE_SECTIONS = [
    BodySection(0.0, 0.0, 0.0, 0.0, "point"),
    BodySection(0.073421, 0.0, 23.0, 23.0, "circle"),
    BodySection(0.200852, -0.0082, 40.486, 71.735),
    BodySection(0.377663, -0.02108, 35.0, 85.5),
    BodySection(0.554817, -0.029332, 34.229, 80.57),
    BodySection(0.871312, -0.018439, 29.5, 42.5),
    BodySection(1.0, -0.025046, 2.0, 18.0),
]

OUTBOARD_NACELLE_SECTIONS = [
    BodySection(0.0, 0.0, 0.0, 0.0, "point"),
    BodySection(0.073253, 0.0, 23.0, 23.0, "circle"),
    BodySection(0.20123, 0.013146, 40.492, 54.876),
    BodySection(0.377334, 0.006482, 29.5, 55.5),
    BodySection(0.555716, 0.006482, 29.5, 55.5),
    BodySection(0.871489, -0.010131, 29.5, 38.5),
    BodySection(1.0, -0.024142, 2.0, 18.0),
]

VERTICAL_TAIL_STATIONS = [
    WingStation(
        y=0.0,
        chord=381.443,
        sweep=0.0,
        dihedral=0.0,
        twist=0.0,
        thick_chord=0.061187,
    ),
    WingStation(
        y=52.24,
        chord=174.678,
        sweep=77.0,
        dihedral=0.0,
        twist=0.0,
        thick_chord=0.113522,
    ),
    WingStation(
        y=66.044,
        chord=157.582,
        sweep=58.2,
        dihedral=0.0,
        twist=0.0,
        thick_chord=0.119964,
    ),
    WingStation(
        y=169.0,
        chord=99.741,
        sweep=43.086,
        dihedral=0.0,
        twist=0.0,
        thick_chord=0.117323,
    ),
]

HORIZONTAL_TAIL_STATIONS = [
    WingStation(
        y=0.0,
        chord=55.5,
        sweep=0.0,
        dihedral=0.0,
        twist=0.0,
        thick_chord=0.216,
    ),
    WingStation(
        y=27.101,
        chord=94.636,
        sweep=6.94,
        dihedral=0.0,
        twist=0.0,
        thick_chord=0.119965,
    ),
    WingStation(
        y=188.0,
        chord=62.792,
        sweep=6.94,
        dihedral=0.0,
        twist=0.0,
        thick_chord=0.119965,
    ),
]


def set_geom_parm(geom_id: str, name: str, group: str, value: float) -> None:
    vsp.SetParmVal(geom_id, name, group, value)


def set_xsec_parm(xsec_id: str, name: str, value: float) -> None:
    parm_id = vsp.GetXSecParm(xsec_id, name)
    if parm_id:
        vsp.SetParmVal(parm_id, value)


WING_PLANFORM_CONTROL_NAMES = {
    "Span",
    "Area",
    "ProjectedSpan",
    "Chord",
    "Root_Chord",
    "Tip_Chord",
    "Sweep",
    "Sweep_Location",
    "Sec_Sweep",
    "InLESweep",
    "OutLESweep",
    "InTESweep",
    "OutTESweep",
    "Dihedral",
    "InLEDihedral",
    "OutLEDihedral",
    "InTEDihedral",
    "OutTEDihedral",
    "Twist",
    "ThickChord",
    "BaseThickChord",
}

SKINNING_SYMMETRY_CONTROL_NAMES = {
    "AllSym",
    "TBSym",
    "TopLRAngleEq",
    "TopLRSlewEq",
    "TopLRStrengthEq",
    "TopLRCurveEq",
    "RightLRAngleEq",
    "RightLRSlewEq",
    "RightLRStrengthEq",
    "RightLRCurveEq",
    "BottomLRAngleEq",
    "BottomLRSlewEq",
    "BottomLRStrengthEq",
    "BottomLRCurveEq",
    "LeftLRAngleEq",
    "LeftLRSlewEq",
    "LeftLRStrengthEq",
    "LeftLRCurveEq",
}


def is_curvature_control(name: str) -> bool:
    return name.endswith("Curve") or name.endswith("CurveSet") or name.endswith("CurveEq")


SKINNING_CORNERS = ("Top", "Right", "Bottom", "Left")
SKINNING_SIDES = ("L", "R")
SKINNING_SUFFIXES = ("Angle", "Slew", "Strength", "Curve")


def is_tangent_control(name: str) -> bool:
    for corner in SKINNING_CORNERS:
        for side in SKINNING_SIDES:
            for suffix in SKINNING_SUFFIXES:
                base_name = f"{corner}{side}{suffix}"
                if name in {base_name, f"{base_name}Set"}:
                    return True
        for suffix in SKINNING_SUFFIXES:
            if name == f"{corner}LR{suffix}Eq":
                return True
    return False


def set_xsec_controls(
    xsec_id: str,
    controls: dict[str, float],
    skip_names: set[str] | None = None,
    apply_curvature: bool = True,
) -> None:
    skip_names = skip_names or set()
    parm_ids_by_name = {vsp.GetParmName(pid): pid for pid in vsp.GetXSecParmIDs(xsec_id)}
    set_xsec_skinning_symmetry(controls, parm_ids_by_name, apply_curvature)

    for name, value in controls.items():
        if name in skip_names or name in {"index", "shape"}:
            continue
        if is_tangent_control(name):
            continue
        if not apply_curvature and is_curvature_control(name):
            continue
        parm_id = parm_ids_by_name.get(name)
        if parm_id:
            vsp.SetParmVal(parm_id, value)

    set_xsec_edit_points(xsec_id, controls)
    set_xsec_tangent_controls(xsec_id, controls, apply_curvature=apply_curvature)


def set_xsec_skinning_symmetry(
    controls: dict[str, float],
    parm_ids_by_name: dict[str, str],
    apply_curvature: bool,
) -> None:
    for name in SKINNING_SYMMETRY_CONTROL_NAMES:
        if name not in controls:
            continue
        if not apply_curvature and is_curvature_control(name):
            continue
        parm_id = parm_ids_by_name.get(name)
        if parm_id:
            vsp.SetParmVal(parm_id, controls[name])


def set_xsec_edit_points(xsec_id: str, controls: dict[str, float]) -> None:
    point_indices = sorted(
        int(name.split("_", 1)[1])
        for name in controls
        if name.startswith("X_") and name.split("_", 1)[1].isdigit()
    )
    if not point_indices:
        return

    u_vec = vsp.DoubleVector()
    r_vec = vsp.DoubleVector()
    point_vec = vsp.Vec3dVec()
    for index in point_indices:
        x_name = f"X_{index}"
        y_name = f"Y_{index}"
        z_name = f"Z_{index}"
        u_name = f"U_{index}"
        r_name = f"R_{index}"
        if x_name not in controls or y_name not in controls or u_name not in controls:
            return
        u_vec.push_back(controls[u_name])
        r_vec.push_back(controls.get(r_name, 0.0))
        point_vec.push_back(vsp.vec3d(controls[x_name], controls[y_name], controls.get(z_name, 0.0)))

    vsp.SetEditXSecPnts(xsec_id, u_vec, point_vec, r_vec)


def set_xsec_tangent_controls(
    xsec_id: str,
    controls: dict[str, float],
    apply_curvature: bool = True,
) -> None:
    tangent_specs = [
        ("Angle", vsp.SetXSecTanAngles),
        ("Slew", vsp.SetXSecTanSlews),
        ("Strength", vsp.SetXSecTanStrengths),
    ]
    if apply_curvature:
        tangent_specs.append(("Curve", vsp.SetXSecCurvatures))
    side_specs = [
        ("L", vsp.XSEC_LEFT_SIDE),
        ("R", vsp.XSEC_RIGHT_SIDE),
    ]

    for suffix, setter in tangent_specs:
        for side_suffix, side in side_specs:
            names = [f"{corner}{side_suffix}{suffix}" for corner in SKINNING_CORNERS]
            set_names = [f"{name}Set" for name in names]
            if all(controls.get(set_name, 0.0) > 0.5 for set_name in set_names):
                setter(xsec_id, side, *(controls[name] for name in names))


def load_reference_xsec_details() -> dict[str, object]:
    if not PLANF_XSEC_DETAILS.exists():
        return {}
    return json.loads(PLANF_XSEC_DETAILS.read_text(encoding="utf-8"))


def apply_reference_xsec_details(geoms: dict[str, str]) -> None:
    reference = load_reference_xsec_details()
    if not reference:
        return

    for geom_key, geom_id in geoms.items():
        geom_reference = reference.get(geom_key)
        if not isinstance(geom_reference, dict):
            continue
        xsecs = geom_reference.get("xsecs", [])
        if not isinstance(xsecs, list):
            continue

        xsec_surf = vsp.GetXSecSurf(geom_id, 0)
        skip_names = WING_PLANFORM_CONTROL_NAMES if vsp.GetGeomTypeName(geom_id) == "Wing" else set()
        apply_curvature = geom_key not in {"inboard_nacelle", "outboard_nacelle"}
        for index, controls in enumerate(xsecs):
            if index >= vsp.GetNumXSec(xsec_surf) or not isinstance(controls, dict):
                continue
            shape = controls.get("shape")
            if isinstance(shape, int):
                vsp.ChangeXSecShape(xsec_surf, index, shape)
                vsp.Update()
            xsec_id = vsp.GetXSec(xsec_surf, index)
            set_xsec_controls(xsec_id, controls, skip_names, apply_curvature=apply_curvature)
            vsp.Update()
            set_xsec_controls(xsec_id, controls, skip_names, apply_curvature=apply_curvature)


def apply_transform(
    geom_id: str,
    location: tuple[float, float, float],
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    sym: float | None = None,
) -> None:
    set_geom_parm(geom_id, "Abs_Or_Relitive_flag", "XForm", 1.0)
    set_geom_parm(geom_id, "Origin", "XForm", 0.0)
    set_geom_parm(geom_id, "X_Rel_Location", "XForm", location[0])
    set_geom_parm(geom_id, "Y_Rel_Location", "XForm", location[1])
    set_geom_parm(geom_id, "Z_Rel_Location", "XForm", location[2])
    set_geom_parm(geom_id, "X_Rel_Rotation", "XForm", rotation[0])
    set_geom_parm(geom_id, "Y_Rel_Rotation", "XForm", rotation[1])
    set_geom_parm(geom_id, "Z_Rel_Rotation", "XForm", rotation[2])
    if sym is not None:
        set_geom_parm(geom_id, "Sym_Planar_Flag", "Sym", sym)


def ensure_xsec_count(geom_id: str, target_count: int, shape: int) -> str:
    xsec_surf = vsp.GetXSecSurf(geom_id, 0)
    while vsp.GetNumXSec(xsec_surf) < target_count:
        before = vsp.GetNumXSec(xsec_surf)
        insert_index = max(1, before - 2)
        vsp.InsertXSec(geom_id, insert_index, shape)
        vsp.Update()
        after = vsp.GetNumXSec(xsec_surf)
        if after <= before:
            raise RuntimeError(f"InsertXSec did not increase section count for {geom_id}")
    while vsp.GetNumXSec(xsec_surf) > target_count:
        before = vsp.GetNumXSec(xsec_surf)
        cut_index = max(1, before - 2)
        vsp.CutXSec(geom_id, cut_index)
        vsp.Update()
        after = vsp.GetNumXSec(xsec_surf)
        if after >= before:
            raise RuntimeError(f"CutXSec did not reduce section count for {geom_id}")
    return xsec_surf


def xsec_shape_id(shape: str) -> int:
    if shape == "point":
        return vsp.XS_POINT
    if shape == "circle":
        return vsp.XS_CIRCLE
    if shape == "general":
        return vsp.XS_GENERAL_FUSE
    raise ValueError(f"Unsupported XSec shape {shape!r}")


def add_body(
    name: str,
    length: float,
    location: tuple[float, float, float],
    sections: list[BodySection],
    sym: float = 0.0,
) -> str:
    geom_id = vsp.AddGeom("FUSELAGE")
    vsp.SetGeomName(geom_id, name)
    set_geom_parm(geom_id, "Length", "Design", length)
    apply_transform(geom_id, location, sym=sym)

    xsec_surf = ensure_xsec_count(geom_id, len(sections), vsp.XS_GENERAL_FUSE)
    for index, section in enumerate(sections):
        vsp.ChangeXSecShape(xsec_surf, index, xsec_shape_id(section.shape))
        vsp.Update()
        xsec_id = vsp.GetXSec(xsec_surf, index)
        set_xsec_parm(xsec_id, "XLocPercent", section.x)
        set_xsec_parm(xsec_id, "ZLocPercent", section.z)
        if section.shape == "circle":
            set_xsec_parm(xsec_id, "Circle_Diameter", section.width)
        elif section.shape == "general":
            set_xsec_parm(xsec_id, "Width", section.width)
            set_xsec_parm(xsec_id, "Height", section.height)

    apply_transform(geom_id, location, sym=sym)
    return geom_id


def add_stack(
    name: str,
    location: tuple[float, float, float],
    sections: list[StackSection],
) -> str:
    geom_id = vsp.AddGeom("STACK")
    vsp.SetGeomName(geom_id, name)
    apply_transform(geom_id, location)

    xsec_surf = ensure_xsec_count(geom_id, len(sections), vsp.XS_GENERAL_FUSE)
    for index, section in enumerate(sections):
        vsp.ChangeXSecShape(xsec_surf, index, xsec_shape_id(section.shape))
        vsp.Update()
        xsec_id = vsp.GetXSec(xsec_surf, index)
        set_xsec_parm(xsec_id, "XDelta", section.dx)
        set_xsec_parm(xsec_id, "ZDelta", section.dz)
        set_xsec_parm(xsec_id, "Width", section.width)
        set_xsec_parm(xsec_id, "Height", section.height)

    apply_transform(geom_id, location)
    return geom_id


def add_wing(name: str, planform: WingPlanform) -> str:
    return add_wing_from_stations(
        name=name,
        location=(planform.x, planform.y, planform.z),
        rotation=(planform.x_rot, 0.0, 0.0),
        sym=planform.sym,
        stations=planform.stations(),
    )


def add_wing_from_stations(
    name: str,
    location: tuple[float, float, float],
    rotation: tuple[float, float, float],
    sym: float,
    stations: list[WingStation],
) -> str:
    stations = [station for index, station in enumerate(stations) if index == 0 or station.y > stations[index - 1].y]
    geom_id = vsp.AddGeom("WING")
    vsp.SetGeomName(geom_id, name)
    apply_transform(geom_id, location, rotation, sym)

    ensure_xsec_count(geom_id, len(stations), vsp.XS_FOUR_SERIES)
    set_geom_parm(geom_id, "RotateAirfoilMatchDideralFlag", "WingGeom", 1.0)

    for station_index, station in enumerate(stations):
        set_geom_parm(geom_id, "ThickChord", f"XSecCurve_{station_index}", station.thick_chord)

    for section_index in range(1, len(stations)):
        root = stations[section_index - 1]
        tip = stations[section_index]
        group = f"XSec_{section_index}"
        vsp.SetDriverGroup(
            geom_id,
            section_index,
            vsp.SPAN_WSECT_DRIVER,
            vsp.ROOTC_WSECT_DRIVER,
            vsp.TIPC_WSECT_DRIVER,
        )
        set_geom_parm(geom_id, "Span", group, tip.y - root.y)
        set_geom_parm(geom_id, "Root_Chord", group, root.chord)
        set_geom_parm(geom_id, "Tip_Chord", group, tip.chord)
        set_geom_parm(geom_id, "Sweep", group, tip.sweep)
        set_geom_parm(geom_id, "Dihedral", group, tip.dihedral)
        set_geom_parm(geom_id, "Twist", group, tip.twist)
        vsp.Update()

    apply_transform(geom_id, location, rotation, sym)
    return geom_id


def apply_round_tail_caps(geom_id: str, max_length: float) -> None:
    set_geom_parm(geom_id, "CapUMinOption", "EndCap", 1.0)
    set_geom_parm(geom_id, "CapUMinLength", "EndCap", 1.0)
    set_geom_parm(geom_id, "CapUMinStrength", "EndCap", 0.5)
    set_geom_parm(geom_id, "CapUMinTess", "EndCap", 5.0)
    set_geom_parm(geom_id, "CapUMaxOption", "EndCap", 2.0)
    set_geom_parm(geom_id, "CapUMaxLength", "EndCap", max_length)
    set_geom_parm(geom_id, "CapUMaxStrength", "EndCap", 1.0)

    for parm_id in vsp.GetGeomParmIDs(geom_id):
        if vsp.GetParmGroupName(parm_id) != "Cap":
            continue
        parm_name = vsp.GetParmName(parm_id)
        if parm_name in {"LE_Cap_Type", "TE_Cap_Type"}:
            vsp.SetParmVal(parm_id, 1.0)
        elif parm_name in {"LE_Cap_Length", "TE_Cap_Length"}:
            vsp.SetParmVal(parm_id, 1.0)
        elif parm_name in {"LE_Cap_Strength", "TE_Cap_Strength"}:
            vsp.SetParmVal(parm_id, 0.5)
        elif parm_name in {"LE_Cap_Offset", "TE_Cap_Offset"}:
            vsp.SetParmVal(parm_id, 0.0)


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
    value = Path(raw_value) if isinstance(current_value, Path) else float(raw_value)
    setattr(target, field_name, value)


def build_planf(params: PlanFParameters) -> dict[str, str]:
    vsp.VSPRenew()

    geoms = {
        "fuselage": add_body(
            "Fuselage (B3)",
            params.fuselage_length,
            (params.fuselage_x, 0.0, params.fuselage_z),
            FUSELAGE_SECTIONS,
        ),
        "wing_body_fairing": add_stack(
            "WTBF (BF4)",
            (841.072333, 0.0, 104.8005),
            FAIRING_SECTIONS,
        ),
        "main_wing": add_wing("Wing(W4b2_w3)", params.wing),
        "vertical_tail": add_wing_from_stations(
            name="Vstab(V3b)",
            location=(params.vertical_tail.x, params.vertical_tail.y, params.vertical_tail.z),
            rotation=(params.vertical_tail.x_rot, 0.0, 0.0),
            sym=params.vertical_tail.sym,
            stations=VERTICAL_TAIL_STATIONS,
        ),
        "horizontal_tail": add_wing_from_stations(
            name="Hstab(H3a1)",
            location=(
                params.horizontal_tail.x,
                params.horizontal_tail.y,
                params.horizontal_tail.z,
            ),
            rotation=(params.horizontal_tail.x_rot, 0.0, 0.0),
            sym=params.horizontal_tail.sym,
            stations=HORIZONTAL_TAIL_STATIONS,
        ),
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
    apply_round_tail_caps(geoms["vertical_tail"], max_length=1.8)
    apply_round_tail_caps(geoms["horizontal_tail"], max_length=1.35)
    vsp.Update()
    return geoms


def run_vspaero_sweep() -> None:
    vsp.SetAnalysisInputDefaults("VSPAEROComputeGeometry")
    vsp.ExecAnalysis("VSPAEROComputeGeometry")

    vsp.SetAnalysisInputDefaults("VSPAEROSweep")
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "AlphaStart", [0.0])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "AlphaEnd", [10.0])
    vsp.SetIntAnalysisInput("VSPAEROSweep", "AlphaNpts", [11])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "MachStart", [0.15])
    vsp.SetIntAnalysisInput("VSPAEROSweep", "AnalysisMethod", [vsp.VORTEX_LATTICE])
    vsp.ExecAnalysis("VSPAEROSweep")

    history_id = vsp.FindLatestResultsID("VSPAERO_History")
    alpha = vsp.GetDoubleResults(history_id, "Alpha")
    cl = vsp.GetDoubleResults(history_id, "CL")
    cd = vsp.GetDoubleResults(history_id, "CDtot")
    for a, lift, drag in zip(alpha, cl, cd):
        print(f"alpha={a:5.2f} deg  CL={lift:.4f}  CD={drag:.5f}  L/D={lift / drag:6.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--set",
        dest="assignments",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Override a parameter, e.g. --set wing.nacelle_panel_sweep=0",
    )
    parser.add_argument("--run-vspaero", action="store_true")
    args = parser.parse_args()

    params = PlanFParameters(output=args.output)
    for assignment in args.assignments:
        apply_assignment(params, assignment)

    build_planf(params)
    vsp.WriteVSPFile(str(params.output))
    print(f"Wrote {params.output}")

    if args.run_vspaero:
        run_vspaero_sweep()


if __name__ == "__main__":
    main()
