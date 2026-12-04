"""FLUXVortex ANSYS-style General Multi-Physics CAE Kernel (`fluxvortex.kernel`).

Provides modular, reusable engineering abstractions decoupled from any specific airframe:
  - `MaterialCard`, `MaterialLibrary`, `DEFAULT_MATERIALS`: Extensible composite/FDM/metal/skin materials
  - `DatumFrame`, `AirfoilModel`, `WingGeometryModel`, `VTailGeometryModel`: Arbitrary geometry & datums
  - `TubeSectionStep`, `SparSpec`, `RibStationSpec`, `WingStructureModel`: Arbitrary straight/swept/oblique
    multi-spar topologies with physical spar-to-spar junctions & automatic upper-skin clearance checks
  - `SpaceFrame3DSolver`: 6-DOF/node 3D Space-Frame FEM for triangulated/connected spar load-path analysis
  - `RibFrame2DSolver`, `OnlineRibStressOperator`, `rainflow_count_astm_e1049`, `palmgren_miner_fatigue`:
    Generalized multi-spar 2D hollowed-rib FEM + 500 Hz online transient stress recovery & Rainflow fatigue
  - `AeroVLM3DSolver`: General 3D Biot-Savart horseshoe VLM for arbitrary wing + articulated V-tail
  - `write_binary_stl`, `extrude_2d_truss_rib_stl`, `generate_interactive_urdf_html`: Real-scale CAD/URDF export
"""

from .aero_vlm_3d import AeroVLM3DSolver
from .exporters import (
    extrude_2d_truss_rib_stl,
    generate_interactive_urdf_html,
    make_box_mesh,
    make_cylinder_between,
    make_sphere_mesh,
    write_binary_stl,
)
from .geometry import AirfoilModel, DatumFrame, VTailGeometryModel, WingGeometryModel
from .hinge_line import (
    CoaxialHingeLineSpec,
    HingeStationSpec,
    make_v44_c3_coaxial_hinge_spec,
    solve_coaxial_hinge_loads,
)
from .materials import DEFAULT_MATERIALS, MaterialCard, MaterialLibrary
from .rib_frame_2d import (
    OnlineRibStressOperator,
    RibFrame2DSolver,
    build_general_hollowed_rib_2d,
    palmgren_miner_fatigue,
    rainflow_count_astm_e1049,
)
from .space_frame_3d import SpaceFrame3DResult, SpaceFrame3DSolver
from .structural_model import (
    RibStationSpec,
    SparSpec,
    TubeSectionStep,
    WingStructureModel,
    make_v42_triangulated_cloudowl_wing,
    make_v43_le_opt_cloudowl_wing,
    make_v44_coplanar30_cloudowl_wing,
)

__all__ = [
    "MaterialCard", "MaterialLibrary", "DEFAULT_MATERIALS",
    "DatumFrame", "AirfoilModel", "WingGeometryModel", "VTailGeometryModel",
    "TubeSectionStep", "SparSpec", "RibStationSpec", "WingStructureModel",
    "make_v42_triangulated_cloudowl_wing", "make_v43_le_opt_cloudowl_wing", "make_v44_coplanar30_cloudowl_wing",
    "SpaceFrame3DSolver", "SpaceFrame3DResult",
    "HingeStationSpec", "CoaxialHingeLineSpec", "make_v44_c3_coaxial_hinge_spec", "solve_coaxial_hinge_loads",
    "RibFrame2DSolver", "OnlineRibStressOperator", "build_general_hollowed_rib_2d",
    "rainflow_count_astm_e1049", "palmgren_miner_fatigue",
    "AeroVLM3DSolver",
    "write_binary_stl", "make_cylinder_between", "make_box_mesh", "make_sphere_mesh",
    "extrude_2d_truss_rib_stl", "generate_interactive_urdf_html",
]
