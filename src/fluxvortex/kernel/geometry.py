"""Parametric Wing/Empennage Geometry & Datum Reference Frame Module for FLUXVortex CAE Kernel.

Decouples airfoil camber/thickness, wing planform contour, and global datum coordinate transforms
so airfoils (E378, NACA 4-digit, custom), planforms (Cloud Owl, trapezoid, elliptic, custom CSV),
and coordinate datums (e.g. Foremost Tip of Fuselage Main Spine Boom) can be swapped freely.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fluxvortex.cases.avian_wing_geometry_data import AIRFOIL_CAMBER_PROFILES, DIGITIZED_PLANFORMS


@dataclass(frozen=True)
class DatumFrame:
    """Rigid-body coordinate datum (default: Foremost Tip of Fuselage Main Spine Beam = (0, 0, 0)).

    Conventions (right-handed aerospace/MuJoCo body frame):
      +X: Forward (towards nose)
      +Y: Port / Left wing
      +Z: Upward (dorsal)
    `origin_in_torso_m` gives the datum origin's coordinates expressed in MuJoCo torso body frame.
    """

    name: str = "Fuselage_Main_Spine_Foremost_Tip"
    origin_in_torso_m: tuple[float, float, float] = (0.160, 0.0, -0.046)

    def torso_to_datum_m(self, p_torso_m: np.ndarray | tuple[float, float, float]) -> np.ndarray:
        p = np.asarray(p_torso_m, dtype=np.float64)
        o = np.asarray(self.origin_in_torso_m, dtype=np.float64)
        return p - o

    def torso_to_datum_mm(self, p_torso_m: np.ndarray | tuple[float, float, float]) -> list[float]:
        d = self.torso_to_datum_m(p_torso_m) * 1000.0
        return [round(float(d[0]), 2), round(float(d[1]), 2), round(float(d[2]), 2)]

    def datum_to_torso_m(self, p_datum_m: np.ndarray | tuple[float, float, float]) -> np.ndarray:
        p = np.asarray(p_datum_m, dtype=np.float64)
        o = np.asarray(self.origin_in_torso_m, dtype=np.float64)
        return p + o


@dataclass
class AirfoilModel:
    """Parametric thin-surface or closed airfoil profile."""

    name: str = "e378"
    camber_scale: float = 1.00         # 1.00 = exact Eppler E378 (~8.0-8.1%c max camber at xi=35-36%c)
    max_thickness_ratio: float = 0.012 # Single-surface ripstop membrane effective thickness ~0.4-1.2%c
    custom_xi: np.ndarray | None = None
    custom_zc_over_c: np.ndarray | None = None

    def camber_over_c(self, xi: np.ndarray | float) -> np.ndarray:
        xi_arr = np.asarray(xi, dtype=np.float64)
        if self.custom_xi is not None and self.custom_zc_over_c is not None:
            raw = np.interp(xi_arr, self.custom_xi, self.custom_zc_over_c)
        elif self.name in AIRFOIL_CAMBER_PROFILES:
            prof = AIRFOIL_CAMBER_PROFILES[self.name]
            raw = np.interp(xi_arr, prof.xi, prof.zc_over_c)
        elif self.name.lower().startswith("naca") and len(self.name) >= 8:
            # Standard NACA 4-digit camber line (e.g., "naca6409")
            m = int(self.name[4]) / 100.0
            p = max(int(self.name[5]) / 10.0, 0.05)
            raw = np.where(
                xi_arr < p,
                (m / (p * p)) * (2.0 * p * xi_arr - xi_arr ** 2),
                (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * xi_arr - xi_arr ** 2),
            )
        else:
            # Parabolic avian camber fallback peaking at xi=0.36
            raw = 0.081 * np.sin(math.pi * np.power(np.clip(xi_arr, 0.0, 1.0), 0.68))
        return raw * self.camber_scale

    def camber_z(self, xi: np.ndarray | float, chord_m: float) -> np.ndarray:
        return self.camber_over_c(xi) * chord_m

    def max_camber_station(self) -> tuple[float, float]:
        xs = np.linspace(0.0, 1.0, 401)
        zc = self.camber_over_c(xs)
        idx = int(np.argmax(zc))
        return float(xs[idx]), float(zc[idx])


@dataclass
class WingGeometryModel:
    """Parametric 3D Wing Geometry (supports Cloud Owl Fig. 7, linear trapezoid, elliptic, or custom arrays).

    Coordinates in Torso Frame (+X forward, +Y left, +Z up):
      - Wing root leading-edge anchor at `root_le_torso_m = (x_le0, y_root_offset, z_le0)` (for Left wing, +Y).
      - Spanwise variable `eta in [0, 1]` maps to `y_abs = y_root_offset + eta * (0.5 * active_span_m)`.
      - Chordwise variable `xi in [0, 1]` maps from LE (`xi=0`) to TE (`xi=1`) along `-X`.
    """

    planform_name: str = "cloud_owl"
    active_span_m: float = 2.262
    area_m2: float = 0.778
    root_le_torso_m: tuple[float, float, float] = (0.030, 0.035, 0.002)
    dihedral_deg: float = 0.0
    taper_ratio: float = 0.55
    sweep_le_deg: float = 0.0
    airfoil: AirfoilModel = field(default_factory=lambda: AirfoilModel("e378", camber_scale=1.00))
    custom_eta: np.ndarray | None = None
    custom_x_le_aft_m: np.ndarray | None = None
    custom_x_te_aft_m: np.ndarray | None = None

    def chord_and_le_aft(self, eta: float) -> tuple[float, float, float]:
        """Return `(chord_m, x_le_aft_root_m, x_te_aft_root_m)` where +x_aft runs aft from root LE."""
        e = float(np.clip(eta, 0.0, 1.0))
        half_b = 0.5 * self.active_span_m
        if self.custom_eta is not None and self.custom_x_le_aft_m is not None and self.custom_x_te_aft_m is not None:
            xle = float(np.interp(e, self.custom_eta, self.custom_x_le_aft_m))
            xte = float(np.interp(e, self.custom_eta, self.custom_x_te_aft_m))
            return xte - xle, xle, xte
        if self.planform_name in DIGITIZED_PLANFORMS:
            pf = DIGITIZED_PLANFORMS[self.planform_name]
            yn = np.asarray(pf.y_m, dtype=np.float64) / pf.half_span_m
            xl = np.asarray(pf.x_le_m, dtype=np.float64)
            xt = np.asarray(pf.x_te_m, dtype=np.float64)
            s_y = half_b / pf.half_span_m
            raw_area_2 = 2.0 * float(np.trapezoid(xt - xl, np.asarray(pf.y_m, dtype=np.float64)))
            s_c = self.area_m2 / (raw_area_2 * s_y)
            xle = float(np.interp(e, yn, xl)) * s_c
            xte = float(np.interp(e, yn, xt)) * s_c
            return xte - xle, xle, xte
        # Linear trapezoid fallback
        c_root = 2.0 * self.area_m2 / (self.active_span_m * (1.0 + self.taper_ratio))
        c_e = c_root * (1.0 - (1.0 - self.taper_ratio) * e)
        xle = e * half_b * math.tan(math.radians(self.sweep_le_deg))
        return c_e, xle, xle + c_e

    def mac_m(self) -> float:
        es = np.linspace(0.0, 1.0, 200)
        cs = np.array([self.chord_and_le_aft(e)[0] for e in es])
        return float(np.trapezoid(cs ** 2, es) / np.trapezoid(cs, es))

    def surface_point_torso_m(
        self,
        eta: float,
        xi: float,
        *,
        side: str = "l",
        flap_angle_deg: float | None = None,
    ) -> np.ndarray:
        """Exact 3D point on the wing camber surface in Torso Frame (+X fwd, +Y left, +Z up)."""
        s_y = +1.0 if side.lower().startswith("l") else -1.0
        c_e, xle_aft, _ = self.chord_and_le_aft(eta)
        x_le0, y0, z0 = self.root_le_torso_m
        x_torso = x_le0 - (xle_aft + xi * c_e)
        s_span = float(np.clip(eta, 0.0, 1.0)) * (0.5 * self.active_span_m)
        z_cam = float(self.airfoil.camber_z(xi, c_e))
        dih = math.radians(self.dihedral_deg if flap_angle_deg is None else flap_angle_deg)
        y_torso = s_y * (y0 + s_span * math.cos(dih) - z_cam * math.sin(dih))
        z_torso = z0 + s_span * math.sin(dih) + z_cam * math.cos(dih)
        return np.array([x_torso, y_torso, z_torso], dtype=np.float64)

    def four_corners_torso_m(self, side: str = "l", flap_angle_deg: float = 0.0) -> dict[str, np.ndarray]:
        """Exact Root LE, Root TE, Tip LE, Tip TE 3D coordinates in Torso Frame."""
        return {
            "root_le": self.surface_point_torso_m(0.0, 0.0, side=side, flap_angle_deg=flap_angle_deg),
            "root_te": self.surface_point_torso_m(0.0, 1.0, side=side, flap_angle_deg=flap_angle_deg),
            "tip_le": self.surface_point_torso_m(1.0, 0.0, side=side, flap_angle_deg=flap_angle_deg),
            "tip_te": self.surface_point_torso_m(1.0, 1.0, side=side, flap_angle_deg=flap_angle_deg),
        }


@dataclass
class VTailGeometryModel:
    """Parametric 3D Articulated V-Tail Geometry (for Aero VLM, CAD STL, URDF & exact corner coordinates)."""

    root_quarter_chord_torso_m: tuple[float, float, float] = (-1.050, 0.006, 0.064)
    proj_span_m: float = 0.660
    mean_chord_m: float = 0.200
    taper_root_mult: float = 1.18
    taper_tip_mult: float = 0.82
    dihedral_deg: float = 40.0
    incidence_deg: float = -1.20
    sweep_qc_aft_m: float = 0.045
    ruddervator_hinge_frac: float = 0.62

    @property
    def blade_span_m(self) -> float:
        return 0.5 * self.proj_span_m / math.cos(math.radians(self.dihedral_deg))

    @property
    def c_root_m(self) -> float:
        return self.mean_chord_m * self.taper_root_mult

    @property
    def c_tip_m(self) -> float:
        return self.mean_chord_m * self.taper_tip_mult

    def four_corners_torso_m(self, side: str = "l") -> dict[str, np.ndarray]:
        """Exact Root LE, Root TE, Tip LE, Tip TE 3D coordinates in Torso Frame (+X fwd, +Y left, +Z up)."""
        s_y = +1.0 if side.lower().startswith("l") else -1.0
        xr, y0, zr = self.root_quarter_chord_torso_m
        gam = math.radians(self.dihedral_deg)
        L = self.blade_span_m
        y_root = s_y * y0
        y_tip = s_y * (y0 + L * math.cos(gam))
        z_tip = zr + L * math.sin(gam)
        # In local stabilizer frame (matching build_v4_split_vtail_stls):
        #   root LE = xr + 0.25*c_root, root TE = xr - 0.75*c_root
        #   tip  LE = xr + 0.25*c_tip - sweep, tip TE = xr - 0.75*c_tip - sweep
        return {
            "root_le": np.array([xr + 0.25 * self.c_root_m, y_root, zr], dtype=np.float64),
            "root_te": np.array([xr - 0.75 * self.c_root_m, y_root, zr], dtype=np.float64),
            "tip_le": np.array([xr + 0.25 * self.c_tip_m - self.sweep_qc_aft_m, y_tip, z_tip], dtype=np.float64),
            "tip_te": np.array([xr - 0.75 * self.c_tip_m - self.sweep_qc_aft_m, y_tip, z_tip], dtype=np.float64),
        }
