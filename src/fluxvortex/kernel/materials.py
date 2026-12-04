"""ANSYS-style Engineering Material Library for FLUXVortex CAE Kernel.

Supports arbitrary user-registered isotropic, orthotropic composite (CFRP tubes / prepreg),
anisotropic FDM 3D-printed polymers, and ripstop wing membranes with full strength, shear,
density, and Basquin S-N fatigue properties.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MaterialCard:
    """Engineering material card analogous to ANSYS Engineering Data."""

    name: str
    category: str                 # "cfrp_tube", "fdm_composite", "fdm_polymer", "membrane", "metal"
    density_kg_m3: float
    E1_gpa: float                 # Primary longitudinal / raster-aligned modulus [GPa]
    G12_gpa: float                # In-plane / torsional shear modulus [GPa]
    sigma_t_mpa: float            # Conservative B-basis tensile allowable [MPa]
    sigma_c_mpa: float            # Conservative B-basis compressive allowable [MPa]
    tau_shear_mpa: float          # Conservative shear / interlaminar allowable [MPa]
    E2_gpa: float | None = None   # Transverse modulus [GPa] (defaults to E1 for isotropic)
    nu12: float = 0.30
    basquin_b: float = 0.085      # S-N Basquin fatigue slope b in S_a = sigma_t * (2N)^(-b)
    areal_density_kg_m2: float = 0.0  # Optional for 2D membranes (e.g., Icarex PC31 = 0.031)
    notes: str = ""

    @property
    def E_pa(self) -> float:
        return self.E1_gpa * 1e9

    @property
    def G_pa(self) -> float:
        return self.G12_gpa * 1e9

    @property
    def E2_eff_gpa(self) -> float:
        return self.E2_gpa if self.E2_gpa is not None else self.E1_gpa


class MaterialLibrary:
    """Extensible registry of aerospace structural, composite, FDM, and membrane materials."""

    def __init__(self) -> None:
        self._cards: dict[str, MaterialCard] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        defaults = [
            MaterialCard(
                name="T700_CFRP_Tube",
                category="cfrp_tube",
                density_kg_m3=1550.0,
                E1_gpa=115.0,
                E2_gpa=9.0,
                G12_gpa=6.2,
                nu12=0.28,
                sigma_t_mpa=1450.0,
                sigma_c_mpa=920.0,
                tau_shear_mpa=75.0,
                basquin_b=0.055,
                notes="Roll-wrapped T700 UD/±45° pultruded/wrapped carbon spar tube (conservative B-basis)",
            ),
            MaterialCard(
                name="T800_HM_CFRP_Tube",
                category="cfrp_tube",
                density_kg_m3=1580.0,
                E1_gpa=142.0,
                E2_gpa=9.5,
                G12_gpa=7.0,
                nu12=0.28,
                sigma_t_mpa=1750.0,
                sigma_c_mpa=1050.0,
                tau_shear_mpa=82.0,
                basquin_b=0.052,
                notes="High-modulus T800 roll-wrapped carbon tube",
            ),
            MaterialCard(
                name="T300_Commercial_3K_Tube",
                category="cfrp_tube",
                density_kg_m3=1520.0,
                E1_gpa=70.0,
                E2_gpa=10.0,
                G12_gpa=9.5,
                nu12=0.28,
                sigma_t_mpa=550.0,
                sigma_c_mpa=420.0,
                tau_shear_mpa=60.0,
                basquin_b=0.060,
                notes="Ordinary off-the-shelf commercial 3K roll-wrapped T300 carbon tube (conservative B-basis with knockdown)",
            ),
            MaterialCard(
                name="T300_Commercial_Pultruded_Rod",
                category="cfrp_tube",
                density_kg_m3=1520.0,
                E1_gpa=105.0,
                E2_gpa=8.0,
                G12_gpa=4.5,
                nu12=0.28,
                sigma_t_mpa=950.0,
                sigma_c_mpa=620.0,
                tau_shear_mpa=50.0,
                basquin_b=0.058,
                notes="Ordinary off-the-shelf pultruded Ø1.5 mm solid T300 carbon leading-edge contour rod (conservative)",
            ),
            MaterialCard(
                name="T700_RollWrap_0_45_Tube",
                category="cfrp_tube",
                density_kg_m3=1560.0,
                E1_gpa=95.0,
                E2_gpa=14.0,
                G12_gpa=16.0,
                nu12=0.28,
                sigma_t_mpa=980.0,
                sigma_c_mpa=740.0,
                tau_shear_mpa=115.0,
                basquin_b=0.054,
                notes="Commercial 65% 0° / 35% ±45° 3K roll-wrapped torsion-resistant CFRP spar tube (V4.4)",
            ),
            MaterialCard(
                name="T800_Pultruded_LE_Rod",
                category="cfrp_tube",
                density_kg_m3=1560.0,
                E1_gpa=140.0,
                E2_gpa=8.5,
                G12_gpa=6.0,
                nu12=0.28,
                sigma_t_mpa=1850.0,
                sigma_c_mpa=1200.0,
                tau_shear_mpa=75.0,
                basquin_b=0.050,
                notes="Pultruded Ø1.5 mm solid T700/T800 carbon leading-edge contour rod (V4.4)",
            ),
            MaterialCard(
                name="FibreSeek_X_CCF",
                category="fdm_composite",
                density_kg_m3=1280.0,
                E1_gpa=22.0,
                E2_gpa=4.2,
                G12_gpa=3.8,
                nu12=0.32,
                sigma_t_mpa=180.0,
                sigma_c_mpa=135.0,
                tau_shear_mpa=36.0,
                basquin_b=0.075,
                notes="Continuous-carbon-fiber FDM (with conservative raster/interlayer knockdown)",
            ),
            MaterialCard(
                name="Bambu_PLA_CF",
                category="fdm_composite",
                density_kg_m3=1220.0,
                E1_gpa=5.2,
                E2_gpa=3.1,
                G12_gpa=1.9,
                nu12=0.35,
                sigma_t_mpa=48.0,
                sigma_c_mpa=52.0,
                tau_shear_mpa=22.0,
                basquin_b=0.092,
                notes="Short-carbon-fiber FDM PLA-CF",
            ),
            MaterialCard(
                name="Bambu_PAHT_CF",
                category="fdm_composite",
                density_kg_m3=1180.0,
                E1_gpa=6.8,
                E2_gpa=3.4,
                G12_gpa=2.4,
                nu12=0.34,
                sigma_t_mpa=78.0,
                sigma_c_mpa=74.0,
                tau_shear_mpa=30.0,
                basquin_b=0.086,
                notes="High-temp nylon PAHT-CF FDM (tough spar collars & hubs)",
            ),
            MaterialCard(
                name="Bambu_PLA_Aero",
                category="fdm_polymer",
                density_kg_m3=550.0,
                E1_gpa=0.90,
                E2_gpa=0.72,
                G12_gpa=0.33,
                nu12=0.36,
                sigma_t_mpa=14.0,
                sigma_c_mpa=16.0,
                tau_shear_mpa=7.5,
                basquin_b=0.105,
                notes="Active-foamed Bambu PLA-Aero (0.55 g/cm^3 @ ~245C, HDT 53-54C)",
            ),
            MaterialCard(
                name="Bambu_ASA_Aero",
                category="fdm_polymer",
                density_kg_m3=600.0,
                E1_gpa=1.05,
                E2_gpa=0.80,
                G12_gpa=0.39,
                nu12=0.36,
                sigma_t_mpa=16.0,
                sigma_c_mpa=18.0,
                tau_shear_mpa=8.5,
                basquin_b=0.098,
                notes="Active-foamed Bambu ASA-Aero (0.60 g/cm^3 @ ~255C, HDT 85C outdoor UV-resistant)",
            ),
            MaterialCard(
                name="Al7075_T6",
                category="metal",
                density_kg_m3=2810.0,
                E1_gpa=71.7,
                E2_gpa=71.7,
                G12_gpa=26.9,
                nu12=0.33,
                sigma_t_mpa=460.0,
                sigma_c_mpa=460.0,
                tau_shear_mpa=280.0,
                basquin_b=0.095,
                notes="CNC 7075-T6 aluminum motor/root hinge hubs",
            ),
            MaterialCard(
                name="Icarex_PC31_Ripstop",
                category="membrane",
                density_kg_m3=1380.0,
                E1_gpa=2.8,
                E2_gpa=2.8,
                G12_gpa=0.9,
                nu12=0.35,
                sigma_t_mpa=65.0,
                sigma_c_mpa=1.0,
                tau_shear_mpa=20.0,
                basquin_b=0.090,
                areal_density_kg_m2=0.031,
                notes="Polycarbonate-coated ripstop polyester membrane (31 g/m^2)",
            ),
            MaterialCard(
                name="Mylar_PET_75um",
                category="membrane",
                density_kg_m3=1390.0,
                E1_gpa=4.0,
                E2_gpa=4.0,
                G12_gpa=1.45,
                nu12=0.35,
                sigma_t_mpa=160.0,
                sigma_c_mpa=12.0,
                tau_shear_mpa=45.0,
                basquin_b=0.085,
                areal_density_kg_m2=0.1043,
                notes="Biaxially oriented PET/Mylar 75 um nose-shaping film (104.3 g/m^2, inboard 0..36%c)",
            ),
            MaterialCard(
                name="Mylar_PET_50um",
                category="membrane",
                density_kg_m3=1390.0,
                E1_gpa=4.0,
                E2_gpa=4.0,
                G12_gpa=1.45,
                nu12=0.35,
                sigma_t_mpa=160.0,
                sigma_c_mpa=10.0,
                tau_shear_mpa=45.0,
                basquin_b=0.085,
                areal_density_kg_m2=0.0695,
                notes="Biaxially oriented PET/Mylar 50 um nose-shaping film (69.5 g/m^2, outboard 0..36%c)",
            ),
        ]
        for card in defaults:
            self.register(card)
        # Friendly aliases matching legacy V4 names
        self._aliases = {
            "FibreSeek X-CCF": "FibreSeek_X_CCF",
            "Bambu PLA-CF": "Bambu_PLA_CF",
            "Bambu PLA-Aero": "Bambu_PLA_Aero",
            "Bambu ASA-Aero": "Bambu_ASA_Aero",
        }

    def register(self, card: MaterialCard) -> None:
        self._cards[card.name] = card

    def get(self, name: str) -> MaterialCard:
        key = self._aliases.get(name, name)
        if key not in self._cards:
            raise KeyError(f"Unknown material '{name}'. Available: {sorted(self._cards.keys())}")
        return self._cards[key]

    def list_names(self) -> list[str]:
        return sorted(self._cards.keys())

    def load_json(self, path: str | Path) -> None:
        raw = json.loads(Path(path).read_text())
        for item in raw if isinstance(raw, list) else raw.get("materials", []):
            self.register(MaterialCard(**item))

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"materials": [asdict(c) for c in self._cards.values()]}, indent=2))


DEFAULT_MATERIALS = MaterialLibrary()
