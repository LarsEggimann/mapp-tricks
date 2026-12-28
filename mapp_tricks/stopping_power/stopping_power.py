"""Proton stopping power data (SRIM) and energy loss in foils.

To add a material, put its SRIM table (stopping units MeV/(mg/cm2)) into the `data` folder,
named `MSP_<Z><Symbol>_srim.txt`, e.g. `MSP_29Cu_srim.txt`.
"""
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore
from scipy.integrate import cumulative_trapezoid
from uncertainties import UFloat, ufloat  # type: ignore
from uncertainties import nominal_value  # type: ignore

from ..utils import interpolate_srim_data, parse_srim_data_normalized

DATA_DIR = Path(__file__).parent / "data"

# SRIM tables start at 10 keV, protons below this energy are considered stopped
E_MIN_MEV = 0.01
E_STEP_MEV = 1e-3


def _material_files() -> dict[str, Path]:
    files = {}
    for path in sorted(DATA_DIR.glob("MSP_*_srim.txt")):
        match = re.fullmatch(r"MSP_\d+([A-Za-z]+)_srim\.txt", path.name)
        if match:
            files[match.group(1)] = path
    return files


def _material_file(material: str) -> Path:
    files = _material_files()
    symbol = material.strip().capitalize()
    if symbol not in files:
        raise ValueError(f"No stopping power data for material '{material}'. Available: {', '.join(files)}")
    return files[symbol]


def available_materials() -> list[str]:
    """Element symbols for which stopping power data is available."""
    return list(_material_files())


@lru_cache(maxsize=None)
def _load(path: Path) -> tuple[pd.DataFrame, float]:
    text = path.read_text(encoding="utf-8")
    if not re.search(r"Stopping Units =\s+MeV / \(mg/cm2\)", text):
        raise ValueError(f"{path.name}: stopping units must be MeV / (mg/cm2).")
    density = re.search(r"Target Density =\s+(\S+) g/cm3", text)
    if density is None:
        raise ValueError(f"{path.name}: no target density found.")
    return parse_srim_data_normalized(path), float(density.group(1))


def load_stopping_power(material: str) -> pd.DataFrame:
    """Load the SRIM table of a material, e.g. 'Cu'. For the columns see `parse_srim_data_normalized`,
    stopping powers are in MeV/(mg/cm²)."""
    return _load(_material_file(material))[0].copy()


def get_material_density(material: str) -> float:
    """Density in g/cm³ used in the SRIM calculation of the material."""
    return _load(_material_file(material))[1]


def _exit_energy(energy: float, areal_density: float, factor: float, stopping_power: pd.DataFrame) -> float:
    """Solve  ∫ dE / (factor * S(E)) = areal_density [mg/cm²]  (from E_out to E_in) for E_out [MeV]."""
    e_max = stopping_power["Energy_MeV"].max()
    if energy > e_max:
        raise ValueError(f"Energy {energy:.3f} MeV is above the stopping power data (max. {e_max:g} MeV).")
    if energy <= E_MIN_MEV:
        return 0.0

    grid = np.linspace(E_MIN_MEV, energy, int(np.ceil((energy - E_MIN_MEV) / E_STEP_MEV)) + 1)
    s = factor * interpolate_srim_data(stopping_power)(grid)
    ranges = cumulative_trapezoid(1 / s, grid, initial=0.0)  # mg/cm²

    remaining_range = ranges[-1] - areal_density
    if remaining_range <= 0:
        return 0.0
    return float(np.interp(remaining_range, ranges, grid))


# One variable for all calls, so that the stopping power error is fully correlated between the foils of a stack
DEFAULT_STOPPING_POWER_FACTOR = ufloat(1.0, 0.05)


def get_exit_energy(
    material: str,
    incident_energy_MeV: UFloat | float,
    thickness_um: UFloat | float,
    density_g_cm3: float | None = None,
    stopping_power_factor: UFloat | float = DEFAULT_STOPPING_POWER_FACTOR,
) -> UFloat:
    """Calculate the energy of a proton after passing through a foil.

    The uncertainties of the incident energy, the thickness and the stopping power are propagated
    linearly with the analytic derivatives of the range equation
    ∫ dE / (factor * S(E)) = areal density. This is unreliable if the proton almost stops in the foil.

    The result stays correlated with the inputs, so a foil stack can be calculated by using the exit
    energy as the incident energy of the next foil. Errors that share the same ufloat object are
    correlated: by default this is the stopping power error of all foils and materials. For independent
    errors pass separate objects, e.g. one `ufloat(1.0, 0.05)` per material.

    Args:
        material: Element symbol, e.g. 'Al' or 'Cu', see `available_materials`.
        incident_energy_MeV: Incident energy [MeV].
        thickness_um: Foil thickness [µm].
        density_g_cm3: Foil density [g/cm³]. Defaults to the density used by SRIM.
        stopping_power_factor: Factor applied to the stopping power, its uncertainty is the relative
            uncertainty of the stopping power. Defaults to 1.00 +/- 0.05.

    Returns:
        Exit energy [MeV] with uncertainty. It is 0 +/- 0 if the proton stops in the foil.
    """
    density = get_material_density(material) if density_g_cm3 is None else density_g_cm3
    stopping_power = load_stopping_power(material)

    e_in, thickness, factor = (float(nominal_value(x)) for x in (incident_energy_MeV, thickness_um, stopping_power_factor))
    if e_in <= 0 or thickness < 0 or factor <= 0 or density <= 0:
        raise ValueError("Energy, density and stopping power factor must be positive, thickness must not be negative.")

    density_per_um = density * 1e-4 * 1e3  # areal density per thickness, mg/cm² per µm
    e_out = _exit_energy(e_in, thickness * density_per_um, factor, stopping_power)
    if e_out <= 0:
        return ufloat(0.0, 0.0)

    s_in, s_out = interpolate_srim_data(stopping_power)([e_in, e_out])  # MeV/(mg/cm²)
    dE_dEin = s_out / s_in
    dE_dthickness = -factor * s_out * density_per_um
    dE_dfactor = -s_out * thickness * density_per_um

    # linear combination of the inputs (deviations from their nominal values) to keep the correlations
    result = (
        e_out
        + dE_dEin * (incident_energy_MeV - e_in)
        + dE_dthickness * (thickness_um - thickness)
        + dE_dfactor * (stopping_power_factor - factor)
    )
    return result if isinstance(result, UFloat) else ufloat(result, 0.0)
