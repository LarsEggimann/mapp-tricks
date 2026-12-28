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
from uncertainties import nominal_value, std_dev  # type: ignore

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
        raise ValueError(f"Energy {energy:.3f} MeV is above the stopping power data (max. {e_max:g} MeV). "
                         "Note that the energy uncertainty is added to the incident energy.")
    if energy <= E_MIN_MEV:
        return 0.0

    grid = np.linspace(E_MIN_MEV, energy, int(np.ceil((energy - E_MIN_MEV) / E_STEP_MEV)) + 1)
    s = factor * interpolate_srim_data(stopping_power)(grid)
    ranges = cumulative_trapezoid(1 / s, grid, initial=0.0)  # mg/cm²

    remaining_range = ranges[-1] - areal_density
    if remaining_range <= 0:
        return 0.0
    return float(np.interp(remaining_range, ranges, grid))


def get_exit_energy(
    material: str,
    incident_energy_MeV: UFloat | float,
    thickness_um: UFloat | float,
    density_g_cm3: float | None = None,
    stopping_power_factor: UFloat | float = ufloat(1.0, 0.05),
) -> UFloat:
    """Calculate the energy of a proton after passing through a foil.

    The uncertainties of the incident energy, the thickness and the stopping power are propagated
    with central finite differences and added in quadrature (assumed to be independent). This is a
    linear approximation, so it is unreliable if the proton almost stops in the foil.

    Args:
        material: Element symbol, e.g. 'Al' or 'Cu', see `available_materials`.
        incident_energy_MeV: Incident energy [MeV].
        thickness_um: Foil thickness [µm].
        density_g_cm3: Foil density [g/cm³]. Defaults to the density used by SRIM.
        stopping_power_factor: Factor applied to the stopping power, its uncertainty is the relative
            uncertainty of the stopping power. Defaults to 1.00 +/- 0.05.

    Returns:
        Exit energy [MeV] with uncertainty, the nominal value is 0 if the proton stops in the foil.
    """
    density = get_material_density(material) if density_g_cm3 is None else density_g_cm3
    stopping_power = load_stopping_power(material)

    inputs = (incident_energy_MeV, thickness_um, stopping_power_factor)
    nominal = [float(nominal_value(x)) for x in inputs]
    if nominal[0] <= 0 or nominal[1] < 0 or nominal[2] <= 0 or density <= 0:
        raise ValueError("Energy, density and stopping power factor must be positive, thickness must not be negative.")

    def solve(energy: float, thickness: float, factor: float) -> float:
        areal_density = thickness * 1e-4 * density * 1e3  # µm -> cm, g/cm³ -> mg/cm³
        return _exit_energy(energy, areal_density, factor, stopping_power)

    variance = 0.0
    for i, x in enumerate(inputs):
        sigma = std_dev(x)
        if sigma > 0:
            upper, lower = nominal.copy(), nominal.copy()
            upper[i] += sigma
            lower[i] -= sigma
            variance += ((solve(*upper) - solve(*lower)) / 2) ** 2

    return ufloat(solve(*nominal), np.sqrt(variance))
