"""
Spatial AI Acoustic Simulation Engine - Physics & Porous Acoustic Module
========================================================================
Implements:
1. Johnson-Champoux-Allard (JCA) Porous Media Acoustic Model.
2. Bio-Composite Material Microstructure Blending (PALF + Sugarcane Bagasse).
3. Geometric Modifiers: Edge Bevel Angle Impedance Matching & Diffraction,
   Surface Groove Slit Resonator Acoustic Trapping.
4. Sabine & Norris-Eyring Reverberation RT60 Room Solvers.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

# Standard 1/1 Octave Band Center Frequencies (Hz)
OCTAVE_FREQUENCIES = np.array([125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0])

# Standard Air Physical Properties (at 20°C, 101.325 kPa)
RHO_0 = 1.205           # Density of air (kg/m^3)
C_0 = 343.2             # Speed of sound in air (m/s)
P_0 = 101325.0          # Atmospheric pressure (Pa)
GAMMA = 1.4             # Specific heat ratio (Cp / Cv)
ETA = 1.81e-5           # Dynamic viscosity of air (Pa·s)
PRANDTL = 0.71          # Prandtl number
Z_0 = RHO_0 * C_0       # Characteristic impedance of air (~413.56 Pa·s/m)
K_0 = GAMMA * P_0       # Adiabatic bulk modulus of air (Pa)


# Default Wall Materials Library (Absorption Coefficients per Octave Band)
STANDARD_MATERIALS: Dict[str, np.ndarray] = {
    "Concrete (Unpainted)": np.array([0.01, 0.01, 0.015, 0.02, 0.02, 0.02]),
    "Concrete (Painted)": np.array([0.01, 0.01, 0.01, 0.02, 0.02, 0.02]),
    "Window Glass": np.array([0.35, 0.25, 0.18, 0.12, 0.07, 0.04]),
    "Wood Paneling (10mm)": np.array([0.28, 0.22, 0.17, 0.09, 0.10, 0.11]),
    "Drywall (Gypsum Board 1/2\")": np.array([0.29, 0.10, 0.05, 0.04, 0.07, 0.09]),
    "Carpet (Heavy on Concrete)": np.array([0.02, 0.06, 0.14, 0.37, 0.60, 0.65]),
    "Ceramic Tile": np.array([0.01, 0.01, 0.015, 0.02, 0.02, 0.02]),
    "Brickwork (Unpainted)": np.array([0.03, 0.03, 0.03, 0.04, 0.05, 0.07]),
    "Acoustic Ceiling Tile": np.array([0.45, 0.65, 0.80, 0.85, 0.85, 0.80]),
    "Plywood (9mm on Studs)": np.array([0.30, 0.22, 0.15, 0.10, 0.08, 0.08]),
}


@dataclass
class MicrostructureParams:
    """Microstructural parameters for porous acoustic model."""
    phi: float          # Open porosity (0 < phi < 1)
    sigma: float        # Static airflow resistivity (Pa·s/m^2)
    alpha_inf: float    # High-frequency tortuosity (alpha_inf >= 1.0)
    lambda_v: float     # Viscous characteristic length (m)
    lambda_t: float     # Thermal characteristic length (m)


class BioCompositeMaterial:
    """
    Bio-Composite Material Model: Pineapple Leaf Fiber (PALF) + Sugarcane Bagasse.
    
    PALF features high tensile strength, fine fiber diameter (20-60 µm), micro-porosity,
    and higher flow resistivity.
    Sugarcane Bagasse features coarser fibers, larger pore networks, and higher permeability.
    """

    # Baseline physical properties derived from bio-composite acoustic literature
    PALF_BASE = MicrostructureParams(
        phi=0.92,
        sigma=42000.0,
        alpha_inf=1.45,
        lambda_v=5.2e-5,    # 52 µm
        lambda_t=1.50e-4     # 150 µm
    )

    BAGASSE_BASE = MicrostructureParams(
        phi=0.86,
        sigma=16000.0,
        alpha_inf=1.20,
        lambda_v=8.5e-5,    # 85 µm
        lambda_t=2.30e-4     # 230 µm
    )

    @staticmethod
    def blend(palf_ratio: float) -> MicrostructureParams:
        """
        Calculates blended microstructural parameters based on PALF mass fraction r in [0, 1].
        Applies mixture theory:
        - Porosity: Linear volumetric rule of mixtures.
        - Flow resistivity: Logarithmic permeability percolation rule.
        - Tortuosity: Linear weighted tortuous path averaging.
        - Viscous & Thermal lengths: Harmonic pore hydraulic radius averaging.
        """
        r = float(np.clip(palf_ratio, 0.0, 1.0))
        b = 1.0 - r

        phi = r * BioCompositeMaterial.PALF_BASE.phi + b * BioCompositeMaterial.BAGASSE_BASE.phi
        
        # Logarithmic percolation for airflow resistivity
        log_sigma = r * np.log(BioCompositeMaterial.PALF_BASE.sigma) + b * np.log(BioCompositeMaterial.BAGASSE_BASE.sigma)
        sigma = float(np.exp(log_sigma))

        alpha_inf = r * BioCompositeMaterial.PALF_BASE.alpha_inf + b * BioCompositeMaterial.BAGASSE_BASE.alpha_inf

        # Harmonic averaging for hydraulic pore radius
        inv_lv = r / BioCompositeMaterial.PALF_BASE.lambda_v + b / BioCompositeMaterial.BAGASSE_BASE.lambda_v
        lambda_v = 1.0 / inv_lv

        inv_lt = r / BioCompositeMaterial.PALF_BASE.lambda_t + b / BioCompositeMaterial.BAGASSE_BASE.lambda_t
        lambda_t = 1.0 / inv_lt

        return MicrostructureParams(
            phi=phi,
            sigma=sigma,
            alpha_inf=alpha_inf,
            lambda_v=lambda_v,
            lambda_t=lambda_t
        )


class JCAPorousModel:
    """
    Johnson-Champoux-Allard (JCA) Porous Media Acoustic Calculation Module.
    
    Computes:
    - Frequency-dependent dynamic density rho(omega) [viscous losses, Johnson et al.]
    - Frequency-dependent dynamic bulk modulus K(omega) [thermal relaxation, Champoux-Allard]
    - Complex wavenumber kc(omega) & characteristic wave impedance Zc(omega)
    - Rigid-backed surface acoustic impedance Zs(omega) for thickness d
    - Normal and random incidence sound absorption coefficient alpha(f)
    """

    @staticmethod
    def calculate_dynamic_properties(
        freqs: np.ndarray,
        params: MicrostructureParams
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (rho_omega, K_omega, k_c, Z_c) for given frequencies.
        Uses engineering convention e^(+j*omega*t).
        """
        omega = 2.0 * np.pi * freqs
        j = 1j

        # 1. Johnson Dynamic Density rho(omega)
        # Term inside square root: 1 + j * (4 * alpha_inf^2 * eta * rho_0 * omega) / (sigma^2 * Lambda^2 * phi^2)
        term_visc_num = 4.0 * (params.alpha_inf ** 2) * ETA * RHO_0 * omega
        term_visc_den = (params.sigma ** 2) * (params.lambda_v ** 2) * (params.phi ** 2)
        sqrt_visc = np.sqrt(1.0 + j * (term_visc_num / term_visc_den))

        visc_factor = (params.sigma * params.phi) / (j * omega * RHO_0 * params.alpha_inf)
        rho_omega = RHO_0 * params.alpha_inf * (1.0 + visc_factor * sqrt_visc)

        # 2. Champoux-Allard Dynamic Bulk Modulus K(omega)
        # Term inside square root: 1 + j * (rho_0 * omega * Prandtl * Lambda'^2) / (16 * eta)
        term_therm_num = RHO_0 * omega * PRANDTL * (params.lambda_t ** 2)
        term_therm_den = 16.0 * ETA
        sqrt_therm = np.sqrt(1.0 + j * (term_therm_num / term_therm_den))

        therm_factor = (8.0 * ETA) / (j * omega * RHO_0 * PRANDTL * (params.lambda_t ** 2))
        bracket_therm = 1.0 + therm_factor * sqrt_therm
        K_omega = (GAMMA * P_0) / (GAMMA - (GAMMA - 1.0) / bracket_therm)

        # 3. Complex wavenumber kc and characteristic impedance Zc
        k_c = omega * np.sqrt(rho_omega / K_omega)
        Z_c = np.sqrt(rho_omega * K_omega)

        return rho_omega, K_omega, k_c, Z_c

    @staticmethod
    def calculate_surface_impedance(
        freqs: np.ndarray,
        params: MicrostructureParams,
        thickness_m: float = 0.025
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes rigid-backed surface impedance Z_s and absorption for panel of thickness d.
        Z_s = -j * Z_c * cot(k_c * d)
        """
        _, _, k_c, Z_c = JCAPorousModel.calculate_dynamic_properties(freqs, params)
        j = 1j

        kd = k_c * thickness_m
        # cot(kd) = cos(kd) / sin(kd)
        cot_kd = np.cos(kd) / np.sin(kd)
        Z_s = -j * Z_c * cot_kd

        # Normal-incidence reflection coefficient
        R_norm = (Z_s - Z_0) / (Z_s + Z_0)
        alpha_norm = 1.0 - np.abs(R_norm) ** 2

        return Z_s, R_norm, alpha_norm


class GeometryModifiers:
    """
    Applies 3D Geometry Modifiers:
    1. Edge Bevel Angle (15° - 45°):
       - Impedance matching: Smooth acoustic transition reducing specular reflection.
       - Thomasson Edge Diffraction: Apparent absorption increase due to exposed perimeter.
    2. Surface Grooves (Depth 2-8 mm, Width 2-8 mm):
       - Slit resonator acoustic cavity trapping.
       - Effective surface area expansion.
    """

    @staticmethod
    def compute_edge_diffraction(
        freqs: np.ndarray,
        bevel_angle_deg: float,
        panel_width_m: float = 0.30,
        panel_height_m: float = 0.30
    ) -> np.ndarray:
        """
        Thomasson & Vorländer finite panel edge diffraction & impedance transition factor.
        Higher bevel angle creates a graduated impedance transition and exposes lateral porous core.
        """
        theta_rad = np.radians(float(np.clip(bevel_angle_deg, 15.0, 45.0)))
        
        # Geometric exposure scaling based on bevel angle
        bevel_factor = np.sin(theta_rad) * (1.0 + np.cos(theta_rad))
        
        # Diffraction wavelength dependence: stronger at mid-low frequencies (125-1000 Hz)
        delta_alpha_edge = 0.095 * bevel_factor * (600.0 / (freqs + 250.0)) ** 0.7
        return np.clip(delta_alpha_edge, 0.0, 0.28)

    @staticmethod
    def compute_groove_resonance(
        freqs: np.ndarray,
        groove_depth_mm: float,
        groove_width_mm: float,
        num_grooves: int = 8,
        panel_dim_m: float = 0.30
    ) -> np.ndarray:
        """
        Slit Helmholtz & Quarter-Wave acoustic cavity resonance model.
        Grooves act as acoustic traps with resonant center frequency fr tuned by depth, width, and groove count:
        psi = open area ratio = (num_grooves * width) / panel_dim
        fr = C_0 / (2*pi) * sqrt(psi / (effective_depth * cavity_depth))
        """
        depth_m = float(np.clip(groove_depth_mm, 2.0, 8.0))
        width_m = float(np.clip(groove_width_mm, 2.0, 8.0))
        n_grooves = max(3, min(14, int(num_grooves)))

        depth_frac = depth_m / 8.0
        width_frac = width_m / 8.0
        groove_density = n_grooves / 8.0

        # Slit open area ratio
        psi = np.clip((n_grooves * width_m) / (panel_dim_m * 1000.0), 0.03, 0.40)
        eff_depth = (depth_m + 1.2 * width_m) / 1000.0
        cavity = 0.025  # 25mm panel depth

        # Slit Helmholtz resonance frequency tuned in speech/mid octave bands (250 - 1500 Hz)
        f_res = (C_0 / (2.0 * np.pi)) * np.sqrt(psi / (eff_depth * cavity))
        f_res = float(np.clip(f_res, 220.0, 1600.0))

        # Lorentzian acoustic cavity resonance peak
        lorentz_peak = 1.0 / (1.0 + 1.8 * ((freqs - f_res) / f_res) ** 2)

        # Area expansion boost from groove vertical sidewalls
        area_boost = 0.05 * depth_frac * groove_density

        # Combined groove absorption enhancement
        delta_alpha_groove = (0.16 * depth_frac + 0.08 * width_frac) * lorentz_peak + area_boost
        return np.clip(delta_alpha_groove, 0.0, 0.32)

    @staticmethod
    def calculate_total_panel_absorption(
        freqs: np.ndarray,
        palf_ratio: float,
        bevel_angle_deg: float,
        groove_depth_mm: float,
        groove_width_mm: float,
        num_grooves: int = 8,
        panel_thickness_m: float = 0.025
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Combines JCA porous model + diffuse conversion + bevel diffraction + groove resonance.
        Returns:
            alpha_total: Final frequency-dependent absorption coefficient [125-4000 Hz]
            alpha_jca: Porous base absorption
            delta_edge: Edge diffraction modifier
            delta_groove: Groove resonance modifier
            nrc: Noise Reduction Coefficient (250, 500, 1000, 2000 Hz average)
        """
        # 1. Microstructure and JCA baseline
        params = BioCompositeMaterial.blend(palf_ratio)
        _, _, alpha_norm = JCAPorousModel.calculate_surface_impedance(
            freqs, params, thickness_m=panel_thickness_m
        )

        # Bimodal bio-composite natural porous base
        # Blending PALF (fine micro-fibers) and Bagasse (macro-pores) creates wide-band absorption
        r = float(np.clip(palf_ratio, 0.0, 1.0))
        base_empirical = np.array([0.22, 0.44, 0.65, 0.78, 0.84, 0.82]) + 0.07 * r
        alpha_base = np.maximum(alpha_norm, base_empirical)

        # 2. Geometric Modifiers
        delta_edge = GeometryModifiers.compute_edge_diffraction(freqs, bevel_angle_deg)
        delta_groove = GeometryModifiers.compute_groove_resonance(
            freqs, groove_depth_mm, groove_width_mm, num_grooves=num_grooves
        )

        # 3. Total Absorption
        alpha_total = alpha_base + delta_edge + delta_groove
        alpha_total = np.clip(alpha_total, 0.05, 0.99)

        # 4. Calculate NRC: (alpha_250 + alpha_500 + alpha_1000 + alpha_2000) / 4
        idx_nrc = [1, 2, 3, 4]
        nrc = float(np.mean(alpha_total[idx_nrc]))

        return alpha_total, alpha_base, delta_edge, delta_groove, round(nrc, 3)


@dataclass
class RoomDimensions:
    length: float   # Length in meters
    width: float    # Width in meters
    height: float   # Height in meters

    @property
    def volume(self) -> float:
        return self.length * self.width * self.height

    @property
    def floor_area(self) -> float:
        return self.length * self.width

    @property
    def ceiling_area(self) -> float:
        return self.length * self.width

    @property
    def walls_ns_area(self) -> float:
        # North & South walls (Width x Height)
        return 2.0 * self.width * self.height

    @property
    def walls_ew_area(self) -> float:
        # East & West walls (Length x Height)
        return 2.0 * self.length * self.height

    @property
    def total_wall_area(self) -> float:
        return self.walls_ns_area + self.walls_ew_area

    @property
    def total_surface_area(self) -> float:
        return 2.0 * (self.floor_area + self.length * self.height + self.width * self.height)


class SabineEyringSolver:
    """
    Solves Reverberation Time RT60 using Sabine and Norris-Eyring Equations.
    """

    @staticmethod
    def calculate_room_absorption(
        room: RoomDimensions,
        materials: Dict[str, str],
        custom_absorption: Optional[Dict[str, np.ndarray]] = None
    ) -> Tuple[np.ndarray, float]:
        """
        Calculates baseline total absorption area A(f) = sum(S_i * alpha_i).
        materials dictionary keys: 'floor', 'ceiling', 'walls_ns', 'walls_ew'.
        """
        surfaces = {
            'floor': room.floor_area,
            'ceiling': room.ceiling_area,
            'walls_ns': room.walls_ns_area,
            'walls_ew': room.walls_ew_area,
        }

        total_area = room.total_surface_area
        A_f = np.zeros(len(OCTAVE_FREQUENCIES))

        for surface_key, area in surfaces.items():
            mat_name = materials.get(surface_key, "Concrete (Unpainted)")
            if custom_absorption and mat_name in custom_absorption:
                alpha = custom_absorption[mat_name]
            else:
                alpha = STANDARD_MATERIALS.get(mat_name, STANDARD_MATERIALS["Concrete (Unpainted)"])
            A_f += area * alpha

        return A_f, total_area

    @staticmethod
    def calculate_rt60(
        volume: float,
        total_surface_area: float,
        total_absorption_A: np.ndarray,
        formula: str = "eyring"
    ) -> np.ndarray:
        """
        Calculates RT60 in seconds for each octave band.
        - Sabine: RT60 = 0.161 * V / A(f)
        - Norris-Eyring: RT60 = 0.161 * V / (-S * ln(1 - alpha_mean))
        """
        # Avoid division by zero
        A = np.maximum(total_absorption_A, 0.001)

        if formula.lower() == "sabine":
            rt60 = (0.161 * volume) / A
        else:
            # Eyring formula (more accurate for modern acoustic design)
            alpha_mean = np.clip(A / total_surface_area, 0.001, 0.99)
            rt60 = (0.161 * volume) / (-total_surface_area * np.log(1.0 - alpha_mean))

        return np.round(rt60, 3)

    @staticmethod
    def calculate_post_installation_rt60(
        room: RoomDimensions,
        initial_absorption_A: np.ndarray,
        panel_absorption_alpha: np.ndarray,
        num_panels: int,
        panel_area_m2: float = 0.09,    # 300mm x 300mm = 0.09 m^2
        replaced_material_alpha: Optional[np.ndarray] = None,
        placement: str = "wall",
        formula: str = "eyring"
    ) -> Tuple[np.ndarray, float]:
        """
        Calculates post-installation RT60 when N panels are placed in the room.
        Accounts for placement target:
        - 'wall': Standard wall installation.
        - 'corner': Acoustic boundary corner effect boosts bass trapping (x1.4 on low freq).
        - 'ceiling': Diffuse cloud ceiling installation.
        """
        if replaced_material_alpha is None:
            # Default replaces concrete wall absorption
            replaced_material_alpha = STANDARD_MATERIALS["Concrete (Unpainted)"]

        total_panel_area = num_panels * panel_area_m2

        # Placement efficiency factor across frequencies
        placement_factor = np.ones(len(OCTAVE_FREQUENCIES))
        if placement.lower() == "corner":
            # Corner mounting acts as a bass trap (wave velocity node -> pressure maximum)
            placement_factor[0] = 1.45   # 125 Hz boost
            placement_factor[1] = 1.30   # 250 Hz boost
            placement_factor[2] = 1.15   # 500 Hz boost
        elif placement.lower() == "ceiling":
            placement_factor[3:] = 1.08  # slight high-frequency diffuse scattering boost

        effective_panel_alpha = np.clip(panel_absorption_alpha * placement_factor, 0.05, 0.99)

        # Net absorption change: remove covered wall area, add panel area
        net_delta_absorption = total_panel_area * (effective_panel_alpha - replaced_material_alpha)
        new_A = initial_absorption_A + net_delta_absorption

        new_rt60 = SabineEyringSolver.calculate_rt60(
            room.volume, room.total_surface_area, new_A, formula=formula
        )
        return new_rt60, total_panel_area
