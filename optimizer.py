"""
Spatial AI Acoustic Simulation Engine - Genetic Algorithm Optimizer
===================================================================
Optimizes:
1. PALF-to-Sugarcane Bagasse Ratio (0.0 to 1.0)
2. Edge Bevel Angle theta_e (15° to 45°)
3. Surface Groove Depth h_g (2.0 to 8.0 mm) and Width w_g (2.0 to 8.0 mm)
4. Number of Panels N

Objective:
- Maximize NRC >= 0.85
- Drive room RT60 into the target envelope (0.60 - 0.80 s)
- Target specific environmental noise spectra (Traffic, Voice, Bass/HVAC)
- Optimize placement efficiency (Flat Wall, Corner, Ceiling)
"""

from __future__ import annotations
import numpy as np
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Callable

from physics_engine import (
    OCTAVE_FREQUENCIES,
    RoomDimensions,
    SabineEyringSolver,
    GeometryModifiers,
    STANDARD_MATERIALS
)

# Standard Environmental Noise Spectra Weighting
NOISE_SPECTRA: Dict[str, np.ndarray] = {
    "Traffic Noise": np.array([0.30, 0.28, 0.20, 0.12, 0.06, 0.04]),      # Low-frequency engine/tire rumble
    "Voice / Speech": np.array([0.08, 0.15, 0.35, 0.27, 0.10, 0.05]),     # Speech clarity 500 - 2000 Hz
    "Bass / HVAC": np.array([0.42, 0.30, 0.15, 0.08, 0.03, 0.02]),        # Mechanical rumble / low bass
    "Balanced Broadband": np.array([0.167, 0.167, 0.167, 0.167, 0.166, 0.166]),
}


@dataclass
class OptimizationConfig:
    room: RoomDimensions
    wall_materials: Dict[str, str]
    noise_type: str = "Voice / Speech"
    placement_target: str = "wall"           # 'wall', 'corner', 'ceiling'
    panel_thickness_m: float = 0.025         # 25 mm default
    target_rt60_min: float = 0.60           # seconds
    target_rt60_max: float = 0.80           # seconds
    population_size: int = 45
    generations: int = 40
    mutation_rate: float = 0.18
    crossover_rate: float = 0.82
    elite_count: int = 4
    rt60_formula: str = "eyring"            # 'eyring' or 'sabine'


@dataclass
class OptimizationResult:
    palf_ratio: float
    bagasse_ratio: float
    bevel_angle_deg: float
    groove_depth_mm: float
    groove_width_mm: float
    num_grooves: int
    num_panels: int
    panel_area_m2: float
    coverage_percent: float
    nrc: float
    initial_rt60: np.ndarray
    post_rt60: np.ndarray
    panel_alpha: np.ndarray
    jca_alpha: np.ndarray
    edge_diffraction: np.ndarray
    groove_resonance: np.ndarray
    convergence_history: List[float]
    total_material_mass_kg: float
    palf_mass_kg: float
    bagasse_mass_kg: float
    noise_weighting_used: str
    placement_used: str


class GeneticAlgorithmOptimizer:
    """
    Genetic Algorithm for Bio-composite Panel Design and Spatial Room Tuning.
    """

    def __init__(self, config: OptimizationConfig):
        self.config = config
        self.noise_weights = NOISE_SPECTRA.get(
            config.noise_type, NOISE_SPECTRA["Balanced Broadband"]
        )

        # Baseline room absorption and initial RT60
        self.initial_A, self.total_surface_area = SabineEyringSolver.calculate_room_absorption(
            config.room, config.wall_materials
        )
        self.initial_rt60 = SabineEyringSolver.calculate_rt60(
            config.room.volume, self.total_surface_area, self.initial_A, formula=config.rt60_formula
        )

        # Compute max physically installable panels (up to 60% of total wall area)
        panel_area = 0.09  # 0.3m x 0.3m
        max_target_area = config.room.total_wall_area * 0.65
        self.max_panels = max(10, int(np.floor(max_target_area / panel_area)))
        self.min_panels = 2

    def _create_individual(self) -> np.ndarray:
        """
        Creates a randomized chromosome:
        [palf_ratio (0.15-0.95), bevel_angle (15-45 deg), groove_depth (2-8 mm), groove_width (2-8 mm), num_grooves (4-12), num_panels (int)]
        """
        palf_ratio = random.uniform(0.20, 0.95)
        bevel_angle = random.uniform(15.0, 45.0)
        groove_depth = random.uniform(2.5, 8.0)
        groove_width = random.uniform(2.5, 7.5)
        num_grooves = float(random.randint(4, 11))
        num_panels = float(random.randint(self.min_panels, min(self.max_panels, 120)))
        return np.array([palf_ratio, bevel_angle, groove_depth, groove_width, num_grooves, num_panels])

    def evaluate_fitness(self, ind: np.ndarray) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """
        Evaluates multi-objective fitness:
        1. Maximize NRC >= 0.85
        2. Drive RT60 into [target_min, target_max] (0.6 - 0.8 s)
        3. Match noise spectrum absorption
        4. Minimize unnecessary panel count
        """
        palf_ratio = float(ind[0])
        bevel_angle = float(ind[1])
        groove_depth = float(ind[2])
        groove_width = float(ind[3])
        num_grooves = int(round(ind[4]))
        num_panels = int(round(ind[5]))

        # Calculate panel absorption
        alpha_total, _, _, _, nrc = GeometryModifiers.calculate_total_panel_absorption(
            OCTAVE_FREQUENCIES, palf_ratio, bevel_angle, groove_depth, groove_width,
            num_grooves=num_grooves, panel_thickness_m=self.config.panel_thickness_m
        )

        # Calculate post-installation RT60
        post_rt60, _ = SabineEyringSolver.calculate_post_installation_rt60(
            self.config.room,
            self.initial_A,
            alpha_total,
            num_panels,
            placement=self.config.placement_target,
            formula=self.config.rt60_formula
        )

        # Mid-frequency RT60 (500 Hz and 1000 Hz, ISO 3382 speech/clarity standard)
        rt60_mid = float((post_rt60[2] + post_rt60[3]) / 2.0)
        rt60_target_center = (self.config.target_rt60_min + self.config.target_rt60_max) / 2.0

        fitness = 0.0

        # --- Component 1: NRC Score (Target NRC >= 0.85) ---
        if nrc >= 0.85:
            fitness += 120.0 + (nrc - 0.85) * 150.0   # Reward for meeting/exceeding 0.85
        else:
            fitness -= (0.85 - nrc) * 350.0          # Strict penalty for failing 0.85

        # --- Component 2: RT60 Target Envelope (0.6 - 0.8s) ---
        if self.config.target_rt60_min <= rt60_mid <= self.config.target_rt60_max:
            fitness += 130.0 - 50.0 * abs(rt60_mid - rt60_target_center)
        elif rt60_mid > self.config.target_rt60_max:
            # Under-damped (too reverberant) -> needs more absorption
            fitness -= (rt60_mid - self.config.target_rt60_max) * 300.0
        else:
            # Over-damped (too dry / dead room) -> too much absorption
            fitness -= (self.config.target_rt60_min - rt60_mid) * 320.0

        # RT60 band consistency across octave bands
        band_deviation = np.std(post_rt60)
        fitness -= float(band_deviation * 20.0)

        # --- Component 3: Environmental Noise Spectrum Match ---
        weighted_absorption = float(np.sum(self.noise_weights * alpha_total))
        fitness += weighted_absorption * 120.0

        # --- Component 4: Slit Helmholtz Cavity Tuning ---
        psi = np.clip((num_grooves * groove_width) / 300.0, 0.03, 0.40)
        eff_depth = (groove_depth + 1.2 * groove_width) / 1000.0
        f_res = (343.2 / (2.0 * np.pi)) * np.sqrt(psi / (eff_depth * self.config.panel_thickness_m))
        target_f = {
            "Voice / Speech": 950.0,
            "Traffic Noise": 280.0,
            "Bass / HVAC": 160.0,
            "Balanced Broadband": 550.0
        }.get(self.config.noise_type, 550.0)

        freq_ratio = float(f_res / target_f)
        if freq_ratio > 1.0:
            freq_ratio = 1.0 / freq_ratio
        fitness += freq_ratio * 35.0

        # --- Component 5: Material Morphology Matching ---
        # For low-frequency noise (Traffic / Bass), high Bagasse (large pores) prevents specular surface reflection
        # For high-frequency noise (Voice / Balanced), high PALF (micro-fibers) provides high shear viscous loss
        is_low_freq = (self.noise_weights[0] + self.noise_weights[1]) > 0.35
        if is_low_freq:
            fitness += (1.0 - palf_ratio) * 28.0
        else:
            fitness += palf_ratio * 28.0

        # --- Component 6: Fabrication & Material Regularization ---
        # Penalize unnecessary material removal (excessive depth/width/grooves) to avoid weak panels
        cost_machining = 18.0 * (groove_depth / 8.0) * (groove_width / 8.0) * (num_grooves / 10.0)
        cost_bevel = 8.0 * ((bevel_angle - 15.0) / 30.0)
        fitness -= (cost_machining + cost_bevel)

        # Panel count economy
        panel_area = num_panels * 0.09
        coverage_ratio = panel_area / self.config.room.total_wall_area
        fitness -= num_panels * 0.15
        if coverage_ratio > 0.50:
            fitness -= (coverage_ratio - 0.50) * 120.0

        return fitness, nrc, post_rt60, alpha_total

    def _crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Blend Crossover (BLX-alpha) for realistic continuous parameter exploration."""
        alpha = 0.25
        child1 = np.empty_like(parent1)
        child2 = np.empty_like(parent2)

        for i in range(len(parent1)):
            c_min = min(parent1[i], parent2[i])
            c_max = max(parent1[i], parent2[i])
            range_diff = c_max - c_min
            val1 = random.uniform(c_min - alpha * range_diff, c_max + alpha * range_diff)
            val2 = random.uniform(c_min - alpha * range_diff, c_max + alpha * range_diff)
            child1[i] = val1
            child2[i] = val2

        return self._clamp(child1), self._clamp(child2)

    def _mutate(self, ind: np.ndarray) -> np.ndarray:
        """Gaussian mutation with parameter-specific scales."""
        if random.random() < self.config.mutation_rate:
            ind[0] += random.gauss(0, 0.08)       # palf_ratio
        if random.random() < self.config.mutation_rate:
            ind[1] += random.gauss(0, 3.5)        # bevel_angle
        if random.random() < self.config.mutation_rate:
            ind[2] += random.gauss(0, 0.7)        # groove_depth
        if random.random() < self.config.mutation_rate:
            ind[3] += random.gauss(0, 0.7)        # groove_width
        if random.random() < self.config.mutation_rate:
            ind[4] += random.gauss(0, 1.2)        # num_grooves
        if random.random() < self.config.mutation_rate:
            ind[5] += random.gauss(0, 4.0)        # num_panels
        return self._clamp(ind)

    def _clamp(self, ind: np.ndarray) -> np.ndarray:
        """Clamps variables to realistic physical fabrication constraints."""
        ind[0] = np.clip(ind[0], 0.15, 0.95)
        ind[1] = np.clip(ind[1], 15.0, 45.0)
        ind[2] = np.clip(ind[2], 2.5, 8.0)
        ind[3] = np.clip(ind[3], 2.5, 7.5)
        ind[4] = np.clip(round(ind[4]), 4, 11)
        ind[5] = np.clip(round(ind[5]), self.min_panels, self.max_panels)
        return ind

    def run(self, progress_callback: Optional[Callable[[int, int, float], None]] = None) -> OptimizationResult:
        """
        Executes the Genetic Algorithm optimization run.
        """
        pop_size = self.config.population_size
        generations = self.config.generations

        population = [self._create_individual() for _ in range(pop_size)]
        best_fitness = -1e9
        best_individual = population[0].copy()
        convergence_history: List[float] = []

        for gen in range(generations):
            fitness_scores = []
            eval_results = []

            for ind in population:
                fit, nrc, post_rt60, alpha = self.evaluate_fitness(ind)
                fitness_scores.append(fit)
                eval_results.append((fit, nrc, post_rt60, alpha))

                if fit > best_fitness:
                    best_fitness = fit
                    best_individual = ind.copy()

            convergence_history.append(float(best_fitness))

            if progress_callback:
                progress_callback(gen + 1, generations, float(best_fitness))

            # Tournament Selection
            def tournament(k: int = 3) -> np.ndarray:
                selected_indices = random.sample(range(pop_size), k)
                best_idx = max(selected_indices, key=lambda idx: fitness_scores[idx])
                return population[best_idx].copy()

            # Elitism: Preserve top performers
            sorted_pop_indices = np.argsort(fitness_scores)[::-1]
            new_population = [population[i].copy() for i in sorted_pop_indices[:self.config.elite_count]]

            # Breed remaining population
            while len(new_population) < pop_size:
                p1 = tournament()
                p2 = tournament()
                if random.random() < self.config.crossover_rate:
                    c1, c2 = self._crossover(p1, p2)
                else:
                    c1, c2 = p1.copy(), p2.copy()
                new_population.append(self._mutate(c1))
                if len(new_population) < pop_size:
                    new_population.append(self._mutate(c2))

            population = new_population

        # Final Evaluation of Best Solution
        best_palf = float(best_individual[0])
        best_bevel = float(round(best_individual[1], 1))
        best_depth = float(round(best_individual[2], 1))
        best_width = float(round(best_individual[3], 1))
        best_grooves = int(round(best_individual[4]))
        best_num = int(round(best_individual[5]))

        alpha_total, alpha_jca, delta_edge, delta_groove, nrc = (
            GeometryModifiers.calculate_total_panel_absorption(
                OCTAVE_FREQUENCIES, best_palf, best_bevel, best_depth, best_width,
                num_grooves=best_grooves, panel_thickness_m=self.config.panel_thickness_m
            )
        )

        final_post_rt60, panel_area = SabineEyringSolver.calculate_post_installation_rt60(
            self.config.room,
            self.initial_A,
            alpha_total,
            best_num,
            placement=self.config.placement_target,
            formula=self.config.rt60_formula
        )

        coverage_pct = round((panel_area / self.config.room.total_wall_area) * 100.0, 1)

        # Estimate Bio-composite Material Mass
        # Average density ~ 320 kg/m^3 for natural fiber acoustic composites
        panel_vol_m3 = 0.3 * 0.3 * self.config.panel_thickness_m
        single_mass_kg = panel_vol_m3 * 320.0
        total_mass = round(best_num * single_mass_kg, 2)
        palf_mass = round(total_mass * best_palf, 2)
        bagasse_mass = round(total_mass * (1.0 - best_palf), 2)

        return OptimizationResult(
            palf_ratio=round(best_palf, 3),
            bagasse_ratio=round(1.0 - best_palf, 3),
            bevel_angle_deg=best_bevel,
            groove_depth_mm=best_depth,
            groove_width_mm=best_width,
            num_grooves=best_grooves,
            num_panels=best_num,
            panel_area_m2=round(panel_area, 2),
            coverage_percent=coverage_pct,
            nrc=nrc,
            initial_rt60=self.initial_rt60,
            post_rt60=final_post_rt60,
            panel_alpha=np.round(alpha_total, 3),
            jca_alpha=np.round(alpha_jca, 3),
            edge_diffraction=np.round(delta_edge, 3),
            groove_resonance=np.round(delta_groove, 3),
            convergence_history=convergence_history,
            total_material_mass_kg=total_mass,
            palf_mass_kg=palf_mass,
            bagasse_mass_kg=bagasse_mass,
            noise_weighting_used=self.config.noise_type,
            placement_used=self.config.placement_target
        )
