# -*- coding: utf-8 -*-
#
# @Author: 孙士杰 <static_ssj@outlook.com>
# @Date: 2026-12-25 17:25:39 +08:00
# @Description: 开普勒优化算法（KOA）核心实现，对应 Abdel-Basset 等人 2023 年论文数学模型
# Copyright (c) 2026 孙士杰. Licensed under the MIT License.
#

"""Core implementation of the Kepler Optimization Algorithm (KOA).

Reference:
    Abdel-Basset, M., Mohamed, R., Azeem, S. A. A., Jameel, M., & Abouhawwash, M. (2023).
    Kepler optimization algorithm: A new metaheuristic algorithm inspired by Kepler's
    laws of planetary motion. Knowledge-Based Systems, 268, 110454.
    DOI: 10.1016/j.knosys.2023.110454
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Union

import numpy as np

ObjectiveFunc = Callable[[np.ndarray], float]
BoundLike = Union[float, int, Sequence[float], np.ndarray]

_EPS = float(np.finfo(np.float64).eps)


@dataclass(frozen=True)
class KOAConfig:
    """Configuration parameters for the Kepler Optimization Algorithm."""

    pop_size: int = 25
    max_evals: int = 20000
    tc: float = 3.0
    m0: float = 0.1
    lambda_decay: float = 15.0
    maximize: bool = False
    seed: Optional[int] = None

    def validate(self) -> None:
        if self.pop_size < 2:
            raise ValueError(f"pop_size must be >= 2, got {self.pop_size}")
        if self.max_evals < 1:
            raise ValueError(f"max_evals must be >= 1, got {self.max_evals}")
        if self.tc <= 0:
            raise ValueError(f"tc must be > 0, got {self.tc}")
        if self.m0 <= 0:
            raise ValueError(f"m0 must be > 0, got {self.m0}")
        if self.lambda_decay < 0:
            raise ValueError(f"lambda_decay must be >= 0, got {self.lambda_decay}")


@dataclass
class KOAResult:
    """Optimization result returned by KeplerOptimizer."""

    best_score: float
    best_position: np.ndarray
    convergence_curve: np.ndarray
    n_evals: int
    elapsed_seconds: float


def _as_bound_vector(bound: BoundLike, dim: int, name: str) -> np.ndarray:
    arr = np.asarray(bound, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(dim, float(arr), dtype=np.float64)
    if arr.ndim == 1 and arr.shape[0] == dim:
        return arr.copy()
    raise ValueError(f"{name} must be a scalar or 1D array of length {dim}, got shape {arr.shape}")


def _normalize01(values: np.ndarray) -> np.ndarray:
    """Min-max normalize values to [0, 1] safely without dividing by zero."""
    v_min = float(np.min(values))
    v_max = float(np.max(values))
    denom = v_max - v_min
    if denom == 0.0:
        return np.zeros_like(values, dtype=np.float64)
    return (values - v_min) / denom


def initialize_population(
    pop_size: int,
    dim: int,
    lb: np.ndarray,
    ub: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Uniformly initialize planet positions within [lb, ub]."""
    return lb + rng.random((pop_size, dim)) * (ub - lb)


class KeplerOptimizer:
    """Kepler Optimization Algorithm (KOA) single-objective optimizer."""

    def __init__(self, config: Optional[KOAConfig] = None) -> None:
        self.config = config if config is not None else KOAConfig()
        self.config.validate()

    def optimize(
        self,
        objective: ObjectiveFunc,
        dim: int,
        lb: BoundLike,
        ub: BoundLike,
    ) -> KOAResult:
        """Run KOA optimization on the given objective function.

        Args:
            objective: Callable taking a 1D numpy array of shape (dim,) and returning a scalar float.
            dim: Search space dimensionality.
            lb: Lower bound (scalar or sequence of length dim).
            ub: Upper bound (scalar or sequence of length dim).

        Returns:
            KOAResult containing the best score, best position, and convergence history.
        """
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")

        lb_vec = _as_bound_vector(lb, dim, "lb")
        ub_vec = _as_bound_vector(ub, dim, "ub")
        if np.any(lb_vec >= ub_vec):
            raise ValueError("Every element of lb must be strictly less than ub")

        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        sign = -1.0 if cfg.maximize else 1.0

        def eval_internal(x: np.ndarray) -> float:
            return sign * float(objective(x))

        t_start = time.perf_counter()

        pop_size = cfg.pop_size
        max_evals = cfg.max_evals
        period = max_evals / cfg.tc

        # Step 1: Initialize orbital parameters and planet positions
        orbital = rng.random(pop_size)                       # Eq. (4) orbital eccentricity e
        orbital_period = np.abs(rng.standard_normal(pop_size))  # Eq. (5) orbital period T
        positions = initialize_population(pop_size, dim, lb_vec, ub_vec, rng)

        fitness = np.full(pop_size, np.inf, dtype=np.float64)
        sun_score = math.inf
        sun_pos = np.zeros(dim, dtype=np.float64)
        convergence_curve = np.empty(max_evals, dtype=np.float64)

        # Evaluate initial population within the evaluation budget
        t = 0
        for i in range(pop_size):
            if t >= max_evals:
                break
            fit_val = eval_internal(positions[i])
            fitness[i] = fit_val
            if fit_val < sun_score:
                sun_score = fit_val
                sun_pos = positions[i].copy()
            convergence_curve[t] = sun_score
            t += 1

        # Main optimization loop
        while t < max_evals:
            worst_fitness = float(np.max(fitness))                   # Eq. (11)
            mu = cfg.m0 * math.exp(-cfg.lambda_decay * (t / max_evals))  # Eq. (12)

            # Euclidean distances between planets and the Sun, Eq. (7)
            distances = np.linalg.norm(positions - sun_pos, axis=1)

            # Masses of Sun and planets, Eq. (8) & Eq. (9)
            fit_diff = fitness - worst_fitness
            fit_sum = float(np.sum(fit_diff))
            if fit_sum == 0.0:
                mass_sun = np.zeros(pop_size, dtype=np.float64)
                mass_planet = np.zeros(pop_size, dtype=np.float64)
            else:
                mass_sun = rng.random(pop_size) * (sun_score - worst_fitness) / fit_sum
                mass_planet = fit_diff / fit_sum

            # Step 2: Gravitational force, Eq. (6) & Eq. (24)
            r_norm = _normalize01(distances)
            ms_norm = _normalize01(mass_sun)
            m_norm = _normalize01(mass_planet)
            fg = (
                orbital * mu * ((ms_norm * m_norm) / (r_norm * r_norm + _EPS))
                + rng.random(pop_size)
            )

            # Semimajor axis of elliptical orbit, Eq. (23)
            a1 = rng.random(pop_size) * np.cbrt(
                (orbital_period ** 2) * (mu * (mass_sun + mass_planet) / (4.0 * math.pi ** 2))
            )

            # Update each planet
            for i in range(pop_size):
                if t >= max_evals:
                    break

                # Cyclic controlling parameter a2 in [-2, -1], Eq. (29)
                a2 = -1.0 - ((t % period) / period)
                # Linearly decreasing factor n in [-2, 1], Eq. (28)
                n_factor = (a2 - 1.0) * rng.random() + 1.0

                idx_a = int(rng.integers(0, pop_size))
                idx_b = int(rng.integers(0, pop_size))
                rd = rng.random(dim)
                r_scalar = rng.random()
                u1 = (rd < r_scalar).astype(np.float64)              # Eq. (21)
                old_pos = positions[i].copy()

                if rng.random() < rng.random():
                    # Step 6: Updating distance with the Sun, Eq. (26)-(27)
                    exponent = float(np.clip(n_factor * rng.standard_normal(), -500.0, 500.0))
                    h = 1.0 / math.exp(exponent)
                    xm = (positions[idx_b] + sun_pos + positions[i]) / 3.0
                    new_pos = positions[i] * u1 + (xm + h * (xm - positions[idx_a])) * (1.0 - u1)
                else:
                    # Step 3: Calculating orbital velocity, Eq. (13)-(22)
                    direction = 1.0 if rng.random() < 0.5 else -1.0  # Eq. (18)
                    l_scalar = math.sqrt(
                        mu
                        * (mass_sun[i] + mass_planet[i])
                        * abs((2.0 / (distances[i] + _EPS)) - (1.0 / (a1[i] + _EPS)))
                    )  # Eq. (15)
                    u_vec = (rd > rng.random(dim)).astype(np.float64)

                    if r_norm[i] < 0.5:                              # Eq. (13a)
                        m_scale = rng.random() * (1.0 - r_scalar) + r_scalar  # Eq. (16)
                        l_vec = l_scalar * m_scale * u_vec           # Eq. (14)
                        mv_vec = rng.random() * (1.0 - rd) + rd      # Eq. (20)
                        l1_vec = l_scalar * mv_vec * (1.0 - u_vec)   # Eq. (19)
                        velocity = (
                            l_vec * (2.0 * rng.random() * positions[i] - positions[idx_a])
                            + l1_vec * (positions[idx_b] - positions[idx_a])
                            + (1.0 - r_norm[i]) * direction * u1 * rng.random(dim) * (ub_vec - lb_vec)
                        )
                    else:                                            # Eq. (13b)
                        u2 = 1.0 if rng.random() > rng.random() else 0.0      # Eq. (22)
                        velocity = (
                            rng.random() * l_scalar * (positions[idx_a] - positions[i])
                            + (1.0 - r_norm[i])
                            * direction
                            * u2
                            * rng.random(dim)
                            * (rng.random() * ub_vec - lb_vec)
                        )

                    # Step 4: Escaping from local optimum, Eq. (18)
                    direction = 1.0 if rng.random() < 0.5 else -1.0

                    # Step 5: Updating planet position, Eq. (25)
                    new_pos = (
                        (positions[i] + velocity * direction)
                        + (fg[i] + abs(rng.standard_normal())) * u_vec * (sun_pos - positions[i])
                    )

                # Boundary handling: random re-initialization or clamping
                if rng.random() < rng.random():
                    oob = (new_pos > ub_vec) | (new_pos < lb_vec)
                    if np.any(oob):
                        new_pos[oob] = lb_vec[oob] + rng.random(int(np.sum(oob))) * (
                            ub_vec[oob] - lb_vec[oob]
                        )
                else:
                    new_pos = np.clip(new_pos, lb_vec, ub_vec)

                # Step 7: Fitness evaluation & elitism, Eq. (30)
                new_fit = eval_internal(new_pos)
                if new_fit < fitness[i]:
                    fitness[i] = new_fit
                    positions[i] = new_pos
                    if new_fit < sun_score:
                        sun_score = new_fit
                        sun_pos = new_pos.copy()
                else:
                    positions[i] = old_pos

                convergence_curve[t] = sun_score
                t += 1

        elapsed = time.perf_counter() - t_start
        return KOAResult(
            best_score=sign * sun_score,
            best_position=sun_pos,
            convergence_curve=sign * convergence_curve[:t],
            n_evals=t,
            elapsed_seconds=elapsed,
        )


def optimize_koa(
    objective: ObjectiveFunc,
    dim: int,
    lb: BoundLike,
    ub: BoundLike,
    *,
    pop_size: int = 25,
    max_evals: int = 20000,
    tc: float = 3.0,
    m0: float = 0.1,
    lambda_decay: float = 15.0,
    maximize: bool = False,
    seed: Optional[int] = None,
) -> KOAResult:
    """Convenience functional wrapper around KeplerOptimizer."""
    config = KOAConfig(
        pop_size=pop_size,
        max_evals=max_evals,
        tc=tc,
        m0=m0,
        lambda_decay=lambda_decay,
        maximize=maximize,
        seed=seed,
    )
    return KeplerOptimizer(config).optimize(objective=objective, dim=dim, lb=lb, ub=ub)
