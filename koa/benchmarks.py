# -*- coding: utf-8 -*-
#
# @Author: 孙士杰 <static_ssj@outlook.com>
# @Date: 2026-12-25 17:25:39 +08:00
# @Description: 常用单目标连续优化基准测试函数集合（Sphere、Rastrigin、Zakharov 等）
# Copyright (c) 2026 孙士杰. Licensed under the MIT License.
#

"""Standard continuous single-objective benchmark functions for testing KOA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np


@dataclass(frozen=True)
class BenchmarkFunction:
    """Metadata and callable for a benchmark test function."""

    name: str
    func: Callable[[np.ndarray], float]
    lb: float
    ub: float
    default_dim: int
    global_optimum: float
    category: str


def sphere(x: np.ndarray) -> float:
    return float(np.sum(x * x))


def rastrigin(x: np.ndarray) -> float:
    dim = x.size
    return float(10.0 * dim + np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x)))


def zakharov(x: np.ndarray) -> float:
    idx = np.arange(1, x.size + 1, dtype=np.float64)
    term1 = float(np.sum(x * x))
    term2 = float(np.sum(0.5 * idx * x))
    return term1 + term2 ** 2 + term2 ** 4


def rosenbrock(x: np.ndarray) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1.0) ** 2))


def ackley(x: np.ndarray) -> float:
    dim = x.size
    term1 = -20.0 * np.exp(-0.2 * np.sqrt(np.sum(x * x) / dim))
    term2 = -np.exp(np.sum(np.cos(2.0 * np.pi * x)) / dim)
    return float(term1 + term2 + 20.0 + np.e)


def griewank(x: np.ndarray) -> float:
    idx = np.arange(1, x.size + 1, dtype=np.float64)
    sum_sq = float(np.sum(x * x)) / 4000.0
    prod_cos = float(np.prod(np.cos(x / np.sqrt(idx))))
    return sum_sq - prod_cos + 1.0


def schwefel(x: np.ndarray) -> float:
    dim = x.size
    return float(418.9829 * dim - np.sum(x * np.sin(np.sqrt(np.abs(x)))))


BENCHMARKS: Dict[str, BenchmarkFunction] = {
    "sphere": BenchmarkFunction(
        name="Sphere",
        func=sphere,
        lb=-100.0,
        ub=100.0,
        default_dim=10,
        global_optimum=0.0,
        category="Unimodal",
    ),
    "rastrigin": BenchmarkFunction(
        name="Rastrigin",
        func=rastrigin,
        lb=-5.12,
        ub=5.12,
        default_dim=10,
        global_optimum=0.0,
        category="Multimodal",
    ),
    "zakharov": BenchmarkFunction(
        name="Zakharov",
        func=zakharov,
        lb=-5.0,
        ub=10.0,
        default_dim=10,
        global_optimum=0.0,
        category="Unimodal",
    ),
    "rosenbrock": BenchmarkFunction(
        name="Rosenbrock",
        func=rosenbrock,
        lb=-30.0,
        ub=30.0,
        default_dim=10,
        global_optimum=0.0,
        category="Non-convex Valley",
    ),
    "ackley": BenchmarkFunction(
        name="Ackley",
        func=ackley,
        lb=-32.768,
        ub=32.768,
        default_dim=10,
        global_optimum=0.0,
        category="Multimodal",
    ),
    "griewank": BenchmarkFunction(
        name="Griewank",
        func=griewank,
        lb=-600.0,
        ub=600.0,
        default_dim=10,
        global_optimum=0.0,
        category="Multimodal",
    ),
    "schwefel": BenchmarkFunction(
        name="Schwefel",
        func=schwefel,
        lb=-500.0,
        ub=500.0,
        default_dim=10,
        global_optimum=0.0,
        category="Deceptive Multimodal",
    ),
}


def get_benchmark(key: str) -> BenchmarkFunction:
    """Lookup a benchmark function by case-insensitive key."""
    norm_key = key.strip().lower()
    if norm_key not in BENCHMARKS:
        available = ", ".join(sorted(BENCHMARKS.keys()))
        raise KeyError(f"Unknown benchmark '{key}'. Available: {available}")
    return BENCHMARKS[norm_key]
