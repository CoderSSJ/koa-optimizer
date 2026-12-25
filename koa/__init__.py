# -*- coding: utf-8 -*-
#
# @Author: 孙士杰 <static_ssj@outlook.com>
# @Date: 2026-12-25 17:25:39 +08:00
# @Description: KOA 优化算法包初始化入口，导出核心优化器、配置、结果及基准测试集
# Copyright (c) 2026 孙士杰. Licensed under the MIT License.
#

"""Kepler Optimization Algorithm (KOA) standalone Python package."""

from .benchmarks import BENCHMARKS, BenchmarkFunction, get_benchmark
from .optimizer import KOAConfig, KOAResult, KeplerOptimizer, optimize_koa
from .plotting import save_convergence_svg

__all__ = [
    "BENCHMARKS",
    "BenchmarkFunction",
    "KOAConfig",
    "KOAResult",
    "KeplerOptimizer",
    "get_benchmark",
    "optimize_koa",
    "save_convergence_svg",
]
