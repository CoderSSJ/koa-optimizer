# -*- coding: utf-8 -*-
#
# @Author: 孙士杰 <static_ssj@outlook.com>
# @Date: 2026-12-25 17:25:39 +08:00
# @Description: KOA 优化器、基准函数与 SVG 绘图模块的单元测试
# Copyright (c) 2026 孙士杰. Licensed under the MIT License.
#

"""Unit tests for the standalone KOA Python implementation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from koa import KOAConfig, KeplerOptimizer, get_benchmark, optimize_koa, save_convergence_svg


class TestKeplerOptimizer(unittest.TestCase):
    def test_sphere_convergence_and_reproducibility(self) -> None:
        bench = get_benchmark("sphere")
        res1 = optimize_koa(
            bench.func, dim=10, lb=bench.lb, ub=bench.ub, pop_size=25, max_evals=10000, seed=7
        )
        res2 = optimize_koa(
            bench.func, dim=10, lb=bench.lb, ub=bench.ub, pop_size=25, max_evals=10000, seed=7
        )

        self.assertEqual(res1.n_evals, 10000)
        self.assertEqual(res1.convergence_curve.shape, (10000,))
        self.assertLess(res1.best_score, 1e-6)
        self.assertEqual(res1.best_score, res2.best_score)
        np.testing.assert_array_equal(res1.best_position, res2.best_position)
        # Convergence curve must be monotonically non-increasing for minimization
        self.assertTrue(np.all(np.diff(res1.convergence_curve) <= 1e-15))

    def test_rastrigin_and_zakharov_convergence(self) -> None:
        ras = get_benchmark("rastrigin")
        res_ras = optimize_koa(
            ras.func, dim=5, lb=ras.lb, ub=ras.ub, pop_size=30, max_evals=12000, seed=123
        )
        self.assertLess(res_ras.best_score, 1.0)

        zak = get_benchmark("zakharov")
        res_zak = optimize_koa(
            zak.func, dim=10, lb=zak.lb, ub=zak.ub, pop_size=25, max_evals=12000, seed=123
        )
        self.assertLess(res_zak.best_score, 1e-3)

    def test_vector_bounds_respected(self) -> None:
        lb = np.array([-2.0, 1.0, -5.0, 0.5])
        ub = np.array([2.0, 4.0, -1.0, 3.0])

        def shifted_quadratic(x: np.ndarray) -> float:
            target = np.array([0.0, 2.5, -3.0, 1.5])
            return float(np.sum((x - target) ** 2))

        res = optimize_koa(shifted_quadratic, dim=4, lb=lb, ub=ub, pop_size=20, max_evals=3000, seed=9)
        self.assertTrue(np.all(res.best_position >= lb))
        self.assertTrue(np.all(res.best_position <= ub))
        self.assertLess(res.best_score, 1e-4)

    def test_maximize_mode(self) -> None:
        def negative_parabola(x: np.ndarray) -> float:
            return float(10.0 - np.sum((x - 1.5) ** 2))

        res = optimize_koa(
            negative_parabola,
            dim=5,
            lb=-5.0,
            ub=5.0,
            pop_size=25,
            max_evals=5000,
            maximize=True,
            seed=21,
        )
        self.assertGreater(res.best_score, 9.99)
        self.assertTrue(np.all(np.diff(res.convergence_curve) >= -1e-15))

    def test_constant_objective_no_nan(self) -> None:
        res = optimize_koa(
            lambda x: 5.0, dim=4, lb=-10.0, ub=10.0, pop_size=10, max_evals=200, seed=1
        )
        self.assertEqual(res.best_score, 5.0)
        self.assertTrue(np.all(np.isfinite(res.best_position)))
        self.assertTrue(np.all(np.isfinite(res.convergence_curve)))

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            KeplerOptimizer(KOAConfig(pop_size=1))
        with self.assertRaises(ValueError):
            optimize_koa(lambda x: float(np.sum(x)), dim=3, lb=5.0, ub=5.0)

    def test_svg_plotting(self) -> None:
        res = optimize_koa(
            get_benchmark("sphere").func, dim=5, lb=-10, ub=10, pop_size=15, max_evals=500, seed=3
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            svg_file = save_convergence_svg(
                {"Sphere": res.convergence_curve}, Path(tmpdir) / "curve.svg"
            )
            content = svg_file.read_text(encoding="utf-8")
            self.assertIn("<svg", content)
            self.assertIn("<polyline", content)


if __name__ == "__main__":
    unittest.main()
