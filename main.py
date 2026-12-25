#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# @Author: 孙士杰 <static_ssj@outlook.com>
# @Date: 2026-12-25 17:25:39 +08:00
# @Description: KOA 单目标优化命令行演示脚本，支持基准函数测试、多次独立运行统计与收敛曲线导出
# Copyright (c) 2026 孙士杰. Licensed under the MIT License.
#

"""Standalone CLI runner for the Kepler Optimization Algorithm (KOA)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np

from koa import BENCHMARKS, KOAConfig, KeplerOptimizer, get_benchmark, save_convergence_svg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Kepler Optimization Algorithm (KOA) on standard benchmark functions."
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="all",
        help=f"Benchmark name ({', '.join(sorted(BENCHMARKS.keys()))}) or 'all' (default: all).",
    )
    parser.add_argument("--dim", type=int, default=10, help="Problem dimension (default: 10).")
    parser.add_argument("--pop-size", type=int, default=25, help="Number of planets N (default: 25).")
    parser.add_argument(
        "--max-evals",
        type=int,
        default=15000,
        help="Maximum function evaluations per run (default: 15000).",
    )
    parser.add_argument("--runs", type=int, default=5, help="Number of independent runs (default: 5).")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for saving convergence SVG plots (default: outputs).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating SVG convergence plots.",
    )
    return parser.parse_args()


def run_benchmark_suite(args: argparse.Namespace) -> None:
    keys: List[str] = (
        list(BENCHMARKS.keys()) if args.benchmark.strip().lower() == "all" else [args.benchmark]
    )

    header = (
        f"{'Benchmark':<12} {'Dim':>4} {'Runs':>4} "
        f"{'Best':>13} {'Mean':>13} {'Std':>13} {'AvgTime(s)':>11}"
    )
    print("=" * len(header))
    print(f"Kepler Optimization Algorithm (KOA) | N={args.pop_size}, MaxEvals={args.max_evals}")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    mean_curves: Dict[str, np.ndarray] = {}

    for key in keys:
        bench = get_benchmark(key)
        scores = np.empty(args.runs, dtype=np.float64)
        times = np.empty(args.runs, dtype=np.float64)
        curves = np.empty((args.runs, args.max_evals), dtype=np.float64)

        for run_idx in range(args.runs):
            cfg = KOAConfig(
                pop_size=args.pop_size,
                max_evals=args.max_evals,
                seed=args.seed + run_idx,
            )
            result = KeplerOptimizer(cfg).optimize(
                objective=bench.func,
                dim=args.dim,
                lb=bench.lb,
                ub=bench.ub,
            )
            scores[run_idx] = result.best_score
            times[run_idx] = result.elapsed_seconds
            curves[run_idx] = result.convergence_curve

        mean_curve = np.mean(curves, axis=0)
        mean_curves[bench.name] = mean_curve

        print(
            f"{bench.name:<12} {args.dim:>4d} {args.runs:>4d} "
            f"{np.min(scores):>13.4e} {np.mean(scores):>13.4e} "
            f"{np.std(scores):>13.4e} {np.mean(times):>11.4f}"
        )

        if not args.no_plot and len(keys) == 1:
            svg_path = args.output_dir / f"koa_{bench.name.lower()}_d{args.dim}.svg"
            save_convergence_svg(
                {f"KOA ({bench.name})": mean_curve},
                svg_path,
                title=f"KOA Mean Convergence Curve - {bench.name} (dim={args.dim}, runs={args.runs})",
            )
            print(f"\nSaved convergence plot: {svg_path.resolve()}")

    print("=" * len(header))

    if not args.no_plot and len(keys) > 1:
        svg_path = args.output_dir / f"koa_benchmarks_d{args.dim}.svg"
        save_convergence_svg(
            mean_curves,
            svg_path,
            title=f"KOA Mean Convergence Curves (dim={args.dim}, runs={args.runs})",
        )
        print(f"Saved combined convergence plot: {svg_path.resolve()}")


if __name__ == "__main__":
    run_benchmark_suite(parse_args())
