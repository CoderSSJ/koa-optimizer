# -*- coding: utf-8 -*-
#
# @Author: 孙士杰 <static_ssj@outlook.com>
# @Date: 2026-12-25 17:25:39 +08:00
# @Description: 零外部依赖的半对数收敛曲线 SVG 绘图工具，支持多曲线叠加输出
# Copyright (c) 2026 孙士杰. Licensed under the MIT License.
#

"""Zero-dependency SVG convergence curve plotter."""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Mapping, Sequence, Tuple, Union

import numpy as np

_PALETTE: Tuple[str, ...] = (
    "#d62728",
    "#1f77b4",
    "#2ca02c",
    "#ff7f0e",
    "#9467bd",
    "#17becf",
    "#8c564b",
)


def _downsample_curve(curve: np.ndarray, max_points: int = 400) -> Tuple[np.ndarray, np.ndarray]:
    n = curve.size
    if n <= max_points:
        x = np.arange(1, n + 1, dtype=np.float64)
        return x, curve.astype(np.float64)
    idx = np.unique(np.linspace(0, n - 1, max_points, dtype=int))
    return (idx + 1).astype(np.float64), curve[idx].astype(np.float64)


def save_convergence_svg(
    curves: Mapping[str, Sequence[float]],
    output_path: Union[str, Path],
    *,
    title: str = "KOA Convergence Curve",
    log_y: bool = True,
    width: int = 860,
    height: int = 480,
) -> Path:
    """Render one or more convergence curves to a clean standalone SVG file."""
    if not curves:
        raise ValueError("curves must not be empty")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pad_left, pad_right, pad_top, pad_bottom = 90, 36, 56, 62
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    prepared = []
    all_x_max = 1.0
    all_y_vals = []

    for label, raw in curves.items():
        arr = np.asarray(raw, dtype=np.float64)
        if arr.size == 0:
            continue
        xs, ys = _downsample_curve(arr)
        all_x_max = max(all_x_max, float(xs[-1]))
        prepared.append((label, xs, ys))
        all_y_vals.append(ys)

    if not prepared:
        raise ValueError("All provided curves are empty")

    concat_y = np.concatenate(all_y_vals)
    use_log = log_y and bool(np.all(concat_y >= 0.0)) and bool(np.any(concat_y > 0.0))

    if use_log:
        floor_val = 1e-16
        y_transformed = np.log10(np.maximum(concat_y, floor_val))
        y_min = math.floor(float(np.min(y_transformed)))
        y_max = math.ceil(float(np.max(y_transformed)))
        if y_min == y_max:
            y_min -= 1.0
            y_max += 1.0
    else:
        y_min = float(np.min(concat_y))
        y_max = float(np.max(concat_y))
        if y_min == y_max:
            delta = abs(y_min) * 0.1 + 1.0
            y_min -= delta
            y_max += delta

    def map_x(x_val: float) -> float:
        return pad_left + (x_val - 1.0) / max(all_x_max - 1.0, 1.0) * plot_w

    def map_y(y_val: float) -> float:
        yv = math.log10(max(y_val, 1e-16)) if use_log else y_val
        ratio = (yv - y_min) / max(y_max - y_min, 1e-12)
        return pad_top + plot_h * (1.0 - ratio)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="30" text-anchor="middle" '
        f'font-family="sans-serif" font-size="16" font-weight="600" fill="#1f2937">'
        f"{html.escape(title)}</text>",
        f'<rect x="{pad_left}" y="{pad_top}" width="{plot_w}" height="{plot_h}" '
        f'fill="#fafafa" stroke="#d1d5db" stroke-width="1"/>',
    ]

    # Grid & Y ticks
    y_ticks = 5
    for k in range(y_ticks + 1):
        frac = k / y_ticks
        yv = y_min + frac * (y_max - y_min)
        py = pad_top + plot_h * (1.0 - frac)
        label_str = f"1e{yv:.0f}" if use_log else f"{yv:.3g}"
        lines.append(
            f'<line x1="{pad_left}" y1="{py:.1f}" x2="{pad_left + plot_w}" y2="{py:.1f}" '
            f'stroke="#e5e7eb" stroke-dasharray="3,3"/>'
        )
        lines.append(
            f'<text x="{pad_left - 10}" y="{py + 4:.1f}" text-anchor="end" '
            f'font-family="monospace" font-size="11" fill="#4b5563">{label_str}</text>'
        )

    # Grid & X ticks
    x_ticks = 5
    for k in range(x_ticks + 1):
        frac = k / x_ticks
        xv = 1.0 + frac * (all_x_max - 1.0)
        px = pad_left + frac * plot_w
        lines.append(
            f'<line x1="{px:.1f}" y1="{pad_top}" x2="{px:.1f}" y2="{pad_top + plot_h}" '
            f'stroke="#e5e7eb" stroke-dasharray="3,3"/>'
        )
        lines.append(
            f'<text x="{px:.1f}" y="{pad_top + plot_h + 20}" text-anchor="middle" '
            f'font-family="monospace" font-size="11" fill="#4b5563">{int(round(xv))}</text>'
        )

    # Axis labels
    lines.append(
        f'<text x="{pad_left + plot_w / 2:.1f}" y="{height - 14}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="12" fill="#374151">Function Evaluations</text>'
    )
    y_label = "Best Fitness (log10 scale)" if use_log else "Best Fitness"
    lines.append(
        f'<text x="22" y="{pad_top + plot_h / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 22 {pad_top + plot_h / 2:.1f})" '
        f'font-family="sans-serif" font-size="12" fill="#374151">{y_label}</text>'
    )

    # Plot curves and legend
    legend_x = pad_left + plot_w - 175
    legend_y = pad_top + 14
    legend_h = 20 * len(prepared) + 12
    lines.append(
        f'<rect x="{legend_x - 8}" y="{legend_y - 10}" width="175" height="{legend_h}" '
        f'rx="4" fill="#ffffff" fill-opacity="0.9" stroke="#d1d5db"/>'
    )

    for idx, (label, xs, ys) in enumerate(prepared):
        color = _PALETTE[idx % len(_PALETTE)]
        pts = " ".join(f"{map_x(x):.1f},{map_y(y):.1f}" for x, y in zip(xs, ys))
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>'
        )
        ly = legend_y + idx * 20 + 6
        lines.append(
            f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x + 18}" y2="{ly}" '
            f'stroke="{color}" stroke-width="2.5"/>'
        )
        lines.append(
            f'<text x="{legend_x + 25}" y="{ly + 4}" font-family="sans-serif" '
            f'font-size="11" fill="#1f2937">{html.escape(label)}</text>'
        )

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
