"""Small standalone SVG plots for saved experiment data."""
from html import escape
from pathlib import Path

import numpy as np


def line_plot(path, series, xlabel, ylabel, points_only=False):
    points = [p for line in series for p in line]
    if not points:
        return
    x, y = np.asarray(points, dtype=float).T
    lo = np.array([x.min(), y.min()])
    hi = np.array([x.max(), y.max()])
    hi = np.where(hi == lo, lo + 1, hi)
    def xy(a, b):
        return (90 + 540 * (a-lo[0]) / (hi[0]-lo[0]),
                345 - 290 * (b-lo[1]) / (hi[1]-lo[1]))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="680" height="420" viewBox="0 0 680 420">',
           '<rect width="680" height="420" fill="white"/>',
           '<g font-family="Arial,sans-serif" font-size="12" fill="#263445">']
    for i in range(6):
        px, py = 90 + i*108, 345-i*58
        svg.extend([f'<path d="M {px} 55 V 345 M 90 {py} H 630" stroke="#e2e8f0" fill="none"/>',
                    f'<text x="{px}" y="365" text-anchor="middle">{lo[0]+i*(hi[0]-lo[0])/5:.3g}</text>',
                    f'<text x="82" y="{py+4}" text-anchor="end">{lo[1]+i*(hi[1]-lo[1])/5:.3g}</text>'])
    colors = ["#2563eb", "#0f766e", "#9333ea", "#c2410c"]
    for i, line in enumerate(series):
        coords = [xy(a,b) for a,b in line]
        color = colors[i % len(colors)]
        if points_only:
            svg.extend(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="2.5" fill="{color}" opacity=".7"/>' for a,b in coords)
        else:
            poly = " ".join(f"{a:.2f},{b:.2f}" for a,b in coords)
            svg.append(f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="1.5" opacity=".55"/>')
    svg.extend([f'<text x="360" y="402" text-anchor="middle" font-size="15">{escape(xlabel)}</text>',
                f'<text transform="translate(20 200) rotate(-90)" text-anchor="middle" font-size="15">{escape(ylabel)}</text>',
                '</g></svg>'])
    Path(path).write_text("\n".join(svg), encoding="utf-8")


def variability_plot(path, values, label):
    if not values:
        return
    low, q1, med, q3, high = np.quantile(values, [0, .25, .5, .75, 1])
    def pos(v):
        return 95 + 500*(v-low)/(high-low if high != low else 1)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="680" height="220">
    <rect width="680" height="220" fill="white"/>
    <g font-family="Arial,sans-serif" fill="#263445" font-size="13">
    <path d="M {pos(low)} 100 H {pos(high)} M {pos(low)} 80 V 120 M {pos(high)} 80 V 120" stroke="#334155" stroke-width="2"/>
    <rect x="{pos(q1)}" y="70" width="{max(1,pos(q3)-pos(q1))}" height="60" fill="#bfdbfe" stroke="#2563eb"/>
    <path d="M {pos(med)} 70 V 130" stroke="#1e40af" stroke-width="3"/>
    <text x="95" y="155">{low:.5g}</text><text x="595" y="155" text-anchor="end">{high:.5g}</text>
    <text x="340" y="195" text-anchor="middle" font-size="15">{escape(label)} (min–max)</text>
    </g></svg>'''
    Path(path).write_text(svg, encoding="utf-8")
