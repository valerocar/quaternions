from __future__ import annotations
import sys
from pathlib import Path

# Ensure project root is importable
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import plotly.graph_objects as go

from src.quaternions import axis_angle_to_quaternion, rotate_vectors

OUT_DIR = ROOT / "site" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _unit_axes(length: float = 1.0):
	axes = {
		"x": np.array([[0,0,0],[length,0,0]], dtype=float),
		"y": np.array([[0,0,0],[0,length,0]], dtype=float),
		"z": np.array([[0,0,0],[0,0,length]], dtype=float),
	}
	return axes


def figure_quaternion_axis_rotation(axis=(0,0,1), angle_deg=45.0) -> go.Figure:
	axis = np.asarray(axis, dtype=float)
	q = axis_angle_to_quaternion(axis, np.deg2rad(angle_deg))
	axes = _unit_axes(1.0)

	traces = []
	colors = {"x":"#c53030","y":"#2f855a","z":"#2b6cb0"}
	for key, pts in axes.items():
		traces.append(go.Scatter3d(x=pts[:,0], y=pts[:,1], z=pts[:,2],
			mode="lines+markers",
			line=dict(color=colors[key], width=8),
			marker=dict(size=3, color=colors[key]),
			name=f"{key}-axis (orig)",
		))
		rot = rotate_vectors(q, pts)
		traces.append(go.Scatter3d(x=rot[:,0], y=rot[:,1], z=rot[:,2],
			mode="lines+markers",
			line=dict(color=colors[key], width=4, dash="dash"),
			marker=dict(size=3, color=colors[key]),
			name=f"{key}-axis (rot)",
		))

	fig = go.Figure(data=traces)
	fig.update_layout(
		showlegend=True,
		scene=dict(
			xaxis=dict(title="x"),
			yaxis=dict(title="y"),
			zaxis=dict(title="z"),
			aspectmode="cube",
		),
		margin=dict(l=0,r=0,t=30,b=0),
		title=f"Rotation about axis {tuple(axis)} by {angle_deg}°",
		template="plotly_white",
	)
	return fig


def save_figure_html(fig: go.Figure, filename: str):
	path = OUT_DIR / filename
	fig.write_html(str(path), include_plotlyjs="cdn", full_html=True)
	return path


def main():
	fig = figure_quaternion_axis_rotation(axis=(0,0,1), angle_deg=45)
	path = save_figure_html(fig, "axis_rotation.html")
	print(f"Wrote {path}")


if __name__ == "__main__":
	main()
