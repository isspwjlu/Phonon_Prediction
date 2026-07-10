"""Output writers: JSON report + high-quality PNG plots + batch summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from matplotlib import rcParams

# Publication-quality defaults
rcParams["font.family"] = "DejaVu Sans"
rcParams["font.size"] = 10
rcParams["axes.linewidth"] = 0.8
rcParams["lines.linewidth"] = 1.2
rcParams["savefig.dpi"] = 200

from phonon_prediction.properties import PhononReport


# Color palette
COLOR_BAND = "#1f3a93"
COLOR_GAMMA_LINE = "#d62728"
COLOR_DOS = "#2ca02c"
COLOR_FILL = "#a8d8a8"


def _flatten_dos_freqs(phonon_dos: dict) -> np.ndarray:
    """Extract a flat 1-D array of frequencies (THz) from phonon_dos dict."""
    raw = phonon_dos.get("frequencies_THz", [])
    if not raw:
        return np.array([])
    arr = np.asarray(raw, dtype=float)
    while arr.ndim > 1:
        arr = arr.flatten() if arr.shape[0] > 0 else arr.reshape(-1)
    return arr


def _make_dos_plot(report: PhononReport, path: Path) -> None:
    """Render phonon density of states as a publication-quality PNG."""
    freqs = _flatten_dos_freqs(report.phonon_dos)
    if freqs.size == 0:
        return
    fmin, fmax = float(freqs.min()), float(freqs.max())
    if fmax <= fmin:
        fmax = fmin + 1e-3
    bins = np.linspace(fmin, fmax, 250)
    hist, edges = np.histogram(freqs, bins=bins, density=False)
    centers = 0.5 * (edges[1:] + edges[:-1])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.fill_between(centers, hist, color=COLOR_FILL, alpha=0.85, edgecolor=COLOR_DOS, linewidth=0.5)
    ax.plot(centers, hist, color=COLOR_DOS, linewidth=0.8)
    ax.axhline(0, color="black", linewidth=0.4)
    ax.set_xlabel("Frequency (THz)", fontsize=11)
    ax.set_ylabel("Density of states (arb. units)", fontsize=11)
    ax.set_title(f"Phonon DOS — {report.formula} ({report.material_id})", fontsize=12)
    ax.text(0.02, 0.95, f"N={report.n_atoms}  T={report.temperature if hasattr(report, 'temperature') else 300} K",
            transform=ax.transAxes, fontsize=9, va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _make_band_plot(report: PhononReport, path: Path) -> None:
    """Render phonon band structure as a publication-quality PNG.

    Supports two formats:
      Format A (seekpath-based, smooth): distances is a 1D continuous array
      Format B (legacy phonopy auto_band_structure): distances is segmented
    """
    band = report.phonon_band
    if not band or "distances" not in band or "frequencies" not in band:
        return

    distances = band["distances"]
    frequencies = band["frequencies"]
    labels = band.get("labels", [])
    tick_positions = band.get("tick_positions", [])

    # Detect format: continuous (seekpath) vs segmented (phonopy auto)
    is_continuous = isinstance(distances, list) and all(isinstance(d, (int, float)) for d in distances)

    if is_continuous:
        _make_band_plot_continuous(distances, frequencies, labels, tick_positions, report, path)
    else:
        _make_band_plot_segmented(distances, frequencies, report, path)


def _make_band_plot_continuous(
    distances, frequencies, labels, tick_positions, report: PhononReport, path: Path
) -> None:
    """Smooth band plot with continuous distances (seekpath format)."""
    x = np.asarray(distances, dtype=float)
    freqs = np.asarray(frequencies, dtype=float)  # (n_pts, n_modes)
    if freqs.ndim == 3:
        # Reshape: (n_seg, n_pts, n_modes) -> (n_seg*n_pts, n_modes) flatten
        n_seg, n_pts, n_modes = freqs.shape
        freqs = freqs.reshape(n_seg * n_pts, n_modes)
    if freqs.ndim != 2 or freqs.shape[0] != x.shape[0]:
        return

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for mode_idx in range(freqs.shape[1]):
        ax.plot(x, freqs[:, mode_idx], color=COLOR_BAND, linewidth=1.0, alpha=0.95)

    # Mark high-symmetry points
    if labels and tick_positions and len(tick_positions) == len(labels):
        for pos in tick_positions:
            ax.axvline(pos, color="gray", linewidth=0.4, linestyle=":", alpha=0.5)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(labels, fontsize=10)

    ax.axhline(0, color=COLOR_GAMMA_LINE, linewidth=0.6, linestyle="--", alpha=0.7)
    ax.set_xlabel("Wave vector", fontsize=11)
    ax.set_ylabel("Frequency (THz)", fontsize=11)
    formula = report.formula
    sg = report.phonon_band.get("spacegroup", "") if hasattr(report, "phonon_band") else ""
    title = f"Phonon band — {formula} ({report.material_id})"
    if sg:
        title += f"  [{sg}]"
    ax.set_title(title, fontsize=12)
    ax.set_ylim(bottom=min(-0.5, ax.get_ylim()[0]))
    ax.grid(axis="x", linestyle=":", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _make_band_plot_segmented(
    seg_distances, seg_frequencies, report: PhononReport, path: Path
) -> None:
    """Legacy segmented band plot (phonopy auto_band_structure format)."""
    if not seg_distances or not seg_frequencies:
        return
    n_seg = len(seg_distances)
    if len(seg_frequencies) != n_seg:
        return

    # Build cumulative x-axis across segments
    x_positions = []
    cumul = 0.0
    for i, d_seg in enumerate(seg_distances):
        d = np.asarray(d_seg, dtype=float)
        if i == 0:
            x_positions.append(d - d[0])
            cumul = float(d[-1] - d[0])
        else:
            x_positions.append(d + cumul)
            cumul = float(d[-1] + cumul)

    # Determine number of modes
    first_seg_freq = seg_frequencies[0]
    if not first_seg_freq or not first_seg_freq[0]:
        return
    n_modes = len(first_seg_freq[0])

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for mode_idx in range(n_modes):
        for seg_i in range(n_seg):
            seg_data = seg_frequencies[seg_i]
            if not seg_data:
                continue
            freqs = np.asarray([pt[mode_idx] for pt in seg_data], dtype=float)
            x = x_positions[seg_i]
            if len(freqs) == len(x):
                ax.plot(x, freqs, color=COLOR_BAND, linewidth=0.9, alpha=0.9)

    boundaries = [float(x[0]) for x in x_positions] + [float(x_positions[-1][-1])]
    for b in boundaries:
        ax.axvline(b, color="gray", linewidth=0.4, linestyle=":", alpha=0.6)
    ax.set_xticks(boundaries)
    ax.set_xticklabels([""] * len(boundaries), fontsize=8)
    ax.set_xlabel("Wave vector (cumulative)", fontsize=11)
    ax.set_ylabel("Frequency (THz)", fontsize=11)
    ax.set_title(f"Phonon band (legacy) — {report.formula} ({report.material_id})", fontsize=12)
    ax.axhline(0, color=COLOR_GAMMA_LINE, linewidth=0.6, linestyle="--", alpha=0.7)
    ax.set_ylim(bottom=min(-0.5, ax.get_ylim()[0]))
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _make_thermal_plot(report: PhononReport, path: Path) -> None:
    """Render heat-capacity-vs-temperature plot as PNG."""
    fig, ax = plt.subplots(figsize=(6, 4))
    cv = report.heat_capacity_300K_J_per_K_mol
    ax.axhline(
        cv, color="darkorange",
        label=f"Cv @ 300 K = {cv:.2f} J/K/mol",
        linewidth=2,
    )
    # Dulong-Petit reference line
    n_atoms = report.n_atoms
    if n_atoms > 0:
        # For an N-atom primitive cell with Z formula units, the per-mole Cv
        # is approximately 3 * R * (N * Z) / Z = 3NR; but our values are per mole
        # of formula unit, so we show 3R*N*Z per formula unit. We don't have
        # Z from the report, so just show the high-T limit ~ 3R*N.
        ax.axhline(3 * 8.314 * n_atoms, color="gray", linestyle="--",
                    linewidth=1, alpha=0.6,
                    label=f"3R·N = {3*8.314*n_atoms:.0f} J/K/mol")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Heat capacity (J/K/mol)")
    ax.set_title(f"Thermal properties — {report.formula} ({report.material_id})", fontsize=12)
    ax.legend(loc="best", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_report(
    report: PhononReport,
    output_dir: Path,
    output_formats: Sequence[str] = ("json", "png"),
) -> None:
    """Write a single report (JSON + optional PNG plots)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if "json" in output_formats:
        with open(output_dir / "report.json", "w") as f:
            json.dump(report.to_dict(), f, indent=2, default=str)

    if "png" in output_formats:
        try:
            _make_dos_plot(report, output_dir / "phonon_dos.png")
        except Exception as e:
            pass
        try:
            _make_band_plot(report, output_dir / "phonon_band.png")
        except Exception as e:
            pass
        try:
            _make_thermal_plot(report, output_dir / "thermal.png")
        except Exception as e:
            pass


def write_summary(reports: Sequence[PhononReport], output_path: Path) -> None:
    """Write a batch summary JSON aggregating all reports."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_structures": len(reports),
        "n_success": sum(1 for r in reports if r.status == "success"),
        "n_relax_failed": sum(1 for r in reports if r.status == "relax_failed"),
        "n_unstable": sum(
            1 for r in reports
            if r.status == "success" and not r.dynamically_stable
        ),
        "reports": [r.to_dict() for r in reports],
    }
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
