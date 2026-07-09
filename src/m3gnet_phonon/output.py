"""Output writers: JSON report + PNG plots + batch summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt

from m3gnet_phonon.properties import PhononReport


def _flatten_dos_freqs(phonon_dos: dict) -> np.ndarray:
    """Extract a flat 1-D array of frequencies (THz) from phonon_dos dict."""
    raw = phonon_dos.get("frequencies_THz", [])
    if not raw:
        return np.array([])
    # Structure is typically nested: [[[...]]] or [[...]] or [...]
    arr = np.asarray(raw, dtype=float)
    while arr.ndim > 1:
        arr = arr.flatten() if arr.shape[0] > 0 else arr.reshape(-1)
    return arr


def _make_dos_plot(report: PhononReport, path: Path) -> None:
    """Render phonon density of states as PNG."""
    freqs = _flatten_dos_freqs(report.phonon_dos)
    if freqs.size == 0:
        return
    # Bin frequencies into a histogram (states/THz)
    fmin = float(freqs.min())
    fmax = float(freqs.max())
    if fmax <= fmin:
        fmax = fmin + 1e-3
    bins = np.linspace(fmin, fmax, 200)
    hist, edges = np.histogram(freqs, bins=bins, density=False)
    centers = 0.5 * (edges[1:] + edges[:-1])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.fill_between(centers, hist, alpha=0.7, color="steelblue")
    ax.set_xlabel("Frequency (THz)")
    ax.set_ylabel("Density of states")
    ax.set_title(f"Phonon DOS — {report.formula}")
    ax.axhline(0, color="black", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _make_band_plot(report: PhononReport, path: Path) -> None:
    """Render phonon band structure as PNG."""
    band = report.phonon_band
    if not band or "distances" not in band or "frequencies" not in band:
        return
    distances = np.asarray(band["distances"])
    frequencies = np.asarray(band["frequencies"])
    if frequencies.size == 0 or distances.size == 0:
        return
    # Frequencies shape can be (n_segs, n_branches, n_kpoints) or similar
    if frequencies.ndim < 2:
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    # Try to plot all branches
    flat_d = distances.flatten()
    flat_f = frequencies.reshape(-1, frequencies.shape[-1]) if frequencies.ndim >= 2 else frequencies
    for branch in flat_f:
        if branch.size == flat_d.size:
            ax.plot(flat_d, branch, color="navy", linewidth=0.8)
    ax.set_xlabel("Wave vector")
    ax.set_ylabel("Frequency (THz)")
    ax.set_title(f"Phonon band structure — {report.formula}")
    ax.axhline(0, color="red", linewidth=0.5, linestyle="--")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _make_thermal_plot(report: PhononReport, path: Path) -> None:
    """Render heat-capacity-vs-temperature plot as PNG (placeholder)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axhline(
        report.heat_capacity_300K_J_per_K_mol,
        color="darkorange",
        label=f"Cv @ 300 K = {report.heat_capacity_300K_J_per_K_mol:.2f} J/K/mol",
    )
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Heat capacity (J/K/mol)")
    ax.set_title(f"Thermal properties — {report.formula}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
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
        except Exception:
            pass
        try:
            _make_band_plot(report, output_dir / "phonon_band.png")
        except Exception:
            pass
        try:
            _make_thermal_plot(report, output_dir / "thermal.png")
        except Exception:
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
