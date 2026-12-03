"""Export measured benchmark data to tables and charts."""

import csv
import html
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _number(value: float | str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def export_benchmark_report(report: dict[str, Any], json_path: Path) -> list[Path]:
    """Export formats derived only from the supplied measured benchmark rows."""
    stem = json_path.with_suffix("")
    results = report["results"]
    comparison = "config_files" in report
    label = "Configuration" if comparison else "Mode"
    title = "Configuration comparison" if comparison else "Spatial Noise Isolation benchmark"
    table = [
        ("Input", report["input_snr_db"], report["input_si_sdr_db"]),
        *((row["mode"], row["snr_db"], row["si_sdr_db"]) for row in results),
    ]
    csv_path = stem.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow((label, "SNR dB", "SI-SDR dB"))
        writer.writerows(table)

    markdown_path = stem.with_suffix(".md")
    markdown = [
        f"# {title}",
        "",
        f"Sample rate: {report['sample_rate']} Hz · Samples: {report['samples']}",
        "",
        f"| {label} | SNR (dB) | SI-SDR (dB) |",
        "|---|---:|---:|",
    ]
    markdown.extend(
        f"| {str(mode).replace('|', '\\|')} | {snr} | {si_sdr} |"
        for mode, snr, si_sdr in table
    )
    markdown_path.write_text("\n".join(markdown) + "\n", encoding="utf-8")

    html_path = stem.with_suffix(".html")
    rows = "\n".join(
        f"<tr><td>{html.escape(str(mode))}</td><td>{html.escape(str(snr))}</td>"
        f"<td>{html.escape(str(si_sdr))}</td></tr>"
        for mode, snr, si_sdr in table
    )
    html_path.write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title><style>body{{font:16px system-ui;max-width:850px;"
        "margin:4rem auto;background:#111421;color:#eef0fa}table{width:100%;"
        "border-collapse:collapse}td,th{padding:.8rem;border-bottom:1px solid #3a435f}"
        f"th{{text-align:left}}</style><h1>{html.escape(title)}</h1>"
        f"<p>{report['sample_rate']} Hz · {report['samples']} samples</p>"
        f"<table><tr><th>{label}</th><th>SNR (dB)</th><th>SI-SDR (dB)</th></tr>"
        f"{rows}</table></html>",
        encoding="utf-8",
    )

    labels = [row[0] for row in table]
    snr = np.array([_number(row[1]) for row in table])
    si_sdr = np.array([_number(row[2]) for row in table])
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(max(8, len(table) * 1.1), 5.5))
    ax.bar(x - 0.18, snr, width=0.36, label="SNR", color="#50d5e8")
    ax.bar(x + 0.18, si_sdr, width=0.36, label="SI-SDR", color="#e86aae")
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("dB")
    ax.set_title("Measured comparison against clean reference")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    png_path = stem.with_suffix(".png")
    svg_path = stem.with_suffix(".svg")
    fig.savefig(png_path, dpi=150)
    fig.savefig(svg_path)
    plt.close(fig)
    return [csv_path, markdown_path, html_path, png_path, svg_path]
