from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
DASHBOARD = ROOT / "dashboard" / "index.html"


def test_reports_and_figures_exist_and_valid():
    if not (REPORTS / "mechanism_comparison.csv").exists():
        pytest.skip("Experiment artifacts not generated yet.")

    for name in [
        "wdp_benchmark.csv",
        "mechanism_comparison.csv",
        "stress_complementarity.csv",
        "stress_shill_bidding.csv",
        "stress_ood_shift.csv",
        "ablation_summary.csv",
    ]:
        p = REPORTS / name
        assert p.exists(), f"Missing report CSV: {p}"
        df = pd.read_csv(p)
        assert len(df) > 0, f"Empty report CSV: {p}"

    for jname in ["mechanism_comparison.json", "wdp_benchmark.json", "stress_summary.json"]:
        jp = REPORTS / jname
        assert jp.exists(), f"Missing report JSON: {jp}"
        data = json.loads(jp.read_text(encoding="utf-8"))
        assert isinstance(data, (dict, list)) and len(data) > 0

    pngs = sorted(FIGURES.glob("*.png"))
    assert len(pngs) >= 3, f"Expected >= 3 PNG figures, found {len(pngs)}"
    for png in pngs:
        assert png.stat().st_size > 15_000, f"Figure suspiciously small: {png}"

    assert DASHBOARD.exists(), "Missing dashboard/index.html"
    sz = DASHBOARD.stat().st_size
    assert sz < 300_000, f"Dashboard exceeds 300 KB limit: {sz} bytes"
    html = DASHBOARD.read_text(encoding="utf-8")
    assert "plotly" in html.lower()
