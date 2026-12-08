from fractions import Fraction
import csv
import json
from pathlib import Path

from scripts.certify import build_certificate


def test_replay_published_exact_enclosures_and_winding():
    path = Path(__file__).resolve().parents[1]/"results"/"certificate.json"
    published = json.loads(path.read_text(encoding="utf-8"))
    replay = build_certificate()
    assert replay["order_certificate"] == published["order_certificate"]
    assert Fraction(replay["order_certificate"]["max_relative_growth_error_bound"]) < Fraction("0.007724")
    assert replay["boxes_left_right_bottom_top"] == published["boxes_left_right_bottom_top"]
    assert replay["max_winding_abs_error"] < 1e-8
    for kind, case in replay["cases"].items():
        saved = published["cases"][kind]
        assert case["C"] == saved["C"] and case["growth"] == saved["growth"]
        for window, check in case["rectangles"].items():
            assert check["count"] == saved["rectangles"][window]["count"]


def test_published_phase_cells_by_direct_growth_intervals():
    path = Path(__file__).resolve().parents[1]/"results"/"phase_map.csv"
    seen = {"fluid": set(), "landau": set()}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            left, right, k0, k1 = (Fraction(row[key]) for key in
                                   ("band_left", "band_right", "K_low", "K_high"))
            for kind in ("kinetic", "fluid", "landau"):
                c0, c1 = (Fraction(row[f"{kind}_C_{edge}"]) for edge in ("low", "high"))
                low = (1/k1-k1)/(2*c1)
                high = (1/k0-k0)/(2*c0)
                count = "uncertain"
                if low > right or high < left:
                    count = "0"
                elif left < low <= high < right:
                    count = "1"
                assert row[f"{kind}_window_count"] == count
            for kind in seen:
                seen[kind].add(row[f"{kind}_vs_kinetic"])
    for outcomes in seen.values():
        assert outcomes == {"equal", "missed", "surplus", "uncertain"}
