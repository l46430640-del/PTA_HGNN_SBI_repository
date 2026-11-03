from __future__ import annotations

import json

from pta_sbi_hgnn.future_pta_unlock_sequence_figure import (
    DEFAULT_OUTPUT_DIR,
    generate_future_pta_unlock_sequence_package,
)


def test_generate_future_pta_unlock_sequence_package() -> None:
    payload = generate_future_pta_unlock_sequence_package(output_dir=DEFAULT_OUTPUT_DIR)

    assert len(payload["unlock_sequence"]) == 4
    assert payload["unlock_sequence"][0]["quantities"] == ["beta", "m_eff"]
    assert payload["pairwise_unlock_order"][0]["pair"] == ["beta", "m_eff"]
    assert "full raw 4D" in payload["core_forecast"] or "clustering" in payload["core_forecast"]

    assert (DEFAULT_OUTPUT_DIR / "figure_future_pta_unlock_sequence.png").exists()
    assert (DEFAULT_OUTPUT_DIR / "future_pta_unlock_sequence_summary.md").exists()
    results_path = DEFAULT_OUTPUT_DIR / "future_pta_unlock_sequence_results.json"
    assert results_path.exists()
    stored = json.loads(results_path.read_text(encoding="utf-8"))
    assert stored["unlock_sequence"][-1]["quantities"] == ["b_BH", "clustering / anisotropy-like information"]
