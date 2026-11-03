from __future__ import annotations

import json

from pta_sbi_hgnn.effective_manifold_hierarchy_figure import (
    DEFAULT_OUTPUT_DIR,
    generate_effective_manifold_hierarchy_package,
)


def test_generate_effective_manifold_hierarchy_package() -> None:
    payload = generate_effective_manifold_hierarchy_package(output_dir=DEFAULT_OUTPUT_DIR)

    assert [item["name"] for item in payload["headline_manifold"]] == ["beta", "phi_eff", "m_eff"]
    assert len(payload["supplementary_quantities"]) == 2
    assert len(payload["future_frontier"]) == 2
    assert payload["strongest_pair"]["pair"] == ["beta", "m_eff"]

    figure_path = DEFAULT_OUTPUT_DIR / "figure_effective_manifold_hierarchy.png"
    summary_path = DEFAULT_OUTPUT_DIR / "effective_manifold_hierarchy_summary.md"
    results_path = DEFAULT_OUTPUT_DIR / "effective_manifold_hierarchy_results.json"
    assert figure_path.exists()
    assert summary_path.exists()
    assert results_path.exists()

    stored = json.loads(results_path.read_text(encoding="utf-8"))
    assert stored["core_claim"].startswith("Current PTA-like data first senses")
    assert {item["name"] for item in stored["future_frontier"]} == {
        "b_BH",
        "clustering / anisotropy-like information",
    }
