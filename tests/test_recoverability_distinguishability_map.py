from __future__ import annotations

import json

from pta_sbi_hgnn.recoverability_distinguishability_map import (
    DEFAULT_OUTPUT_DIR,
    generate_recoverability_distinguishability_package,
)


def test_generate_recoverability_distinguishability_package() -> None:
    results = generate_recoverability_distinguishability_package(output_dir=DEFAULT_OUTPUT_DIR)
    assert len(results) == 3
    for item in results:
        total = sum(item.class_fractions.values())
        assert abs(total - 1.0) < 1.0e-9
        assert item.median_distinguishability > 0.0
    payload = json.loads((DEFAULT_OUTPUT_DIR / "recoverability_distinguishability_results.json").read_text(encoding="utf-8"))
    assert len(payload["pairs"]) == 3
