# PTA-SBI-HGNN

Simulation and inference tools for effective supermassive black-hole binary
population coordinates in pulsar timing arrays. The package includes a stochastic
population model, timing residual simulation, a heterogeneous graph encoder,
normalizing-flow inference, and numerical comparisons of population coordinates.

## Released Results

The current numerical release uses 256 simulated evaluation realizations and fixed
trained models. All posterior comparisons, including all six summary ablations,
are included. Arrays use NumPy's non-pickled NPZ format.

| Location | Contents |
| --- | --- |
| `data/benchmark_256/` | Current posterior draws, recovery, calibration, geometry, direction scans, and comparisons |
| `data/evaluation_design/` | Evaluation inputs, parameters, seeds, normalization controls, and replay checks |
| `data/physical_controls/` | Coordinate responses, mass contributions, source-count and grid controls |
| `data/previous_evaluation/` | Preceding posterior draws and numerical summaries |
| `outputs/` | Historical numerical results and figures, retained for comparison |
| `figures/` | Current scientific figures |
| `src/pta_sbi_hgnn/` | Simulation, training, inference, and analysis code |
| `configs/` | Simulation and training configurations |

Current results take precedence over historical files under `outputs/` and
`data/previous_evaluation/`. `data/release_manifest.json` records the distributed
data and figure checksums. No training bank or serialized model is bundled.

## Numerical Checks

Python 3.11 is recommended. Basic checks require NumPy and PyYAML:

```bash
python -m pip install -e .
python scripts/verify_release.py
python -m pip install -e ".[test]"
python -m pytest tests/test_released_metrics.py -q
```

The verification command checks file hashes and recomputes main recovery,
calibration, covariance diagnostics, matched recovery comparisons, native and
projected common-process recovery, and every ablation's recovery and coverage.
It also checks evaluation overlap against the numerical identities of all 16,384
reference realizations. It reads the distributed draws without creating a second cache.

The extended check also recomputes paired bootstrap intervals, local separation,
width rescaling, and posterior geometry. It uses the scientific dependencies
listed in `requirements-analysis.txt`:

```bash
python scripts/verify_release.py --extended
```

## Evaluation Conventions

Ten parameter/seed pairs shared with the reference bank in the preceding
evaluation were replaced by ten prespecified new realizations. The remaining 246
were retained. The new design uses a Latin-hypercube candidate pool and a maximin
selection, without using posterior performance. The current bank has no shared
reference parameter/seed pairs. Coordinate choices used the earlier evaluation,
so this update does not constitute an independent coordinate-selection test.

The archived models use RMS features normalized to 491 padded epochs. The
preceding evaluation used 444; the affected RMS inputs are rescaled by
`sqrt(444/491)`. New inputs also retain the archived background-response
normalization: background powers carry a factor `4*pi/192`, and background
residuals its square root, relative to the corrected simulator. Foreground moments
and noise are unchanged. These compatibility transformations are implemented in
`released_metrics.py`; they do not retrain the models under the corrected physical
normalization. `main_refresh.json` is a diagnostic run with incompatible response
normalization; `main_refresh_compatible.json` records the accepted comparison.

NMAE divides mean absolute error by the evaluation truth standard deviation.
Matched recovery bootstrap intervals recompute this denominator within each
resample. Common-process and ablation bootstraps hold the full evaluation
denominator fixed. The native and reference-standardized covariance condition
numbers are both retained. Width rescaling is an illustrative fixed-summary law,
not a simulation of a longer observing campaign.

## Simulation and Training

The original module entry points remain available, for example:

```bash
python -m pta_sbi_hgnn.pipeline --help
python -m pta_sbi_hgnn.residual_dataset --help
python -m pta_sbi_hgnn.hgnn_train --help
python -m pta_sbi_hgnn.sbi_4d --help
```

Full simulation, training, and independent posterior sampling require additional
compute and model assets. HEALPix runs require `healpy`; inference requires
PyTorch and SBI. The compact release reproduces numerical diagnostics from saved
draws. It does not provide the original training bank or promise bitwise replay
of training. Public observational products must be obtained from their original
providers using the source URLs recorded with the numerical results.

## License

BSD 3-Clause; see `LICENSE`.
