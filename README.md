# PTA-SBI-HGNN

Simulation and inference tools for effective supermassive black-hole binary
population coordinates in pulsar timing arrays. The package includes a stochastic
population model, timing residual simulation, a heterogeneous graph encoder,
normalizing-flow inference, and numerical comparisons of population coordinates.

## Released Results

The current results use 256 simulated realizations, 2048 posterior draws per
realization and fixed trained models. Coordinate selection and assessment use the
same ensemble. The selected mass coefficients are (0.152, 0.988); the abundance
direction remains (1, -1)/sqrt(2). Saved samples from the original trained basis
are transformed analytically into these coordinates. No model was retrained for
the selected coefficients.

| Location | Contents |
| --- | --- |
| `data/selected_256/` | Current design, inputs, posterior draws, complete direction scans and numerical results |
| `data/selected_256/posteriors/` | Three main/matched and nine common-process/ablation posterior caches |
| `data/benchmark_256/` | Preceding evaluation and its posterior comparisons |
| `data/evaluation_design/` | Preceding design and numerical identities of the 16,384 reference realizations |
| `data/physical_controls/` | Retained source-count, angular and grid controls |
| `data/previous_evaluation/`, `outputs/` | Earlier numerical results and figures |
| `figures/` | Current scientific figures |
| `src/pta_sbi_hgnn/`, `configs/` | Simulation, training, inference and analysis code and configurations |

`data/selected_256/` takes precedence over the earlier evaluation directories.
It retains both original and selected coordinate definitions, every realization,
all six summary ablations, coverage diagnostics, and all comparison intervals.
The endpoint files retain both current physical responses and their replay in the
original coordinates. `data/release_manifest.json` identifies the current result
directory and records file checksums. Arrays use NumPy's non-pickled NPZ format.

## Numerical Checks

Basic checks require NumPy, SciPy and PyYAML:

```bash
python -m pip install -e . scipy
python scripts/verify_selected.py
python -m pip install -e ".[test]"
python -m pytest tests/test_selected_release.py -q
```

The verifier checks file hashes, realization identities, coordinate transforms,
the mass-direction scan, recovery and coverage for all 12 posterior models under
both definitions, half-draw diagnostics, covariance geometry, projection maps,
and response arithmetic. It reads the distributed arrays without creating a
second posterior cache. Small reference-coordinate arrays suffice to reproduce
the standardization and fitted maps; the full training bank is not bundled.

The extended check also replays the parameter draw sequence and exclusions,
and recomputes the abundance-direction scan, paired bootstrap intervals,
precision-axis geometry, local separation, width rescaling and mass-bin summaries.
It uses the dependencies in `requirements-analysis.txt`:

```bash
python scripts/verify_selected.py --extended
```

The preceding release remains reproducible with `scripts/verify_release.py`.

## Evaluation Conventions

The current ensemble consists of the first 256 accepted uniform unit-cube draws,
mapped into the stated parameter ranges. Abundance and maximum black-hole mass
use logarithmic mappings; the remaining parameters use linear mappings. The
existing two population exclusion rules apply. Parameters and simulation seeds
are recorded in `design.json`; no realization is removed after inference. No
parameter/seed pair is shared with the reference bank or the earlier ensembles.

The abundance direction uses the original benchmark-plus-selection score over
the stated angular domain. The mass direction minimizes projected NMAE in the
reference-standardized plane; its coefficients are rounded to three decimals.
The full scans include the alternative standardization and unconstrained
abundance optimum. Reported uncertainty is conditional on the selected
coefficients and fixed models. Coverage and probability-integral-transform
statistics describe this selection ensemble.

The trained models use RMS inputs normalized to 491 padded epochs. Background
powers retain the models' normalization factor `4*pi/192`, and background
residuals its square root, relative to the corrected simulator. Foreground
moments and noise retain their original conventions. The released inputs already
include these transformations. Earlier normalization checks remain in
`data/evaluation_design/`.

NMAE divides mean absolute error by the evaluation truth standard deviation;
reference-scale values are also retained. Matched recovery bootstrap intervals
recompute the evaluation denominator within each resample. Common-process and
ablation bootstraps hold that denominator fixed. Native and reference-standardized
covariance condition numbers are both retained. Width rescaling is an
illustrative fixed-summary law. Physical PTA response summaries are evaluated
before residual noise is added; they do not establish posterior robustness to
noise.

## Simulation and Training

The original module entry points remain available, for example:

```bash
python -m pta_sbi_hgnn.pipeline --help
python -m pta_sbi_hgnn.residual_dataset --help
python -m pta_sbi_hgnn.hgnn_train --help
python -m pta_sbi_hgnn.sbi_4d --help
```

Full simulation, training and new posterior sampling require additional compute
and model assets. HEALPix runs require `healpy`; inference requires PyTorch and
SBI. The compact release reproduces numerical diagnostics from saved draws.
It does not include the original training bank or serialized models, or promise
bitwise replay of training. Public observational products must be obtained from
their original providers using the source URLs recorded with the results.

## License

BSD 3-Clause; see `LICENSE`.
