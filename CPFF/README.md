# CPFF: Conformal Prediction Fusion Framework

This folder contains the implementation of the Conformal Prediction Fusion Framework (CPFF) and a demonstration notebook
that reproduces results of the paper

> Yam Tawachi and Bracha Laufer-Goldshtein. *A Unified Framework for Combining Conformal Prediction Methods via
> Multidimensional Nonconformity.* Proceedings of the AAAI Conference on Artificial Intelligence, 2027.

The supplementary material of the paper, which contains Appendices A to J, is provided as
[`supplementary_material.pdf`](supplementary_material.pdf).

CPFF combines several conformal prediction methods into a single prediction set. Each method contributes one axis of a
multidimensional nonconformity space, a learned cell geometry over this space defines a fused one-dimensional score, and
the fused score is calibrated with split conformal prediction. The prediction sets therefore have finite-sample marginal
coverage for any collection of methods.

## Contents

| File | Description |
|---|---|
| [`cpff.py`](cpff.py) | The complete method in a single module that depends only on NumPy and SciPy |
| [`demo.ipynb`](demo.ipynb) | Four examples that reproduce results of the paper, with their outputs saved |
| [`requirements.txt`](requirements.txt) | The Python packages required by the module and the notebook |
| [`supplementary_material.pdf`](supplementary_material.pdf) | Appendices A to J of the paper |
| `outputs/parkinsons_MLP-3.npz` | Outputs of the paper's MLP-3 models on the 2,938 calibration and test samples of the `parkinsons` dataset |
| `outputs/pool41/` | The 41-axis library of `parkinsons`, one file for each of the ten repetitions |

The classification example additionally reads the CIFAR-100 outputs stored in [`../MDCP/outputs`](../MDCP/outputs).

## Installation

From the root of the repository, with Python 3.9 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r CPFF/requirements.txt jupyter
```

To use the method in your own code, add this folder to your Python path and import from `cpff`.

## Demonstration notebook

The notebook reads the stored outputs through relative paths and must be started from this folder.

```bash
cd CPFF
jupyter notebook demo.ipynb
```

Alternatively, `jupyter nbconvert --to notebook --execute --inplace demo.ipynb` executes all cells and saves the results
into the notebook. A complete run takes about five minutes on a laptop CPU.

Each example prints a table in which every reproduced value appears next to the value reported in the paper, together
with a column that indicates whether the two agree. All values agree at the precision printed in the paper. The examples
use the paper's data splits and random seeds, so the agreement holds for every repetition and not only for the averages.

| Section | Result of the paper | Content |
|---|---|---|
| 1. Regression on `parkinsons` | Table 1, MLP-3 | Mean interval length over ten repetitions at α = 0.1: R2CCP 1.038, kNN-Blend 0.926, LLLA 1.040, MDCP 1.029, FLAGSHIP without denoising 0.920 and FLAGSHIP 0.914, all with valid coverage. A single test sample is then traced through its five axes, its fused score and its prediction interval. |
| 2. Pure-noise axes | Figure 2a | Up to 50 axes that carry no information about the response are appended to the five FLAGSHIP axes. Without denoising, the mean interval length grows with every added axis and increases by 150.6% with 50 axes. With denoising it remains within 1.4% of the original length up to 20 added axes and increases by 9.8% with 50. |
| 3. A 41-axis library | Figure 2b | Nested sub-libraries of 5, 14, 23, 32 and 41 axes, from FLAGSHIP to an uncurated library of 41 methods. Without denoising, the additional axes lengthen the intervals by up to 16%. Denoising shortens the intervals of the 23-axis and 41-axis libraries by 3.7% and 4.9%. The section also plots the eigenvalue spectrum of the projection and the contribution of each original axis to the retained directions. |
| 4. Classification on CIFAR-100 | Table 16, Appendix J | The same module applied to a library of 20 axes computed from a seven-head ResNet-50. The fused score yields the smallest prediction sets at both levels, with mean set sizes of 14.93 at α = 0.1 and 2.71 at α = 0.2. At α = 0.2 this is 17.6% smaller than the best single-axis method. |

## Using CPFF on your own data

### Input format

An axis is a nonconformity curve, a score for every candidate label of every sample, where lower values indicate more
plausible candidates. For a predictive density over the candidates, a natural axis is one minus the density. A library of
`d` methods evaluated on `n` samples and `C` candidates is stored as an array of shape `(d, n, C)`, called an axis stack.
In regression, the candidates are the centers of `C` bins that cover the range of the response. In classification, they
are the classes.

The calibration data are divided into two disjoint parts. The projection and the cells are fitted on the first part,
`D_build`, and the conformal threshold is computed on the second part, `D_recal`. Any other component that is learned
from data, such as a neighbor index used to construct an axis, must also be fitted on `D_build` only.

### Regression

The following example is self-contained and runs in a few seconds. It combines two predictive densities with different
views of the noise level into one fused score.

```python
import numpy as np
from cpff import CPFF, bin_index, conformal_quantile, score_at, intervals

rng = np.random.default_rng(0)
n, bins = 3000, np.linspace(-3, 3, 50)                 # samples and the grid of candidate responses
x = rng.uniform(-2, 2, n)
y = np.clip(np.sin(2 * x) + (0.2 + 0.3 * np.abs(x)) * rng.standard_normal(n), -3, 3)

def density(center, width):                             # a predictive density over the bins
    p = np.exp(-0.5 * ((bins[None] - center[:, None]) / width[:, None]) ** 2)
    return p / p.sum(1, keepdims=True)

# two methods with different views of the uncertainty: a homoscedastic and a heteroscedastic density
S = 1 - np.stack([density(np.sin(2 * x), np.full(n, 0.6)),
                  density(np.sin(2 * x) + 0.1 * rng.standard_normal(n), 0.2 + 0.3 * np.abs(x))])   # (d, n, C)

build, recal, test = np.split(rng.permutation(n), [750, 1500])
model = CPFF().fit(S[:, build], bin_index(y[build], bins))                          # fitted on D_build only
q = conformal_quantile(score_at(model.score(S[:, recal]), y[recal], bins), alpha=0.1)
length, covered = intervals(model.score(S[:, test]), q, bins, y[test])
print(f"coverage {covered.mean():.3f}, mean interval length {length.mean():.3f}, d' = {len(model.W)}")
```

The example prints a coverage of 0.901 at the target level of 0.9. The three steps are the same for any regression
library.

1. `CPFF().fit(S_build, labels)` fits the projection and the cells on `D_build`, where `labels` are the bin indices of
   the true responses (`bin_index`).
2. `score_at` evaluates the fused score of each `D_recal` sample at its true response by linear interpolation between
   bins, and `conformal_quantile` returns the split-conformal threshold.
3. `intervals` returns, for each test sample, the total length of the prediction set and whether it contains the true
   response. The prediction set is a union of intervals.

### Classification

In classification the true label is itself a candidate, so the calibration scores are read directly from the fused
score, and `prediction_sets` returns a boolean array of shape `(n_test, C)`.

```python
from cpff import CPFF, conformal_quantile, prediction_sets

model = CPFF().fit(S_build, y_build)
q = conformal_quantile(model.score(S_recal)[np.arange(len(y_recal)), y_recal], alpha=0.1)
sets = prediction_sets(model.score(S_test), q)
```

### Configuration

| Argument of `CPFF` | Default | Meaning |
|---|---|---|
| `project` | `True` | Apply the Fisher-SNR projection before the cells are built |
| `tau` | `1.5` | Threshold on the generalized eigenvalues that determines the number of retained directions `d'` |
| `n_keep` | `None` | Fixed number of retained directions, which overrides `tau` when given |
| `readout_k` | `2` | Number `K` of nearest cells whose scores are averaged to obtain the fused score |

The defaults reproduce the paper's FLAGSHIP configuration with denoising. `CPFF(project=False, readout_k=1)` is the
configuration without denoising. After fitting, `model.W` holds the projection, `model.eigenvalues` the generalized
eigenvalues from which `d'` is chosen, and `model.D` the cell scores.

### Constructing axes

`cpff.py` also provides the building blocks of the axes used in the paper.

| Function or class | Purpose |
|---|---|
| `KNNDensity` | Local label density of the nearest `D_build` samples in a feature space, the local component of kNN-Blend. On `D_build` itself, call it with `exclude_self=True` so that no sample is its own neighbor. |
| `KronLLLA` | Predictive density of a last-layer Laplace approximation with a Kronecker-factored generalized Gauss-Newton matrix, used for the LLLA axis |
| `aps_scores`, `raps_scores`, `saps_scores`, `rank_scores`, `eraps_scores`, `tsraps_scores` | Standard classification nonconformity scores computed from a predictive distribution |
| `type_scales`, `axis_scales` | Scale factors, fitted on `D_build`, that bring score axes to the scale of the density axes before the cells are built |
| `multi_dim_cp` | The Multi-Dimensional Conformal Prediction algorithm of the MDCP paper, used as a baseline |

Axes of different types, for example densities and APS scores, should be rescaled with `type_scales` (regression) or
`axis_scales` (classification) before fitting, since the cells are defined by Euclidean distances.

## Method

The following summary uses the notation of the paper. Section 3 of the paper gives the full description, and Appendix B
of the supplementary material gives the proofs.

- **Fisher-SNR projection.** Let `M` be the second moment of the per-sample contrasts between the true-label point and
  the mean of the false-candidate points, and let `S_w` be the pooled within-class scatter of true and false points, both
  computed on `D_build`. The projection retains an orthonormal basis of the generalized eigenvectors of `M v = λ S_w v`
  whose eigenvalues exceed `τ`, that is, the directions along which the separation between true and false candidates
  exceeds the within-class variability.
- **Cells.** The projected true-label points of `D_build` are the centers of a Voronoi partition. A cell `l` with `T_l`
  true-label centers and `F_l` false candidates receives the score `D_l = 1 + F_l / T_l`.
- **Nearest-cell averaging.** The fused score of a candidate is the mean of `D_l` over its `K` nearest cells. Averaging
  reduces the variance of the estimated cell scores. Projection and averaging together constitute the denoising step.
- **Calibration.** The threshold is the `⌈(n + 1)(1 − α)⌉`-th smallest fused score of the `n` samples of `D_recal` at
  their true labels. The prediction set contains every candidate whose fused score does not exceed the threshold.

Since the projection and the cells are fitted on `D_build`, the fused score is a fixed function of the input and the
candidate on `D_recal` and the test data. The coverage guarantee of split conformal prediction therefore applies to every
library of axes.

## Implementation notes

- In regression, the calibration score of a sample is its fused score interpolated at the true response, for CPFF and
  for every single-score baseline in the notebook.
- `KNNDensity` uses an exact nearest-neighbor search in the standardized feature space.
- In the classification example, the single-score baselines follow the released MDCP code, which uses the order
  statistic immediately above the one returned by `conformal_quantile`. All CPFF results use `conformal_quantile`.

## Citation

```bibtex
@inproceedings{tawachi2027cpff,
  title     = {A Unified Framework for Combining Conformal Prediction Methods via Multidimensional Nonconformity},
  author    = {Tawachi, Yam and Laufer-Goldshtein, Bracha},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
