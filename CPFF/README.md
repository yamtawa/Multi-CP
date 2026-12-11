# CPFF: A Unified Framework for Combining Conformal Prediction Methods

Code for the paper **A Unified Framework for Combining Conformal Prediction Methods via Multidimensional
Nonconformity** (Tawachi and Laufer-Goldshtein, 2026).

Conformal prediction turns any nonconformity score into a prediction set with a finite-sample coverage guarantee, but
the size of that set depends entirely on the score, and no single score is the most efficient on every dataset, every
model, or even every test point. Many scores exist, each capturing a different aspect of predictive uncertainty, and
they are usually compared rather than combined. CPFF is a framework for combining them while keeping the guarantee.

## The method

**Axes.** A conformal prediction method is a function that assigns a nonconformity value to every candidate label of a
test point. In regression the candidates are the bins of a discretized target, in classification they are the classes.
CPFF renders every method it combines into such a curve over the common candidate grid and calls it an *axis*. A library
of `d` methods therefore gives every (sample, candidate) pair a point in a `d`-dimensional nonconformity space.

**The build/recalibration split.** The calibration set is split in half. Everything that is learned below is fitted on
the first half, `D_build`, and the conformal threshold is taken on the second half, `D_recal`. Since the fused score is
then a fixed function of the test point and the candidate, the usual exchangeability argument applies unchanged, and the
prediction sets have the nominal finite-sample coverage for any library of axes, in any number.

**Fisher-SNR projection.** Adding axes adds information, but also noise: redundant copies of the same signal and axes that
do not separate true labels from false candidates stretch the geometry of the space without helping. CPFF projects the
stack onto the directions along which the true-label points of `D_build` separate from the false candidates. With `M` the
second moment of the per-sample contrasts between the true-label point and the mean of its false candidates, and `S_w`
the pooled within-class scatter of true and false points, the projection keeps an orthonormal basis of the generalized
eigenvectors of `M v = lambda S_w v` whose eigenvalue exceeds `tau = 1`, that is, every direction in which the
true-versus-false signal exceeds the within-class noise. The number of retained directions `d'` is chosen by that rule,
not by hand.

**Cells and the fused score.** The projected true-label points of `D_build` are the centers of a Voronoi partition of the
space. Each cell `i` receives the score `D_i = 1 + F_i / T_i`, where `T_i` is the number of true-label points at its
center and `F_i` the number of false candidates that fall into it. A cell with few false candidates per true label is a
region where labels are usually correct. The fused nonconformity score of a (sample, candidate) pair is the score of the
cell it falls into.

**Calibration.** Read along the candidates of one sample, `D` is an ordinary one-dimensional nonconformity curve. The
threshold is the split-conformal quantile of `D` at the true labels of `D_recal`, and the prediction set of a test point
collects every candidate whose fused score lies below it: a union of intervals in regression, a set of classes in
classification.

**Relation to MDCP.** [Multi-Dimensional Conformal Prediction](../MDCP) (ICLR 2025) is the special case where the axes
are the scores of several diverse classification heads of one backbone and no projection is applied. CPFF keeps its
cell construction and opens the library to any conformal method.

## FLAGSHIP, the default regression instance

The paper's default library combines five axes computed from an ensemble of three [R2CCP](https://arxiv.org/abs/2404.08168)
regression-as-classification models, each producing a density over the target bins:

| axis | construction |
|---|---|
| 1 to 3 | the bin densities of the three ensemble members |
| 4, **kNN-Blend** | the mean density blended with a local one: a label-smoothed histogram of the 12 nearest `D_build` samples in the standardized penultimate-feature space, with weight 0.3 |
| 5, **LLLA** | the mean density flattened by a last-layer Laplace variance, which widens it where the model's final layer is uncertain |

The three members see the problem the same way three times, kNN-Blend sees the local response structure, LLLA sees the
model's own uncertainty. The paper shows that these complementary views, fused through the cells, shorten intervals by
14.2% on average relative to the best single model across four datasets and three backbones at valid coverage, and that
the same library beats averaging the scores, majority voting over the sets, and learned score-fusion rules.

## What is in this folder

| file | content |
|---|---|
| [`cpff.py`](cpff.py) | the whole method: the two feature-based axes (`KNNDensity`, `LastLayerLaplace`), the classification score axes (`aps_scores`, `raps_scores`, `saps_scores`, `rank_scores`, `entropy_reweight`, `fit_eraps_temperature`), the per-axis scaling (`axis_scales`), the Fisher-SNR projection (`fisher_projection`) and the cells (`CPFF`), and the split-conformal step (`conformal_quantile`, `score_at`, `intervals`, `prediction_sets`) |
| [`demo.ipynb`](demo.ipynb) | the three examples below, with their outputs saved |
| `outputs/parkinsons_MLP-3.npz` | outputs of the paper's MLP-3 backbones on the 2,938 calibration and test samples of `parkinsons`: the bin densities of three R2CCP ensemble members (`ens_density`, 3 x 2938 x 50), their penultimate features averaged over the ensemble (`features`, 2938 x 256), a single R2CCP model (`r2ccp_density`, 2938 x 50), the standardized targets `y` and the 50 bin centers `bins` |
| `outputs/pool41/` | the 41-axis library of the paper's less-curated-library experiment on `parkinsons`, one file per repetition, with the `D_build`, `D_recal` and test stacks (41 x n x 50) and their labels, exactly as the paper's pipeline fed them to the cells |
| [`../MDCP/outputs`](../MDCP/outputs) | the seven-head ResNet-50 outputs on CIFAR-100 of the MDCP paper, used by the classification example |

An axis stack is an array of shape `(d, n_samples, n_candidates)`. The core of a regression run, given the stacks of
`D_build`, `D_recal` and the test set, is three lines:

```python
model = CPFF().fit(S_build, ybin_build)                                        # projection + cells, D_build only
q = conformal_quantile(score_at(model.score(S_recal), y_recal, bins), alpha)   # one split-conformal threshold
length, covered = intervals(model.score(S_test), q, bins, y_test)              # the prediction sets
```

`CPFF(project=False)` gives the raw cells, `model.W` is the fitted projection, `model.eigenvalues` the spectrum it was
chosen from, and `model.D` the cell scores. For classification, `prediction_sets` replaces `intervals` and the scores
at the true label are read directly, since the candidates are discrete.

## The three examples in the notebook

**1. Regression on `parkinsons`.** FLAGSHIP against the R2CCP anchor, MDCP (the three members through the cells) and
FLAGSHIP without the projection, over the paper's ten calibration/test splits, followed by one test sample traced
through its five axes, its fused score and its interval. In the paper (Table 1, MLP-3) the mean interval lengths are
1.056 for R2CCP, 1.025 for MDCP, 0.928 for FLAGSHIP without denoising and 0.925 for FLAGSHIP. The notebook's FLAGSHIP
reproduces the paper's run split by split when the paper's quantile rule is used (see the notes below).

**2. The 41-axis library.** The five FLAGSHIP axes plus 36 uncurated ones: conformal histogram regression, a
gradient-boosted residual density, a CQR interval rendered as a density, per-member APS and RAPS scores, four temperature
reshapes, a kernel density, conformal Bayes, the marginal histogram, three MC-dropout passes, a second kNN-Blend, and
sixteen difficulty measures. Without the projection the 41 raw axes lose the whole gain of FLAGSHIP (+0.7% relative to
R2CCP in the paper), with it about half of the directions are kept and a good part of the gain returns (-3.3%). The
notebook also plots the generalized eigenvalue spectrum the projection chose from and how much of each original axis
survives it.

**3. Classification on CIFAR-100.** The same code on a library of 20 axes: the seven head densities of the MDCP
backbone, five classification scores computed on their mean (APS, RAPS, SAPS, RANK and entropy-reweighted APS), and
kNN-Blend applied to each head and to the mean. This example follows the paper's experiment pipeline step by step
(its splitting protocol, quantile rules and random seeds) and prints the paper's table next to its own: every row that
involves no nearest-neighbour search reproduces the paper's values exactly, split by split, and the kNN-based rows agree
to a few tenths of a class. In the paper (alpha = 0.1) the mean set size is 15.99 for kNN-Blend alone, 25.15 for the
seven head axes through the cells, and 14.15 for the 20-axis fusion, the smallest of the table.

## Notes on the implementation

- **Conformal threshold.** `conformal_quantile` returns the `ceil((n + 1)(1 - alpha))`-th smallest calibration score,
  the order statistic the coverage guarantee calls for. The paper's experiment code used numpy's linearly interpolated
  quantile at level `(n + 1)(1 - alpha) / n`, which lies half an order statistic lower. With that rule `cpff.py`
  reproduces the paper's FLAGSHIP and 41-axis lengths on `parkinsons` to four decimals, split by split, with the same
  retained dimensions; with the order statistic the lengths are up to half a percent longer.
- **The R2CCP anchor.** The paper's R2CCP row comes from the original R2CCP calibration code, which evaluates the
  calibration score on the bin grid rather than by interpolation at the true `y`. The notebook calibrates every method,
  the anchor included, by interpolation, which gives 1.038 instead of 1.056 on `parkinsons`; the improvements relative to
  the anchor are correspondingly about 1.5 points smaller than in the paper's table.
- **Classification.** The CIFAR-100 example mirrors the paper's pipeline: the MDCP code's `higher` quantile for the
  single-score rows, the pipeline's interpolated quantile for the fused scores, its random streams (one stream seeded
  55 for the splits, `9700 + rep` for the single-score randomization, a seed per repetition and axis position inside
  the stacks), and its per-axis rescaling. The only source of difference is the breaking of exact ties among
  neighbour distances in the standardized softmax space, which the pipeline's float32 brute-force search and the exact
  float64 tree used here resolve differently; a rerun of the pipeline itself moves the kNN-based rows by a similar
  amount. The paper's row "CPFF fusion, 20 axes" is the unprojected fusion; the notebook also reports the projected one.
- **Neighbors.** kNN-Blend uses an exact nearest-neighbor search in the standardized feature space; the query point is
  excluded from its own neighborhood on `D_build`, where it would otherwise leak its label.
- **Scaling of heterogeneous axes.** Score axes (APS and the like) do not live on the scale of a density. Before the
  cells are built, `axis_scales` rescales every axis to the pooled standard deviation of the density axes, fitted on
  `D_build`. The stored 41-axis stacks are already scaled.
