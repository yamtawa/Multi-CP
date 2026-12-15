# CPFF: A Unified Framework for Combining Conformal Prediction Methods

Code for the paper **A Unified Framework for Combining Conformal Prediction Methods via Multidimensional
Nonconformity** (Tawachi and Laufer-Goldshtein, AAAI 2027). The paper's technical appendices (App. A to J) are in
[`supplementary_material.pdf`](supplementary_material.pdf).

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
eigenvectors of `M v = lambda S_w v` whose eigenvalue exceeds `tau = 1.5`, that is, every direction in which the
true-versus-false signal clearly exceeds the within-class noise. The number of retained directions `d'` is chosen by that
rule, not by hand.

**Cells and the fused score.** The projected true-label points of `D_build` are the centers of a Voronoi partition of the
space. Each cell `i` receives the score `D_i = 1 + F_i / T_i`, where `T_i` is the number of true-label points at its
center and `F_i` the number of false candidates that fall into it. A cell with few false candidates per true label is a
region where labels are usually correct.

**Nearest-cell averaging.** A single cell score is estimated from few points and is noisy. The fused nonconformity score
of a (sample, candidate) pair is therefore the mean of `D_i` over its `K = 2` nearest cells, which lowers the variance of
the estimate at the price of a little bias. The projection and the averaging together form the paper's denoising step.
Without denoising (no projection, `K = 1`) the score is that of the single nearest cell.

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
| 5, **LLLA** | a last-layer Laplace density: for each ensemble member, a Kronecker-factored Laplace approximation of its final layer fitted on `D_build` (prior precision by marginal likelihood) and its probit predictive density, averaged over the three members, which widens the density where the final layer is uncertain |

The three members see the problem the same way three times, kNN-Blend sees the local response structure, LLLA sees the
model's own uncertainty. The paper shows that these complementary views, fused through the cells, shorten intervals by
14.0% on average relative to R2CCP across five datasets and three backbones at valid coverage, and that the same library
beats averaging the scores, majority voting over the sets, and learned score-fusion rules.

## What is in this folder

| file | content |
|---|---|
| [`cpff.py`](cpff.py) | the whole method: the feature-based axes (`KNNDensity`, `KronLLLA`), the classification score axes (`aps_scores`, `raps_scores`, `saps_scores`, `rank_scores`, `entropy_reweight`, `eraps_scores`, `tsraps_scores`, `fit_temperature`), the scaling of heterogeneous axes (`axis_scales`, `type_scales`), the Fisher-SNR projection (`fisher_projection`), the cells with nearest-cell averaging (`CPFF`), the MDCP algorithm (`multi_dim_cp`), and the split-conformal step (`conformal_quantile`, `score_at`, `intervals`, `prediction_sets`) |
| [`demo.ipynb`](demo.ipynb) | the four examples below, with their outputs saved |
| [`supplementary_material.pdf`](supplementary_material.pdf) | the paper's technical appendices A to J |
| `outputs/parkinsons_MLP-3.npz` | outputs of the paper's MLP-3 backbones on the 2,938 calibration and test samples of `parkinsons` (standardized targets, 50 bins): a single R2CCP model and members 1 to 3 of the R2CCP ensemble (densities, penultimate features, logits and last-layer weights, which the Laplace axis needs), and the ensemble feature space of kNN-Blend |
| `outputs/pool41/` | the 41-axis library of `parkinsons`, one file per repetition with the `D_build`, `D_recal` and test curves (41 x n x 50), computed by the paper's pipeline and stored in the order in which the nested sub-libraries add them |
| [`../MDCP/outputs`](../MDCP/outputs) | the seven-head ResNet-50 outputs on CIFAR-100 of the MDCP paper, used by the classification example |

An axis stack is an array of shape `(d, n_samples, n_candidates)`. The core of a regression run, given the stacks of
`D_build`, `D_recal` and the test set, is three lines:

```python
model = CPFF().fit(S_build, ybin_build)                                        # projection + cells, D_build only
q = conformal_quantile(score_at(model.score(S_recal), y_recal, bins), alpha)   # one split-conformal threshold
length, covered = intervals(model.score(S_test), q, bins, y_test)              # the prediction sets
```

`CPFF()` is FLAGSHIP's denoising (`tau = 1.5`, `K = 2`) and `CPFF(project=False, readout_k=1)` the variant without
denoising. `model.W` is the fitted projection, `model.eigenvalues` the spectrum it was chosen from, and `model.D` the
cell scores. For classification, `prediction_sets` replaces `intervals` and the scores at the true label are read
directly, since the candidates are discrete.

## The four examples in the notebook

Every example reproduces a result of the paper from the stored outputs, and every table in the notebook prints the
paper's value next to the value computed there. All of them match at the paper's printed precision. The notebook runs
in about five minutes on a laptop CPU.

**1. Regression on `parkinsons` (main table, MLP-3).** Over the paper's ten calibration/test splits, the mean interval
length is 1.038 for R2CCP, 0.926 for kNN-Blend, 1.040 for LLLA, 1.029 for MDCP (the three members through the cells),
0.920 for FLAGSHIP without denoising and 0.914 for FLAGSHIP, all at valid coverage. One test sample is then traced
through its five axes, its fused score and its interval.

**2. Pure-noise axes (Fig. 2a).** Up to 50 axes that carry no information about `y` are appended to the five FLAGSHIP
axes. Without denoising the intervals grow with every noise axis, by 150.6% with 50 of them. With denoising the
projection keeps about five directions and the intervals stay within 1.4% of the clean library up to 20 noise axes
(+9.8% with 50).

**3. The 41-axis library (Fig. 2b).** The five FLAGSHIP axes plus 36 uncurated ones: conformal histogram regression, a
gradient-boosted residual density, a CQR interval rendered as a density, per-member APS and RAPS scores, four
temperature reshapes, a kernel density, conformal Bayes, the marginal histogram, three MC-dropout passes, a second
kNN-Blend, and sixteen per-input difficulty scores. On nested sub-libraries, the raw extra axes lengthen the intervals by
up to 16%, and denoising shortens the 23- and 41-axis libraries by 3.7% and 4.9% while keeping 17 and 19 of their
directions. The notebook also plots the generalized eigenvalue spectrum the projection chose from and how much of each
original axis survives it.

**4. Classification on CIFAR-100 (supplement, App. J).** The same code on a library of 20 axes: the seven head densities
of the MDCP backbone, five classification scores computed on their mean (APS, RAPS, SAPS, RANK and entropy-reweighted
APS), and kNN-Blend applied to each head and to the mean. The notebook reproduces every row of the paper's table,
single-score methods, kNN-Blend, Multi-Dim CP and the two CPFF rows. The 20-axis fusion gives the smallest sets at both
levels: 14.93 classes at `alpha = 0.1` and 2.71 at `alpha = 0.2`, a 17.6% reduction relative to the best single-axis
method at `alpha = 0.2`.

## Notes on the implementation

- **Conformal threshold.** `conformal_quantile` returns the `ceil((n + 1)(1 - alpha))`-th smallest calibration score,
  the order statistic the coverage guarantee calls for, and the rule the paper uses for every CPFF row. In the
  classification example the single-score rows follow the released MDCP code, which takes the order statistic just
  above the exact one.
- **Calibration at the true response.** In regression the calibration score of a sample is its fused curve
  interpolated at the true `y`, for every method including the R2CCP anchor.
- **Neighbors.** kNN-Blend uses an exact nearest-neighbor search in the standardized feature space, and the query point
  is excluded from its own neighborhood on `D_build`, where it would otherwise leak its label.
- **Scaling of heterogeneous axes.** Score axes (APS and the like) do not live on the scale of a density. Before the
  cells are built, every score type is rescaled on `D_build` to the pooled standard deviation of the density axes
  (`type_scales` in regression, `axis_scales` in classification).
- **Splits and seeds.** The examples use the paper's splits and random seeds, so the per-repetition lengths and set
  sizes match the paper's runs, not only their means.
