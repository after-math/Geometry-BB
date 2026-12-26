# Geometry-BB

**Nearest Is Not Always Best: Source-Anchored Boundary Selection for Minimum-L2 Adversarial Attacks**

Jiaming Cheng, Geqing Ma, Lei Zhong, Yuhao Huang, Sichen Guo · Xiangtan University · 2026 preprint

[中文说明](README.zh-CN.md) · [Reference implementation](geometry_bb/search.py) · [Result verification](scripts/verify_results.py) · [Data guide](data/README.md)

Which class boundary should a minimum-norm search follow? At the current point, boundary A is just 0.05 away and boundary B is 0.20 away. From the original image, the distances are 0.45 and 0.20. Geometry-BB ranks candidate boundaries by the perturbation required **from the original image**. This can reverse the choice even for a linear classifier.

<p align="center">
  <img width="580" src="data/boundary_selection.png" alt="Example where the current point favors A and the original input favors B">
</p>

## Verify the results

After cloning or downloading this repository, run the following from its root. Only the Python standard library is required for this step.

```bash
python3 scripts/verify_results.py
```

The verifier recomputes 70 main-table rows from **184,268 trials** on 13,162 clean-correct model–input pairs, checks budgets and paired coverage, and reapplies Holm correction to the supplied permutation p-values. It also rebuilds 1,000 empirical reference distances from 3,000 baseline trials, checks 42 quality and cost summaries, and reads 6,000 serial timing records.

## Results

At 100 propagations per input, the following methods reach a stable distance within 1.10 times an independent empirical reference. The reference is the best stable result of Native BB, ALMA and FMN at 2,000 propagations. It is an estimate of the achievable distance. Each of five models contributes 200 references.

| Method | Reached the target | Mean capped propagations |
| --- | ---: | ---: |
| **Geometry-BB** | **865 / 1,000** | **37.314** |
| Budget-Adapted BB | 783 / 1,000 | 45.962 |
| Native BB | 694 / 1,000 | 46.146 |
| ALMA | 741 / 1,000 | 66.280 |
| FMN | 587 / 1,000 | 56.486 |
| SuperDeepFool | 239 / 1,000 | 85.042 |
| Targeted FAB | 297 / 1,000 | 74.265 |

Non-attainers incur the full budget. The metric above differs from the success rate for any misclassification. On the main cohort, Geometry-BB has the lowest failure-aware score on five of five models at budget 100 and three of five at budget 200. ALMA has the lowest score on standard CIFAR-10 and standard ImageNet at budget 200.

![Propagation and serial-time attainment curves, including non-attainers](data/attainment.png)

**Compute and elapsed time differ.** One image forward or one scalar input vector–Jacobian product (VJP) costs one propagation. At budget 100 the mean capped cost is 19.1% lower than Native BB. On the separate standard ImageNet timing subset, a complete Geometry-BB run averages **2.010 s** compared with **1.445 s** for Native BB. The time curves use recorded events during propagation-limited runs. They cannot establish the outcome of stopping each method at an equal wall-clock deadline.

## Run the example

Use Python 3.11 or 3.12. The example runs on a CPU with a two-pixel classifier and has a known distance infimum of 0.2. The first Foolbox call compiles a Numba solver.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m geometry_bb.demo
python -m unittest discover -s tests -v
```

For a deterministic local classifier, supply one clean-correct FP32 NCHW tensor in the unit box. Put normalization inside the model and return logits for at least three classes. Use a separate FP64 copy for the optional stability check.

```python
from copy import deepcopy
from geometry_bb.search import search

model.eval()
result = search(model, x0, int(y), budget=100, rule="source")
print(result.cost, result.l2)
point, stable_l2 = result.verify(deepcopy(model).double().eval())
```

A missing success returns `None` and an infinite distance. FP64 verification only reads successful FP32 records after search. Choose `rule="distance"` or `rule="logit"` for matched two-candidate controls. Run 100 and 200 as independent budgets.

## Implementation

1. Check the clean prediction and choose the initial competitor. After five FAB updates, compare the incumbent with the highest-logit alternative. Both scalar input gradients are charged.
2. Project the original input onto each linearized error halfspace intersected with the pixel box. Rank by half the squared displacement, retaining the incumbent on ties. The complete prefix costs 39 of its 40 propagations.
3. Hand the closest verified FP32 seed to fixed-class Brendel–Bethge refinement. Without a seed, continue FAB. Reserve up to three final forwards for interpolation along the best segment.

The [geometry solver](geometry_bb/geometry.py) and [figure scripts](scripts/plot_figures.py) come from the research code. The single-image driver adapts the original budget, refresh, handoff and final-search routines for local use. It calls [Foolbox](https://github.com/bethgelab/foolbox) for the L2 trust-region solver. The portable FAB projection uses a CPU scalar root solve. To use the historical FP32 projector, pass `projector=projection_l2` imported from `autoattack.fab_projections` in an environment with [AutoAttack](https://github.com/fra31/auto-attack) installed. Floating-point differences can change the trajectory.

The archived metrics came from the original GPU experiments. This release supports calculation checks, figure regeneration and single-image evaluation. It omits datasets, weights, cluster launchers and the six end-to-end baseline runners. The local example is a correctness check on a known problem. Reproducing the full GPU campaign also requires the original benchmark environment and inputs.

## Regenerate figures

```bash
python -m pip install -r requirements-figures.txt
MPLBACKEND=Agg python scripts/plot_figures.py
```

Figures 3–5 and four appendix plots are written to `outputs/` in PDF, SVG and PNG. See the [data guide](data/README.md) for cohort definitions, hardware and interpretation.
