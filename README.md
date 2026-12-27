# PML-DIC · Partial Multi-Label Learning

**[学生交接说明 · 全文重写、逐图重画和实验复核](HANDOFF.md)**

## Reproduce the figures

[绘图代码、数据和中文说明](figures/README.md) · [Plotting inputs and Python scripts](figures/)

Use a separate Python environment for the plotting dependencies. From the repository root, run

~~~bash
python -m pip install -r figures/requirements.txt
python figures/reproduce.py --out plots
~~~

## Reproduce the Birds results

This release reproduces the Birds entries in Table 1 of *Direct and Indirect Label Comparisons for Partial Multi-Label Learning*. Birds contains 645 recordings, 260 precomputed features and 19 labels. The example uses five frozen outer folds at each of the two candidate ambiguity levels.

```bash
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python prepare_data.py
python reproduce.py
```

Tested on Windows with CPython 3.13.9 and CPU PyTorch 2.12.1. The data setup downloads and verifies the public [Birds ARFF from OpenML](https://www.openml.org/d/40588), converts the nominal location attribute to its zero-based ARFF index and applies the two frozen candidate additions bundled in `data/candidate_additions.npz`. The observed candidates and the evaluation labels are saved separately. No audio recordings are copied. You can supply the same downloaded ARFF as a local file with `python prepare_data.py --arff birds.arff`.

Dataset authors and citation are documented by [Mulan](https://mulan.sourceforge.net/datasets-mlc.html). See F. Briggs et al., *Acoustic classification of multiple simultaneous bird species: A multi-instance multi-label approach*, JASA 131(6), 2012. The MIT license in this repository applies to the algorithm and scripts.

## Expected results

Percentages are means over the five frozen folds. Table 1 prints AP and RL. The evaluation script also checks all five archived metrics for every fold.

| Candidate ambiguity | AP ↑ | RL ↓ | OE ↓ | Coverage ↓ | AUC ↑ |
|---|---:|---:|---:|---:|---:|
| 100% | 61.59 | 18.73 | 41.03 | 13.46 | 73.76 |
| 200% | 58.86 | 18.81 | 44.58 | 13.53 | 74.07 |

To check the table, group the output by ambiguity level, average the five values of each metric and multiply by 100 before rounding. The ten fits cover one dataset. Assessing the contribution of indirect comparisons requires the matched controls in Table 2.

## How to handle examples with no relevant labels

Coverage in Figure 2 is the last relevant rank minus one, divided by the number of labels. The archived convention sets the rank to zero for an empty truth set, so such an example contributes −1/q. Birds contains 294 of these examples among 645 rows and has 19 labels.

Run the following command from the repository root. It uses the [fold scores](figures/data/scores_by_fold.csv) and [aggregate fold counts](data/coverage_counts.csv). No features, individual labels or model fits are needed.

~~~bash
python coverage_check.py
~~~

For Birds at 100% ambiguity, the original mean is 13.46%. Assigning zero loss to empty truth sets gives 15.85%. Omitting those examples gives 29.12%. Apply each change **within each fold** before averaging the five folds. Although absolute values can change, the ordering of all eight methods is unchanged within each of the 29 settings. This is a post hoc check of Coverage only.

## Parameters

For exact reproduction use the validation-selected values recorded in `data/reference.json`. The rows give the kernel family (`G` or `N`), bandwidth factor, ridge coefficient and exponent η. The original procedure uses binary candidate sets for four-block training-side selection. The included runner uses the already selected values and then refits the kernel model from scratch. Test labels are read after predictions are written. No historical predictions are inputs to the learner.

For a new dataset use the search candidates `GATE`, `RIDGE` and `EXP` in `learner.py` with the candidate-utility criterion in `tune.py`. Select a configuration within the training fold. On Birds, the normalized-distance kernel with factor 0.25–1 and ridge 0.25–1 is a starting range supported by the selected configurations. The exact frozen values differ across folds and ambiguity conditions.
