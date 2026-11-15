# Experiment log

It is already at the root of your repository; fill it in as you go.

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference, your own run | Reference baseline, scored on the same four `group_strict` folds | `configs/reference.yaml` | 0.1703 | 0.1844 | 0.2286 | 0.1776 | 0.1937 | yes |
| 1 | learning rate 2e-3 → 1e-3 | A lower learning rate may make training more stable | `configs/lr1e-3.yaml` | 0.1791 | 0.1864 | 0.2331 | 0.1778 | 0.1974 | no |
| 2 | 12 → 8 epochs | Validation RMSE reached its minimum before the final epoch in several folds; a shorter fixed schedule may limit overfitting | `configs/epochs8.yaml` | 0.1767 | 0.1878 | 0.2263 | 0.1785 | 0.1950 | no |
| 3 | train only `eval_ok=1` | The scored metric excludes these 47 low-resolution images, so removing them from training may better match the scored distribution | `configs/eval-ok-only.yaml` | 0.1841 | 0.1844 | 0.2293 | 0.1752 | 0.1959 | no |
| 4 | image size 768 → 1024 | The cache preserves this resolution; the larger input may retain fine blur detail relevant to usability | `configs/image1024.yaml` | 0.1638 | 0.1749 | 0.2190 | 0.1744 | 0.1866 | yes |
| 5 | dropout 0 → 0.1 | Light regularization may reduce overfitting at the higher image resolution | `configs/image1024_dropout.yaml` | 0.1669 | 0.1691 | 0.2187 | 0.1791 | 0.1876 | no |
| 6 | widths `[8,16,32,64]` → `[12,24,48,96]` | More channel capacity may represent the sparse-page patterns better | `configs/wide1024.yaml` | 0.1538 | 0.1672 | 0.2224 | 0.1760 | 0.1852 | yes |
| 7 | average predictions from steps 4 and 6 | Their different capacities may provide complementary errors and reduce variance | `configs/image1024.yaml` + `configs/wide1024.yaml` | 0.1568 | 0.1694 | 0.2197 | 0.1740 | 0.1845 | yes |
| 8 | batch size 32 → 16 for the wide ensemble component | Smaller updates may improve generalization without changing the model or the other ensemble member | `configs/image1024.yaml` + `configs/wide1024_batch16.yaml` | 0.1569 | 0.1675 | 0.2176 | 0.1740 | 0.1835 | yes |
| 9 | stem stride 4 → 2 for the wide ensemble component | A finer early feature map may retain subtle blur and text detail | `configs/image1024.yaml` + `configs/wide1024_stride2_batch16.yaml` | 0.1538 | 0.1690 | 0.2129 | 0.1676 | 0.1797 | yes |

**Selected submission:** step __, `submissions/<file>.csv`, public RMSE ____,
checkpoint `<path or link>`.
