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

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? | submission CSV |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference, your own run | Reference baseline, scored on the same four `group_strict` folds | `configs/reference.yaml` | 0.1703 | 0.1844 | 0.2286 | 0.1776 | 0.1937 | yes | `submissions/step00_reference_cv.csv` |
| 1 | learning rate 2e-3 → 1e-3 | A lower learning rate may make training more stable | `configs/lr1e-3.yaml` | 0.1794 | 0.1903 | 0.2309 | 0.1799 | 0.1979 | no | `submissions/step01_lr1e-3_cv.csv` |
| 2 | 12 → 8 epochs | Validation RMSE reached its minimum before the final epoch in several folds; a shorter fixed schedule may limit overfitting | `configs/epochs8.yaml` | 0.1767 | 0.1878 | 0.2263 | 0.1785 | 0.1950 | no | `submissions/step02_epochs8_cv.csv` |
| 3 | train only `eval_ok=1` | The scored metric excludes these 47 low-resolution images, so removing them from training may better match the scored distribution | `configs/eval-ok-only.yaml` | 0.1841 | 0.1844 | 0.2293 | 0.1752 | 0.1959 | no | `submissions/step03_eval_ok_only_cv.csv` |
| 4 | image size 768 → 1024 | The cache preserves this resolution; the larger input may retain fine blur detail relevant to usability | `configs/image1024.yaml` | 0.1638 | 0.1749 | 0.2190 | 0.1744 | 0.1866 | yes | `submissions/step04_image1024_cv.csv` |
| 5 | dropout 0 → 0.1 | Light regularization may reduce overfitting at the higher image resolution | `configs/image1024_dropout.yaml` | 0.1669 | 0.1691 | 0.2187 | 0.1791 | 0.1876 | no | `submissions/step05_image1024_dropout_cv.csv` |
| 6 | widths `[8,16,32,64]` → `[12,24,48,96]` | More channel capacity may represent the sparse-page patterns better | `configs/wide1024.yaml` | 0.1538 | 0.1672 | 0.2224 | 0.1760 | 0.1852 | yes | `submissions/step06_wide1024_cv.csv` |
| 7 | average predictions from steps 4 and 6 | Their different capacities may provide complementary errors and reduce variance | `configs/image1024.yaml` + `configs/wide1024.yaml` | 0.1568 | 0.1694 | 0.2197 | 0.1740 | 0.1845 | yes | `submissions/step07_image1024_wide1024_ensemble.csv` |
| 8 | batch size 32 → 16 for the wide ensemble component | Smaller updates may improve generalization without changing the model or the other ensemble member | `configs/image1024.yaml` + `configs/wide1024_batch16.yaml` | 0.1569 | 0.1675 | 0.2176 | 0.1740 | 0.1835 | yes | `submissions/step08_batch16_ensemble.csv` |
| 9 | stem stride 4 → 2 for the wide ensemble component | A finer early feature map may retain subtle blur and text detail | `configs/image1024.yaml` + `configs/wide1024_stride2_batch16.yaml` | 0.1538 | 0.1690 | 0.2129 | 0.1676 | 0.1797 | yes | `submissions/step09_stride2_ensemble.csv` |
| 10 | family-balanced sampling for the wide stride-2 component | The `sparse` family remains much harder than the others; equal-family sampling may improve its representation | `configs/image1024.yaml` + `configs/wide1024_stride2_batch16_balanced.yaml` | 0.1576 | 0.1671 | 0.2168 | 0.1643 | 0.1805 | no | `submissions/step10_family_balanced_ensemble.csv` |
| 11 | use the wide stride-2 model without the image1024 ensemble member | The wide member alone may avoid averaging in errors from the weaker base model | `configs/wide1024_stride2_batch16.yaml` | 0.1492 | 0.1683 | 0.2091 | 0.1666 | 0.1772 | yes | `submissions/step11_wide_stride2_cv.csv` |
| 12 | grayscale → RGB input | Color cues may contain useful information about lighting and photograph quality | `configs/rgb_wide1024_stride2_batch16.yaml` | 0.1713 | 0.1659 | 0.2066 | 0.1682 | 0.1805 | no | `submissions/step12_rgb_stride2_cv.csv` |
| 13 | 12 → 10 epochs for the stride-2 model | Several folds reached lower validation RMSE before the final epoch | `configs/wide1024_stride2_batch16_epochs10.yaml` | 0.1653 | 0.1641 | 0.2134 | 0.1727 | 0.1827 | no | `submissions/step13_stride2_epochs10_cv.csv` |
| 14 | fine-tune pretrained ResNet-18 on RGB | ImageNet features may transfer better to page texture and blur than the small network trained from scratch | `configs/pretrained_resnet18.yaml` | 0.1188 | 0.1290 | 0.1550 | 0.1354 | 0.1371 | yes | `submissions/step14_pretrained_resnet18_cv.csv` |
| 15 | 12 → 10 epochs for pretrained ResNet-18 | Several folds had their lowest validation error near epochs 10–11 | `configs/pretrained_resnet18_epochs10.yaml` | 0.1182 | 0.1248 | 0.1602 | 0.1314 | 0.1368 | yes | `submissions/step15_pretrained_resnet18_epochs10_cv.csv` |
| 16 | image size 768 → 1024 for pretrained ResNet-18 | More pixels may preserve the fine blur cues that dominate the target | `configs/pretrained_resnet18_1024_epochs10.yaml` | 0.1181 | 0.1296 | 0.1574 | 0.1382 | 0.1387 | no | `submissions/step16_pretrained_resnet18_1024_cv.csv` |
| 17 | ResNet-18 → ResNet-34 | A deeper pretrained feature extractor may model page texture and blur better | `configs/pretrained_resnet34.yaml` | 0.1181 | 0.1239 | 0.1549 | 0.1304 | 0.1346 | yes | `submissions/step17_pretrained_resnet34_cv.csv` |
| 18 | average pretrained ResNet-18 and ResNet-34 predictions | Different pretrained feature extractors may provide complementary errors | `configs/pretrained_resnet18_epochs10.yaml` + `configs/pretrained_resnet34.yaml` | 0.1127 | 0.1213 | 0.1544 | 0.1287 | 0.1325 | yes | `submissions/step18_resnet18_resnet34_ensemble.csv` |
| 19 | image size 768 → 1024 for pretrained ResNet-34 | More image detail may help the deeper pretrained model detect blur | `configs/pretrained_resnet34_1024.yaml` | pending | pending | pending | pending | pending | pending | pending |

Each submission CSV was generated by averaging the four corresponding fold checkpoints. For ensemble steps, the two model groups are averaged as well. These are valid comparison submissions, not full-training (`--fold all`) checkpoints.

**Current best local OOF candidate:** step 18, `submissions/step18_resnet18_resnet34_ensemble.csv`, OOF RMSE 0.1325. It has not been uploaded to Kaggle, so its public/private score is unknown.
