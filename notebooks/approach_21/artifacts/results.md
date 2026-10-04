# Approach 21 results

**Public champion remains A15-B: 0.50631. These are local results; no A21 public score is known.**

## Teacher and student comparison

| Candidate | Ordinary OOF | Complete OOF | Domain OOF | Latest fold | Fold SD | Worst fold |
|---|---:|---:|---:|---:|---:|---:|
| A15_B | 0.898637 | 0.393557 | 0.486777 | 0.866338 | 0.351590 | 1.617306 |
| normal_full_data | 0.971847 | 0.439708 | 0.502231 | 0.975893 | 0.375239 | 1.731512 |
| normal_student | 1.013121 | 0.472821 | 0.555433 | 0.923173 | 0.368187 | 1.731814 |
| T1 | 0.625806 | 0.232128 | 0.275440 | 0.607065 | 0.301852 | 1.200678 |
| T2 | 0.624212 | 0.213555 | 0.262865 | 0.602042 | 0.326367 | 1.257364 |
| T3 | 0.545707 | 0.185379 | 0.233589 | 0.507040 | 0.291875 | 1.107786 |
| T4 | 0.550839 | 0.185280 | 0.237454 | 0.511315 | 0.300002 | 1.133414 |
| T4_lambda_0.50 | 0.985796 | 0.433411 | 0.512183 | 0.940168 | 0.380219 | 1.735820 |
| T4_lambda_0.50_reliable | 0.993636 | 0.441099 | 0.516064 | 0.941418 | 0.377503 | 1.730196 |
| mlp_normal | 1.006617 | 0.404078 | 0.499995 | 0.889079 | 0.362079 | 1.697160 |
| mlp_distilled | 0.949419 | 0.399897 | 0.504677 | 0.899462 | 0.374182 | 1.699089 |
| blend_0.20_zero | 0.895213 | 0.384580 | 0.481936 | 0.860786 | 0.356238 | 1.623622 |
| blend_0.30_zero | 0.894390 | 0.381135 | 0.480525 | 0.858614 | 0.358705 | 1.628008 |

- T3 improves ordinary teacher OOF over the matched normal student by 46.1%. Teacher inputs are unavailable at inference; this is an information benchmark.
- Best GBDT: **T4_lambda_0.50**; selection diagnostic improves 11.4% over matched lambda=1.
- Selected standalone distilled model: **mlp_distilled**. Beats the full-data normal model on the selection diagnostic: **True**.
- Reliability weighting improves the uniform selection diagnostic: **False**.
- Normalized signed-error correlation with A15-B: **0.988418**. High correlation limits the scope for a large ensemble gain.
- Neural comparison: Tested normal and dual-loss MLP. Optional representation distillation and pretraining were not pursued.
- The distilled MLP improves ordinary and complete-history OOF versus its normal MLP, but its domain-weighted score and latest fold are worse. Transfer is mixed, not uniform.

## Submission pack

| File | Candidate | Zero rate | Changed rows vs champion |
|---|---|---:|---:|
| submission_A.csv | mlp_distilled | 17.21% | 60,507 |
| submission_B.csv | blend_0.20_zero | 40.73% | 41,659 |
| submission_C.csv | blend_0.30_zero | 40.73% | 42,127 |

**First trial: submission_B.csv** (blend_0.20_zero). Selection diagnostic change versus A15-B: -0.003079. This is an exploratory candidate, not evidence of a large public improvement.

**Second:** try submission_C.csv only if B clearly improves the public champion. If B ties or loses, retain A15-B and do not spend the next slot on the stronger version. Submission A is an ablation candidate, not the first recommendation.

Best zero-preserving blend by the selection rule: **blend_0.30_zero**. Best non-preserving blend: **blend_0.10_free**. Optional D is created only if its predefined gain and fold-win gates pass.

## Interpretation and limits

Future occupancy and shows are strongly informative, but much of that information cannot be reconstructed from three opening days with these students. Distillation helps its matched student; compare against the full-data normal baseline before attributing practical gains to it. There is no demonstrated large leap over A15-B.

Continue distillation only if the conservative public trial confirms useful complementary information. The current evidence does not justify a large neural/representation-distillation expansion.

The selection diagnostic averages complete-history and domain-weighted MASE on folds 1-4. Fold 5 was excluded from current selection but inspected in previous experiments. The historical/test coverage mismatch makes ordinary OOF and public MASE non-comparable in level.

See `paired_film_uncertainty.csv` for stratified film-bootstrap intervals. These are descriptive and do not account for candidate selection or future distribution shift.

## Verified

- 35,959 historical rows; 29,036 strict teacher-OOF rows; 6,923 burn-in exclusions.
- Five purged film folds; no same-film overlap; teacher fitting dates precede teacher target dates.
- Student feature allow-list excludes all future operations and labels.
- Saved selected-model inference matches generated predictions.
- Every submission has 72,611 unique sample-ordered IDs and finite, nonnegative integer tickets.
- Only this experiment folder was written; comparator source/data hashes are recorded.

![Local score comparison](score_comparison.png)

![Lambda comparison](lambda_comparison.png)
