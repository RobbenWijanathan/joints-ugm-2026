# Approach 27 measured results

Public benchmark: A15-B = 0.50631. Public scores did not enter selection.

Rolling offsets: [0, 1, 2, 3, 5, 7, 10]; 298,305 training target windows; five chronological film-grouped folds.
Test complete-history share 0.911; historical OOF share 0.238.

## Ticket MASE

| candidate | ordinary | complete | matched | domain_weighted | coverage_weighted | latest_fold | fold_1 | fold_2 | fold_3 | fold_4 | fold_5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A15_B | 0.898637 | 0.393557 | 0.393557 | 0.486777 | 0.452252 | 0.866338 | 1.617306 | 0.828331 | 0.643821 | 0.707654 | 0.866338 |
| rolling_raw | 0.901573 | 0.399405 | 0.399405 | 0.492665 | 0.457760 | 0.905904 | 1.507391 | 0.774514 | 0.676838 | 0.758087 | 0.905904 |
| rolling_anchor_zero | 0.896365 | 0.401442 | 0.401442 | 0.500494 | 0.458956 | 0.867371 | 1.594120 | 0.693380 | 0.668607 | 0.752409 | 0.867371 |
| blend_05 | 0.896792 | 0.391916 | 0.391916 | 0.485422 | 0.450586 | 0.865779 | 1.613774 | 0.820966 | 0.641857 | 0.708908 | 0.865779 |
| blend_10 | 0.895086 | 0.390428 | 0.390428 | 0.484211 | 0.449073 | 0.865255 | 1.610452 | 0.813614 | 0.640172 | 0.710227 | 0.865255 |
| blend_20 | 0.892157 | 0.388154 | 0.388154 | 0.482447 | 0.446723 | 0.864364 | 1.604397 | 0.798938 | 0.637757 | 0.713207 | 0.864364 |

## Selection

| candidate | selection_matched | selection_complete | selection_domain | fold_wins |
| --- | --- | --- | --- | --- |
| A15_B | 0.393124 | 0.393124 | 0.522608 | 0 |
| rolling_raw | 0.389748 | 0.389748 | 0.501403 | 2 |
| rolling_anchor_zero | 0.398927 | 0.398927 | 0.511089 | 2 |
| blend_05 | 0.390718 | 0.390718 | 0.519709 | 4 |
| blend_10 | 0.388519 | 0.388519 | 0.516974 | 4 |
| blend_20 | 0.385033 | 0.385033 | 0.512236 | 4 |

Eligible candidate: blend_20.

Scaled-error correlation, rolling versus A15-B: 0.9875.

## Complete-history fold detail

| fold | rows | A15_B | blend_20 |
| --- | --- | --- | --- |
| 1 | 686 | 0.296859 | 0.265826 |
| 2 | 469 | 0.693227 | 0.677724 |
| 3 | 2051 | 0.358888 | 0.354305 |
| 4 | 924 | 0.388262 | 0.393182 |
| 5 | 1946 | 0.394477 | 0.394777 |

## Segments

| segment | rows | A15_B | rolling_raw | blend_20 |
| --- | --- | --- | --- | --- |
| D4 | 3653 | 0.676623 | 0.689138 | 0.667520 |
| D5 | 3653 | 0.793589 | 0.738126 | 0.784355 |
| D6 | 3653 | 1.066115 | 1.065348 | 1.057895 |
| D7 | 3653 | 1.060060 | 1.093863 | 1.053854 |
| D8 | 3653 | 0.989245 | 1.044910 | 0.988938 |
| D9 | 3653 | 0.968475 | 0.971081 | 0.963832 |
| D10 | 3653 | 0.736356 | 0.708546 | 0.728701 |
| zero | 11719 | 0.211961 | 0.280815 | 0.200448 |
| positive | 13852 | 1.479576 | 1.426744 | 1.477353 |
| matched | 6076 | 0.393557 | 0.399405 | 0.388154 |
| scale_0_10 | 2709 | 0.702543 | 0.758039 | 0.701742 |
| scale_10_50 | 7749 | 1.280645 | 1.288001 | 1.272155 |
| scale_50_200 | 8596 | 0.867360 | 0.813998 | 0.853641 |
| scale_200_inf | 6517 | 0.567183 | 0.617271 | 0.570276 |

Validation fold 5 was previously inspected in earlier work, so it is diagnostic.
A15-B is the frozen anchor. Zero-preserving blends retain every anchor zero.

Submission generated: `submission.csv`; 72,611 sample-ordered rows.
