# Approach 24 measured results

**Public champion:** A15-B = 0.50631. No Approach 24 public score is known.

## Audit

- Opening capacity within 10% of future implied capacity on 57.0% of positive historical rows.
- Capacity with actual future operations (audit only): 0.252008 historical MASE.
- Show MAE, model versus D3 persistence: 3.3962 versus 4.0365.
- Occupancy MAE on active days, model versus D3 persistence: 12.1126 versus 15.9866.
- Active-show Brier: 0.2051; earlier-film rate baseline 0.2676.
- Fold 3 is a failure case: both show and active-day occupancy forecasts lose to D3 persistence there.

## Why ticket reconstruction fails

- Zero-sale days: 45.8% of validation rows.
- Scaled error on zero-sale days: structural 0.775656 versus A15-B 0.211961.
- Scaled error on positive-sale days: structural 1.399472 versus A15-B 1.479576.
Structural reconstruction helps on selling days, but its soft activity probability leaves nonzero forecasts on too many zero days. A hard activity threshold and preserving A15-B zeros were tested; neither closes the total error gap.

## Ticket validation

| Candidate | Ordinary | Complete history | Domain weighted | Latest fold | Fold wins vs A15-B | Error correlation with A15-B |
|---|---:|---:|---:|---:|---:|---:|
| A15_B | 0.898637 | 0.393557 | 0.486777 | 0.866338 | 0 | 1.0000 |
| movie_expert | 1.020178 | 0.507687 | 0.563065 | 1.027055 | 0 | 0.9294 |
| struct_expected | 1.113582 | 0.535496 | 0.624086 | 1.199194 | 0 | 0.9673 |
| struct_hard | 1.100763 | 0.555198 | 0.618906 | 1.229921 | 0 | 0.9572 |
| struct_rawcap | 1.137116 | 0.534465 | 0.627175 | 1.262808 | 0 | 0.9606 |
| struct_expected_anchor_zero | 0.971016 | 0.488387 | 0.579054 | 0.941299 | 0 | 0.9847 |

**Operation support gate:** True. **Submission candidates passing all ticket gates:** 0.

Submission gates: show and active-day occupancy beat D3 persistence; ordinary OOF gains at least 0.005; complete, domain and latest-fold gains at least 0.003 each; and at least three of five folds beat A15-B.

**Decision:** No submission passed the preset gates. Keep A15-B as the public champion.

All forecasts use D1-D3 and known calendar/metadata only. Capacity priors use earlier completed films. Five validation folds contain later film groups than their fitting data. The latest fold was inspected by earlier experiments, so it is diagnostic rather than an independent holdout.

The frozen movie-total/share expert was compared through its A15 saved OOF predictions. It is already an A15-B component; the experiment did not claim it as a novel independent expert.

## Horizon and opening-scale detail

| Segment | Rows | A15-B MASE | Structural expected MASE |
|---|---:|---:|---:|
| D4 | 3653 | 0.676623 | 0.857773 |
| D5 | 3653 | 0.793589 | 1.012675 |
| D6 | 3653 | 1.066115 | 1.263439 |
| D7 | 3653 | 1.060060 | 1.319219 |
| D8 | 3653 | 0.989245 | 1.303688 |
| D9 | 3653 | 0.968475 | 1.161201 |
| D10 | 3653 | 0.736356 | 0.877078 |
| Opening small | 10458 | 1.130895 | 1.462799 |
| Opening medium | 8596 | 0.867360 | 1.044172 |
| Opening large | 6517 | 0.567183 | 0.644737 |

![Ticket model comparison](ticket_comparison.png)
