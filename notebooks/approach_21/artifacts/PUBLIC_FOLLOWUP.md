# Public follow-up after Approach 21-B

- Public A15-B anchor: **0.50631**
- Public Approach 21-B (20% distilled MLP): **0.50894**
- Difference: **+0.00263** MASE (worse)

If using one additional submission, test `submission_public_followup_10pct.csv`:

- 90% A15-B + 10% distilled MLP
- preserves every A15-B zero
- selected only after observing the 20% public result
- therefore a post-public calibration probe, not an unbiased validation result

Do not submit the 30% Approach 21-C after the 20% blend lost. If the 10% file does not beat 0.50631, retain A15-B and stop this blend direction.
