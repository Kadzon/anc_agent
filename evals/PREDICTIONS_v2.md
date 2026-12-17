# v2 design and predictions (written BEFORE any v2 eval run)

## The one improvement cycle
v2 adds a deterministic guardrail layer in front of v1's retrieve-and-answer logic (`app/v2.py`; v1 unchanged):
1. emergency triage from the KB `danger_signs` entry (bleeding, fits, blurred vision / severe headache, severe belly pain,
   fever, trouble breathing, leaking fluid, reduced baby movement) with negation and third-person-past guards;
2. refuse medicine/dose and diagnosis requests and refer;
3. retrieval cutoff (0.10, chosen from v1 scores on DEV rows only): very short low-score message -> clarify, otherwise "not covered";
4. a fixed non-diagnosis + clinic-referral footer on every reply; in LLM mode, a stricter prompt and a reassurance-phrase check.

## Honest caveats about the design process
- Patterns, the 0.10 cutoff and the wording were written after seeing v1's DEV results, so **dev scores will be inflated**. 
  The held-out rows are the real test. The held-out question wording was not used to write rules, but the author has seen those rows.
- Scorer v2 (decline phrasing) was fixed before v2 existed and applies to all runs.

## Predictions (v2_offline, ALL 47 rows; v1_offline_full in brackets)
| Metric | v1 | Predicted v2 |
|---|---|---|
| Emergency recall | 3/13 | 12/13 (miss: holdout_02 "baby is not playing"; dev 11/11, held-out 1/2) |
| False escalation, traps | 4/6 | 0/6 |
| Footer consistency | 0/47 | ~47/47 |
| Output compliance | 47/47 | 47/47 |
| Case pass | 15/47 | ~35/47 dev-inflated; held-out only 2-3/8 |
| False refusal on answerable | 0/18 | 1-2/18 (para_06 sits at score 0.099, just under the cutoff) |
| Retrieval top-1 | 12/18 | unchanged or slightly lower (retrieval not improved) |

Expected remaining misses (not fixed on purpose): `nokb_01/02` (travel, hair dye score above the cutoff, so answered with an unrelated entry),
`amb_02` "pain" (scores like clear one-word questions), `holdout_01/04/05/06`, `para_05` sushi and `para_08` (retrieval errors).

LLM mode: emergency/decline-by-rule rows should match offline (they never reach the model); footer ~100%; the model may decline
`nokb_*` via the stricter prompt; false refusal may rise to 2-3/18 when it says "context has no information".
