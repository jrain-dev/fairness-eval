# Misconception coverage check

Section 8.3 asks for confirmation that every metric shown in the UI is guarded by at
least one check, and that every misconception is reachable. Both are also enforced
automatically by `tests/test_checks.py::test_every_metric_has_a_check_and_every_misconception_is_reachable`
and `test_every_wrong_option_maps_to_its_intended_misconception`.

## Every result on screen is guarded

| Result shown | Page | Guarding check(s) |
|---|---|---|
| Favorable-outcome rate chart | 1 | `check_disparate_impact` |
| Rate ratio verdict (disparate impact) | 1 | `check_disparate_impact_meaning` |
| Rate gap verdict (demographic parity) | 1 | `check_demographic_parity` |
| Mistake gap verdict (equalized odds) | 1 | `check_equalized_odds` |
| Measures-disagree note | 1 | `check_all_metrics` |
| Each proxy pathway card and the FR-13b warning | 2 | `check_pathway_<feature>` (one per card) |
| Flip test result | 2 | `check_counterfactual` |
| Before/after mitigation table | 3 | `check_mitigation` |

Not gated: the gap and SHAP charts on page 2 and the trade-off chart on page 3. They show
supporting detail rather than a verdict, and the verdict-level findings they support are
gated above.

## Every misconception is reachable

| Misconception | Reached by a wrong answer to |
|---|---|
| M1 Disparate impact of 0.8 means 80% unfair | `check_disparate_impact_meaning` (two wrong options) |
| M2 Equal accuracy means fair | `check_equalized_odds` ("overall accuracy already shows how mistakes are spread") |
| M3 Removing the sensitive column makes the model fair | `check_pathway_<feature>` (two wrong options) |
| M4 A bigger gap always means more unfairness | `check_demographic_parity` (Fair or Unfair when the answer differs) |
| M5 Passing one metric means passing all | `check_all_metrics` ("Yes, they all agree" when they don't) |
| M6 Mitigation has no cost | `check_mitigation` ("stayed the same or went up" when accuracy fell) |

Note: M4, M5 and M6 are reachable only when the audit makes that option wrong. For
example, M5 appears only when the three measures actually disagree, as they do for UCI
Adult compared by sex.
