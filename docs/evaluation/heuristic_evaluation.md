# Heuristic evaluation

Method: inspect every page against Nielsen's 10 usability heuristics. Log each issue with
a severity rating and the fix applied.

Severity scale (Nielsen): 0 = not a problem, 1 = cosmetic, 2 = minor, 3 = major,
4 = usability catastrophe.

Pages: 1. Who is affected?, 2. Why?, 3. Can we fix it?, 4. Report, and the sidebar.

| # | Heuristic | What to look for in EFAD |
|---|---|---|
| H1 | Visibility of system status | Spinner during the first audit; progress bar for quick checks; "Quick check passed" captions |
| H2 | Match between system and the real world | Plain titles (rate ratio, rate gap, mistake gap) before technical names; group names such as "women" |
| H3 | User control and freedom | Retrying a check; changing sidebar settings; export override |
| H4 | Consistency and standards | Same verdict icons and words on every page and in the report |
| H5 | Error prevention | Export gated on checks; small-group verdicts forced to Not enough evidence |
| H6 | Recognition rather than recall | Values and ranges repeated inside each check prompt |
| H7 | Flexibility and efficiency of use | Expert mode; detail tables for data scientists |
| H8 | Aesthetic and minimalist design | Amount of text per verdict box; chart clutter |
| H9 | Help users recognize, diagnose, and recover from errors | Readable error messages; micro-lessons after wrong answers |
| H10 | Help and documentation | "What does this mean?" expanders; README page guide |

## Issue log

| # | Page | Heuristic | Problem | Severity (0-4) | Fix | Status |
|---|---|---|---|---|---|---|
| 1 | | | | | | |
