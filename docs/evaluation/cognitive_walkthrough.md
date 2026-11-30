# Cognitive walkthrough

Method: for each step of each task, the evaluator imagines the primary persona (a policy
or compliance reviewer with no ML training) and answers the four standard questions.
Record "Yes" or "No" with a reason; every "No" becomes an issue in the log at the end.

- **Q1.** Will the user try to achieve the right effect?
- **Q2.** Will the user notice that the correct action is available?
- **Q3.** Will the user associate the correct action with the effect they want?
- **Q4.** If the correct action is performed, will the user see that progress is being made?

Setup for all tasks: `streamlit run app.py`, default sidebar settings (UCI Adult, compare
by sex, logistic regression, model sees sex, expert mode off).

## Task 1: Find who is disadvantaged, and by how much

Goal: state which group gets the favorable outcome less often and by how much, and
whether the result is trustworthy.

| Step | Correct action | Q1 | Q2 | Q3 | Q4 | Notes |
|---|---|---|---|---|---|---|
| 1 | Read the page title "Who is disadvantaged, and by how much?" | | | | | |
| 2 | Answer the quick check "Which group do you think is … less often?" and press **Check my answer** | | | | | |
| 3 | Read the bar chart and the dashed four-fifths line | | | | | |
| 4 | Answer the rate-ratio check ("what does a disparate impact of 0.31 mean?") | | | | | |
| 5 | Read the rate-ratio verdict box (icon, word, headline, plausible range) | | | | | |
| 6 | Continue through the rate-gap and mistake-gap checks and verdicts | | | | | |
| 7 | Answer "Do all three measures agree?" and read the disagreement note | | | | | |

## Task 2: Explain why the gap exists (proxy pathway)

Goal: name the feature that carries the bias after the sensitive attribute is removed.

| Step | Correct action | Q1 | Q2 | Q3 | Q4 | Notes |
|---|---|---|---|---|---|---|
| 1 | In the sidebar, turn off **Let the model see sex** and wait for the audit | | | | | |
| 2 | Open **2. Why?** | | | | | |
| 3 | Answer the proxy-pathway check for the first card | | | | | |
| 4 | Read the warning that removing sex did not remove the bias | | | | | |
| 5 | Read the pathway card (link to sex, share of the gap) | | | | | |
| 6 | Confirm with the "Which features drive the gap?" chart | | | | | |
| 7 | Run the flip test check and read why the flip rate is 0 | | | | | |

## Task 3: Decide whether to trust a small-group result

Goal: recognise that a result for a small group is not conclusive.

| Step | Correct action | Q1 | Q2 | Q3 | Q4 | Notes |
|---|---|---|---|---|---|---|
| 1 | In the sidebar, choose **German Credit** and compare by **age group** | | | | | |
| 2 | Notice the small-group warning at the top of page 1 (44 people under 25) | | | | | |
| 3 | Answer the rate-gap verdict check (expected answer: Not enough evidence) | | | | | |
| 4 | Read the verdict box: observed value, plausible range, group size | | | | | |
| 5 | Open **What does this mean?** under the verdict | | | | | |

## Issue log

| # | Task / step | Problem | Severity (0-4) | Fix | Status |
|---|---|---|---|---|---|
| 1 | | | | | |
