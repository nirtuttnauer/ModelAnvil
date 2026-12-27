# Honest verdicts, checked in the running app

27 December 2026, on the built web app and API with four made-up builds, one for each result. The messages are invented; no model was trained for these pictures. The "Before" words come from the rule on main (commit 490a915) run on the same answers.

| What | Before | Now |
| --- | --- | --- |
| 9 of 9 right against 4 of 9 | "Training clearly helped" | "Too few cases to tell" |
| 28 of 30 against 19 of 30 (10 wins, 1 loss, p = 0.012) | "Training clearly helped" | "Better than the base model" |
| 23 of 30 against 20 of 30 (5 wins, 2 losses, p = 0.45) | "Training clearly helped" | "No clear difference" |
| 12 of 30 against 22 of 30 (1 win, 11 losses, p = 0.006) | "Training made it worse" | "Worse than the base model" |

![A 9-case build before and after](before-after-nine-cases.png)

Overview, before (top) and now (bottom):

![Overview before and after](before-after-overview.png)

Other pictures: [better](better.png), [no clear difference](no-clear-difference.png), [worse](worse.png), [using a held-back model anyway](use-anyway.png), [the passport's blind test](passport.png), [at 390 px wide](phone.png).

## What was checked

- The passport page, its Markdown card and its JSON show the same numbers as the scorecard, and none of them contains a test message.
- At 390 px wide, only the case table scrolls sideways.
- "Use it anyway" names the result before anything happens, and a refusal is shown next to the button. The seeded models have no weights, so a completed manual deploy is covered by `modelanvil/builds/tests.py`, not by these pictures.
- `modelanvil/core/test_verdict_rule.py` simulates equal models at 16 settings, 10,000 comparisons each. No setting calls one better in more than 5% of them.
