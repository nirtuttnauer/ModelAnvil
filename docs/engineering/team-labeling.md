# Labeling rooms

A labeling room holds items of any kind (text, image, SVG, video, audio), one question about them, and the
whole team's answers. The code is `modelanvil/labeling`, the API is `modelanvil/api/views/labeling.py`, and the page is
`web/src/pages/LabelPage.tsx` with `web/src/components/labeling/`. The older text campaigns (Annotation) are separate and
unchanged; they serve cycles of model drafts with a manager's approval.

`modelanvil/labeling` does not import from `modelanvil/api`.

## What a room keeps

| Record | What it holds |
|---|---|
| `LabelRoom` | The question, the way to answer (`choose`, `mark`, `write`), labels, rules, how many answers each item needs, and the state of a shared round |
| `LabelItem` | One item: its text or cleaned drawing, or the file it came from, its state and the final answer |
| `LabelAnswer` | One person's answer to one item. A new answer replaces the old one and keeps the first, which the results compare |
| `LabelComment` | A remark on an item |
| `LabelGlimpse` | Who saw a model's suggestion for an item before answering it |

An item is `open`, `talk` (the answers differ), `agreed` (enough people gave the same answer) or `decided` (a person chose the
answer). A room holds up to 5,000 items; size limits per kind are in `bringing_in.py`.

## Rules that protect the labels

- **Answers are blind.** A person sees who answered an item, and what they answered only after giving an answer. In a
  shared round nobody sees anything until everyone answered or someone opens the answers.
- **The first answer counts for agreement.** Changing an answer after talking does not make the team look more agreed.
- **"Can't tell" is an answer.** It never settles an item by itself.
- **A mark names a real part.** Text positions count characters (an emoji is one), boxes are shares of the picture's
  width and height, a drawing's mark is the number of its shape or group, and a recording's mark is in seconds.

## Files

- The kind comes from the first bytes of the file, never from its name.
- An SVG is rebuilt from an allowlist of elements and attributes (`svg.py`), each part gets a number, and only the cleaned
  text is stored. The page draws it in a shadow root, so its styles stay inside.
- Browsers load media from an address with a signed ticket (`media.py`). It works for one to two hours, for one item, and
  answers byte ranges so video can seek. The answer carries a sandboxing content policy.

## Labeling at the same moment

`together.py` keeps one round per room: the item, who is present and the phase (`answer`, then `talk`). Every client says it
is here every five seconds; a person who stops is dropped, so a closed laptop does not hold the team. Moving on names
the item it moves from, so two people pressing "next" together move the team one item. Changes reach other screens through
the live channel, and the five-second call is enough on its own when that channel is down.

## Suggestions from a model

`suggesting.py` asks a model for an answer to each text. It gets the model as a function, so it knows nothing about providers. The
view builds that function (`asking`): it goes through the app's own chat as the person whose browser asks, so roles, limits and
the project's privacy choices apply, and a connected model gets text only while it is still the one that was chosen.

- **Sure or not.** The model is asked twice, with the labels in opposite order. Two equal answers count as sure. A model's own
  statement of how sure it is says little, and a small model often prefers the first label in a list.
- **What it knows.** The question, the labels, the rules, and up to eight settled items: first those it got wrong, then an even
  share of every label. A changed rule or three new corrections make the open suggestions again.
- **Answers it did not touch.** About one item in eight shows its suggestion only after the answer (`checked`). The choice comes
  from the item's id, so nobody can steer it. The results report the model against those answers.
- **The blind test.** `led_items` names the settled items whose answer nobody gave before a suggestion was visible. Saved
  examples carry this on the row (`metadata.row_source.saw_suggestion`), and `own_data.split_rows` never tests on such a row.
- **Who does the work.** The open page of a person who may change the room calls `suggest/` with `step: work`, a few seconds at a
  time. One browser holds the work, and the hold ends by itself after 90 seconds.
- **Groups.** `groups/` puts sure items of one label together and sets apart those whose text is least like the rest, measured by
  shared pieces of three characters. It accepts only items this person was shown.

## Checks

An engineer can add **check items** with a known expected answer: `POST /api/v1/labeling-rooms/<room_id>/checks/` with
`{"checks": [{"text": "...", "value": {...}}, ...]}` (1 to 50 per call). They are ordinary text items with
`LabelItem.check_answer` set. The expected value is cleaned by `answers.clean` against the room's tool and labels, and
"can't tell" is refused. Duplicate texts are skipped like other additions.

- **Served first, once each.** `rooms.next_item` serves unanswered checks before normal items and still respects `after`
  and `skipped`. A check stays open for everyone else, and each person sees it once.
- **Never settled.** Answering a check stores the person's answer like any other answer, but the check stays `open`: it
  never reaches `talk`, `agreed` or `decided`, and `together` and model suggestions leave checks alone.
- **Hidden until answered.** Item views carry `is_check`, and only after this person answers do they include
  `check_result` (`correct` from `answers.same(mine, expected)` and `expected`). The expected answer is not sent before
  the person answers and is never in lists, reports or exports.
- **Out of the team totals.** Progress, agreement in `report`, settled exports and training examples exclude checks.
  `report` adds per-person `checks_answered` and `checks_correct` using the latest answer, plus room-level
  `checks: {"total", "answered", "correct"}`.
- **In the page.** A check shows a "Check" badge and its hint. After answering, the result appears in a status notice
  with the expected answer when wrong, and the item stays put until the person moves on with Next or the arrow key.

## Tests

```bash
python manage.py test modelanvil.labeling
cd web && npm run test:e2e -- label.spec.ts label-suggest.spec.ts
```

The browser test runs three people in three browsers, and marks one item of every kind. The second one lets
a stand-in model suggest, answers a group, and turns a correction into a rule.
