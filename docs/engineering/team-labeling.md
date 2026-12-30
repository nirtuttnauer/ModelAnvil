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

## Checks

```bash
python manage.py test modelanvil.labeling
cd web && npm run test:e2e -- label.spec.ts
```

The browser test runs three people in three browsers, and marks one item of every kind.
