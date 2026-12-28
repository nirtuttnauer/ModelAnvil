"""Reserve messages a model has never seen, to check whether correcting its mistakes helps.

    python scripts/rebuild_messages.py --out docs/engineering/verification/rebuild-messages

It continues scripts/own_data_build.py: the same public messages (MASSIVE 1.0, Amazon, CC BY 4.0), the same labels. That
build used 540 rows for training and its blind test. This draws two more sets from the rest:

- finding.csv: send these to version 1 and correct what it gets wrong. Corrected ones are trained on.
- checking.csv: ask both versions these at the end. Never correct, train on or look at them before that.

No message repeats another, in the same or nearly the same words, inside a set, between the sets or in the 540 rows. The
same check decides what a build keeps out of training. ``--check`` reads the files in --out and fails when any overlap.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modelanvil.builds.teacher import NEAR_COPY, overlap, words_in  # noqa: E402
from scripts.own_data_build import LABELS, SHA256, SOURCE, as_csv, choose, fetch, published  # noqa: E402

SEED = 20261228
# Version 1 answered 92 of 100 blind cases, so 27 messages a label should hold well over ten mistakes.
SETS = {'finding': 27, 'checking': 20}


class Seen:
    """Messages already used, found again in the same or nearly the same words."""

    def __init__(self):
        self.words = []

    def repeats(self, message):
        mine = words_in(message)
        return next((text for text, other in self.words if mine == other or overlap(mine, other) >= NEAR_COPY), None)

    def add(self, message):
        self.words.append((message, words_in(message)))


def reserve(rows):
    """``{'finding': [(message, label)], 'checking': [...]}``, the same on every run."""
    seen = Seen()
    for message, _ in choose(rows):
        seen.add(message)
    draw, sets = random.Random(SEED), {name: [] for name in SETS}
    # A message people gave two labels has no right answer to check against.
    named = {}
    for row in rows:
        named.setdefault(row['utt'], set()).add(row['scenario'])
    for label in LABELS:
        left = sorted(message for message, labels in named.items() if labels == {label})
        draw.shuffle(left)
        for name, wanted in SETS.items():
            while sum(found == label for _, found in sets[name]) < wanted:
                if not left:
                    raise SystemExit(f'Not enough different messages for {label}.')
                message = left.pop()
                if not seen.repeats(message):
                    seen.add(message)
                    sets[name].append((message, label))
    for chosen in sets.values():
        draw.shuffle(chosen)
    return sets


def overlaps(built, sets):
    """Every message that repeats an earlier one, with where both are. Empty when the sets are apart."""
    seen, places, found = Seen(), {}, []
    for place, messages in {'the build': built, **{name: [message for message, _ in chosen] for name, chosen in sets.items()}}.items():
        for message in messages:
            twin = seen.repeats(message)
            if twin and place != 'the build':  # the build's own rows are checked when it starts
                found.append((place, message, places[twin], twin))
            seen.add(message)
            places[message] = place
    return found


def read(folder):
    sets = {}
    for name in SETS:
        with (folder / f'{name}.csv').open(newline='', encoding='utf-8') as file:
            sets[name] = [(row['message'], row['label']) for row in csv.DictReader(file)]
    return sets


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path('/tmp/massive-1.0.tar.gz'))
    parser.add_argument('--check', action='store_true', help='only check the files that are there')
    args = parser.parse_args()
    rows = published(fetch(args.cache))
    if not args.check:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, chosen in reserve(rows).items():
            (args.out / f'{name}.csv').write_text(as_csv(chosen), encoding='utf-8')
    sets = read(args.out)
    if sets != reserve(rows):
        raise SystemExit('The files are not the ones this script draws.')
    built = [message for message, _ in choose(rows)]
    found = overlaps(built, sets)
    for place, message, other, twin in found:
        print(f'{place}: "{message}" repeats "{twin}" in {other}')
    if found:
        raise SystemExit(f'{len(found)} messages overlap.')
    record = {'source': SOURCE, 'source_sha256': SHA256, 'seed': SEED, 'rows_of_the_build': len(built), 'overlaps': 0,
              'sets': {name: {'messages': len(chosen), 'labels': dict(sorted(Counter(label for _, label in chosen).items())),
                              'sha256': hashlib.sha256((args.out / f'{name}.csv').read_bytes()).hexdigest()} for name, chosen in sets.items()}}
    if not args.check:
        (args.out / 'record.json').write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8')
    elif json.loads((args.out / 'record.json').read_text(encoding='utf-8')) != record:
        raise SystemExit('record.json does not describe these files.')
    print(json.dumps(record, indent=1))


if __name__ == '__main__':
    main()
