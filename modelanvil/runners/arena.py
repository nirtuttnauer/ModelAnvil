"""Blind chat votes summarized as a leaderboard: wins, losses, ties and an Elo rating.

Only revealed (voted) informal comparisons count. Elo replays votes in the order they
were cast, starting every model at 1000 with K=32; a tie or "neither" counts half a
win for each side, the way public chat arenas score them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

START, K, PROVISIONAL_BELOW = 1000.0, 32.0, 10


@dataclass
class Battle:
    first: str
    second: str
    vote: str  # 'first', 'second', 'tie' or 'neither'
    order: object = None


@dataclass
class Standing:
    model: str
    name: str
    rating: float = START
    wins: int = 0
    losses: int = 0
    ties: int = 0
    neither: int = 0
    opponents: dict = field(default_factory=dict)

    @property
    def battles(self):
        return self.wins + self.losses + self.ties + self.neither


def leaderboard(battles: list[Battle], names: dict[str, str]) -> dict:
    table: dict[str, Standing] = {}
    def standing(model):
        return table.setdefault(model, Standing(model=model, name=names.get(model, model)))
    for battle in sorted(battles, key=lambda b: (b.order is None, b.order)):
        if battle.first == battle.second or battle.vote not in ('first', 'second', 'tie', 'neither'):
            continue
        one, two = standing(battle.first), standing(battle.second)
        score = {'first': 1.0, 'second': 0.0}.get(battle.vote, 0.5)
        expected = 1 / (1 + 10 ** ((two.rating - one.rating) / 400))
        one.rating += K * (score - expected); two.rating -= K * (score - expected)
        if battle.vote == 'first': one.wins += 1; two.losses += 1
        elif battle.vote == 'second': two.wins += 1; one.losses += 1
        elif battle.vote == 'tie': one.ties += 1; two.ties += 1
        else: one.neither += 1; two.neither += 1
        for me, them, points in ((one, two, score), (two, one, 1 - score)):
            record = me.opponents.setdefault(them.model, [0, 0.0])
            record[0] += 1; record[1] += points
    ranked = sorted(table.values(), key=lambda s: (-round(s.rating, 6), -s.battles, s.name))
    rows = []
    for rank, s in enumerate(ranked, start=1):
        rows.append({'rank': rank, 'model': s.model, 'name': s.name, 'rating': round(s.rating),
            'battles': s.battles, 'wins': s.wins, 'losses': s.losses, 'ties': s.ties, 'neither': s.neither,
            'win_rate': round((s.wins + 0.5 * (s.ties + s.neither)) / s.battles, 4) if s.battles else None,
            'provisional': s.battles < PROVISIONAL_BELOW,
            'head_to_head': sorted(({'model': other, 'name': table[other].name, 'battles': count, 'score': round(points / count, 4)}
                for other, (count, points) in s.opponents.items()), key=lambda h: (-h['battles'], h['name']))})
    return {'models': rows, 'votes': sum(1 for b in battles if b.first != b.second and b.vote in ('first', 'second', 'tie', 'neither')),
        'method': {'rating': 'elo', 'start': START, 'k': K, 'provisional_below': PROVISIONAL_BELOW}}
