"""When two messages are the same one: the one rule for the file check, the split of a build and its blind test.

Sharing most words is not enough to find every copy. People and templates put a greeting before a sentence or a line after
it ("Hi, I need a receipt." and "I need a receipt. It has been two days."), and in a short message those words outweigh the
sentence. So messages are also compared without the parts that the file uses around many different sentences, and by
the longest part they share.

Pure functions over text: no list of greetings and no language, so it works the same in every language with spaces
between words. Openings and endings that are not set off by punctuation count as part of the sentence.
"""
from __future__ import annotations

import math
import re
from collections import Counter

NEAR_COPY = 0.6  # of all the words, frames included
SAME_SENTENCE = 0.75  # of the words left without a greeting and an ending: there are few, and most of them carry the meaning
SHORTEST_SENTENCE = 3  # words in a part before sharing it can make two messages the same
MOST, LEAST_PART = 0.5, 0.4  # how much of a message's words are in its main sentence, and in one that counts at all
FRAME_USES = 3  # different, rarer sentences a part must be found around before it counts as a greeting or an ending
_PART = re.compile(r'[^.!?,;:…\n。！？،؛؟]+')


def words_in(text):
    return set(re.findall(r'\w+', text.lower()))


def overlap(first, second):
    """Share of words two word sets have in common, 0 to 1."""
    if not first or not second:
        return 0.0
    shared = len(first & second)
    return shared / (len(first) + len(second) - shared)


def same_words(a, b):
    """The same message once case, spacing and punctuation are ignored."""
    first, second = re.findall(r'\w+', a.casefold()), re.findall(r'\w+', b.casefold())
    return first == second if first or second else a.strip() == b.strip()


def similarity(a, b):
    return overlap(words_in(a), words_in(b))


def _parts(text):
    """The parts of a message between punctuation marks, each as a tuple of words."""
    found = (tuple(re.findall(r'\w+', part)) for part in _PART.findall(text.lower()))
    return [part for part in found if part]


class Message:
    """One message, ready to compare: all its words, the words of its sentences, and its longer parts by their share of those."""

    def __init__(self, text, frames=frozenset()):
        parts = _parts(text)
        own = [part for part in parts if part not in frames] or parts
        length = sum(map(len, own))
        self.text, self.words = text, words_in(text)
        self.core = {word for part in own for word in part}
        self.exact = ' '.join(re.findall(r'\w+', text.casefold())) or text.strip()
        self.sentences = {part: len(part) / length for part in own if len(part) >= SHORTEST_SENTENCE and len(part) / length >= LEAST_PART}


def _alike(a, b):
    """Whether two messages are copies: the same words, a shared sentence that is most of one and much of the other, or nearly the same words."""
    if a.exact == b.exact or any(max(share, b.sentences.get(part, 0)) >= MOST and part in b.sentences for part, share in a.sentences.items()):
        return True
    core = overlap(a.core, b.core)
    # Many shared words count for little when they are all in the greeting and the ending.
    return core >= SAME_SENTENCE or core >= MOST and overlap(a.words, b.words) >= NEAR_COPY


def frames_of(texts):
    """The greetings and endings of these messages: parts found around several different sentences that are each rarer."""
    messages = {tuple(_parts(text)) for text in texts}
    uses = Counter(part for parts in messages for part in set(parts))
    around = {}
    for parts in messages:
        for part in set(parts):
            around.setdefault(part, set()).update(other for other in parts if uses[other] < uses[part])
    return frozenset(part for part, others in around.items() if len(others) >= FRAME_USES)


class Copies:
    """Finds which of the messages added so far a message repeats.

    ``texts`` are all the messages in question, added or not: together they show which parts are greetings and endings."""

    def __init__(self, texts):
        texts = list(texts)
        self.frames = frames_of(texts)
        self.common = Counter(word for text in texts for word in words_in(text))
        self.added, self.index, self.seen = [], {}, {}

    def message(self, text):
        if text not in self.seen:
            self.seen[text] = Message(text, self.frames)
        return self.seen[text]

    def _keys(self, message):
        """Two copies always have one of these in common, so only messages listed under them are compared."""
        yield 'exact', message.exact
        for part in message.sentences:
            yield 'sentence', part
        for kind, words, share in (('words', message.words, NEAR_COPY), ('core', message.core, SAME_SENTENCE)):
            # Two sets that share this much must have one of their few rarest words in common.
            for word in sorted(words, key=lambda word: (self.common[word], word))[:len(words) - math.ceil(share * len(words)) + 1]:
                yield kind, word

    def add(self, text, item=None):
        message = self.message(text)
        for key in self._keys(message):
            self.index.setdefault(key, []).append(len(self.added))
        self.added.append((message, item))

    def all(self, text):
        """``[(text, item)]`` of every added message this one repeats, in the order they were added."""
        return list(self._matches(text))

    def find(self, text):
        """The first of them, or None."""
        return next(self._matches(text), None)

    def _matches(self, text):
        message = self.message(text)
        for number in sorted({number for key in self._keys(message) for number in self.index.get(key, ())}):
            other, item = self.added[number]
            if _alike(message, other):
                yield other.text, item

    def repeats(self, a, b):
        """Whether one of these two messages repeats the other."""
        return _alike(self.message(a), self.message(b))
