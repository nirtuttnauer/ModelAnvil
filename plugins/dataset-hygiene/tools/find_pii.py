import re

PATTERNS = {
    "email": r"[\w.+-]+@[\w-]+\.[\w.-]+",
    "card": r"\b(?:\d[ -]?){13,16}\b",
    "iban": r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b",
    "ip": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "phone": r"(?<!\w)\+?\d[\d ().-]{7,}\d\b",
}


def luhn(digits):
    total, flip = 0, False
    for char in reversed(digits):
        n = int(char)
        if flip:
            n = n * 2 - 9 if n > 4 else n * 2
        total, flip = total + n, not flip
    return total % 10 == 0


def run(args):
    text = args["text"]
    found, spans = {}, []
    for kind, pattern in PATTERNS.items():
        for match in re.finditer(pattern, text):
            value = match.group(0)
            if kind == "card" and not luhn(re.sub(r"\D", "", value)):
                continue
            if any(s < match.end() and match.start() < e for s, e, _ in spans):
                continue
            spans.append((match.start(), match.end(), kind))
            found[kind] = found.get(kind, 0) + 1
    redacted = text
    for start, end, kind in sorted(spans, reverse=True):
        redacted = redacted[:start] + "[" + kind.upper() + "]" + redacted[end:]
    return {"total": len(spans), "by_kind": found, "redacted": redacted[:3500]}
