import re


def run(args):
    text = args["text"]
    words = re.findall(r"[\w'-]+", text)
    sentences = [s for s in re.split(r"[.!?]+(?:\s|$)", text) if s.strip()]
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    counts = {}
    for word in words:
        key = word.lower()
        if len(key) > 3:
            counts[key] = counts.get(key, 0) + 1
    top = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:5]
    return {
        "words": len(words),
        "characters": len(text),
        "characters_without_spaces": len(re.sub(r"\s", "", text)),
        "sentences": len(sentences),
        "paragraphs": len(paragraphs),
        "reading_minutes": round(len(words) / 230, 1),
        "top_words": [{"word": w, "count": c} for w, c in top],
    }
