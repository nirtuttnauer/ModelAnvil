import re


def run(args):
    flags = re.IGNORECASE if args.get("ignore_case") else 0
    try:
        pattern = re.compile(args["pattern"], flags)
    except re.error as exc:
        return {"error": f"Invalid pattern: {exc}"}
    matches = []
    for match in pattern.finditer(args["text"]):
        matches.append({"match": match.group(0)[:200], "start": match.start(), "end": match.end(),
                        "groups": [g for g in match.groups() if g is not None][:8]})
        if len(matches) == 16:
            break
    return {"count": len(matches), "matches": matches, "truncated": len(matches) == 16}
