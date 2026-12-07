import re


def key(line):
    return " ".join(re.sub(r"[^\w\s]", "", line.lower()).split())


def run(args):
    groups = {}
    for index, line in enumerate(args["lines"]):
        groups.setdefault(key(line), []).append(index)
    duplicates = [{"lines": idx, "text": args["lines"][idx[0]][:120]} for idx in groups.values() if len(idx) > 1]
    return {"total": len(args["lines"]), "unique": len(groups), "duplicate_groups": duplicates}
