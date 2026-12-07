# Runs in ModelAnvil's offline Python sandbox: standard library only, no network, 5 seconds, 128 MB.
# Define run(args) and return anything JSON can encode. Raise or return {"error": ...} on bad input.


def run(args):
    text = args["text"]
    return {"reversed": text[::-1], "characters": len(text)}
