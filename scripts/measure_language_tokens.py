"""Count how much of a training example's token limit the same message takes in each language.

    python scripts/measure_language_tokens.py path/to/SmolLM2-1.7B-Instruct/tokenizer.json

Reads docs/engineering/language-evidence/support-sorting.json and prints one JSON report. Needs the ``tokenizers`` package.
"""
import argparse
import json
import statistics
from pathlib import Path

CASES = Path(__file__).resolve().parent.parent / 'docs/engineering/language-evidence/support-sorting.json'
LIMIT = 128  # hf_runtime.LIMITS['sequence_tokens']
# SmolLM2-Instruct's chat template adds this system message when an example has none, as build examples do.
TEMPLATE = ('<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n'
            '<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n{answer}<|im_end|>\n')


def measure(cases, count, limit=LIMIT):
    """``count(text)`` returns the number of tokens in a text."""
    wrapping = count(TEMPLATE.format(message='', answer=''))
    label = max(count(case['label']) for case in cases)
    languages = {}
    for language in cases[0]['text']:
        messages = [case['text'][language] for case in cases]
        tokens = [count(message) for message in messages]
        examples = [count(TEMPLATE.format(message=case['text'][language], answer=case['label'])) for case in cases]
        per_token = sum(map(len, messages)) / sum(tokens)
        languages[language] = {
            'message_tokens': sum(tokens), 'median_example_tokens': statistics.median(examples), 'longest_example_tokens': max(examples),
            'fit': sum(n <= limit for n in examples), 'cases': len(cases), 'characters_per_token': round(per_token, 2),
            'characters_that_fit': int((limit - wrapping - label) * per_token)}
    return {'limit': limit, 'template_tokens': wrapping, 'longest_label_tokens': label, 'languages': languages}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('tokenizer', help='path to the tokenizer.json of the model that will be trained')
    args = parser.parse_args()
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(args.tokenizer)
    cases = json.loads(CASES.read_text(encoding='utf-8'))['cases']
    print(json.dumps(measure(cases, lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)), indent=2))
