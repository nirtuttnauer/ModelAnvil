"""Train a small byte-level BPE (GPT-2 style pre-tokenizer, so llama.cpp's "gpt-2"
pre-tokenizer reproduces it) on WikiText-2 and write token id arrays.
usage: prep_data.py DATA_DIR VOCAB"""
import sys, json, numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
d, vocab = sys.argv[1], int(sys.argv[2])
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
tok.decoder = decoders.ByteLevel()
tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<|endoftext|>"],
                         initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
tok.train([f"{d}/wt2-train.txt"], tr)
tok.save(f"{d}/tok.json")
for s in ["train", "valid", "test"]:
    ids = tok.encode(open(f"{d}/wt2-{s}.txt", encoding="utf-8").read()).ids
    np.array(ids, dtype=np.uint16).tofile(f"{d}/{s}.bin")
    print(s, len(ids), "tokens")
