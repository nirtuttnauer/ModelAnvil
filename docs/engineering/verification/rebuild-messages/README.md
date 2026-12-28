# Messages kept for checking a rebuild

Two sets of messages for one question: does correcting a model's mistakes help? They continue the [build from people's messages](../own-data-build-2026-12-28/README.md), with the same source and labels.

| File | Messages | What it is for |
| --- | --- | --- |
| `finding.csv` | 243, 27 for each label | Send them to version 1 and correct what it gets wrong. Corrected messages are trained on. |
| `checking.csv` | 180, 20 for each label | Ask both versions at the end. Until then nobody corrects, trains on or looks at them. |

No message repeats another, in the same or nearly the same words, inside a set, between the sets, or in the 540 rows the build trained on and was tested with. The comparison is the one a build uses to keep its test out of training. Messages that people gave more than one label are left out.

`record.json` holds the seed, the counts and the SHA-256 of both files. To draw them again, or to check that they are unchanged and still apart:

```sh
python scripts/rebuild_messages.py --out docs/engineering/verification/rebuild-messages
python scripts/rebuild_messages.py --out docs/engineering/verification/rebuild-messages --check
```

The messages are from [MASSIVE 1.0](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz) by Amazon, English file, CC BY 4.0; its text comes from SLURP, CC BY 4.0.
