# A build from messages people wrote and labelled

Run on 2026-12-28 14:37:01 UTC at commit `c9c45370a7bb90b13a1867148ee615390bafba19`, by `scripts/own_data_build.py`.

- **Status:** completed
- **Outcome:** better
- **Test cases:** 100, all set aside from the file before training
- **Trained model:** 92 right (92%)
- **Base model with written instructions:** 46 right (46%)
- **Rows:** 540 in the file, 415 trained on, 100 tested, 25 dropped, 0 written by a teacher
- **Teacher:** none used
- **Time:** 9.6 minutes from start to finish
- **Computer:** Apple M5 Pro, 48 GB memory, macOS-27.2.1-arm64-arm-64bit
- **Check before the start:** 1000 rows in 0.13, 0.13, 0.12 seconds (three times), lengths counted with the tokenizer of the trained model
- **Memory used on the whole computer:** 33.6 GB at the start, 39.8 GB at most; at least 8.2 GB stayed available. Swap: 6.3 GB at most
- **Lowest free disk:** 168.0 GB

| Step | State | Note |
| --- | --- | --- |
| test | done | 100 of your 540 rows set aside for the blind test; 415 for training. 25 left out. |
| approve | skipped | Review was skipped when the build started. |
| write | skipped | Not needed: your own examples are enough to train on, so no teacher model was used. |
| train | done | Finished 1122 steps. |
| evaluate | done | Better than the base model: 92 of 100 passed, base model 46 (the base model was given the instructions; yours got the bare message). |
| package | skipped | Served from this computer as trained. Export a 4-bit file from Models when you need one for another device. |
| deploy | skipped | Deploying was turned off for this build. |

## Reading the result

*Added by hand from the build's saved result; everything else on this page is what the script wrote.*

- The model is SmolLM2-1.7B-Instruct. In 47 of the 100 cases only the trained model was right, and in 1 only the base model was.
- The 95% ranges are 85% to 96% for the trained model and 37% to 56% for the base model.
- The base model was told: "Sort the user's message into exactly one of these labels: lists, news, alarm, music, transport, email, takeaway, weather, calendar. Reply with the label only, nothing else." It was shown no examples, and no other wording was tried.
- Other programs were running, so the memory and swap figures are for the whole computer. The 6.3 GB of swap was in use before the build began.
- The training rows and the test come from the same dataset and were labelled in the same way. Messages from another source may be harder.
- Someone has to label the rows first. That time is not counted here.

## Data

[MASSIVE 1.0](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz) by Amazon, English file, CC BY 4.0; its text comes from SLURP, CC BY 4.0. SHA-256 of the download: `7df623fd2d300a4d235d6ee5bd396c9a28258d3a0ccb29abdb054506eba153f8`. 60 different messages for each of 9 labels (alarm, calendar, email, lists, music, news, takeaway, transport, weather), drawn with seed 20261227 before any training. SHA-256 of the CSV: `dbc3070292be34d2b75ff049c83f2a3eabde1d7a58e0794e6ff0cdb5db9e566e`.

## Run it again

```sh
python scripts/own_data_build.py --model-dir MODEL_FOLDER --home NEW_FOLDER --out OUT_FOLDER
```

This is one run on one dataset. It shows that the path from a file to a scorecard works. It does not show how well other data will do.
