## Banking intent routing (banking77, test set)

77 labels. Test file sha256 `d12d6e3bc4c31039…`. 25 test messages also appear in the training file; the clean column leaves them out.

| Contestant | Items | Accuracy (95% CI) | Clean accuracy | Macro F1 | p50 latency | Cost / 1,000 | Offline | Size |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| ModelAnvil specialist | 3080 | 91.8% (90.8%–92.8%) | 91.8% | 0.918 | 0.1 ms | $0 (local) | yes | 25.2M params, 101 MB |
