| protocol | optimizer | trial_id | lr | batch_size | weight_decay | dropout | momentum | nesterov | beta1 | beta2 | eps | amsgrad | acc | time_s | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | sgd | 1 | 0.001 | 128 | 0.0 | 0.0 | 0.9 | False | None | None | None | None | 0.893 | 18.30525779724121 | ok |
| A | adam | 1 | 0.001 | 128 | 0.0 | 0.0 | None | None | 0.9 | 0.999 | 1e-08 | False | 0.9524 | 20.58071208000183 | ok |
| B | sgd | 1 | 0.001 | 256 | 0.0 | 0.3 | 0.95 | True | None | None | None | None | 0.8887 | 14.24185585975647 | ok |
| B | sgd | 2 | 0.001 | 128 | 0.0008252900292481859 | 0.3 | 0.5 | False | None | None | None | None | 0.8045 | 19.10100483894348 | ok |
| B | adam | 1 | 0.001 | 128 | 1.5264759516870024e-06 | 0.1 | None | None | 0.9 | 0.999 | 1e-06 | False | 0.9543 | 22.970036029815674 | ok |
| B | adam | 2 | 0.001 | 128 | 0.0009736051885583079 | 0.0 | None | None | 0.95 | 0.99 | 1e-07 | False | 0.9508 | 22.80928897857666 | ok |
