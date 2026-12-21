| quantity                       |     flat-8K |      staged |
| ------------------------------ | ----------: | ----------: |
| whole-model reduction          |      0.2043 |      0.2043 |
| target-block reduction         |      0.2821 |      0.2821 |
| counted MACs / token           | 393,032,832 | 393,032,832 |
| test KL (40×512)               |     1.18490 |     1.18490 |
| test PPL (40×512)              |      49.607 |      49.607 |
| search wall-clock (s)          |         110 |         110 |
| median s/eval                  |        7.13 |        7.13 |
| unique evaluations             |          20 |          20 |
| generations run                |           2 |           2 |
| gen. reaching 90 % of the drop |           2 |           2 |

| finalist scored on | flat-8K arm | staged arm |
|---|---:|---:|
| screen | 1.16819 | 1.16819 |
| mid | 1.23629 | 1.23629 |
| finalist | 1.08246 | 1.08246 |

Blocks differing: **0 / 48**


Staged decision statistics:

- generations recorded: 2
- accept rate at the final stage: 1.0
- accepted although 8K would have rejected: 0
- rejected although 8K would have accepted: 0
- decisions differing from 8K: 0 (0.0)
- stage-1 winner lost at higher fidelity: 0 (0.0)
- median |finalist − parent| at 64K: 0.0
