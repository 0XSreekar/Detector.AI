# Testing

```bash
python -m pytest tests/codex -m "not phone"      # Codex
python -m pytest tests/antigravity               # Antigravity
python -m pytest tests/verify -m "not phone"     # Sonnet
python -m pytest tests/integration               # Opus
```

## Counting sample (Goal 1)

1. The 3 videos kept out of training: all 3 counts right.
2. Live from the phone: 5, 4 and 0 capacitors shown correctly.

This shows that live counting works. It says nothing about 50.

## Joined app (Goal 2)

| Case | Expected |
|---|---|
| Right capacitors, 50 / 50, matching sticker | Green |
| 49 / 50 | Red |
| Hidden slot | Amber |
| A different type in the run | Red |
| Sticker with the wrong rating | Red |
| Sticker with the wrong quantity | Red |
| **No sticker** | **Red** |
| One unclear capacitor, everything else right | Amber |
| Fewer than 50 capacitors read before the box | Red, with a sound when the open box arrives |
| Two boxes in a row, different types | Two separate verdicts |

## Real belt (BOSS)

| Test | Amount | Pass mark |
|---|---|---|
| Capacitor reading | 60 passes per type, 300 in total | No wrong Green |
| Box count | 30 new arrangements, counted by hand first | No wrong Green or Red |
| Sticker | 10 right, 10 wrong, 10 without | All correct |
| Speed | Whole run | Result before the item leaves the picture |

Report right, wrong and not sure for each test. 30 boxes without a mistake still allow a true error rate of up to about 10%. 300 readings without a mistake mean it is likely below 1%.

Never move a test video into the training set. A test that could not run is "not tested".
