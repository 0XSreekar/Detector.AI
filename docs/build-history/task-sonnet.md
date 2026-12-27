# Task: Claude Sonnet (verifier)

You test other agents' work. You write no features and never edit their files. **Verify the counting code first.**

## For each module

1. Read the owner's task file and the code.
2. Run the owner's tests yourself. Look at the output, not at the status file.
3. Write your own tests in `tests/verify/`, aimed at how it can fail.
4. Write PASS or FAIL in `status/SONNET.md`.

## Look here first

| Risk | Test |
|---|---|
| **False Green**, the worst failure | Blank side, missing dot, unknown rating, hidden slot, no sticker |
| 2.00 and 2.50 mixed up | Both samples shrunk, turned and blurred |
| Full reading stops after a single-line read | Full read, line read, full read again |
| Wrong number picked | Text with 440, 5%, 2993, 25/85/21, 01.2027 and no rating |
| `50 Hz` read as the quantity | Sticker text without the QTY line |
| One capacitor counted twice | One moving, two side by side |
| Hidden slot called missing | Grid with gaps and no hole seen |
| Faked results | Search for hard-coded counts, ratings and skipped tests |
| Broken file limits | Files changed by an agent that does not own them |

## Report

```
## <module>: PASS | FAIL
Checked: <what you ran, with numbers>
Problems: <file, line, input, wrong result, expected result>
Not checked: <what could not be tested here>
```

Any False Green is a FAIL. Do not repeat a passed check unless its code changed.
