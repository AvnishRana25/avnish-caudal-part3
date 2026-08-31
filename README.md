# AvnishRana-Caudal-Part3

Caudal AI Labs — Research Internship Assessment, Part 3.

**The submission is [`avnish-part3/`](avnish-part3/). Start with
[`avnish-part3/README.md`](avnish-part3/README.md).**

| | Task | Deliverable |
|---|---|---|
| 1 | REINFORCE on a constrained-generation environment, then break its reward on purpose and repair it | [`avnish-part3/task1-report.md`](avnish-part3/task1-report.md) |
| 2 | Find a deterministic mock model's behavioural weaknesses black-box, then reconcile against its source | [`avnish-part3/memo.md`](avnish-part3/memo.md) |
| 3 | Audit an RL training bundle and decide whether it can ship | [`avnish-part3/review.md`](avnish-part3/review.md) |

How AI was used, and where it was wrong:
[`avnish-part3/AI-USAGE.md`](avnish-part3/AI-USAGE.md).

Everything runs offline on a laptop CPU — no API keys, no network, no GPU. One command reproduces it:

```bash
cd avnish-part3 && ./validate.sh
```

Eight steps in a throwaway virtualenv — the kit's smoke checks, the frozen black-box manifest, the
number traces, all 116 tests, Task 1's seven reward arms retrained from scratch at five seeds, Task
2's full 8,975-trial grid, Task 3's five-step audit, and both hash manifests — in about two minutes.
