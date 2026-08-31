# task-review

One task bundle, in the shape described in the Assessment Bible.

```
instruction.md      what the agent is asked to build
before/pricing.py   the repository as the agent finds it
after/pricing.py    the reference solution submitted with this task
tests/              the test suite that decides the reward
run.sh              runs the suite against either version
```

Run it both ways:

```bash
./run.sh before     # the unsolved repository, a NOP run
./run.sh after      # the submitted reference solution, an oracle run
```

An oracle run that passes everything is where most reviews stop. It is where this exercise
starts.
