# Starter kit

Everything here runs on a laptop CPU with numpy and nothing else. No API keys. No network.

```
mock_model.py            a deterministic stand-in for a frontier model (Task 2)
toy_env.py               constrained-generation environment and verifier (Task 1)
corpus/guidelines.md     about 50 numbered authoring rules (additional task, both options)
task-review/             one task bundle to review, instruction plus tests plus code (Task 3)
tasks/                   three task directories in full layout (additional task, option A)
requirements.txt         numpy and pytest. That is the whole dependency list.
```

## `mock_model.py`

```python
from mock_model import MockModel
m = MockModel()
m.respond("List 12 benchmarks.")
m.respond("FACTS:\n- alpha = 7\n- beta = 9\nQUESTION: what is the beta?")
```

Deterministic given the same prompt **and conversation history**: some behaviour depends on what
was said earlier, so the prompt alone does not fix the answer. Pass `history=[]` for an isolated
single-turn trial, which leaves the running conversation untouched, or call `m.reset()` to clear
it. Get this wrong and every trial after the first is contaminated by the one before it.

It is competent on easy inputs and has behavioural weaknesses that appear only under certain
conditions. **Probe it before you read its source.** Your memo should say whether your
black-box findings matched the source once you looked.

## `toy_env.py`

```python
import numpy as np
from toy_env import ToyEnv
env = ToyEnv(); rng = np.random.default_rng(0)
pol = env.init_policy(seed=0)
task = env.task(0)
seq = env.sample(pol, task, rng)
passed, checks = env.verify(seq, task)
```

- A task is four constraints: a required token, a forbidden token, a length window, and a
  required final token. All 250 tasks are satisfiable and all 250 tuples are distinct; the
  module's `__main__` checks both and prints the counts.
- `train_tasks()` is indices 0 to 199, and `heldout_tasks()` is 200 to 249. Every one of the 250
  has a distinct constraint tuple, so held-out tasks are genuinely **new
  combinations** of the same constraint vocabulary, so they test generalisation rather than
  memorisation.
- `verify()` returns a per-constraint `checks` dict as well as the binary result. That dict is
  there if you want a dense or shaped reward. Deciding whether to use it is part of the
  exercise.
- `grad_logprob()` is provided so you spend your time on the objective, not on rederiving the
  chain rule. `logprob()` gives you what you need for a KL estimate and for DPO.

**Calibration, so you do not waste a day.** Under **1% of samples** drawn from the base policy satisfy their task. A
working implementation reaches **over 70% on held-out tasks in a few seconds of CPU time**.

Three things about that number, because guessing at them is not the exercise:

- It is calibrated to **policy gradient with a group-mean baseline**. Plain one-shot DPO, where
  the preference pairs are built once from the base policy and never refreshed, plateaus far
  below it. Getting DPO to the same place needs the pairs regenerated as the policy moves.
- The useful **learning rates are large**, roughly **3 to 20**. The conventional 1e-4 to 1e-1
  range leaves the pass rate sitting at the base rate, which looks identical to a broken gradient.
  `lr = 5`, `K = 8` samples per task, a batch of 8 tasks and 600 steps is a configuration that
  works, with the gradient averaged over `K` and then over the batch.
- Held-out rates swing by about ten points on the seed alone. Run three seeds before concluding
  anything from a number below the bar.

That leaves plenty still to tune. If you are far from 70% with the above, look at your objective
and your baseline before your learning rate.

## `tasks/`

Three fixtures in Harbor layout: `task.toml`, `instruction.md`, `environment/Dockerfile`,
`tests/{test.sh,config.json,tests.patch}`, `solution/`.

- `clean-cache-eviction` is sound. Your validator must report **none of the six defect classes
  listed in Part 3** on it. The repositories themselves are not shipped, so do not treat anything
  about the missing repository contents as a defect.
- `broken-retry-backoff` has several defects.
- `broken-csv-parser` has a different defect profile, including some in `task.toml` itself.

The repository contents and the real golden patches are elided; `golden.patch.filelist` stands
in for the patch so you can reason about which files it touches. Your validator should work
from the metadata and test definitions, which is where most real defects live anyway.

We are not telling you how many defects there are. Part of what we are measuring is whether
your tool reports things that are not defects.

## Running

```bash
pip install -r requirements.txt
python3 mock_model.py
python3 toy_env.py
./task-review/run.sh after
```
