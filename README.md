# task-planner

Dependency graphs for agent plans: validated once, scheduled without
barriers, and failed without taking the rest of the plan down.

An agent that decomposes a goal produces a DAG whether or not anybody calls it
one. What usually follows is a `for level in levels:` loop, which is correct,
obvious, and makes every level cost as much as its slowest task.

```python
from task_planner import Plan, Task, execute, simulate

plan = Plan([
    Task("brief", cost=2),
    *[Task(f"search{i}", cost=5, depends_on=("brief",)) for i in range(6)],
    Task("synthesise", cost=4, depends_on=tuple(f"search{i}" for i in range(6))),
])

plan.critical_path()          # (('brief', 'search3', 'synthesise'), 11.0)
simulate(plan, workers=4)     # a timeline, before spending anything
report = execute(plan, run_tool, workers=4)
report.cost_wasted            # what ran and cannot contribute
```

Python 3.10+. No dependencies.

---

## Two measurements

Both run in CI on every push.

### 1. Barriers cost what the level is uneven by

`python bench/bench_scheduling.py`

An 18-task research plan - fan out to six searches, read each, synthesise,
check, write - scheduled level-by-level against a ready queue that dispatches
the moment a task is runnable.

| workers | barrier | ready queue | saved |
| ------: | ------: | ----------: | ----: |
|       1 |    68.3 |        68.3 |  0.0% |
|       2 |    39.8 |        39.8 |  0.0% |
|       3 |    32.6 |        31.9 |  2.1% |
|       4 |    30.7 |        29.3 | **4.6%** |
|       8 |    30.0 |        29.3 |  2.3% |

4.6% at its worst - this plan's levels happen to be fairly even, and the
honest result is that barriers cost little when they are.

The shape that does hurt is one long task beside a chain of short ones:

| workers | barrier | ready queue | saved |
| ------: | ------: | ----------: | ----: |
|       2 |    15.0 |         8.0 | **46.7%** |
|       4 |    15.0 |         8.0 | **46.7%** |

The ready queue reaches the critical path exactly (8.0, a 1.00x ratio); the
barrier version waits for the long task before starting the second step of a
chain that never needed it.

Both schedulers are in the library. The executor uses the ready queue, because
a batch-and-wait dispatch loop is the same mistake in a different file.

### 2. One failed task, three policies

`python bench/bench_failure.py`

`search2` fails, six tasks downstream of it:

| policy            | ran | useful work | wasted cost |
| ----------------- | --: | ----------: | ----------: |
| abort             |   6 |     5 of 11 |        11.2 |
| continue          |  18 |    11 of 11 |    **33.3** |
| skip dependents   |  12 |    11 of 11 |    **11.2** |

Skipping exactly what cannot succeed recovers **120% more useful work than
aborting** and wastes **66% less than continuing**. It finishes **11 of the 11
tasks that were still achievable**.

Aborting protects the budget by abandoning work that would have succeeded.
Continuing protects the work by spending the budget on results built on a
hole. Neither trade is necessary.

---

## What it does

**Validation with a named cause.** Cycles come back with the actual cycle
(`a -> b -> c -> a`), not just the fact of one. A missing dependency names the
task and what it was looking for.

**Critical paths and upward ranks.** `critical_path()` is the floor no worker
count can beat; `upward_rank()` is the priority the ready queue dispatches on.

**Simulation before execution.** `simulate()` gives a full timeline - per
worker, with utilisation and idle time - from declared costs or measured ones,
so a plan can be costed before anything runs.

**Three failure policies.** Abort, continue, or skip exactly the descendants
of what failed. Independent work keeps running under the third.

**Retries per task**, counted and charged: a task that fails three times costs
three times its cost in `cost_wasted`.

**Pruning.** `plan.without(["search2"])` returns a new validated plan with
that task and everything downstream removed - the starting point for a replan.

## Install

```bash
git clone https://github.com/ayesha-akram-dev/task-planner
cd task-planner
pip install -e ".[dev]"
pytest -q
```

## Tests

110 tests, on Python 3.10, 3.11, 3.12 and 3.13 in CI, including a test that
asserts tasks genuinely overlap on a thread pool rather than merely finishing
in the right order.

```bash
pytest -q
ruff check .
python bench/bench_scheduling.py
python bench/bench_failure.py
```

## One thing worth saying out loud

The first executor submitted a batch of ready tasks, waited for all of them,
then submitted the next batch. That is a barrier - the exact pathology
`simulate_barrier` exists to measure, reproduced in the component that
actually runs the work. It dispatches from a ready queue now.

## License

MIT
