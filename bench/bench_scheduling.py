"""What a barrier between levels costs.

Grouping a plan into levels and running one level at a time is the scheduling
every DAG tutorial shows, because `levels()` makes it a two-line loop. It is
also the scheduling that makes every level cost as much as its slowest task.

Dispatching from a ready queue instead - start a task the moment its
dependencies are done and a worker is free - costs no more code and no more
time, and the difference grows with how uneven the plan is.
"""

from __future__ import annotations

import random

from _common import row, rule
from task_planner import Plan, Task, simulate_barrier, simulate_ready

SEED = 20261217


def research_plan(seed: int = SEED) -> Plan:
    """A shape agents produce constantly: fan out, gather, fan out again.

    Durations are lognormal-ish, because one of the six searches is always
    the slow one and nobody knows which in advance.
    """
    rng = random.Random(seed)
    tasks = [Task("brief", cost=2.0)]
    for i in range(6):
        tasks.append(Task(f"search{i}", cost=round(rng.uniform(1, 12), 1), depends_on=("brief",)))
    for i in range(6):
        tasks.append(
            Task(f"read{i}", cost=round(rng.uniform(1, 6), 1), depends_on=(f"search{i}",))
        )
    tasks.append(Task("synthesise", cost=4.0, depends_on=tuple(f"read{i}" for i in range(6))))
    for i in range(3):
        tasks.append(Task(f"check{i}", cost=round(rng.uniform(1, 5), 1), depends_on=("synthesise",)))
    tasks.append(Task("write", cost=3.0, depends_on=tuple(f"check{i}" for i in range(3))))
    return Plan(tasks)


def staggered_plan(depth: int = 8) -> Plan:
    """One long task beside a deep chain of short ones."""
    tasks = [Task("long", cost=float(depth))]
    tasks.append(Task("step0", cost=1.0))
    for i in range(1, depth):
        tasks.append(Task(f"step{i}", cost=1.0, depends_on=(f"step{i - 1}",)))
    return Plan(tasks)


def compare(plan: Plan, name: str, worker_counts=(1, 2, 3, 4, 6, 8)) -> None:
    path, length = plan.critical_path()
    rule(f"{name}: {len(plan)} tasks, {plan.total_cost:.1f} total cost")
    row("critical path", f"{length:.1f}", " -> ".join(path[:4]) + ("..." if len(path) > 4 else ""))
    row("workers", "barrier", "ready queue", "saved", "vs critical path")
    for workers in worker_counts:
        barrier = simulate_barrier(plan, workers).makespan
        ready = simulate_ready(plan, workers).makespan
        row(
            str(workers),
            f"{barrier:.1f}",
            f"{ready:.1f}",
            f"{(barrier - ready) / barrier * 100:.1f}%",
            f"{ready / length:.2f}x",
        )


def main() -> None:
    research = research_plan()
    compare(research, "Research plan")

    staggered = staggered_plan()
    compare(staggered, "One long task beside a chain of short ones", (2, 3, 4))

    rule("Utilisation at 4 workers, research plan")
    for label, schedule in (
        ("barrier", simulate_barrier(research, 4)),
        ("ready queue", simulate_ready(research, 4)),
    ):
        row(label, f"{schedule.utilisation * 100:.1f}% busy", f"{schedule.idle_time:.1f} idle")

    rule("Where the barrier hurts most")
    best_gap, best_workers = 0.0, 0
    for workers in range(1, 9):
        barrier = simulate_barrier(research, workers).makespan
        ready = simulate_ready(research, workers).makespan
        gap = (barrier - ready) / barrier
        if gap > best_gap:
            best_gap, best_workers = gap, workers
    row("worst case tested", f"{best_gap * 100:.1f}% slower", f"at {best_workers} workers")
    print()
    print("  A barrier costs nothing when every level is uniform, and costs")
    print("  the whole spread when it is not. Plans an agent writes are never")
    print("  uniform.")


if __name__ == "__main__":
    main()
