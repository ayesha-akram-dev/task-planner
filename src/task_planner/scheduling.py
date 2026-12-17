"""Turning a plan into a timeline.

Two ways to run a dependency graph on a fixed number of workers:

barrier
    Run level 0, wait for all of it, run level 1, and so on. It is the
    scheduling every tutorial shows, because `levels()` makes it a two-line
    loop. Every level costs as much as its slowest task.

ready queue
    Start a task the moment its dependencies are done and a worker is free,
    highest upward rank first. No barriers, so a long task in level 0 overlaps
    with level 1 instead of blocking it.

The gap between them is measured in ``bench/bench_scheduling.py``.
"""

from __future__ import annotations

import heapq
from collections.abc import Mapping
from dataclasses import dataclass

from task_planner.graph import Plan


@dataclass(frozen=True)
class Slot:
    """When one task ran, and on which worker."""

    task_id: str
    worker: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Schedule:
    """A simulated timeline."""

    slots: tuple[Slot, ...] = ()
    workers: int = 1
    strategy: str = "ready"

    @property
    def makespan(self) -> float:
        return max((slot.end for slot in self.slots), default=0.0)

    @property
    def busy_time(self) -> float:
        return sum(slot.duration for slot in self.slots)

    @property
    def utilisation(self) -> float:
        capacity = self.makespan * self.workers
        return self.busy_time / capacity if capacity else 0.0

    @property
    def idle_time(self) -> float:
        return max(0.0, self.makespan * self.workers - self.busy_time)

    def by_worker(self) -> dict[int, tuple[Slot, ...]]:
        out: dict[int, list[Slot]] = {}
        for slot in sorted(self.slots, key=lambda s: (s.worker, s.start)):
            out.setdefault(slot.worker, []).append(slot)
        return {worker: tuple(slots) for worker, slots in out.items()}

    def start_of(self, task_id: str) -> float:
        for slot in self.slots:
            if slot.task_id == task_id:
                return slot.start
        raise KeyError(task_id)

    def __len__(self) -> int:
        return len(self.slots)


def _durations(plan: Plan, durations: Mapping[str, float] | None) -> dict[str, float]:
    if durations is None:
        return {task.id: task.cost for task in plan}
    return {task.id: float(durations.get(task.id, task.cost)) for task in plan}


def simulate_barrier(
    plan: Plan, workers: int, durations: Mapping[str, float] | None = None
) -> Schedule:
    """Level by level, with a barrier between levels."""
    cost = _durations(plan, durations)
    slots: list[Slot] = []
    now = 0.0
    for level in plan.levels():
        free = [(now, worker) for worker in range(workers)]
        heapq.heapify(free)
        for task_id in sorted(level, key=lambda t: (-cost[t], t)):
            available_at, worker = heapq.heappop(free)
            start = max(available_at, now)
            end = start + cost[task_id]
            slots.append(Slot(task_id, worker, start, end))
            heapq.heappush(free, (end, worker))
        now = max(slot.end for slot in slots)
    return Schedule(tuple(slots), workers, "barrier")


def simulate_ready(
    plan: Plan,
    workers: int,
    durations: Mapping[str, float] | None = None,
    *,
    priority: str = "rank",
) -> Schedule:
    """Greedy list scheduling: dispatch as soon as a task is runnable."""
    cost = _durations(plan, durations)
    rank = plan.upward_rank() if priority == "rank" else {t.id: 0.0 for t in plan}

    remaining = {task.id: len(task.depends_on) for task in plan}
    finished_at: dict[str, float] = {}
    slots: list[Slot] = []

    # (available_at, worker)
    free: list[tuple[float, int]] = [(0.0, worker) for worker in range(workers)]
    heapq.heapify(free)
    # (-rank, task_id, earliest_start)
    ready: list[tuple[float, str, float]] = [
        (-rank[tid], tid, 0.0) for tid, left in remaining.items() if left == 0
    ]
    heapq.heapify(ready)

    while ready:
        available_at, worker = heapq.heappop(free)
        _, task_id, earliest = heapq.heappop(ready)
        start = max(available_at, earliest)
        end = start + cost[task_id]
        slots.append(Slot(task_id, worker, start, end))
        finished_at[task_id] = end
        heapq.heappush(free, (end, worker))
        for dependent in sorted(plan.dependents(task_id)):
            remaining[dependent] -= 1
            if remaining[dependent] == 0:
                earliest_start = max(
                    finished_at[d] for d in plan[dependent].depends_on
                )
                heapq.heappush(ready, (-rank[dependent], dependent, earliest_start))

    return Schedule(tuple(slots), workers, f"ready/{priority}")


STRATEGIES = {
    "barrier": simulate_barrier,
    "ready": simulate_ready,
}


def simulate(
    plan: Plan,
    workers: int = 1,
    durations: Mapping[str, float] | None = None,
    *,
    strategy: str = "ready",
) -> Schedule:
    if workers < 1:
        raise ValueError("workers must be at least 1")
    try:
        run = STRATEGIES[strategy]
    except KeyError:
        raise ValueError(
            f"unknown strategy {strategy!r}; expected one of {', '.join(sorted(STRATEGIES))}"
        ) from None
    return run(plan, workers, durations)


def speedup(plan: Plan, workers: int, durations: Mapping[str, float] | None = None) -> float:
    """Sequential time over parallel time, for one worker count."""
    sequential = simulate(plan, 1, durations).makespan
    parallel = simulate(plan, workers, durations).makespan
    return sequential / parallel if parallel else 0.0
