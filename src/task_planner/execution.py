"""Running a plan, and deciding what a failure costs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from task_planner.graph import Plan, Task


class Status(str, Enum):
    PENDING = "pending"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"

    @property
    def ran(self) -> bool:
        return self in (Status.DONE, Status.FAILED)


class OnFailure(str, Enum):
    """What to do with the rest of the plan when a task fails."""

    #: Mark everything downstream skipped, keep running what is independent.
    SKIP_DEPENDENTS = "skip_dependents"
    #: Stop the whole run at the first failure.
    ABORT = "abort"
    #: Run everything anyway. Dependents get ``None`` where a result should be.
    CONTINUE = "continue"


@dataclass
class TaskResult:
    """What happened to one task."""

    task_id: str
    status: Status
    value: Any = None
    error: str = ""
    attempts: int = 0
    cost: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status is Status.DONE


@dataclass
class RunReport:
    """What happened to the plan."""

    results: dict[str, TaskResult] = field(default_factory=dict)
    order: tuple[str, ...] = ()
    on_failure: OnFailure = OnFailure.SKIP_DEPENDENTS

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, task_id: str) -> TaskResult:
        return self.results[task_id]

    def of_status(self, status: Status) -> tuple[str, ...]:
        return tuple(tid for tid, r in self.results.items() if r.status is status)

    @property
    def succeeded(self) -> bool:
        return not self.of_status(Status.FAILED)

    @property
    def completed(self) -> tuple[str, ...]:
        return self.of_status(Status.DONE)

    @property
    def failed(self) -> tuple[str, ...]:
        return self.of_status(Status.FAILED)

    @property
    def skipped(self) -> tuple[str, ...]:
        return self.of_status(Status.SKIPPED)

    @property
    def attempts(self) -> int:
        return sum(r.attempts for r in self.results.values())

    @property
    def cost_spent(self) -> float:
        """Cost of everything that actually ran, successful or not."""
        return sum(r.cost for r in self.results.values() if r.status.ran)

    @property
    def cost_wasted(self) -> float:
        """Cost of work that ran and cannot contribute to the answer."""
        return sum(
            r.cost for r in self.results.values() if r.status is Status.FAILED
        )


Runner = Callable[[Task, Mapping[str, Any]], Any]


class Executor:
    """Runs a plan with a worker pool, honouring dependencies and retries."""

    def __init__(
        self,
        runner: Runner,
        *,
        workers: int = 1,
        on_failure: OnFailure = OnFailure.SKIP_DEPENDENTS,
    ) -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self.runner = runner
        self.workers = workers
        self.on_failure = on_failure

    def run(self, plan: Plan) -> RunReport:
        """Run every task whose dependencies are met, as soon as they are met.

        Dispatch is a ready queue, not a wave: submitting a batch and waiting
        for all of it before submitting the next makes every level cost as
        much as its slowest task, which is the thing ``simulate_barrier``
        exists to measure.
        """
        results: dict[str, TaskResult] = {}
        order: list[str] = []
        blocked: set[str] = set()
        remaining = {task.id: len(task.depends_on) for task in plan}
        aborted = False

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            inflight: dict[Any, str] = {}

            def submit(task_id: str) -> None:
                inflight[pool.submit(self._attempt, plan[task_id], results)] = task_id

            for task_id in sorted(tid for tid, left in remaining.items() if left == 0):
                submit(task_id)

            while inflight and not aborted:
                done, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
                unblocked: list[str] = []
                for future in done:
                    task_id = inflight.pop(future)
                    result = future.result()
                    results[task_id] = result
                    order.append(task_id)

                    if result.status is Status.FAILED:
                        if self.on_failure is OnFailure.ABORT:
                            aborted = True
                        elif self.on_failure is OnFailure.SKIP_DEPENDENTS:
                            blocked |= plan.descendants(task_id)

                    for dependent in plan.dependents(task_id):
                        remaining[dependent] -= 1
                        if remaining[dependent] == 0:
                            unblocked.append(dependent)

                if aborted:
                    break
                for task_id in sorted(set(unblocked)):
                    if task_id in blocked:
                        continue
                    submit(task_id)

        for task in plan:
            if task.id not in results:
                if aborted:
                    reason = "aborted"
                elif task.id in blocked:
                    reason = "blocked"
                else:
                    reason = "not reached"
                results[task.id] = TaskResult(
                    task_id=task.id, status=Status.SKIPPED, error=reason
                )

        return RunReport(results=results, order=tuple(order), on_failure=self.on_failure)

    def _attempt(self, task: Task, results: Mapping[str, TaskResult]) -> TaskResult:
        inputs = {
            dependency: results[dependency].value
            for dependency in task.depends_on
            if dependency in results
        }
        last_error = ""
        for attempt in range(1, task.retries + 2):
            try:
                value = self.runner(task, inputs)
            except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            return TaskResult(task.id, Status.DONE, value, attempts=attempt, cost=task.cost * attempt)
        return TaskResult(
            task.id,
            Status.FAILED,
            error=last_error,
            attempts=task.retries + 1,
            cost=task.cost * (task.retries + 1),
        )


def execute(
    plan: Plan,
    runner: Runner,
    *,
    workers: int = 1,
    on_failure: OnFailure = OnFailure.SKIP_DEPENDENTS,
) -> RunReport:
    return Executor(runner, workers=workers, on_failure=on_failure).run(plan)
