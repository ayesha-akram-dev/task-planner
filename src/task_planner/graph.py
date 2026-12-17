"""Plans as directed acyclic graphs."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


class PlanError(Exception):
    """The plan cannot be executed as written."""


class CyclicPlan(PlanError):
    """Two or more tasks depend on each other."""

    def __init__(self, cycle: Sequence[str]) -> None:
        self.cycle = tuple(cycle)
        super().__init__("cycle: " + " -> ".join([*cycle, cycle[0]]))


class MissingDependency(PlanError):
    """A task depends on something that is not in the plan."""

    def __init__(self, task: str, missing: str) -> None:
        self.task = task
        self.missing = missing
        super().__init__(f"task {task!r} depends on {missing!r}, which is not in the plan")


@dataclass(frozen=True)
class Task:
    """One unit of work and what it waits for."""

    id: str
    description: str = ""
    depends_on: tuple[str, ...] = ()
    cost: float = 1.0
    tool: str = ""
    arguments: Mapping[str, Any] = field(default_factory=dict)
    retries: int = 0

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("a task needs an id")
        if self.cost < 0:
            raise ValueError("cost cannot be negative")
        if self.retries < 0:
            raise ValueError("retries cannot be negative")
        if self.id in self.depends_on:
            raise CyclicPlan((self.id,))
        if len(set(self.depends_on)) != len(self.depends_on):
            object.__setattr__(self, "depends_on", tuple(dict.fromkeys(self.depends_on)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "depends_on": list(self.depends_on),
            "cost": self.cost,
            "tool": self.tool,
            "arguments": dict(self.arguments),
            "retries": self.retries,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Task:
        return cls(
            id=raw["id"],
            description=raw.get("description", ""),
            depends_on=tuple(raw.get("depends_on", ())),
            cost=float(raw.get("cost", 1.0)),
            tool=raw.get("tool", ""),
            arguments=dict(raw.get("arguments", {})),
            retries=int(raw.get("retries", 0)),
        )


class Plan:
    """A set of tasks, checked once and then safe to schedule."""

    def __init__(self, tasks: Iterable[Task]) -> None:
        self._tasks: dict[str, Task] = {}
        for task in tasks:
            if task.id in self._tasks:
                raise PlanError(f"duplicate task id {task.id!r}")
            self._tasks[task.id] = task
        self._validate()
        self._order = self._topological_order()

    # ------------------------------------------------------------ structure

    def _validate(self) -> None:
        for task in self._tasks.values():
            for dependency in task.depends_on:
                if dependency not in self._tasks:
                    raise MissingDependency(task.id, dependency)

    def _topological_order(self) -> tuple[str, ...]:
        indegree = {tid: len(task.depends_on) for tid, task in self._tasks.items()}
        ready = deque(sorted(tid for tid, n in indegree.items() if n == 0))
        order: list[str] = []
        while ready:
            current = ready.popleft()
            order.append(current)
            for dependent in sorted(self.dependents(current)):
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    ready.append(dependent)
        if len(order) != len(self._tasks):
            raise CyclicPlan(self._find_cycle())
        return tuple(order)

    def _find_cycle(self) -> tuple[str, ...]:
        """Depth-first search for one concrete cycle, to name it in the error."""
        colour: dict[str, int] = {}
        stack: list[str] = []

        def visit(node: str) -> tuple[str, ...] | None:
            colour[node] = 1
            stack.append(node)
            for dependency in self._tasks[node].depends_on:
                state = colour.get(dependency, 0)
                if state == 1:
                    start = stack.index(dependency)
                    return tuple(reversed(stack[start:]))
                if state == 0:
                    found = visit(dependency)
                    if found:
                        return found
            stack.pop()
            colour[node] = 2
            return None

        for node in sorted(self._tasks):
            if colour.get(node, 0) == 0:
                found = visit(node)
                if found:
                    return found
        return ()  # pragma: no cover - only reached if the graph is acyclic

    # -------------------------------------------------------------- reading

    def __len__(self) -> int:
        return len(self._tasks)

    def __iter__(self) -> Iterator[Task]:
        return iter(self._tasks.values())

    def __contains__(self, task_id: object) -> bool:
        return task_id in self._tasks

    def __getitem__(self, task_id: str) -> Task:
        try:
            return self._tasks[task_id]
        except KeyError:
            raise PlanError(f"no task {task_id!r} in this plan") from None

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(self._tasks)

    @property
    def order(self) -> tuple[str, ...]:
        """A topological order: every task after everything it depends on."""
        return self._order

    @property
    def total_cost(self) -> float:
        return sum(task.cost for task in self._tasks.values())

    def dependents(self, task_id: str) -> tuple[str, ...]:
        return tuple(
            tid for tid, task in self._tasks.items() if task_id in task.depends_on
        )

    def roots(self) -> tuple[str, ...]:
        return tuple(tid for tid, task in self._tasks.items() if not task.depends_on)

    def leaves(self) -> tuple[str, ...]:
        return tuple(tid for tid in self._tasks if not self.dependents(tid))

    def descendants(self, task_id: str) -> frozenset[str]:
        """Everything that cannot run if ``task_id`` never finishes."""
        seen: set[str] = set()
        queue = deque(self.dependents(task_id))
        while queue:
            current = queue.popleft()
            if current in seen:
                continue
            seen.add(current)
            queue.extend(self.dependents(current))
        return frozenset(seen)

    def levels(self) -> tuple[tuple[str, ...], ...]:
        """Tasks grouped by depth: everything in a level is mutually independent."""
        depth: dict[str, int] = {}
        for task_id in self._order:
            parents = self._tasks[task_id].depends_on
            depth[task_id] = 1 + max((depth[p] for p in parents), default=-1)
        grouped: dict[int, list[str]] = {}
        for task_id, level in depth.items():
            grouped.setdefault(level, []).append(task_id)
        return tuple(tuple(sorted(grouped[level])) for level in sorted(grouped))

    def critical_path(self) -> tuple[tuple[str, ...], float]:
        """The longest chain by cost, and its length.

        No schedule, however many workers it has, can finish sooner than this.
        """
        best_cost: dict[str, float] = {}
        best_next: dict[str, str | None] = {}
        for task_id in reversed(self._order):
            children = self.dependents(task_id)
            if children:
                follower = max(children, key=lambda c: (best_cost[c], c))
                best_cost[task_id] = self._tasks[task_id].cost + best_cost[follower]
                best_next[task_id] = follower
            else:
                best_cost[task_id] = self._tasks[task_id].cost
                best_next[task_id] = None
        if not best_cost:
            return (), 0.0
        start = max(self.roots() or self.ids, key=lambda t: (best_cost[t], t))
        path = [start]
        while best_next[path[-1]] is not None:
            path.append(best_next[path[-1]])  # type: ignore[arg-type]
        return tuple(path), best_cost[start]

    def upward_rank(self) -> dict[str, float]:
        """Cost of the longest chain starting at each task. A priority."""
        rank: dict[str, float] = {}
        for task_id in reversed(self._order):
            children = self.dependents(task_id)
            rank[task_id] = self._tasks[task_id].cost + max(
                (rank[c] for c in children), default=0.0
            )
        return rank

    # ------------------------------------------------------------- editing

    def without(self, task_ids: Iterable[str]) -> Plan:
        """A new plan with these tasks and everything downstream removed."""
        doomed: set[str] = set()
        for task_id in task_ids:
            doomed.add(task_id)
            doomed |= self.descendants(task_id)
        return Plan(task for task in self._tasks.values() if task.id not in doomed)

    def to_dict(self) -> dict[str, Any]:
        return {"tasks": [task.to_dict() for task in self._tasks.values()]}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Plan:
        return cls(Task.from_dict(t) for t in raw["tasks"])
