from __future__ import annotations

import pytest

from task_planner import Plan, Task


@pytest.fixture
def diamond() -> Plan:
    """a -> b, a -> c, (b, c) -> d."""
    return Plan(
        [
            Task("a", cost=1),
            Task("b", cost=2, depends_on=("a",)),
            Task("c", cost=5, depends_on=("a",)),
            Task("d", cost=1, depends_on=("b", "c")),
        ]
    )


@pytest.fixture
def wide() -> Plan:
    """One root, eight independent children, one join."""
    return Plan(
        [
            Task("root", cost=1),
            *[Task(f"leaf{i}", cost=1 + i, depends_on=("root",)) for i in range(8)],
            Task("join", cost=1, depends_on=tuple(f"leaf{i}" for i in range(8))),
        ]
    )
