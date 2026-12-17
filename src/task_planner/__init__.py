"""Plan, schedule and run a dependency graph of agent tasks."""

from task_planner.execution import (
    Executor,
    OnFailure,
    RunReport,
    Status,
    TaskResult,
    execute,
)
from task_planner.graph import (
    CyclicPlan,
    MissingDependency,
    Plan,
    PlanError,
    Task,
)
from task_planner.scheduling import (
    STRATEGIES,
    Schedule,
    Slot,
    simulate,
    simulate_barrier,
    simulate_ready,
    speedup,
)

__all__ = [
    "STRATEGIES",
    "CyclicPlan",
    "Executor",
    "MissingDependency",
    "OnFailure",
    "Plan",
    "PlanError",
    "RunReport",
    "Schedule",
    "Slot",
    "Status",
    "Task",
    "TaskResult",
    "execute",
    "simulate",
    "simulate_barrier",
    "simulate_ready",
    "speedup",
]

__version__ = "0.1.0"
