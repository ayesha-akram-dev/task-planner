"""What one failed task costs the rest of the plan.

Three policies, measured on the same plan with the same task failing:

abort
    Stop at the first failure. Nothing downstream is wasted, and everything
    independent is abandoned too.
continue
    Run the whole plan regardless. Dependents receive ``None`` where a result
    should be, and whatever they produce is built on it.
skip dependents
    Skip exactly what cannot succeed, run everything else.

"Useful" below means a task that completed and does not sit downstream of the
failure. "Wasted" means a task that ran and cannot contribute: the failure
itself, and anything that ran on top of it.
"""

from __future__ import annotations

from _common import row, rule
from bench_scheduling import research_plan
from task_planner import OnFailure, Plan, Status, execute

FAILING = "search2"       # on the critical path, with five tasks downstream
FAILING_LEAF = "check1"   # near the end, with one task downstream


def runner_that_fails(target: str):
    def run(task, inputs):
        if task.id == target:
            raise RuntimeError(f"{target} timed out")
        return task.id

    return run


def measure(plan: Plan, target: str, policy: OnFailure) -> dict[str, float]:
    doomed = plan.descendants(target) | {target}
    report = execute(plan, runner_that_fails(target), workers=4, on_failure=policy)

    useful = [
        tid for tid, r in report.results.items() if r.status is Status.DONE and tid not in doomed
    ]
    wasted = [
        tid for tid, r in report.results.items() if r.status.ran and tid in doomed
    ]
    not_run = [tid for tid, r in report.results.items() if r.status is Status.SKIPPED]
    available = [tid for tid in plan.ids if tid not in doomed]

    return {
        "ran": sum(1 for r in report.results.values() if r.status.ran),
        "useful": len(useful),
        "available": len(available),
        "wasted_tasks": len(wasted),
        "wasted_cost": sum(plan[t].cost for t in wasted),
        "spent": report.cost_spent,
        "skipped": len(not_run),
    }


def compare(plan: Plan, target: str) -> None:
    doomed = plan.descendants(target)
    rule(f"{target!r} fails ({len(doomed)} tasks downstream of it)")
    row("policy", "ran", "useful", "of", "wasted", "wasted cost")
    for policy in (OnFailure.ABORT, OnFailure.CONTINUE, OnFailure.SKIP_DEPENDENTS):
        m = measure(plan, target, policy)
        row(
            policy.value,
            int(m["ran"]),
            int(m["useful"]),
            int(m["available"]),
            int(m["wasted_tasks"]),
            f"{m['wasted_cost']:.1f}",
        )


def main() -> None:
    plan = research_plan()
    rule(f"Plan: {len(plan)} tasks, {plan.total_cost:.1f} total cost")

    compare(plan, FAILING)
    compare(plan, FAILING_LEAF)

    rule("Against the other two policies")
    abort = measure(plan, FAILING, OnFailure.ABORT)
    keep_going = measure(plan, FAILING, OnFailure.CONTINUE)
    skip = measure(plan, FAILING, OnFailure.SKIP_DEPENDENTS)

    row(
        "useful work recovered vs abort",
        f"{skip['useful']} vs {abort['useful']}",
        f"{(skip['useful'] / max(abort['useful'], 1) - 1) * 100:+.0f}%",
    )
    row(
        "wasted cost vs continue",
        f"{skip['wasted_cost']:.1f} vs {keep_going['wasted_cost']:.1f}",
        f"{(1 - skip['wasted_cost'] / keep_going['wasted_cost']) * 100:.0f}% less",
    )
    row(
        "available work actually done",
        f"{skip['useful']}/{skip['available']}",
        f"{skip['useful'] / skip['available'] * 100:.0f}%",
    )

    print()
    print("  Aborting protects the budget by abandoning work that would have")
    print("  succeeded. Continuing protects the work by spending the budget on")
    print("  results that are built on a hole.")


if __name__ == "__main__":
    main()
