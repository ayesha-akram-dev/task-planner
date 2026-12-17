from __future__ import annotations

import threading
import time

import pytest

from task_planner import OnFailure, Plan, Status, Task, execute


def identity(task, inputs):
    return task.id.upper()


def test_a_clean_run_completes_everything(diamond):
    report = execute(diamond, identity)
    assert report.succeeded
    assert len(report.completed) == 4
    assert not report.failed


def test_results_are_addressable_by_id(diamond):
    assert execute(diamond, identity)["a"].value == "A"


def test_dependencies_are_passed_as_inputs(diamond):
    seen = {}

    def runner(task, inputs):
        seen[task.id] = dict(inputs)
        return task.id

    execute(diamond, runner)
    assert set(seen["d"]) == {"b", "c"}
    assert seen["a"] == {}


def test_execution_order_respects_dependencies(diamond):
    report = execute(diamond, identity)
    assert report.order.index("a") < report.order.index("d")


def test_workers_must_be_at_least_one(diamond):
    with pytest.raises(ValueError, match="workers"):
        execute(diamond, identity, workers=0)


def test_a_failure_skips_the_dependents(diamond):
    def runner(task, inputs):
        if task.id == "b":
            raise RuntimeError("nope")
        return task.id

    report = execute(diamond, runner)
    assert report.failed == ("b",)
    assert report.skipped == ("d",)
    assert set(report.completed) == {"a", "c"}
    assert not report.succeeded


def test_the_error_message_is_kept(diamond):
    def runner(task, inputs):
        if task.id == "b":
            raise ValueError("something specific")
        return task.id

    assert "something specific" in execute(diamond, runner)["b"].error


def test_abort_stops_the_rest_of_the_plan(wide):
    def runner(task, inputs):
        if task.id == "root":
            raise RuntimeError("nope")
        return task.id

    report = execute(wide, runner, on_failure=OnFailure.ABORT)
    assert report.failed == ("root",)
    assert len(report.skipped) == len(wide) - 1
    assert all(report[t].error == "aborted" for t in report.skipped)


def test_continue_runs_the_dependents_anyway(diamond):
    def runner(task, inputs):
        if task.id == "b":
            raise RuntimeError("nope")
        return task.id

    report = execute(diamond, runner, on_failure=OnFailure.CONTINUE)
    assert "d" in report.completed
    assert not report.skipped


def test_continue_hands_a_none_to_the_dependent(diamond):
    received = {}

    def runner(task, inputs):
        received[task.id] = dict(inputs)
        if task.id == "b":
            raise RuntimeError("nope")
        return task.id

    execute(diamond, runner, on_failure=OnFailure.CONTINUE)
    assert received["d"]["b"] is None


def test_a_blocked_task_says_so(diamond):
    def runner(task, inputs):
        if task.id == "b":
            raise RuntimeError("nope")
        return task.id

    assert execute(diamond, runner)["d"].error == "blocked"


def test_retries_are_attempted():
    attempts = {"n": 0}

    def flaky(task, inputs):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("not yet")
        return "finally"

    plan = Plan([Task("a", retries=2)])
    report = execute(plan, flaky)
    assert report.succeeded
    assert report["a"].attempts == 3


def test_retries_run_out():
    plan = Plan([Task("a", retries=1)])

    def always_fails(task, inputs):
        raise RuntimeError("nope")

    report = execute(plan, always_fails)
    assert report.failed == ("a",)
    assert report["a"].attempts == 2


def test_total_attempts_are_counted(diamond):
    assert execute(diamond, identity).attempts == 4


def test_cost_spent_counts_work_that_ran(diamond):
    assert execute(diamond, identity).cost_spent == diamond.total_cost


def test_cost_wasted_counts_only_failures(diamond):
    def runner(task, inputs):
        if task.id == "c":
            raise RuntimeError("nope")
        return task.id

    report = execute(diamond, runner)
    assert report.cost_wasted == diamond["c"].cost
    assert report.cost_spent == diamond.total_cost - diamond["d"].cost


def test_a_retried_failure_costs_every_attempt():
    plan = Plan([Task("a", cost=2.0, retries=2)])

    def always_fails(task, inputs):
        raise RuntimeError("nope")

    assert execute(plan, always_fails).cost_wasted == 6.0


def test_independent_work_continues_after_a_failure(wide):
    def runner(task, inputs):
        if task.id == "leaf0":
            raise RuntimeError("nope")
        return task.id

    report = execute(wide, runner, workers=4)
    assert len(report.completed) == len(wide) - 2
    assert report.skipped == ("join",)


def test_tasks_really_do_run_in_parallel():
    plan = Plan([Task(f"t{i}") for i in range(4)])
    overlap = {"max": 0}
    running = {"now": 0}
    lock = threading.Lock()

    def runner(task, inputs):
        with lock:
            running["now"] += 1
            overlap["max"] = max(overlap["max"], running["now"])
        time.sleep(0.02)
        with lock:
            running["now"] -= 1
        return task.id

    execute(plan, runner, workers=4)
    assert overlap["max"] > 1


def test_a_status_knows_whether_it_ran():
    assert Status.DONE.ran
    assert Status.FAILED.ran
    assert not Status.SKIPPED.ran


def test_an_empty_plan_runs_cleanly():
    report = execute(Plan([]), identity)
    assert report.succeeded
    assert len(report) == 0
