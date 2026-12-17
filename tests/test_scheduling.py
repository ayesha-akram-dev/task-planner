from __future__ import annotations

import pytest

from task_planner import Plan, Task, simulate, simulate_barrier, simulate_ready, speedup


def test_one_worker_runs_everything_in_sequence(diamond):
    schedule = simulate(diamond, 1)
    assert schedule.makespan == diamond.total_cost


def test_workers_must_be_at_least_one(diamond):
    with pytest.raises(ValueError, match="workers"):
        simulate(diamond, 0)


def test_an_unknown_strategy_lists_the_known_ones(diamond):
    with pytest.raises(ValueError, match="barrier"):
        simulate(diamond, 2, strategy="vibes")


def test_every_task_gets_exactly_one_slot(diamond):
    assert len(simulate(diamond, 3)) == len(diamond)


def test_no_task_starts_before_its_dependencies_finish(wide):
    schedule = simulate(wide, 3)
    finish = {slot.task_id: slot.end for slot in schedule.slots}
    for task in wide:
        for dependency in task.depends_on:
            assert schedule.start_of(task.id) >= finish[dependency] - 1e-9


def test_barrier_scheduling_also_respects_dependencies(wide):
    schedule = simulate(wide, 3, strategy="barrier")
    finish = {slot.task_id: slot.end for slot in schedule.slots}
    for task in wide:
        for dependency in task.depends_on:
            assert schedule.start_of(task.id) >= finish[dependency] - 1e-9


def test_no_worker_runs_two_tasks_at_once(wide):
    for slots in simulate(wide, 4).by_worker().values():
        for earlier, later in zip(slots, slots[1:], strict=False):
            assert later.start >= earlier.end - 1e-9


def test_a_schedule_can_never_beat_the_critical_path(wide):
    _, length = wide.critical_path()
    assert simulate(wide, 32).makespan >= length - 1e-9


def test_enough_workers_reach_the_critical_path(wide):
    _, length = wide.critical_path()
    assert simulate(wide, 8).makespan == pytest.approx(length)


def test_more_workers_never_make_it_slower(wide):
    spans = [simulate(wide, n).makespan for n in (1, 2, 4, 8, 16)]
    assert spans == sorted(spans, reverse=True)


def test_the_ready_queue_beats_barriers_when_levels_are_uneven(diamond):
    # Level 1 holds a 2-cost and a 5-cost task; a barrier makes "d" wait for
    # both, which it has to anyway - but with one worker fewer it shows.
    assert simulate(diamond, 2, strategy="ready").makespan <= simulate(
        diamond, 2, strategy="barrier"
    ).makespan


def test_barriers_cost_time_on_a_staggered_plan():
    plan = Plan(
        [
            Task("slow", cost=10),
            Task("quick", cost=1),
            Task("after_quick", cost=1, depends_on=("quick",)),
            Task("after_that", cost=1, depends_on=("after_quick",)),
        ]
    )
    ready = simulate_ready(plan, 2).makespan
    barrier = simulate_barrier(plan, 2).makespan
    assert ready < barrier


def test_durations_can_override_the_declared_cost(diamond):
    cheap = simulate(diamond, 1, {"c": 0.0}).makespan
    assert cheap == diamond.total_cost - 5


def test_a_missing_duration_falls_back_to_the_cost(diamond):
    assert simulate(diamond, 1, {"zzz": 99}).makespan == diamond.total_cost


def test_utilisation_is_one_on_a_single_busy_worker():
    plan = Plan([Task("a", cost=1), Task("b", cost=1, depends_on=("a",))])
    assert simulate(plan, 1).utilisation == pytest.approx(1.0)


def test_idle_time_appears_when_workers_outnumber_work():
    plan = Plan([Task("a", cost=4), Task("b", cost=1)])
    schedule = simulate(plan, 2)
    assert schedule.idle_time == pytest.approx(3.0)
    assert schedule.utilisation < 1.0


def test_busy_time_is_the_total_cost(wide):
    assert simulate(wide, 4).busy_time == pytest.approx(wide.total_cost)


def test_utilisation_of_an_empty_schedule_is_zero():
    assert simulate(Plan([]), 2).utilisation == 0.0


def test_an_unknown_task_has_no_start_time(diamond):
    with pytest.raises(KeyError):
        simulate(diamond, 1).start_of("ghost")


def test_speedup_is_one_on_one_worker(wide):
    assert speedup(wide, 1) == pytest.approx(1.0)


def test_speedup_grows_with_workers(wide):
    assert speedup(wide, 4) > speedup(wide, 2) > 1.0


def test_speedup_is_capped_by_the_critical_path(wide):
    _, length = wide.critical_path()
    assert speedup(wide, 64) <= wide.total_cost / length + 1e-9


def test_fifo_priority_is_available(wide):
    assert simulate_ready(wide, 3, priority="fifo").makespan > 0


def test_rank_priority_is_at_least_as_good_as_fifo(wide):
    by_rank = simulate_ready(wide, 3, priority="rank").makespan
    by_fifo = simulate_ready(wide, 3, priority="fifo").makespan
    assert by_rank <= by_fifo
