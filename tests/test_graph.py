from __future__ import annotations

import pytest

from task_planner import CyclicPlan, MissingDependency, Plan, PlanError, Task


def test_a_task_needs_an_id():
    with pytest.raises(ValueError, match="needs an id"):
        Task("")


def test_cost_cannot_be_negative():
    with pytest.raises(ValueError, match="cost"):
        Task("a", cost=-1)


def test_retries_cannot_be_negative():
    with pytest.raises(ValueError, match="retries"):
        Task("a", retries=-1)


def test_a_task_cannot_depend_on_itself():
    with pytest.raises(CyclicPlan):
        Task("a", depends_on=("a",))


def test_duplicate_dependencies_are_collapsed():
    assert Task("a", depends_on=("b", "b", "c")).depends_on == ("b", "c")


def test_a_task_round_trips():
    original = Task("a", "do it", ("b",), 2.5, "search", {"q": "x"}, retries=2)
    assert Task.from_dict(original.to_dict()) == original


def test_duplicate_task_ids_are_refused():
    with pytest.raises(PlanError, match="duplicate"):
        Plan([Task("a"), Task("a")])


def test_a_missing_dependency_names_both_tasks():
    with pytest.raises(MissingDependency) as excinfo:
        Plan([Task("a", depends_on=("ghost",))])
    assert excinfo.value.task == "a"
    assert excinfo.value.missing == "ghost"


def test_a_cycle_is_reported_with_its_members():
    with pytest.raises(CyclicPlan) as excinfo:
        Plan([Task("a", depends_on=("b",)), Task("b", depends_on=("a",))])
    assert set(excinfo.value.cycle) == {"a", "b"}


def test_a_three_task_cycle_is_found():
    with pytest.raises(CyclicPlan) as excinfo:
        Plan([
            Task("a", depends_on=("c",)),
            Task("b", depends_on=("a",)),
            Task("c", depends_on=("b",)),
        ])
    assert len(excinfo.value.cycle) == 3


def test_a_cycle_beside_a_valid_chain_is_still_found():
    with pytest.raises(CyclicPlan):
        Plan([
            Task("ok1"),
            Task("ok2", depends_on=("ok1",)),
            Task("x", depends_on=("y",)),
            Task("y", depends_on=("x",)),
        ])


def test_an_empty_plan_is_allowed():
    plan = Plan([])
    assert len(plan) == 0
    assert plan.order == ()
    assert plan.critical_path() == ((), 0.0)


def test_topological_order_respects_dependencies(diamond):
    order = diamond.order
    assert order.index("a") < order.index("b") < order.index("d")
    assert order.index("c") < order.index("d")


def test_order_is_deterministic(diamond):
    assert diamond.order == Plan(list(diamond)).order


def test_membership_and_lookup(diamond):
    assert "a" in diamond
    assert diamond["a"].cost == 1


def test_an_unknown_task_lookup_is_an_error(diamond):
    with pytest.raises(PlanError, match="no task"):
        diamond["ghost"]


def test_roots_and_leaves(diamond):
    assert diamond.roots() == ("a",)
    assert diamond.leaves() == ("d",)


def test_dependents_are_direct_only(diamond):
    assert set(diamond.dependents("a")) == {"b", "c"}


def test_descendants_are_transitive(diamond):
    assert diamond.descendants("a") == frozenset({"b", "c", "d"})


def test_a_leaf_has_no_descendants(diamond):
    assert diamond.descendants("d") == frozenset()


def test_levels_group_independent_tasks(diamond):
    assert diamond.levels() == (("a",), ("b", "c"), ("d",))


def test_levels_of_a_wide_plan(wide):
    levels = wide.levels()
    assert len(levels) == 3
    assert len(levels[1]) == 8


def test_total_cost_sums_every_task(diamond):
    assert diamond.total_cost == 9


def test_the_critical_path_is_the_longest_chain(diamond):
    path, length = diamond.critical_path()
    assert path == ("a", "c", "d")
    assert length == 7


def test_the_critical_path_bounds_any_schedule(wide):
    _, length = wide.critical_path()
    assert length == 1 + 8 + 1


def test_upward_rank_is_highest_at_the_root(diamond):
    rank = diamond.upward_rank()
    assert rank["a"] == 7
    assert rank["d"] == 1


def test_without_removes_a_task_and_its_descendants(diamond):
    pruned = diamond.without(["b"])
    assert set(pruned.ids) == {"a", "c"}


def test_without_a_root_empties_the_plan(diamond):
    assert len(diamond.without(["a"])) == 0


def test_without_an_independent_task_keeps_the_rest(wide):
    pruned = wide.without(["leaf0"])
    assert "join" not in pruned
    assert "leaf1" in pruned


def test_a_plan_round_trips(diamond):
    restored = Plan.from_dict(diamond.to_dict())
    assert restored.order == diamond.order
    assert restored.total_cost == diamond.total_cost


def test_iterating_a_plan_yields_tasks(diamond):
    assert {task.id for task in diamond} == {"a", "b", "c", "d"}
