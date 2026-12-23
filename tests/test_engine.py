# Copyright (C) 2025 PSO Unit, Fondazione Bruno Kessler
# This file is part of TamerLite.
#
# TamerLite is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# TamerLite is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
#

import contextlib
import gc
import os
import re
import threading
import warnings
import weakref
from collections import Counter, OrderedDict
from collections.abc import Callable
from fractions import Fraction
from functools import partial
from types import SimpleNamespace
from typing import Any, NamedTuple, cast

import pytest
import unified_planning
import unified_planning.test
import unified_planning.test.examples
import up_test_cases.builtin
from unified_planning.engines import PlanGenerationResult, ValidationResult
from unified_planning.engines import PlanGenerationResultStatus as ResultStatus
from unified_planning.engines.compilers.timed_to_sequential import TimedToSequential
from unified_planning.exceptions import UPStateMissingFluentError
from unified_planning.plans import SequentialPlan, TimeTriggeredPlan
from unified_planning.shortcuts import (
    GE,
    LE,
    AnytimePlanner,
    BoolType,
    ClosedTimeInterval,
    Div,
    EndTiming,
    Equals,
    Fluent,
    GlobalEndTiming,
    GlobalStartTiming,
    InstantaneousAction,
    InterpretedFunction,
    IntType,
    LeftOpenTimeInterval,
    Minus,
    Object,
    OneshotPlanner,
    OpenTimeInterval,
    PlanValidator,
    Plus,
    Problem,
    RealType,
    RightOpenTimeInterval,
    StartTiming,
    State,
    Times,
    UserType,
    get_environment,
)

import problems_generator
import tamerlite
import tamerlite.encoder
import tamerlite.engine
import testing_utils
from tamerlite.core.heuristics import Heuristic
from tamerlite.core.search_space import ConstantNode, SearchSpaceABC
from tamerlite.encoder import Encoder

env = get_environment()
env.factory.add_engine("tamerlite", "tamerlite.engine", "TamerLite")


HEURISTICS = [
    "hff",
    "hff_repetitions",
    "hadd",
    "hmax",
    "hff_no_numbers",
    "hadd_no_numbers",
    "hmax_no_numbers",
    "hmax_explicit",
    "blind",
]


def _build_problems():
    test_problems = [
        problems_generator.get_problem_logistics(1, 1, 4, 2),
        problems_generator.get_problem_numeric(),
        problems_generator.get_problem_satellite(),
        problems_generator.get_problem_hierarchical_types(),
        problems_generator.get_problem_object_equality_fluents(),
        problems_generator.get_problem_int_vs_rational_equality(),
        problems_generator.get_problem_temporal_flight(),
        problems_generator.get_problem_flight(),
        problems_generator.get_problem_if_bool_condition(),
        problems_generator.get_problem_if_numeric_effect(),
        problems_generator.get_problem_if_object_effect(),
        problems_generator.get_problem_if_object_argument_and_return(),
        problems_generator.get_problem_if_undefined_initial_numeric(),
        problems_generator.get_problem_if_temporal_compression_safe(),
        problems_generator.get_problem_if_duration(),
        problems_generator.get_problem_if_conditions_and_effects(),
        problems_generator.get_problem_if_signature_shapes(),
        problems_generator.get_problem_if_numeric_symmetry_retained(),
        problems_generator.get_problem_if_object_argument_symmetry_unsound(),
        problems_generator.get_problem_if_hierarchical_type_argument(),
        problems_generator.get_problem_metric_object_taint(),
        problems_generator.get_problem_metric_action_cost_object(in_default=True),
        problems_generator.get_problem_metric_action_cost_object(in_default=False),
        problems_generator.get_problem_timed_delivery(),
        problems_generator.get_problem_timed_effects_window(),
        problems_generator.get_problem_timed_effects_at_zero(),
        problems_generator.get_problem_timed_effects_fluent_value(),
        problems_generator.get_problem_timed_effects_undefined_initial_value(),
        problems_generator.get_problem_timed_goal_point(),
        problems_generator.get_problem_timed_goal_window(),
        problems_generator.get_problem_timed_goal_until_end(),
        problems_generator.get_problem_timed_goal_until_end(right_open=True),
        problems_generator.get_problem_timed_goal_with_timed_effect(),
        problems_generator.get_problem_division_by_zero(),
        problems_generator.get_problem_temporal_division_by_zero(),
        problems_generator.get_problem_compression_safe_division_by_zero(),
        problems_generator.get_problem_compression_safe_division_by_zero(
            interpreted=True
        ),
        problems_generator.get_problem_timed_division_by_zero(),
        problems_generator.get_problem_timed_unread_division_by_zero(),
        problems_generator.get_problem_undefined_unread_effect(),
        problems_generator.get_problem_undefined_discarded_bool_effect(),
        problems_generator.get_problem_bounded_counter(),
        problems_generator.get_problem_bounded_battery(),
        problems_generator.get_problem_bounded_mixed_fold(),
        problems_generator.get_problem_bounded_assignment(),
        problems_generator.get_problem_bounded_temporal(),
        problems_generator.get_problem_bounded_temporal(compression_safe=True),
        problems_generator.get_problem_bounded_timed_effect(),
    ]

    up_example_problems = list(
        unified_planning.test.examples.get_example_problems().values()
    )
    up_test_problems = list(up_test_cases.builtin.get_test_cases().values())
    test_problems.extend(
        test_case.problem
        for test_case in up_example_problems + up_test_problems
        if test_case.solvable
        and tamerlite.engine.TamerLite.supports(test_case.problem.kind)
    )

    names: set[str | None] = {None}
    for problem in test_problems:
        if problem.name in names:
            # name duplicated
            i = 0
            base_name = problem.name if problem.name is not None else ""
            new_name = base_name + str(i)
            while new_name in names:
                i += 1
                new_name = base_name + str(i)
            problem.name = new_name
        names.add(problem.name)

    return test_problems


def _build_anytime_problems(problems):
    test_problems = [
        problems_generator.get_problem_temporal_flight_minimize_makespan(),
        problems_generator.get_problem_timed_effects_window_minimize_makespan(),
        problems_generator.get_problem_temporal_flight_minimize_fuel(),
        problems_generator.get_problem_temporal_flight_maximize_fuel(),
        problems_generator.get_problem_flight_minimize_plan_length(),
        problems_generator.get_problem_flight_minimize_fuel(),
        problems_generator.get_problem_flight_maximize_fuel(),
    ]
    test_problems.extend(filter(lambda p: len(p.quality_metrics) == 1, problems))
    return test_problems


# Built once at import time (once per xdist worker) so tests can be parametrized
# per-problem instead of looping internally. Collection order is deterministic
# (insertion-ordered UP dicts + in-order de-dup), which xdist requires.
PROBLEMS = _build_problems()
ANYTIME_PROBLEMS = _build_anytime_problems(PROBLEMS)

# Small hand-built problems targeting the delete-relaxation heuristics' corner
# cases (ties, unreachable leaves, costs dropping after first being set,
# numeric achievers, actions in progress). Only their heuristic values are
# pinned (`test_heuristic_values`, `test_heuristic_reachable_actions`): several
# are unsolvable, so they stay out of `PROBLEMS` and its solve matrices.
HEURISTIC_EDGE_CASE_PROBLEMS = [
    problems_generator.get_problem_goal_satisfied_initially(),
    problems_generator.get_problem_unreachable_goal(),
    problems_generator.get_problem_unreachable_or_branch(),
    problems_generator.get_problem_self_supporting_and_noop(),
    problems_generator.get_problem_cheaper_path_found_late(),
    problems_generator.get_problem_hff_tie_break(swap=False),
    problems_generator.get_problem_hff_tie_break(swap=True),
    problems_generator.get_problem_hff_or_operand_tie(swap=False),
    problems_generator.get_problem_hff_or_operand_tie(swap=True),
    problems_generator.get_problem_diamond_shared_subgoals(),
    problems_generator.get_problem_duplicate_and_nested_leaves(),
    problems_generator.get_problem_negative_and_object_conditions(),
    problems_generator.get_problem_hmax_numeric_reopening(),
    problems_generator.get_problem_hmax_numeric_single_achiever(),
    problems_generator.get_problem_numeric_multi_achievers(),
    problems_generator.get_problem_numeric_chained(),
    problems_generator.get_problem_numeric_strict_and_decrease(),
    problems_generator.get_problem_numeric_assign_and_complex(),
    problems_generator.get_problem_numeric_unreachable(),
    problems_generator.get_problem_temporal_in_progress(reachable_end=True),
    problems_generator.get_problem_temporal_in_progress(reachable_end=False),
    problems_generator.get_problem_wide_equal_costs(),
]
assert not {p.name for p in HEURISTIC_EDGE_CASE_PROBLEMS} & {p.name for p in PROBLEMS}
HEURISTIC_VALUE_PROBLEMS = PROBLEMS + HEURISTIC_EDGE_CASE_PROBLEMS

# depots_pfile1 is by far the largest instance in the set; its unbounded
# (timeout=None) solves run for minutes each and used to dominate the suite's
# wall-clock. We exclude it from the full-solve tests but deliberately KEEP it
# in the cheap large-instance equivalence checks -- test_search_space (Rust vs
# Python state expansion / encoding) and test_heuristic_values (heuristic values
# on generated states) -- so backend agreement on a hard instance is still
# exercised, just without the multi-minute searches.
EXPENSIVE_SOLVE_EXCLUDE = {"depots_pfile1"}


def _solve_problems():
    return [p for p in PROBLEMS if p.name not in EXPENSIVE_SOLVE_EXCLUDE]


@pytest.fixture
def expressions():
    import json
    import pathlib

    data_path = os.path.join(
        pathlib.Path(__file__).parent.resolve(),
        "test_engine",
        "test_simplify_fixed_expressions.json",
    )
    with open(data_path) as f:
        data = json.load(f)

    expressions = [(e["exp"], e["simplified_exp"]) for e in data["expressions"]]
    return expressions


# `reload_package`/`reload_tamerlite`/`check_metrics_equality` live in
# `testing_utils` (shared with `tests/test_novbfs.py`, which needs them
# without pulling in this module's heavier `up_test_cases` import);
# re-exported here under their original names so every existing call site
# below keeps working unchanged.
reload_package = testing_utils.reload_package
reload_tamerlite = testing_utils.reload_tamerlite
check_metrics_equality = testing_utils.check_metrics_equality


class PruneCase(NamedTuple):
    """The dimensions `PERFORMANCE_PRUNES` predicates can look at -- the subset
    of solve-matrix parameters that actually affect runtime."""

    search: str
    heuristic: str | None
    weak_equality: bool
    symmetry_breaking: bool


# Problem name -> which uninformed-style traversals are known to blow up on
# it: "dfs" (can wander arbitrarily deep down a bad branch) and/or "blind".
UNINFORMED_SEARCH_RISK: dict[str, set[str]] = {
    "robot_fluent_of_user_type": {"dfs"},
    "robot_loader": {"dfs"},
    "robot_loader_mod": {"dfs"},
    "robot_loader_adv": {"dfs"},
    "robot_fluent_of_user_type_with_int_id": {"dfs"},
    "depots_p01": {"dfs", "blind"},
    "RoboLogistics": {"dfs", "blind"},
    "NumericProblem": {"dfs"},
    "hierarchical-types": {"dfs", "blind"},
    "object-equality-fluents": {"dfs", "blind"},
    "hierarchical_blocks_world": {"dfs"},
    "hierarchical_blocks_world_object_as_root": {"dfs"},
    "hierarchical_blocks_world_with_object": {"dfs"},
    "tpp_p01": {"dfs"},
    "satellite": {"dfs", "blind"},
    "robot_holding": {"dfs", "blind"},
    "timed_connected_locations": {"dfs"},
    "hierarchical_blocks_world_exists": {"dfs"},
    "existential_linear_conditions": {"dfs"},
    "rovers_pfile2": {"dfs", "blind"},
    "depots_pfile1": {"dfs"},
    "depots_pfile10": {"dfs", "blind"},
    "universal_existential_linear_conditions": {"dfs"},
    "interpreted_functions_minimal_chain_of_assignments": {"dfs"},
    "treasure_hunting_robot_simple": {"dfs"},
    "if_bool_condition": {"dfs"},
    "if_signature_shapes": {"dfs"},
    "robot_package_delivery_joint_static_pruning": {"dfs"},
    "block_grouping_5_5_1_1": {"blind"},
    "farmland_2_100_1229": {"blind"},
    "if_reals_condition_effect_pizza": {"blind"},
}

# (problem_name(s), predicate, reason). Every entry is a performance prune, not
# a correctness exclusion: on the heaviest instances these combinations run for
# minutes under an unbounded (timeout=None) search and/or exhaust available
# memory, dominating the suite's wall-clock. Each search/heuristic involved is
# still exercised on many other problems, so pruning a specific combination
# here costs little coverage.
PERFORMANCE_PRUNES: list[
    tuple[str | tuple[str, ...], Callable[[PruneCase], bool], str]
] = [
    *(
        (name, lambda c: c.search == "dfs", "dfs can wander arbitrarily deep")
        for name, risk in UNINFORMED_SEARCH_RISK.items()
        if "dfs" in risk
    ),
    *(
        (
            name,
            lambda c: c.heuristic == "blind",
            "blind is as uninformed as bfs here",
        )
        for name, risk in UNINFORMED_SEARCH_RISK.items()
        if "blind" in risk
    ),
    (
        (
            "depots_p01",
            "hierarchical-types",
            "satellite",
            "robot_holding",
            "rovers_pfile2",
            "object-equality-fluents",
        ),
        lambda c: c.search == "bfs",
        "bfs explores the whole state space",
    ),
    (
        ("depots_pfile1", "depots_pfile10"),
        lambda c: c.search == "bfs",
        "bfs explores the whole state space",
    ),
    (
        "satellite",
        lambda c: c.heuristic == "custom",
        "custom heuristic times out",
    ),
    (
        "satellite",
        lambda c: (
            c.heuristic in {"hmax", "hmax_no_numbers", "hmax_explicit"}
            and not c.weak_equality
        ),
        "non-weak hmax family times out",
    ),
    (
        "robot_holding",
        lambda c: (
            not c.weak_equality and (c.heuristic == "custom" or c.search == "gbfs")
        ),
        "non-weak custom heuristic / gbfs times out",
    ),
    (
        "plant_watering_4_1",
        lambda c: c.search == "multiqueue" or c.heuristic != "hadd",
        "only hadd (non-multiqueue) solves in reasonable time",
    ),
    (
        "block_grouping_5_5_1_1",
        lambda c: (
            c.heuristic
            in {"custom", "hmax_no_numbers", "hff_no_numbers", "hmax_explicit"}
            or c.search in {"bfs", "ehc"}
        ),
        "weak heuristics / uninformed-ish search time out",
    ),
    (
        "farmland_2_100_1229",
        lambda c: c.search in {"dfs", "bfs", "ehc"} or c.heuristic == "hmax_explicit",
        "uninformed search / hmax_explicit time out on this instance",
    ),
    (
        ("numeric_unreachable", "numeric_strict_and_decrease"),
        lambda c: c.heuristic == "hmax_explicit",
        "hmax_explicit enumerates values forever once a numeric goal is "
        "unreachable by monotone effects",
    ),
    (
        "depots_pfile1",
        lambda c: (
            c.search in {"wastar", "astar", "gbfs", "multiqueue"}
            and not c.weak_equality
        ),
        "non-weak search exhausts memory on this instance",
    ),
    (
        "RoboLogistics",
        lambda c: c.search == "bfs" or c.heuristic == "custom",
        "bfs / custom heuristic time out",
    ),
    (
        "block_grouping_5_5_1_1",
        lambda c: (
            c.search == "astar" or (c.heuristic == "hmax" and not c.weak_equality)
        ),
        "astar / non-weak hmax time out",
    ),
    (
        "rovers_pfile2",
        lambda c: c.heuristic == "custom",
        "custom heuristic times out",
    ),
    (
        "logistic",
        lambda c: (
            not c.weak_equality
            and (
                c.search in {"gbfs", "dfs", "bfs"}
                or (
                    c.search == "wastar"
                    and c.heuristic
                    in {"hff", "hff_repetitions", "hff_no_numbers", "custom", "blind"}
                )
            )
        ),
        "non-weak uninformed/gbfs search or wastar+hff-family/blind times out",
    ),
    (
        "if_reals_condition_effect_pizza",
        lambda c: c.search in {"bfs", "ehc"},
        "uninformed search explores the whole state space",
    ),
    (
        (
            "temporal_counter",
            "IF_in_conditions_complex_1",
            "go_home_with_rain_and_interpreted_functions",
            "interpreted_functions_in_boolean_assignment",
        ),
        lambda c: c.search == "dfs",
        "dfs, which doesn't deduplicate, descends a cycle until memory runs out",
    ),
    (
        "if_numeric_symmetry_retained",
        lambda c: c.heuristic == "hmax_explicit",
        "hmax_explicit never terminates on this problem's unbounded "
        "monotonic interpreted-function effect",
    ),
]


def prune_reason(
    problem, search, heuristic, weak_equality, symmetry_breaking
) -> str | None:
    """The reason this parametrization should be pruned, or `None` if it
    shouldn't be. See `PERFORMANCE_PRUNES`."""
    case = PruneCase(search, heuristic, weak_equality, symmetry_breaking)
    for names, predicate, reason in PERFORMANCE_PRUNES:
        matches_name = (
            problem.name == names if isinstance(names, str) else problem.name in names
        )
        if matches_name and predicate(case):
            return reason
    return None


def max_generated_states(problem):
    if problem.name in {
        "nonlinear_increase_effects",
        "constant_increase_effect",
        "constant_decrease_effect",
        "disjunctive_linear_conditions",
        "basic_undef_numeric",
        "equality_linear_conditions",
    }:
        return 2
    if problem.name in {"constant_increase_effect_2", "constant_decrease_effect_2"}:
        return 4
    if problem.name in {"existential_linear_conditions", "nonlinear_assign_effects"}:
        return 3
    if problem.name == "farmland_2_100_1229":
        return 100
    return 1000


def max_generated_plans(problem):
    if problem.name in {"satellite"}:
        return 1

    return 4


def generate_states(ss: SearchSpaceABC, state, num_states: int):
    states = [state]
    i = 0
    while i < len(states) and len(states) < num_states:
        state = states[i]
        states += list(ss.get_successor_states(state))
        i += 1
    return states


def _inadmissible_flags(problem, heuristic):
    if testing_utils.is_numeric_problem(problem) and heuristic in {
        "hff",
        "hff_repetitions",
        "hadd",
        "hmax",
    }:
        return [True, False]
    return [False]


def _weak_flags(problem):
    return [True, False] if testing_utils.is_temporal_problem(problem) else [False]


def _compression_flags(problem):
    return [True, False] if testing_utils.is_temporal_problem(problem) else [False]


def _heuristics_cases():
    return [
        pytest.param(
            problem,
            heuristic,
            inadmissible_numeric_heuristic,
            weak_equality,
            symmetry_breaking,
            id=f"{problem.name}-{heuristic}"
            f"-inadm{int(inadmissible_numeric_heuristic)}"
            f"-weak{int(weak_equality)}-sym{int(symmetry_breaking)}",
        )
        for problem in _solve_problems()
        for heuristic in HEURISTICS
        for inadmissible_numeric_heuristic in _inadmissible_flags(problem, heuristic)
        for weak_equality in _weak_flags(problem)
        for symmetry_breaking in [True, False]
    ]


@pytest.mark.parametrize(
    "problem,heuristic,inadmissible_numeric_heuristic,weak_equality,symmetry_breaking",
    _heuristics_cases(),
)
def test_heuristics(
    problem,
    heuristic,
    inadmissible_numeric_heuristic,
    weak_equality,
    symmetry_breaking,
):
    search_kind = "wastar"
    reason = prune_reason(
        problem, search_kind, heuristic, weak_equality, symmetry_breaking
    )
    if reason is not None:
        pytest.skip(reason)

    results = []
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        for internal_heuristic_cache in [True, False]:
            search = tamerlite.SearchParams(
                search=search_kind,
                heuristic=heuristic,
                weight=0.8,
                internal_heuristic_cache=internal_heuristic_cache,
                inadmissible_numeric_heuristic_variant=inadmissible_numeric_heuristic,
                weak_equality=weak_equality,
                symmetry_breaking=symmetry_breaking,
                compression_safe_actions=False,
            )

            with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
                planner: tamerlite.engine.TamerLite
                res: PlanGenerationResult = planner.solve(problem, timeout=None)
                assert res.status == ResultStatus.SOLVED_SATISFICING
                results.append(res)
                with PlanValidator(problem_kind=problem.kind) as v:
                    assert v.validate(problem, res.plan)

    check_metrics_equality(results)


def test_heuristic_fixed_values():
    problems = [
        (
            problems_generator.get_problem_logistics(1, 1, 2, 1),
            {
                "hmax_explicit": [4, 4, 3, 3, 2, 1, 0],
                "hmax": [4, 4, 3, 3, 2, 1, 0],
                "hadd": [9, 8, 5, 8, 4, 1, 0],
                "hff": [6, 6, 4, 3, 2, 1, 0],
                "hff_repetitions": [6, 6, 4, 3, 2, 1, 0],
            },
            [
                "load_at_depot_r0_plt0_p1",
                "move_r0_p1_p0",
                "make_treatment_r0_plt0_p0_t0",
                "make_treatment_r0_plt0_p0_t0",
                "load_r0_plt0_p0_t0",
                "make_treatment_r0_plt0_p0_t0",
            ],
        ),
        (
            problems_generator.get_problem_numeric(),
            {
                "hmax_explicit": [5, 4, 3, 3, 3, 2],
                "hmax": [5, 4, 3, 3, 3, 2],
                "hadd": [12, 9, 6, 5, 4, 4],
                "hff": [3, 2, 3, 3, 3, 2],
                "hff_repetitions": [7, 6, 6, 5, 4, 3],
            },
            ["action1", "action2", "action3", "action3", "action4"],
        ),
    ]
    for problem, values, path in problems:
        for disable_rustamer in [True, False]:
            reload_tamerlite(disable_rustamer)
            from tamerlite.core import HFF, HAdd, HMax, HMaxExplicit

            lifted_problem, ground_problem, map_back_action_instance = (
                testing_utils.compile_problem(problem)
            )
            encoder = Encoder(
                ground_problem,
                lifted_problem,
                map_back_action_instance,
                symmetry_breaking=False,
                compression_safe_actions=False,
                relevance_analysis=False,
            )
            ss: SearchSpaceABC = encoder.search_space
            init_state = ss.initial_state()
            assert init_state is not None

            states = [init_state]
            for action_name in path:
                state = ss.get_successor_state(
                    states[-1], encoder.get_action(action_name)
                )
                assert state is not None
                states.append(state)

            heuristic_classes: list[tuple[Callable[..., Heuristic], str]] = [
                (HFF, "hff"),
                (partial(HFF, count_repetitions=True), "hff_repetitions"),
                (HAdd, "hadd"),
                (HMax, "hmax"),
                (HMaxExplicit, "hmax_explicit"),
            ]
            for heuristic_class, heuristic_name in heuristic_classes:
                for internal_caching in [True, False]:
                    heuristic: Heuristic = heuristic_class(
                        encoder.actions,
                        encoder.fluent_domains,
                        encoder.events,
                        encoder.goal,
                        internal_caching=internal_caching,
                        cache_value_in_state=False,
                        inadmissible_numeric_heuristic_variant=False,
                    )

                    for i, state in enumerate(states):
                        h_val = heuristic.eval(state, ss)
                        if h_val is not None:
                            h_val = int(h_val)
                        assert values[heuristic_name][i] == h_val


def _heuristic_on(problem, name, **options):
    """Encode `problem` without preprocessing and build the heuristic
    `tamerlite.core` calls `name` over it, with `options`, on whichever backend
    is loaded; return the heuristic and the search space."""
    import tamerlite.core

    lifted_problem, ground_problem, map_back_action_instance = (
        testing_utils.compile_problem(problem)
    )
    encoder = Encoder(
        ground_problem,
        lifted_problem,
        map_back_action_instance,
        symmetry_breaking=False,
        compression_safe_actions=False,
        relevance_analysis=False,
    )
    assert encoder.goal is not None
    heuristic = getattr(tamerlite.core, name)(
        encoder.actions,
        encoder.fluent_domains,
        encoder.events,
        encoder.goal,
        internal_caching=False,
        cache_value_in_state=False,
        inadmissible_numeric_heuristic_variant=False,
        **options,
    )
    return heuristic, encoder.search_space


def test_hmax_single_numeric_achiever_does_not_drain():
    """hmax only drains the heap when some simple numeric condition has two
    or more numeric achievers: with `inc1` alone, `x >= 2`'s cheapest
    achiever precondition is `inc1`'s own and the fix-point is monotone, so
    `get_problem_hmax_numeric_single_achiever` does not drain while
    `get_problem_hmax_numeric_reopening` does. Only the Python core exposes
    the flag; both cores' values on the two problems are pinned by
    `test_heuristic_values`."""
    reload_tamerlite(True)
    heuristic, _ = _heuristic_on(
        problems_generator.get_problem_hmax_numeric_single_achiever(), "HMax"
    )
    assert heuristic._drain_heap is False
    reopening, _ = _heuristic_on(
        problems_generator.get_problem_hmax_numeric_reopening(), "HMax"
    )
    assert reopening._drain_heap is True


@pytest.mark.parametrize("disable_rustamer", [True, False])
@pytest.mark.parametrize(
    "timing",
    [None, StartTiming(), EndTiming()],
    ids=["instantaneous", "at_start", "at_end"],
)
def test_hff_repetitions_counts_applications(timing, disable_rustamer):
    """hff_repetitions counts an action once per application it needs, but not once per
    condition needing it: raising `level` to 5 takes 5 pumps, for both goals
    at once. The events left to a pump in progress count as one of these pumps
    only if they include the one raising `level`, so every event on the way to
    the goal lowers it by exactly 1. Plain hff counts the pump once."""
    reload_tamerlite(disable_rustamer)
    heuristic, ss = _heuristic_on(
        problems_generator.get_problem_pump(timing, target=5),
        "HFF",
        count_repetitions=True,
    )
    if disable_rustamer:  # the Rust core does not expose it
        assert heuristic.name == "hff_repetitions"
    state = ss.initial_state()
    plain, plain_ss = _heuristic_on(
        problems_generator.get_problem_pump(timing, target=5), "HFF"
    )
    assert plain.eval(plain_ss.initial_state(), plain_ss) == (
        1 if timing is None else 2
    )
    values = [heuristic.eval(state, ss)]
    while not ss.goal_reached(state):
        # the successor that finishes a pump in progress rather than idling
        state = min(ss.get_successor_states(state), key=lambda s: heuristic.eval(s, ss))
        values.append(heuristic.eval(state, ss))
    events = 5 if timing is None else 10
    assert values == list(range(events, -1, -1))


@pytest.mark.parametrize(
    "problem",
    HEURISTIC_VALUE_PROBLEMS,
    ids=[p.name for p in HEURISTIC_VALUE_PROBLEMS],
)
def test_heuristic_values(problem, data_regression):
    """Regression-pins the heuristic values every heuristic (and its
    `_no_numbers`/`_inadmissible` variants where applicable) computes on
    generated states of every problem in `PROBLEMS` and
    `HEURISTIC_EDGE_CASE_PROBLEMS`, asserting the two backends agree
    exactly. `hff_repetitions` is only pinned where it differs from `hff`,
    on the first 100 states."""

    values: dict[str, list[int | None]] = {}
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import HFF, HAdd, HMax, HMaxExplicit

        lifted_problem, ground_problem, map_back_action_instance = (
            testing_utils.compile_problem(problem)
        )
        encoder = Encoder(
            ground_problem,
            lifted_problem,
            map_back_action_instance,
            symmetry_breaking=False,
            compression_safe_actions=False,
            relevance_analysis=False,
        )
        ss: SearchSpaceABC = encoder.search_space
        init_state = ss.initial_state()
        assert init_state is not None

        states = generate_states(
            ss, init_state, num_states=max_generated_states(problem)
        )
        heuristic_classes: list[tuple[Callable[..., Heuristic], str]] = [
            (HFF, "hff"),
            (partial(HFF, count_repetitions=True), "hff_repetitions"),
            (HAdd, "hadd"),
            (HMax, "hmax"),
            (partial(HFF, disable_numeric_reasoning=True), "hff_no_numbers"),
            (partial(HAdd, disable_numeric_reasoning=True), "hadd_no_numbers"),
            (partial(HMax, disable_numeric_reasoning=True), "hmax_no_numbers"),
            (HMaxExplicit, "hmax_explicit"),
        ]
        for heuristic_class, heuristic_name in heuristic_classes:
            reason = prune_reason(problem, "wastar", heuristic_name, True, True)
            if reason is not None:
                continue

            inadmissible_numeric_heuristic_flags = [False]
            if testing_utils.is_numeric_problem(problem) and heuristic_name in {
                "hff",
                "hff_repetitions",
                "hadd",
                "hmax",
            }:
                inadmissible_numeric_heuristic_flags = [True, False]
            for inadmissible_numeric_heuristic in inadmissible_numeric_heuristic_flags:
                for internal_caching in [True, False]:
                    heuristic: Heuristic = heuristic_class(
                        encoder.actions,
                        encoder.fluent_domains,
                        encoder.events,
                        encoder.goal,
                        internal_caching=internal_caching,
                        cache_value_in_state=False,
                        inadmissible_numeric_heuristic_variant=inadmissible_numeric_heuristic,
                        timed_action=encoder.timed_action,
                    )
                    computed_values: list[int | None] = []
                    for state in states:
                        h_val = heuristic.eval(state, ss)
                        if h_val is not None:
                            h_val = int(h_val)
                        computed_values.append(h_val)

                    values_key = heuristic_name
                    if inadmissible_numeric_heuristic:
                        values_key += "_inadmissible"
                    if values_key not in values:
                        values[values_key] = computed_values
                    else:
                        assert computed_values == values[values_key]

    for suffix in ("", "_inadmissible"):
        repetitions_key = f"hff_repetitions{suffix}"
        if values.get(repetitions_key) == values.get(f"hff{suffix}"):
            values.pop(repetitions_key, None)
        elif repetitions_key in values:
            values[repetitions_key] = values[repetitions_key][:100]
    data_regression.check(values)


@pytest.mark.parametrize(
    "problem",
    HEURISTIC_EDGE_CASE_PROBLEMS,
    ids=[p.name for p in HEURISTIC_EDGE_CASE_PROBLEMS],
)
def test_heuristic_reachable_actions(problem, data_regression):
    """Regression-pins the actions `reachable_actions` reports, per
    delete-relaxation heuristic, on the first generated states of every
    problem in `HEURISTIC_EDGE_CASE_PROBLEMS`, asserting the two backends
    agree exactly."""
    num_states = 20
    reachable: dict[str, list[list[str]]] = {}
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import HFF, HAdd, HMax

        encoder = _encode_without_preprocessing(problem)
        ss: SearchSpaceABC = encoder.search_space
        init_state = ss.initial_state()
        assert init_state is not None
        states = generate_states(ss, init_state, num_states=num_states)
        assert encoder.goal is not None
        for heuristic_class, heuristic_name in [
            (HFF, "hff"),
            (HAdd, "hadd"),
            (HMax, "hmax"),
        ]:
            heuristic = heuristic_class(
                encoder.actions,
                encoder.fluent_domains,
                encoder.events,
                encoder.goal,
                internal_caching=False,
                cache_value_in_state=False,
                inadmissible_numeric_heuristic_variant=False,
            )
            computed = [
                sorted(
                    encoder.get_action_name(a)
                    for a in heuristic.reachable_actions(state)
                )
                for state in states[:num_states]
            ]
            if heuristic_name not in reachable:
                reachable[heuristic_name] = computed
            else:
                assert computed == reachable[heuristic_name]

    data_regression.check(reachable)


def _constant_leaves_problem(with_goal: bool) -> Encoder:
    """Bool fluents `p` (false, no achiever), `q` (false, achieved by `a`) and
    `r`, encoded without relevance analysis so every fluent keeps a slot."""
    p = Fluent("p", BoolType())
    q = Fluent("q", BoolType())
    r = Fluent("r", BoolType())
    a = InstantaneousAction("a")
    a.add_effect(q, True)
    problem = Problem("constant_leaves")
    for f in (p, q, r):
        problem.add_fluent(f, default_initial_value=False)
    problem.add_action(a)
    if with_goal:
        problem.add_goal(q)
    lifted_problem, ground_problem, map_back_action_instance = (
        testing_utils.compile_problem(problem)
    )
    return Encoder(
        ground_problem,
        lifted_problem,
        map_back_action_instance,
        symmetry_breaking=False,
        compression_safe_actions=False,
        relevance_analysis=False,
        relevant_equality=False,
    )


def _encode_without_preprocessing(problem: Problem) -> Encoder:
    lifted_problem, ground_problem, map_back_action_instance = (
        testing_utils.compile_problem(problem)
    )
    return Encoder(
        ground_problem,
        lifted_problem,
        map_back_action_instance,
        symmetry_breaking=False,
        compression_safe_actions=False,
        relevance_analysis=False,
        relevant_equality=False,
    )


def _equivalence_groups(problem: Problem) -> list[set[str]]:
    """The names in each equivalence class `Encoder` computes for `problem`."""
    return [
        {obj.name for obj in group}
        for group in _encode_without_preprocessing(
            problem
        )._compute_equivalent_objects()
    ]


def _assign_cancelled_problem(with_enabler: bool) -> Problem:
    """`x = 5`, `y = 0`, goal `x <= y`, achieved by one `a`: `y := 100,
    x += 2`. Under the inadmissible variant the assignment's -1 and the
    increase's +2 cancel into a non-negative net effect. With `with_enabler`,
    `a` first needs `p`, set by `b`."""
    x = Fluent("x", RealType())
    y = Fluent("y", RealType())
    a = InstantaneousAction("a")
    a.add_effect(y, 100)
    a.add_increase_effect(x, 2)
    problem = Problem("assign_cancelled")
    problem.add_fluent(x, default_initial_value=5)
    problem.add_fluent(y, default_initial_value=0)
    problem.add_action(a)
    if with_enabler:
        p = Fluent("p", BoolType())
        problem.add_fluent(p, default_initial_value=False)
        a.add_precondition(p)
        b = InstantaneousAction("b")
        b.add_effect(p, True)
        problem.add_action(b)
    problem.add_goal(LE(x, y))
    return problem


def _complex_progress_problem() -> Problem:
    """`x = 0`, `s = 1`, goal `x >= 5`, achieved by `a`: `x += s`, a complex
    (state-dependent) effect -- `b`: `s += 1` keeps `s` from being folded
    into a constant."""
    x = Fluent("x", RealType())
    s = Fluent("s", RealType())
    a = InstantaneousAction("a")
    a.add_increase_effect(x, s)
    b = InstantaneousAction("b")
    b.add_increase_effect(s, 1)
    problem = Problem("complex_progress")
    problem.add_fluent(x, default_initial_value=0)
    problem.add_fluent(s, default_initial_value=1)
    problem.add_action(a)
    problem.add_action(b)
    problem.add_goal(GE(x, 5))
    return problem


@pytest.mark.parametrize("disable_rustamer", [True, False])
def test_inadmissible_numeric_variant_keeps_assign_and_complex_achievers(
    disable_rustamer,
):
    """The inadmissible numeric variant only changes how many applications an
    assignment/complex-effect achiever needs, never whether it is one: a net
    effect its -1 estimate leaves non-negative falls back to one application,
    like the default variant, instead of reporting a dead end. Where the
    estimate is negative it still differs from the default."""

    reload_tamerlite(disable_rustamer)
    from tamerlite.core import HFF, HAdd, HMax

    def h(encoder: Encoder, heuristic_class, inadmissible: bool) -> float | None:
        assert encoder.goal is not None
        heuristic: Heuristic = heuristic_class(
            encoder.actions,
            encoder.fluent_domains,
            encoder.events,
            encoder.goal,
            internal_caching=False,
            cache_value_in_state=False,
            inadmissible_numeric_heuristic_variant=inadmissible,
        )
        ss: SearchSpaceABC = encoder.search_space
        init_state = ss.initial_state()
        assert init_state is not None
        return heuristic.eval(init_state, ss)

    cancelled = _encode_without_preprocessing(_assign_cancelled_problem(False))
    for heuristic_class in (HFF, HAdd, HMax):
        name = heuristic_class.__name__
        default = h(cancelled, heuristic_class, inadmissible=False)
        assert default is not None, name
        assert h(cancelled, heuristic_class, inadmissible=True) == default, name

    progress = _encode_without_preprocessing(_complex_progress_problem())
    for heuristic_class in (HAdd, HMax):
        name = heuristic_class.__name__
        assert h(progress, heuristic_class, inadmissible=False) == 1, name
        assert h(progress, heuristic_class, inadmissible=True) == 5, name


def _initial_h(encoder: Encoder, heuristic_class) -> float | None:
    assert encoder.goal is not None
    heuristic: Heuristic = heuristic_class(
        encoder.actions,
        encoder.fluent_domains,
        encoder.events,
        encoder.goal,
        internal_caching=False,
        cache_value_in_state=False,
        inadmissible_numeric_heuristic_variant=False,
    )
    ss: SearchSpaceABC = encoder.search_space
    init_state = ss.initial_state()
    assert init_state is not None
    return heuristic.eval(init_state, ss)


@pytest.mark.parametrize("disable_rustamer", [True, False])
def test_zero_weight_fluent_is_not_an_achiever(disable_rustamer):
    """`x = 0`, goal `x + y - y >= 5`: `y`'s coefficient cancels to 0, so `a`:
    `y := 3` must not count as an achiever of the goal -- only `b`: `x += 1`,
    applied 5 times, does."""

    reload_tamerlite(disable_rustamer)
    from tamerlite.core import HAdd, HMax

    x = Fluent("x", RealType())
    y = Fluent("y", RealType())
    a = InstantaneousAction("a")
    a.add_effect(y, 3)
    b = InstantaneousAction("b")
    b.add_increase_effect(x, 1)
    problem = Problem("zero_weight_achiever")
    problem.add_fluent(x, default_initial_value=0)
    problem.add_fluent(y, default_initial_value=0)
    problem.add_action(a)
    problem.add_action(b)
    problem.add_goal(GE(Minus(Plus(x, y), y), 5))

    encoder = _encode_without_preprocessing(problem)
    for heuristic_class in (HAdd, HMax):
        assert _initial_h(encoder, heuristic_class) == 5, heuristic_class.__name__


@pytest.mark.parametrize("disable_rustamer", [True, False])
@pytest.mark.parametrize("zero_term", ["cancelled_fluent", "zero_multiplier"])
def test_zero_weight_term_keeps_constant_increase(zero_term, disable_rustamer):
    """`x = 0`, goal `x >= 5`, achieved by `b`: `x := x + <zero> + 1`, where
    `<zero>` is a term whose coefficients all cancel to 0 -- a constant
    increase of 1, applied 5 times, not a complex effect applied once. With
    `zero_multiplier`, `<zero>` is `(0 * z / 2) * w`, linear only if the
    zero-multiplied `z` term folds into the constant 0. `c` writes the
    fluents in `<zero>` so they aren't folded into constants."""

    reload_tamerlite(disable_rustamer)
    from tamerlite.core import HAdd, HMax

    x = Fluent("x", RealType())
    y = Fluent("y", RealType())
    z = Fluent("z", RealType())
    w = Fluent("w", RealType())
    if zero_term == "cancelled_fluent":
        zero = Minus(Plus(x, y), y)
        value = Plus(zero, 1)
    else:
        zero_times_z = Times(Minus(Minus(Plus(y, 1), y), 1), z)
        zero = Times(Div(zero_times_z, 2), w)
        value = Plus(x, zero, 1)
    b = InstantaneousAction("b")
    b.add_effect(x, value)
    c = InstantaneousAction("c")
    c.add_increase_effect(y, 1)
    c.add_increase_effect(z, 1)
    c.add_increase_effect(w, 1)
    problem = Problem("zero_weight_effect")
    problem.add_fluent(x, default_initial_value=0)
    problem.add_fluent(y, default_initial_value=0)
    problem.add_fluent(z, default_initial_value=0)
    problem.add_fluent(w, default_initial_value=0)
    problem.add_action(b)
    problem.add_action(c)
    problem.add_goal(GE(x, 5))

    encoder = _encode_without_preprocessing(problem)
    for heuristic_class in (HAdd, HMax):
        assert _initial_h(encoder, heuristic_class) == 5, heuristic_class.__name__


@pytest.mark.parametrize("disable_rustamer", [True, False])
@pytest.mark.parametrize("multiqueue", [False, True])
def test_inadmissible_numeric_variant_solves_assign_cancelled(
    multiqueue, disable_rustamer
):
    """End to end: the state after `b` (and with `multiqueue`, the run as a
    whole, which stops once any queue is empty) is not pruned."""
    reload_tamerlite(disable_rustamer)
    if multiqueue:
        search: Any = tamerlite.engine.MultiqueueParams(
            queues=[
                tamerlite.HeuristicParams(heuristic="hff"),
                tamerlite.HeuristicParams(heuristic="blind"),
            ],
            inadmissible_numeric_heuristic_variant=True,
        )
    else:
        search = tamerlite.SearchParams(inadmissible_numeric_heuristic_variant=True)

    problem = _assign_cancelled_problem(with_enabler=True)
    with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
        res = planner.solve(problem, timeout=60)
    assert res.status == ResultStatus.SOLVED_SATISFICING
    with PlanValidator(problem_kind=problem.kind) as v:
        assert v.validate(problem, res.plan)


@pytest.mark.parametrize("disable_rustamer", [True, False])
def test_heuristics_empty_goal(disable_rustamer):
    """A problem with no goals has the constant `True` as goal, which must cost
    0 (not "unreachable") for every heuristic on both backends."""

    reload_tamerlite(disable_rustamer)
    from tamerlite.core import HFF, HAdd, HMax, HMaxExplicit

    encoder = _constant_leaves_problem(with_goal=False)
    assert encoder.goal is not None
    ss: SearchSpaceABC = encoder.search_space
    init_state = ss.initial_state()
    assert init_state is not None
    for heuristic_class in (HFF, HAdd, HMax, HMaxExplicit):
        heuristic: Heuristic = heuristic_class(
            encoder.actions,
            encoder.fluent_domains,
            encoder.events,
            encoder.goal,
            internal_caching=False,
            cache_value_in_state=False,
            inadmissible_numeric_heuristic_variant=False,
        )
        assert heuristic.eval(init_state, ss) == 0, heuristic_class.__name__


@pytest.mark.parametrize("disable_rustamer", [True, False])
def test_heuristics_constant_leaves(disable_rustamer):
    """Boolean constants nested in a goal handed directly to the
    delete-relaxation heuristics (bypassing the encoder's constant folding)
    cost like the empty conjunction (`True`) and disjunction (`False`), not
    like a fact that is never in the cost table."""

    reload_tamerlite(disable_rustamer)
    from tamerlite.core import (
        HFF,
        HAdd,
        HMax,
        make_bool_constant_node,
        make_fluent_node,
        make_operator_node,
    )

    encoder = _constant_leaves_problem(with_goal=True)
    ss: SearchSpaceABC = encoder.search_space
    init_state = ss.initial_state()
    assert init_state is not None
    op = testing_utils._op_tree
    p = make_fluent_node(encoder.fluent_ids["p"])
    q = make_fluent_node(encoder.fluent_ids["q"])
    true = make_bool_constant_node(True)
    false = make_bool_constant_node(False)

    def h(heuristic_class, tree):
        goal = testing_utils._flatten_expression_tree(tree, make_operator_node)
        heuristic: Heuristic = heuristic_class(
            encoder.actions,
            encoder.fluent_domains,
            encoder.events,
            goal,
            internal_caching=False,
            cache_value_in_state=False,
            inadmissible_numeric_heuristic_variant=False,
        )
        return heuristic.eval(init_state, ss)

    for heuristic_class in (HFF, HAdd, HMax):
        name = heuristic_class.__name__
        h_q = h(heuristic_class, q)
        assert h_q == 1, name
        assert h(heuristic_class, true) == 0, name
        assert h(heuristic_class, op("or", p, true)) == 0, name
        assert h(heuristic_class, op("and", q, true)) == h_q, name
        assert h(heuristic_class, op("or", p, false)) is None, name
        assert h(heuristic_class, false) is None, name


def _weak_sym_compression_cases():
    """(problem, weak_equality, symmetry_breaking, compression_safe_actions) tuples;
    temporal problems additionally vary weak_equality and compression_safe_actions."""
    return [
        pytest.param(
            problem,
            weak_equality,
            symmetry_breaking,
            compression_safe_actions,
            id=f"{problem.name}-weak{int(weak_equality)}"
            f"-sym{int(symmetry_breaking)}"
            f"-csa{int(compression_safe_actions)}",
        )
        for problem in _solve_problems()
        for weak_equality in _weak_flags(problem)
        for symmetry_breaking in [True, False]
        for compression_safe_actions in _compression_flags(problem)
    ]


@pytest.mark.parametrize(
    "problem,weak_equality,symmetry_breaking,compression_safe_actions",
    _weak_sym_compression_cases(),
)
def test_custom_heuristic(
    problem, weak_equality, symmetry_breaking, compression_safe_actions
):
    search_kind = "wastar"
    heuristic = "custom"

    reason = prune_reason(
        problem, search_kind, heuristic, weak_equality, symmetry_breaking
    )
    if reason is not None:
        pytest.skip(reason)

    def custom_heuristic(state: State):
        return 1

    results = []
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)

        for internal_heuristic_cache in [True, False]:
            search = tamerlite.SearchParams(
                search=search_kind,
                heuristic=heuristic,
                weight=0.1,
                internal_heuristic_cache=internal_heuristic_cache,
                weak_equality=weak_equality,
                symmetry_breaking=symmetry_breaking,
                compression_safe_actions=compression_safe_actions,
            )

            with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
                planner: tamerlite.engine.TamerLite
                res: PlanGenerationResult = planner.solve(
                    problem, heuristic=custom_heuristic, timeout=None
                )
                assert res.status == ResultStatus.SOLVED_SATISFICING
                results.append(res)
                with PlanValidator(problem_kind=problem.kind) as v:
                    assert v.validate(problem, res.plan)

    check_metrics_equality(results)


def _search_algo_weak_flags(problem, search_kind):
    if testing_utils.is_temporal_problem(problem) and search_kind not in ("dfs", "bfs"):
        return [True, False]
    return [False]


def _search_algo_memory_bounded_flags(problem, search_kind):
    if search_kind in {"wastar", "astar", "gbfs", "novbfs_hg", "novbfs_lg"}:
        return [True, False]
    return [False]


def _memory_bounded_case_is_redundant(problem, memory_bounded, weak_equality):
    # On a temporal problem the Bloom dedup is only enabled under
    # `weak_equality`; without it a memory-bounded run is just the unbounded
    # one with a size-capped open list, so only the weak variant is worth it.
    return (
        memory_bounded
        and testing_utils.is_temporal_problem(problem)
        and not weak_equality
    )


def _search_algorithms_cases():
    return [
        pytest.param(
            problem,
            search_kind,
            memory_bounded,
            weak_equality,
            symmetry_breaking,
            compression_safe_actions,
            id=f"{problem.name}-{search_kind}"
            f"-mb{int(memory_bounded)}"
            f"-weak{int(weak_equality)}"
            f"-sym{int(symmetry_breaking)}"
            f"-csa{int(compression_safe_actions)}",
        )
        for problem in _solve_problems()
        for search_kind in [
            "wastar",
            "astar",
            "gbfs",
            "dfs",
            "bfs",
            "ehc",
            "novbfs_hg",
            "novbfs_lg",
        ]
        for memory_bounded in _search_algo_memory_bounded_flags(problem, search_kind)
        for weak_equality in _search_algo_weak_flags(problem, search_kind)
        if not _memory_bounded_case_is_redundant(problem, memory_bounded, weak_equality)
        for symmetry_breaking in [True, False]
        for compression_safe_actions in _compression_flags(problem)
    ]


@pytest.mark.parametrize(
    "problem,search_kind,memory_bounded,weak_equality,"
    "symmetry_breaking,compression_safe_actions",
    _search_algorithms_cases(),
)
def test_search_algorithms(
    problem,
    search_kind,
    memory_bounded,
    weak_equality,
    symmetry_breaking,
    compression_safe_actions,
):
    heuristic = "hff"
    reason = prune_reason(
        problem, search_kind, heuristic, weak_equality, symmetry_breaking
    )
    if reason is not None:
        pytest.skip(reason)

    results = []
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        search = tamerlite.SearchParams(
            search=search_kind,
            heuristic=heuristic,
            weak_equality=weak_equality,
            symmetry_breaking=symmetry_breaking,
            compression_safe_actions=compression_safe_actions,
            incomplete_memory_bounded_search=memory_bounded,
        )

        with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
            planner: tamerlite.engine.TamerLite
            res: PlanGenerationResult = planner.solve(problem, timeout=None)
            assert res.status == ResultStatus.SOLVED_SATISFICING or (
                search_kind == "ehc"
                and res.status == ResultStatus.UNSOLVABLE_INCOMPLETELY
            )
            if res.status == ResultStatus.SOLVED_SATISFICING:
                results.append(res)
                with PlanValidator(problem_kind=problem.kind) as v:
                    assert v.validate(problem, res.plan)

    check_metrics_equality(results)


@pytest.mark.parametrize(
    "problem",
    [
        pytest.param(p, id=p.name)
        for p in _solve_problems()
        if testing_utils.is_temporal_problem(p)
    ],
)
def test_memory_bounded_weak_equality_matches_unbounded(problem):
    """On a small temporal problem the bounded open list never fills and a
    Bloom false positive is vanishingly unlikely, so the memory-bounded
    search's Bloom dedup must prune exactly what `WeakEqState` prunes. It
    used to key on `assignments` alone, merging states that differ only in
    which durative actions are in progress."""
    reason = prune_reason(
        problem, "wastar", "hff", weak_equality=True, symmetry_breaking=False
    )
    if reason is not None:
        pytest.skip(reason)

    results = []
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        for memory_bounded in [False, True]:
            search = tamerlite.SearchParams(
                search="wastar",
                heuristic="hff",
                weak_equality=True,
                incomplete_memory_bounded_search=memory_bounded,
            )
            with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
                res: PlanGenerationResult = planner.solve(problem, timeout=None)
                assert res.status == ResultStatus.SOLVED_SATISFICING
                results.append(res)

    check_metrics_equality(results)


def _plan_steps(plan) -> list[str]:
    return [f"{start} {ai} {duration}" for start, ai, duration in plan.timed_actions]


@pytest.mark.parametrize(
    "search_kind,num_blocks", [("wastar", 2), ("astar", 1)], ids=["wastar", "astar"]
)
def test_memory_bounded_false_positives_agree_across_backends(
    search_kind, num_blocks, monkeypatch, data_regression
):
    """A Bloom filter of one or two 512-bit blocks makes false positives
    frequent even on a small problem, and both cores must prune the same
    states anyway: their filters are the same design, bit for bit
    (`bloom.py`/`bloom.rs`). Each backend runs twice, so a randomly seeded
    hasher would fail here too; the pinned metrics and plan catch a change
    of the bits themselves, e.g. from a dependency upgrade. The last check
    shows the false positives are real: the default filter runs differently."""
    problem = problems_generator.get_problem_logistics(2, 2, 4, 2)

    def solve() -> PlanGenerationResult:
        search = tamerlite.SearchParams(
            search=search_kind, incomplete_memory_bounded_search=True
        )
        with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
            res: PlanGenerationResult = planner.solve(problem, timeout=None)
        assert res.status == ResultStatus.SOLVED_SATISFICING
        with PlanValidator(problem_kind=problem.kind) as validator:
            assert validator.validate(problem, res.plan)
        return res

    monkeypatch.setenv("TAMERLITE_BLOOM_BLOCKS", str(num_blocks))
    results: list[PlanGenerationResult] = []
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        results.extend(solve() for _ in range(2))
    check_metrics_equality(results)
    plans = {tuple(_plan_steps(res.plan)) for res in results}
    assert len(plans) == 1
    metrics = dict(results[0].metrics or {})
    data_regression.check({**metrics, "plan": list(plans.pop())})

    monkeypatch.delenv("TAMERLITE_BLOOM_BLOCKS")
    assert solve().metrics != metrics


@pytest.mark.parametrize("disable_rustamer", [True, False])
@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_bloom_blocks_override_must_be_positive(disable_rustamer, value, monkeypatch):
    reload_tamerlite(disable_rustamer)
    monkeypatch.setenv("TAMERLITE_BLOOM_BLOCKS", value)
    search = tamerlite.SearchParams(
        search="wastar", incomplete_memory_bounded_search=True
    )
    with (
        OneshotPlanner(name="tamerlite", params={"search": search}) as planner,
        pytest.raises(ValueError, match="TAMERLITE_BLOOM_BLOCKS"),
    ):
        planner.solve(problems_generator.get_problem_numeric(), timeout=None)


def test_bloom_key_and_bits_are_pinned():
    """Pins the Python core's half of the shared Bloom filter design
    (`bloom.py`): the canonical key, the block and the bits it sets. The Rust
    half is pinned against it by
    `test_memory_bounded_false_positives_agree_across_backends`."""
    from tamerlite.core import bloom
    from tamerlite.core.search_space import Action, Object, ObjectNode, State

    state = cast(
        State,
        SimpleNamespace(
            assignments=[False, 7, Fraction(-3, 4), ObjectNode(Object(2)), Fraction(4)],
            todo={Action(5): (1, 0), Action(1): (2, 3)},
        ),
    )
    key = bloom.state_key(state)
    assert key == b"0|7|-3/4|2|4#1:2,5:1"

    f = bloom.BlockedBloomFilter(bloom.NUM_BLOCKS)
    assert f.insert(b"0|7|-3/4|2#1:2,5:1")
    assert not f.insert(b"0|7|-3/4|2#1:2,5:1")
    block = f._bits[445615 * 64 : 445616 * 64]
    set_bits = [i for i in range(512) if block[i // 8] >> (i % 8) & 1]
    assert set_bits == [28, 52, 56, 90, 155, 163, 167, 289, 321, 375, 376, 403]
    # Nothing outside that block.
    assert f._bits.count(0) == len(f._bits) - sum(1 for b in block if b)


@pytest.mark.parametrize(
    "problem,weak_equality,symmetry_breaking,compression_safe_actions",
    _weak_sym_compression_cases(),
)
def test_multiqueue_search(
    problem, weak_equality, symmetry_breaking, compression_safe_actions
):
    reason = prune_reason(
        problem,
        "multiqueue",
        heuristic=None,
        weak_equality=weak_equality,
        symmetry_breaking=symmetry_breaking,
    )
    if reason is not None:
        pytest.skip(reason)

    results = []
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)

        search = tamerlite.engine.MultiqueueParams(
            queues=[
                tamerlite.HeuristicParams(heuristic="hff", weight=0.8),
                tamerlite.HeuristicParams(heuristic="hadd", weight=0.8),
                tamerlite.HeuristicParams(heuristic="hmax", weight=0.8),
            ],
            weak_equality=weak_equality,
            symmetry_breaking=symmetry_breaking,
            compression_safe_actions=compression_safe_actions,
        )
        with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
            res: PlanGenerationResult = planner.solve(problem, timeout=None)
            assert res.status == ResultStatus.SOLVED_SATISFICING
            results.append(res)
            with PlanValidator(problem_kind=problem.kind) as v:
                assert v.validate(problem, res.plan)

    check_metrics_equality(results)


@pytest.mark.parametrize("problem", PROBLEMS, ids=[p.name for p in PROBLEMS])
@pytest.mark.parametrize("relevance_analysis", [True, False])
def test_search_space(problem, relevance_analysis):
    states = {}
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.encoder import Encoder

        lifted_problem, ground_problem, map_back_action_instance = (
            testing_utils.compile_problem(problem)
        )
        encoder = Encoder(
            ground_problem,
            lifted_problem,
            map_back_action_instance,
            symmetry_breaking=False,
            compression_safe_actions=False,
            relevance_analysis=relevance_analysis,
        )
        ss: SearchSpaceABC = encoder.search_space

        init_state = ss.initial_state()
        assert init_state is not None
        backend = "python" if disable_rustamer else "rust"
        states[backend] = generate_states(
            ss, init_state, num_states=max_generated_states(problem)
        )

    assert len(states["python"]) == len(states["rust"])
    for i in range(len(states["python"])):
        state1 = states["python"][i]
        state2 = states["rust"][i]

        assert len(state1.path) == len(state2.path)
        # By id: the timed action has no UP name.
        actions1 = [e[0].idx for e in state1.path]
        actions2 = [e[0].idx for e in state2.path]
        assert actions1 == actions2

        assert len(state1.todo) == len(state2.todo)
        todo2 = {k.idx: v for k, v in state2.todo.items()}
        for k in state1.todo:
            assert k.idx in todo2
            assert state1.todo[k][0] == todo2[k.idx][0]

        assert state1.g == state2.g


def _solve_temporal(problem: Problem, deadline: Fraction | None) -> tuple[bool, int]:
    from tamerlite.core import CustomHeuristic, wastar_search
    from tamerlite.encoder import Encoder

    lifted_problem, ground_problem, map_back_action_instance = (
        testing_utils.compile_problem(problem)
    )
    encoder = Encoder(
        ground_problem,
        lifted_problem,
        map_back_action_instance,
        symmetry_breaking=False,
        compression_safe_actions=False,
        relevance_analysis=False,
        deadline=deadline,
    )
    path, metrics = wastar_search(
        encoder.search_space,
        CustomHeuristic(lambda _: 0.0, False),
        0.0,
        weak_equality=False,
    )
    return path is not None, int(metrics["expanded_states"])


# The three actions of `get_problem_temporal_commuting` can all run at once,
# so its optimal makespan is the longest duration, 5; `end_plan` must
# additionally follow the last end by `epsilon` (1/100).
_COMMUTING_DEADLINES = [None, Fraction(100), Fraction(501, 100), Fraction(5)]


def test_temporal_todo_empty_dedup():
    """Without `weak_equality`, a temporal search still dedups states with no
    durative action in progress: by equality without a deadline
    (`DedupPolicy.TODO_EMPTY`), by `makespan` dominance with one
    (`DedupPolicy.DOMINANCE`) -- which must keep every deadline that has a plan
    solvable, down to the tightest one, on both backends identically."""
    results: dict[tuple[bool, Fraction | None], tuple[bool, int]] = {}
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        for deadline in _COMMUTING_DEADLINES:
            results[disable_rustamer, deadline] = _solve_temporal(
                problems_generator.get_problem_temporal_commuting(), deadline
            )

    for disable_rustamer in [True, False]:
        solved = {d: results[disable_rustamer, d][0] for d in _COMMUTING_DEADLINES}
        assert solved == {
            None: True,
            Fraction(100): True,
            Fraction(501, 100): True,
            Fraction(5): False,
        }
        # Dominance only prunes a state no earlier than one already seen, so
        # it can never prune more than equality does.
        assert (
            results[disable_rustamer, None][1]
            < results[disable_rustamer, Fraction(100)][1]
        )
    for deadline in _COMMUTING_DEADLINES:
        assert results[True, deadline] == results[False, deadline]


def test_temporal_dominance_dedup_prunes(monkeypatch):
    """`DedupPolicy.DOMINANCE` does prune: with `makespan_dominates` stubbed
    out to never hold, the same deadline-constrained searches expand strictly
    more states and still agree on solvability -- including at the tightest
    deadline that has a plan (`c` alongside `a`'s first half is impossible,
    so the optimum is `a` then `c`, or `c` then `a`, plus `b` after `x`)."""
    reload_tamerlite(True)
    import tamerlite.core.search as search

    problem = problems_generator.get_problem_temporal_token_chain()
    deadlines = [Fraction(100), Fraction(251, 50)]
    with_dominance = [_solve_temporal(problem, d) for d in deadlines]
    monkeypatch.setattr(search, "makespan_dominates", lambda *_: False)
    without_dominance = [_solve_temporal(problem, d) for d in deadlines]
    for (solved, expanded), (solved_off, expanded_off) in zip(
        with_dominance, without_dominance, strict=True
    ):
        assert solved and solved_off
        assert expanded < expanded_off


def test_timed_action_dedup_prunes(monkeypatch):
    """With only the timed action in progress, a state is still deduped by
    `makespan` dominance, with or without a deadline: stubbing
    `makespan_dominates` out to never hold (no dedup of those states, as
    before) expands strictly more states, and both backends agree."""
    problem = problems_generator.get_problem_timed_token_chain()
    results = []
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        results.append(_solve_temporal(problem, None))
    assert results[0] == results[1]
    solved, expanded = results[0]
    assert solved

    reload_tamerlite(True)
    import tamerlite.core.search as search

    monkeypatch.setattr(search, "makespan_dominates", lambda *_: False)
    solved_off, expanded_off = _solve_temporal(problem, None)
    assert solved_off
    assert expanded < expanded_off


def test_timed_action_dedup_keeps_earlier_states(monkeypatch):
    """With the timed action in progress, dedup must be by dominance even
    without a deadline: on `get_problem_timed_window_trap` the state reached
    first is the one too late for the timed window. Both backends solve it,
    while pruning by equality (`makespan_dominates` stubbed to always hold)
    loses the plan -- which is what makes this problem a real check."""
    problem = problems_generator.get_problem_timed_window_trap()
    results = []
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        results.append(_solve_temporal(problem, None))
    assert results[0] == results[1]
    assert results[0][0]

    reload_tamerlite(True)
    import tamerlite.core.search as search

    monkeypatch.setattr(search, "makespan_dominates", lambda *_: True)
    assert not _solve_temporal(problem, None)[0]


def test_timed_action_dedup_unsolvable_terminates():
    """An unsolvable problem whose states repeat while a timed effect is
    pending is proved unsolvable after a handful of expansions, on both
    backends: without deduping those states the search runs out of memory."""
    problem = problems_generator.get_problem_timed_toggles_unsolvable()
    results = []
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        results.append(_solve_temporal(problem, None))
    assert results[0] == results[1]
    solved, expanded = results[0]
    assert not solved
    assert expanded <= 20


def test_makespan_dominates():
    """`makespan_dominates`: a makespan lower bound dominates another only when
    smaller by at least `epsilon` -- a future event mutex with a past event
    near the last one must follow it by `epsilon`, so a smaller lead could
    still force that event later."""
    from tamerlite.core.search import makespan_dominates

    eps = Fraction(1, 100)
    assert makespan_dominates(2, 3, eps)
    assert makespan_dominates(3 - eps, 3, eps)
    assert not makespan_dominates(3 - eps / 2, 3, eps)
    assert not makespan_dominates(3, 3, eps)
    assert not makespan_dominates(3, 2, eps)


def _anytime_cases():
    return [
        pytest.param(
            problem,
            weak_equality,
            symmetry_breaking,
            disable_rustamer,
            id=f"{problem.name}-weak{int(weak_equality)}"
            f"-sym{int(symmetry_breaking)}"
            f"-{'py' if disable_rustamer else 'rs'}",
        )
        for problem in ANYTIME_PROBLEMS
        if problem.name not in EXPENSIVE_SOLVE_EXCLUDE
        for weak_equality in _weak_flags(problem)
        for symmetry_breaking in [True, False]
        for disable_rustamer in [True, False]
    ]


@pytest.mark.parametrize(
    "problem,weak_equality,symmetry_breaking,disable_rustamer",
    _anytime_cases(),
)
def test_anytime_planner(problem, weak_equality, symmetry_breaking, disable_rustamer):
    quality_metric = problem.quality_metrics[0]
    is_minimization_metric = (
        quality_metric.is_minimize_action_costs()
        or quality_metric.is_minimize_sequential_plan_length()
        or quality_metric.is_minimize_makespan()
        or quality_metric.is_minimize_expression_on_final_state()
    )

    search_kind = "wastar"
    heuristic = "hff"
    internal_heuristic_cache = True
    max_plans = max_generated_plans(problem)

    reason = prune_reason(
        problem, search_kind, heuristic, weak_equality, symmetry_breaking
    )
    if reason is not None:
        pytest.skip(reason)

    reload_tamerlite(disable_rustamer)
    search = tamerlite.SearchParams(
        search=search_kind,
        heuristic=heuristic,
        weight=0.8,
        internal_heuristic_cache=internal_heuristic_cache,
        weak_equality=weak_equality,
        symmetry_breaking=symmetry_breaking,
        compression_safe_actions=False,
    )

    with AnytimePlanner(name="tamerlite", params={"search": search}) as planner:
        for counter, res in enumerate(planner.get_solutions(problem, timeout=None)):
            assert res.status in {
                ResultStatus.INTERMEDIATE,
                ResultStatus.SOLVED_SATISFICING,
                ResultStatus.SOLVED_OPTIMALLY,
            }
            prev_metric_value = None
            with PlanValidator(problem_kind=problem.kind) as v:
                val_res: ValidationResult = v.validate(problem, res.plan)
                assert val_res
                assert (
                    val_res.metric_evaluations is not None
                    and len(val_res.metric_evaluations) == 1
                )
                metric_value = next(iter(val_res.metric_evaluations.values()))
                if prev_metric_value is not None:
                    if res.status == ResultStatus.INTERMEDIATE:
                        if is_minimization_metric:
                            assert metric_value < prev_metric_value
                        else:
                            assert metric_value > prev_metric_value
                    else:
                        if is_minimization_metric:
                            assert metric_value <= prev_metric_value
                        else:
                            assert metric_value >= prev_metric_value
                else:
                    prev_metric_value = metric_value

            if counter + 1 == max_plans:
                break


def _incomplete_search_cases():
    """`(id, params factory, expected final status)`; factories, since
    `reload_tamerlite` replaces the `tamerlite` module the params must come
    from."""
    cases: list[tuple[str, Callable[[], Any], ResultStatus]] = [
        (
            "complete-wastar",
            lambda: tamerlite.SearchParams(),
            ResultStatus.SOLVED_OPTIMALLY,
        ),
        (
            "inadmissible-wastar",
            lambda: tamerlite.SearchParams(inadmissible_numeric_heuristic_variant=True),
            ResultStatus.SOLVED_OPTIMALLY,
        ),
        (
            "inadmissible-multiqueue",
            lambda: tamerlite.engine.MultiqueueParams(
                queues=[
                    tamerlite.HeuristicParams(heuristic="hff"),
                    tamerlite.HeuristicParams(heuristic="hadd"),
                ],
                inadmissible_numeric_heuristic_variant=True,
            ),
            ResultStatus.SOLVED_OPTIMALLY,
        ),
    ]
    cases.extend(
        (
            f"memory-bounded-{search}",
            partial(
                lambda s: tamerlite.SearchParams(
                    search=s, incomplete_memory_bounded_search=True
                ),
                search,
            ),
            ResultStatus.SOLVED_SATISFICING,
        )
        for search in ["wastar", "astar", "gbfs", "novbfs_hg"]
    )
    return [
        pytest.param(
            make_params,
            expected,
            disable_rustamer,
            id=f"{case_id}-{'py' if disable_rustamer else 'rs'}",
        )
        for case_id, make_params, expected in cases
        for disable_rustamer in [True, False]
    ]


@pytest.mark.parametrize(
    "make_params,expected_status,disable_rustamer", _incomplete_search_cases()
)
def test_anytime_incomplete_search_never_claims_optimality(
    make_params, expected_status, disable_rustamer
):
    """An improvement search that finds no plan proves the incumbent optimal
    only if that search is complete. A memory-bounded search (open-list
    eviction, Bloom-filter dedup) is not, so the run must end
    `SOLVED_SATISFICING` even when no better plan exists. The
    `SOLVED_OPTIMALLY` cases check that this problem does reach the
    optimality branch, including under the inadmissible numeric heuristic
    variant, which changes heuristic values but never reports a dead end the
    default variant wouldn't."""
    reload_tamerlite(disable_rustamer)
    problem = problems_generator.get_problem_flight_minimize_plan_length()
    with AnytimePlanner(name="tamerlite", params={"search": make_params()}) as planner:
        results = list(planner.get_solutions(problem, timeout=60))

    assert results[-1].status == expected_status
    assert results[-1].plan is not None


def test_simplify():
    num_expressions = 100
    results: dict[bool, list] = {
        True: [None] * num_expressions,
        False: [None] * num_expressions,
    }
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        reload_package(testing_utils)
        from tamerlite.core import simplify
        from testing_utils import (
            construct_expressions,
            is_strictly_increasing,
            parse_expression,
        )

        expressions = construct_expressions(num_expressions, max_depth=20)
        for i, exp in enumerate(expressions):
            try:
                results[disable_rustamer][i] = simplify(exp, {})
            except ZeroDivisionError:
                results[disable_rustamer][i] = "ZeroDivisionError"

            if not disable_rustamer:
                if (
                    results[True][i] == "ZeroDivisionError"
                    or results[False][i] == "ZeroDivisionError"
                ):
                    assert results[True][i] == results[False][i]

                else:
                    py_exp = results[True][i]
                    rs_exp = parse_expression(str(py_exp))
                    assert str(list(rs_exp)) == str(results[False][i])

    # verify that operands are in ascending order
    for i in range(num_expressions):
        for node in results[True][i]:
            with contextlib.suppress(AttributeError):
                assert is_strictly_increasing(node.operands)


def test_simplify_fixed_expressions(expressions):
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        reload_package(testing_utils)
        from tamerlite.core import simplify
        from testing_utils import parse_expression

        for exp, simplified_exp in expressions:
            exp = parse_expression(exp)
            if not disable_rustamer:
                simplified_exp = str(list(parse_expression(simplified_exp)))
            assert str(simplify(exp, {})) == simplified_exp


# --- Cross-backend differential tests for `evaluate()` -----------------------
#
# Unlike `test_simplify` above, there was no test asserting the two
# `evaluate()` implementations agree. These build a `SearchSpace` directly
# (no actions), skipping `Encoder`/`Converter`: both backends' `initial_state()`
# accept a plain list of already-built constant nodes, and each backend's own
# `make_*_node` constructors already produce exactly what it expects.


def test_evaluate_fixed_cases():
    """Cross-backend differential test for `evaluate()`. Pins expected
    values for every shape that used to diverge between
    `src/tamerlite/core/search_space.py` and
    `crates/rustamer-base/src/expressions_utils.rs`:

    - `+ - * /` collapsing an integral result down to `int`/`Int`.
    - `make_rational_constant_node` doing the same for a denominator-1
      value at construction: a real-typed fluent holding an integral value
      is an `int`/`Int` on both backends (`fluent_real_3` below), so the
      Rust dedup's structural comparison agrees with Python's `==`.
    - Division, including by zero.

    Plus one fluent read of every constant type (bool, int, real, object) as
    a baseline."""

    (
        F_BOOL_T,
        F_BOOL_F,
        F_INT_3,
        F_INT_6,
        F_INT_NEG2,
        F_INT_0,
        F_REAL_3,
        F_REAL_7_2,
        F_OBJ_L1,
        F_OBJ_L2,
    ) = range(10)

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import (
            Fluent,
            Object,
            SearchSpace,
            evaluate,
            make_bool_constant_node,
            make_fluent_node,
            make_int_constant_node,
            make_object_node,
            make_operator_node,
            make_rational_constant_node,
        )

        search_space = SearchSpace([], {}, [], None, None, None)
        # `make_*_node` is typed to return the general `ExpressionNode`
        # union (per `tamerlite/core/__init__.pyi`'s stub comment, the
        # pure-Python signatures are what the checker sees for both
        # backends); each call here always produces a leaf constant, which
        # is what `initial_state` actually wants (`list[ConstantNode]`).
        state = search_space.initial_state(
            cast(
                "list[ConstantNode]",
                [
                    make_bool_constant_node(True),
                    make_bool_constant_node(False),
                    make_int_constant_node(3),
                    make_int_constant_node(6),
                    make_int_constant_node(-2),
                    make_int_constant_node(0),
                    make_rational_constant_node(3, 1),
                    make_rational_constant_node(7, 2),
                    make_object_node(Object(0)),
                    make_object_node(Object(1)),
                ],
            )
        )

        bool_t = make_bool_constant_node(True)
        i1 = make_int_constant_node(1)
        i2 = make_int_constant_node(2)
        i3 = make_int_constant_node(3)
        i4 = make_int_constant_node(4)
        i7 = make_int_constant_node(7)
        r7_2 = make_rational_constant_node(7, 2)
        r1_2 = make_rational_constant_node(1, 2)
        r0_1 = make_rational_constant_node(0, 1)
        obj_l1 = make_object_node(Object(0))
        f_bool_t = make_fluent_node(Fluent(F_BOOL_T))
        f_bool_f = make_fluent_node(Fluent(F_BOOL_F))
        f_int_3 = make_fluent_node(Fluent(F_INT_3))
        f_int_6 = make_fluent_node(Fluent(F_INT_6))
        f_int_neg2 = make_fluent_node(Fluent(F_INT_NEG2))
        f_int_0 = make_fluent_node(Fluent(F_INT_0))
        f_real_3 = make_fluent_node(Fluent(F_REAL_3))
        f_real_7_2 = make_fluent_node(Fluent(F_REAL_7_2))
        f_obj_l1 = make_fluent_node(Fluent(F_OBJ_L1))
        f_obj_l2 = make_fluent_node(Fluent(F_OBJ_L2))

        op = testing_utils._op_tree
        cases: list[tuple[str, object, tuple]] = [
            ("fluent_bool_true", f_bool_t, ("ok", "bool", True)),
            ("fluent_bool_false", f_bool_f, ("ok", "bool", False)),
            ("fluent_int_3", f_int_3, ("ok", "int", 3)),
            ("fluent_real_3", f_real_3, ("ok", "int", 3)),
            ("fluent_real_7_2", f_real_7_2, ("ok", "real", 7, 2)),
            ("fluent_object_l1", f_obj_l1, ("ok", "object", 0)),
            ("real_minus_real_to_int", op("-", r7_2, r1_2), ("ok", "int", 3)),
            ("real_times_int_to_int", op("*", r1_2, i4), ("ok", "int", 2)),
            ("real_div_real_to_int", op("/", r7_2, r7_2), ("ok", "int", 1)),
            ("real_plus_int_stays_real", op("+", r7_2, i1), ("ok", "real", 9, 2)),
            ("int_minus_real_stays_real", op("-", i3, r1_2), ("ok", "real", 5, 2)),
            ("int_div_int_exact", op("/", f_int_6, i3), ("ok", "int", 2)),
            ("int_div_int_inexact", op("/", i7, i2), ("ok", "real", 7, 2)),
            ("negative_div", op("/", f_int_neg2, i4), ("ok", "real", -1, 2)),
            (
                "div_by_zero_fluent",
                op("/", i3, f_int_0),
                ("raise", "ZeroDivisionError"),
            ),
            (
                "div_by_zero_literal",
                op("/", i3, r0_1),
                ("raise", "ZeroDivisionError"),
            ),
            (
                "int_fluent_eq_nonintegral_real",
                op("==", f_int_3, r7_2),
                ("ok", "bool", False),
            ),
            (
                "real_fluent_eq_int_literal",
                op("==", f_real_3, i3),
                ("ok", "bool", True),
            ),
            (
                "real_fluent_eq_real_literal_exact",
                op("==", f_real_7_2, r7_2),
                ("ok", "bool", True),
            ),
            (
                "le_mixed_representations",
                op("<=", f_int_3, f_real_7_2),
                ("ok", "bool", True),
            ),
            (
                "lt_mixed_representations_false",
                op("<", f_real_3, f_int_3),
                ("ok", "bool", False),
            ),
            ("object_eq_same", op("==", f_obj_l1, obj_l1), ("ok", "bool", True)),
            (
                "object_eq_different",
                op("==", f_obj_l1, f_obj_l2),
                ("ok", "bool", False),
            ),
            (
                "and_over_fluent_and_literal",
                op("and", f_bool_t, bool_t),
                ("ok", "bool", True),
            ),
            ("not_fluent", op("not", f_bool_t), ("ok", "bool", False)),
        ]

        for name, tree, expected in cases:
            exp = testing_utils._flatten_expression_tree(tree, make_operator_node)
            got = testing_utils._evaluate_outcome(evaluate, exp, state)
            assert got == expected, (
                f"case {name!r} on {'python' if disable_rustamer else 'rust'} "
                f"backend: expected {expected}, got {got}"
            )


def test_undefined_goal_is_not_reached():
    """An undefined goal (one that divides by zero, see `evaluate_defined`
    in `src/tamerlite/core/search_space.py`) is not reached, on both
    backends, and undefinedness is strict: `not (10 / d <= 1)` with `d = 0`
    is undefined, not true. `subgoals_sat` reports only the defined,
    satisfied subgoals. `evaluate` itself still raises
    (`test_evaluate_fixed_cases`)."""
    F_BOOL_T, F_INT_0 = range(2)

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import (
            Fluent,
            SearchSpace,
            make_bool_constant_node,
            make_fluent_node,
            make_int_constant_node,
            make_operator_node,
        )

        search_space = SearchSpace([], {}, [], None, None, None)
        state = search_space.initial_state(
            cast(
                "list[ConstantNode]",
                [make_bool_constant_node(True), make_int_constant_node(0)],
            )
        )
        assert state is not None
        backend = "python" if disable_rustamer else "rust"

        op = testing_utils._op_tree
        f_bool_t = make_fluent_node(Fluent(F_BOOL_T))
        ten_over_d = op(
            "/", make_int_constant_node(10), make_fluent_node(Fluent(F_INT_0))
        )
        negated = op("not", op("<=", ten_over_d, make_int_constant_node(1)))
        defined_and_undefined = op(
            "and", f_bool_t, op("<=", ten_over_d, make_int_constant_node(5))
        )

        def flatten(tree):
            return testing_utils._flatten_expression_tree(tree, make_operator_node)

        assert not search_space.goal_reached(state, flatten(negated)), backend
        assert search_space.goal_reached(state, flatten(f_bool_t)), backend
        goal = flatten(defined_and_undefined)
        assert not search_space.goal_reached(state, goal), backend
        # Rust nodes have no value equality: compare their string forms
        assert [str(list(g)) for g in search_space.subgoals_sat(state, goal)] == [
            str(list(flatten(f_bool_t)))
        ], backend


def _check_id_type_contract(id_type: Any, where: str) -> None:
    """The per-type body of `test_id_types_hash_and_order_agree_across_backends`.

    `id_type` is deliberately `Any`. The three id types are mutually unordered
    *by design* -- that is the whole point of giving them distinct types -- so
    iterating over them hands mypy a union on which `<` is correctly an error.
    What this test pins is a runtime contract, so the type is widened here
    rather than silenced with an ignore at each comparison.
    """

    assert hash(id_type(7)) == 7, where
    assert id_type(3) == id_type(3), where
    assert id_type(3) != id_type(4), where
    assert id_type(1) < id_type(2), where
    assert id_type(2) >= id_type(2), where
    ordered = [x.idx for x in sorted({id_type(2), id_type(0), id_type(1)})]
    assert ordered == [0, 1, 2], f"{where}: {ordered}"


def test_id_types_hash_and_order_agree_across_backends():
    """`Fluent`/`Object`/`Action` must hash to their bare index, and order by
    it, on *both* backends.

    Two hazards, neither of which any other test would catch.

    **Hash.** `#[pyclass(hash)]` derives `__hash__` from `DefaultHasher`
    (SipHash) over the Rust `Hash` impl, while the Python core returns the
    index. A `set[Fluent]` built on the Python side of `Encoder` would then
    iterate in a different order depending on which backend is live. Nothing
    reads such a set in an order-sensitive way today -- the fixpoints in
    `_compute_relevant_fluents`/`_compute_relevant_actions` are closures, and
    `dict` iteration is insertion-ordered rather than hash-ordered, so only
    `set`/`frozenset` are exposed at all -- which is exactly the problem:
    `check_metrics_equality` would stay green while the two cores drifted
    apart. Both sides therefore write `__hash__` out by hand
    (`crates/rustamer-base/src/structures.rs`,
    `src/tamerlite/core/search_space.py`), and this test is what stops
    `#[pyclass(hash)]` from coming back.

    **Order.** The Python side is an `order=True` dataclass; the Rust side
    needs an explicit `ord`. Without it `sorted(fluents)` type-checks -- mypy
    resolves these names to the Python classes, via `core/__init__.pyi` -- and
    raises only under the Rust backend.
    """

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import Action, Fluent, Object

        backend = "python" if disable_rustamer else "rust"
        for id_type in (Fluent, Object, Action):
            _check_id_type_contract(id_type, f"{id_type.__name__}, {backend} backend")


def test_numeric_constants_above_i32_range():
    """Cross-backend differential test: pins that both backends accept
    Python ints/`Fraction`s above `2**31` (and rationals with an
    out-of-range numerator/denominator) across the numeric-conversion
    boundary -- constant nodes (`converter.py`'s `walk_int_constant`/
    `walk_real_constant`), a `Timing` delay (`encoder.py`'s durative-action
    events), and `SearchSpace`'s `deadline`/`epsilon` options."""

    HUGE = 2**80
    BIG = 2**40

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import (
            Fluent,
            SearchSpace,
            Timing,
            evaluate,
            make_fluent_node,
            make_int_constant_node,
            make_operator_node,
            make_rational_constant_node,
        )

        backend = "python" if disable_rustamer else "rust"

        # Constant nodes + arithmetic over them, mirroring
        # `converter.py::walk_int_constant`/`walk_real_constant`.
        op = testing_utils._op_tree
        huge_int = make_int_constant_node(HUGE)
        huge_rational = make_rational_constant_node(HUGE + 1, BIG)
        cases: list[tuple[str, object, tuple]] = [
            ("huge_int_literal", huge_int, ("ok", "int", HUGE)),
            (
                "huge_rational_literal",
                huge_rational,
                ("ok", "real", HUGE + 1, BIG),
            ),
            (
                "huge_int_plus_huge_int",
                op("+", huge_int, huge_int),
                ("ok", "int", 2 * HUGE),
            ),
            (
                "huge_rational_times_int",
                op("*", huge_rational, make_int_constant_node(BIG)),
                ("ok", "int", HUGE + 1),
            ),
        ]
        search_space = SearchSpace([], {}, [], None, None, None)
        state = search_space.initial_state([])
        for name, tree, expected in cases:
            exp = testing_utils._flatten_expression_tree(tree, make_operator_node)
            got = testing_utils._evaluate_outcome(evaluate, exp, state)
            assert got == expected, (
                f"case {name!r} on {backend} backend: expected {expected}, got {got}"
            )

        # An out-of-range constant read back through a fluent (initial_state).
        (F0,) = map(Fluent, range(1))
        seeded_state = search_space.initial_state(
            cast("list[ConstantNode]", [make_int_constant_node(HUGE)])
        )
        fluent_exp = (make_fluent_node(F0),)
        assert testing_utils._evaluate_outcome(evaluate, fluent_exp, seeded_state) == (
            "ok",
            "int",
            HUGE,
        ), f"fluent readback failed on {backend} backend"

        # A `Timing` delay above `i32` (`structures.rs::Timing::new`'s
        # `get_big_rational`).
        timing = Timing(True, Fraction(HUGE, 3))
        assert Fraction(timing.delay) == Fraction(HUGE, 3), (
            f"Timing delay round-trip failed on {backend} backend"
        )

        # `SearchSpace`'s `deadline`/`epsilon` options
        # (`search_space.rs::SearchSpace::new`'s `get_option_big_rational`).
        SearchSpace(
            [],
            {},
            [],
            None,
            None,
            None,
            deadline=Fraction(BIG),
            epsilon=Fraction(1, BIG),
        )


def test_evaluate_interpreted_function_normalization():
    """Cross-backend differential test for interpreted-function calls
    through `evaluate()`, covering every `IfReturnType`: an integral `REAL`
    return is an `int`/`Int` on both backends, a non-integral one a
    `Fraction`/`Rational` (`InterpretedFunctionNode.call`'s `REAL` branch,
    `interpreted_function_result`'s `Real` arm). Also covers `BOOL`/`OBJECT`
    returns and an object-typed argument, and a nested interpreted-function
    call (the outer call's argument is itself the inner call's result)."""

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import (
            IfReturnType,
            Object,
            SearchSpace,
            evaluate,
            make_int_constant_node,
            make_interpreted_function_node,
            make_object_node,
        )

        search_space = SearchSpace([], {}, [], None, None, None)
        state = search_space.initial_state([])

        def to_real(x):
            return Fraction(x)

        def half(x):
            return Fraction(x, 2)

        def obj_identity(o):
            return make_object_node(o.object)

        def is_first_object(o):
            return o.object.idx == 0

        three = make_int_constant_node(3)

        to_real_node = make_interpreted_function_node(to_real, IfReturnType.REAL, (0,))
        assert testing_utils._evaluate_outcome(
            evaluate, (three, to_real_node), state
        ) == (
            "ok",
            "int",
            3,
        )

        half_node = make_interpreted_function_node(half, IfReturnType.REAL, (0,))
        assert testing_utils._evaluate_outcome(evaluate, (three, half_node), state) == (
            "ok",
            "real",
            3,
            2,
        )

        obj0 = make_object_node(Object(0))
        obj_identity_node = make_interpreted_function_node(
            obj_identity, IfReturnType.OBJECT, (0,)
        )
        assert testing_utils._evaluate_outcome(
            evaluate, (obj0, obj_identity_node), state
        ) == (
            "ok",
            "object",
            0,
        )

        is_first_object_node = make_interpreted_function_node(
            is_first_object, IfReturnType.BOOL, (0,)
        )
        assert testing_utils._evaluate_outcome(
            evaluate, (obj0, is_first_object_node), state
        ) == (
            "ok",
            "bool",
            True,
        )

        # Nested call: the outer `to_real` receives the inner one's
        # (integral, hence `int`) result directly.
        inner = make_interpreted_function_node(to_real, IfReturnType.REAL, (0,))
        outer = make_interpreted_function_node(to_real, IfReturnType.REAL, (1,))
        assert testing_utils._evaluate_outcome(
            evaluate, (three, inner, outer), state
        ) == (
            "ok",
            "int",
            3,
        )


def test_evaluate_random_differential():
    """Cross-backend differential test mirroring `test_simplify` above:
    generates the same 100 random expressions on both backends via
    `testing_utils.construct_expressions` and asserts `evaluate()` agrees on
    every one, including which ones raise `ZeroDivisionError`. Unlike the
    fixed matrix, this is bool-rooted (`construct_exp_rec`'s only root
    shape) and exercises whatever nesting of `and`/`or`/`==`/`<=`/`</+`/`-`/
    `*`/`/` the generator happens to produce, catching combinations the
    fixed matrix didn't think to write down -- in particular, `==` over a
    numeric subexpression is exactly the shape that used to surface the
    integral-rational structural-equality divergence."""

    num_expressions = 100
    results: dict[bool, list[tuple]] = {True: [], False: []}

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        reload_package(testing_utils)
        from tamerlite.core import (
            SearchSpace,
            evaluate,
            make_bool_constant_node,
            make_int_constant_node,
        )
        from testing_utils import construct_expressions

        search_space = SearchSpace([], {}, [], None, None, None)
        # Matches `construct_exp_rec`/`construct_numeric_exp_rec`'s hardcoded
        # `make_fluent_node(0)` (bool) / `make_fluent_node(1)` (numeric).
        state = search_space.initial_state(
            cast(
                "list[ConstantNode]",
                [make_bool_constant_node(True), make_int_constant_node(5)],
            )
        )

        expressions = construct_expressions(num_expressions, max_depth=20)
        for exp in expressions:
            results[disable_rustamer].append(
                testing_utils._evaluate_outcome(evaluate, exp, state)
            )

    for i in range(num_expressions):
        assert results[True][i] == results[False][i], (
            f"expression #{i} disagrees between backends: "
            f"python={results[True][i]!r} rust={results[False][i]!r}"
        )


def test_temporal_fluent_duration():
    problem = problems_generator.get_problem_temporal_fluent_duration()

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)

        search = tamerlite.SearchParams(
            search="wastar",
            heuristic="hff",
            weight=0.8,
            compression_safe_actions=False,
        )

        with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
            planner: tamerlite.engine.TamerLite
            res: PlanGenerationResult = planner.solve(problem, timeout=None)
            assert res.status == ResultStatus.SOLVED_SATISFICING

            with PlanValidator(problem_kind=problem.kind) as v:
                assert v.validate(problem, res.plan)

            assert isinstance(res.plan, TimeTriggeredPlan)
            timed_actions = res.plan.timed_actions
            assert len(timed_actions) == 1
            _, _, duration = timed_actions[0]
            assert duration == Fraction(5)


def test_relevance_analysis_keeps_duration_only_writer():
    """
    `_compute_relevant_actions`'s backward goal-dependency walk must count
    fluents read by an action's duration bounds as dependencies too, not just
    fluents read by its conditions/effect values -- otherwise an action whose
    sole role is to write a fluent read only by another action's duration
    (`tune` writing `charge`, which only `run`'s duration reads) is wrongly
    pruned as irrelevant. `get_problem_duration_fluent_relevance` makes this
    an actual solvability difference (not just a suboptimal plan): without
    `tune`, `run`'s duration bound is never satisfiable, so pruning `tune`
    makes the problem UNSOLVABLE.

    The `PlanValidator` round-trip additionally covers the ordering side of
    the same relationship: `tune` and `run` share no condition, only a
    duration-read against an effect-write on `charge`. `run`'s start event
    carries its duration bounds' fluents in its read set, which makes it
    mutex with `tune`'s write; without that the reconstructed plan places
    them at the same timestamp and an external validator sees `run` as
    inapplicable even though the search's own state sequence runs `tune`
    first.
    """
    problem = problems_generator.get_problem_duration_fluent_relevance()
    lifted_problem, ground_problem, map_back_action_instance = (
        testing_utils.compile_problem(problem)
    )

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)

        encoder = Encoder(
            ground_problem,
            lifted_problem,
            map_back_action_instance,
            symmetry_breaking=False,
            compression_safe_actions=False,
            relevance_analysis=True,
        )
        assert encoder.relevant_actions is not None
        relevant_actions = {
            name
            for name, action in encoder.action_by_name.items()
            if action in encoder.relevant_actions
        }
        assert "tune" in relevant_actions
        assert "run" in relevant_actions

        search = tamerlite.SearchParams(
            search="wastar",
            heuristic="hff",
            weight=0.8,
            compression_safe_actions=False,
            relevance_analysis=True,
        )
        with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
            planner: tamerlite.engine.TamerLite
            res: PlanGenerationResult = planner.solve(problem, timeout=None)
            assert res.status == ResultStatus.SOLVED_SATISFICING

            with PlanValidator(problem_kind=problem.kind) as v:
                assert v.validate(problem, res.plan)


def test_compressed_search_respects_empty_duration_interval():
    """
    When every action is compression-safe, the search runs on the
    `TimedToSequential`-compiled problem and the path it finds is replayed
    by `build_plan` in the uncompressed encoding, which checks each
    action's duration bounds. The compiled actions must therefore carry the
    precondition that their duration interval admits a positive value in
    the state before the start (UP's `TimedToSequential` adds it): without
    it, the compressed search applies `run` in the initial state, where its
    duration `[10, charge]` is empty, and replaying that path fails
    (a `PanicException` in the Rust core, an `AssertionError` in the Python
    one).
    """
    problem = problems_generator.get_problem_compressed_empty_duration()
    lifted_problem, ground_problem, map_back_action_instance = (
        testing_utils.compile_problem(problem)
    )

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)

        encoder = Encoder(
            ground_problem,
            lifted_problem,
            map_back_action_instance,
            symmetry_breaking=False,
            compression_safe_actions=True,
            relevance_analysis=True,
        )
        assert encoder.are_all_actions_compression_safe()

        search = tamerlite.SearchParams(
            search="wastar",
            heuristic="hff",
            weight=0.8,
            compression_safe_actions=True,
        )
        with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
            planner: tamerlite.engine.TamerLite
            res: PlanGenerationResult = planner.solve(problem, timeout=None)
            assert res.status == ResultStatus.SOLVED_SATISFICING

            with PlanValidator(problem_kind=problem.kind) as v:
                assert v.validate(problem, res.plan)

            assert isinstance(res.plan, TimeTriggeredPlan)
            assert [a.action.name for _, a, _ in res.plan.timed_actions] == [
                "tune",
                "run",
            ]


@pytest.mark.parametrize("disable_rustamer", [True, False])
@pytest.mark.parametrize("interpreted", [False, True])
@pytest.mark.parametrize("relevant_equality", [True, False])
def test_sequential_compile_keeps_duration_definedness(
    monkeypatch, disable_rustamer, interpreted, relevant_equality
):
    """A duration that may be undefined doesn't keep a compression-safe
    problem off the `TimedToSequential` compile, which drops durations: the
    precondition UP's `TimedToSequential` gives the compiled action, that
    its duration admits a positive value, reads the duration, so it is false
    where the duration is undefined. In
    `get_problem_compression_safe_division_by_zero`, `run` must therefore
    still wait for `set_d`, or `build_plan` would evaluate `10 / 0`."""
    reload_tamerlite(disable_rustamer)
    compiles = 0
    compile_ = tamerlite.engine.TimedToSequential.compile

    def counting_compile(self, *args, **kwargs):
        nonlocal compiles
        compiles += 1
        return compile_(self, *args, **kwargs)

    monkeypatch.setattr(tamerlite.engine.TimedToSequential, "compile", counting_compile)
    problem = problems_generator.get_problem_compression_safe_division_by_zero(
        interpreted=interpreted
    )
    search = tamerlite.SearchParams(relevant_equality=relevant_equality)
    with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
        res: PlanGenerationResult = planner.solve(problem, timeout=None)
    assert compiles == 1
    assert res.status == ResultStatus.SOLVED_SATISFICING
    assert isinstance(res.plan, TimeTriggeredPlan)
    starts = {a.action.name: s for s, a, _ in res.plan.timed_actions}
    assert starts["set_d"] < starts["run"]
    with PlanValidator(problem_kind=problem.kind) as v:
        assert v.validate(problem, res.plan)


def test_relevant_equality_excludes_bookkeeping_fluents_from_encoding():
    """
    `Encoder._compute_relevant_fluents` decides what `relevant_equality`
    (default `True`) compacts the encoding down to: the least fixpoint of a
    backward slice seeded from the fluents read by a
    precondition/effect-condition/goal/duration-bound, closed under "an
    effect's RHS matters only if the fluent it writes matters". A dropped
    fluent never gets a slot in `state.assignments` at all -- there is no
    separate dedup-side or heuristic-side filter left to apply after the
    fact, unlike the two-consumer design this replaced (see git history).

    That closure is what makes exclusion of an effect's own target fluent
    from its own right-hand side fall out for free: `_convert_effects`
    desugars `increase`/`decrease` into a self-referencing assignment (`cost
    := cost + 1`), and without the closure a pure bookkeeping fluent that
    only bumps itself would trivially mark itself relevant and nothing would
    ever be dropped -- exactly the bug this analysis exists to avoid. The
    closure also correctly drops fluents that are only *transitively*
    bookkeeping (fluent `A` feeds only fluent `B`, and `B` is read nowhere)
    -- see `get_problem_bookkeeping_fluent_transitive`, which a one-step
    "everything read by an effect's RHS is relevant" rule would get wrong
    even with the same-fluent exclusion, since the two fluents involved are
    never equal.

    Covers three fixtures: `get_problem_bookkeeping_fluent_classical` (direct
    self-reference), `get_problem_bookkeeping_fluent_temporal` (temporal
    problem -- compaction is unconditional on `is_temporal`/`weak_equality`,
    unlike the old dedup-only reduction), and
    `get_problem_bookkeeping_fluent_transitive` (transitive chain) -- see their
    docstrings for why each is shaped the way it is. Also covers
    `relevant_equality=False`, which must leave every fluent in the encoding
    even on a fixture that would otherwise qualify for compaction.
    """
    classical = problems_generator.get_problem_bookkeeping_fluent_classical()
    temporal = problems_generator.get_problem_bookkeeping_fluent_temporal()
    transitive = problems_generator.get_problem_bookkeeping_fluent_transitive()

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)

        for problem, excluded_names, kept_names in [
            (classical, ["cost"], ["ready"]),
            (temporal, ["tcost"], ["charge", "done"]),
            (transitive, ["counter", "log"], ["ready"]),
        ]:
            lifted_problem, ground_problem, map_back_action_instance = (
                testing_utils.compile_problem(problem)
            )
            encoder = Encoder(
                ground_problem,
                lifted_problem,
                map_back_action_instance,
                symmetry_breaking=False,
                compression_safe_actions=False,
                relevance_analysis=True,
            )
            fluent_names = set(encoder.fluents)
            for excluded_name in excluded_names:
                assert excluded_name not in fluent_names
            for name in kept_names:
                assert name in fluent_names

            if problem is transitive:
                # Sharp regression guard for the transitive-chain case: the
                # pre-fixpoint one-step rule kept `counter` (read by `log`'s
                # RHS) even though `log` itself is never seeded as relevant.
                # Assert the exact set, not just the two checks above, so a
                # regression to the one-step rule is caught even if it
                # happens to keep `ready` and drop `log`.
                assert fluent_names == set(kept_names)

            # relevant_equality=False must skip compaction entirely, even
            # though the fixture's own fluents would otherwise qualify --
            # this is the flag's whole purpose, distinct from a problem
            # simply having nothing to exclude (covered by the
            # numeric_problem case below).
            disabled_encoder = Encoder(
                ground_problem,
                lifted_problem,
                map_back_action_instance,
                symmetry_breaking=False,
                compression_safe_actions=False,
                relevance_analysis=True,
                relevant_equality=False,
            )
            disabled_fluent_names = set(disabled_encoder.fluents)
            for excluded_name in excluded_names:
                assert excluded_name in disabled_fluent_names
            assert len(disabled_fluent_names) > len(fluent_names)

        # A problem where every fluent is read somewhere leaves the encoding
        # untouched -- compaction narrows the state, but never invents a
        # difference where every fluent is already relevant.
        numeric_problem = problems_generator.get_problem_numeric()
        lifted_problem, ground_problem, map_back_action_instance = (
            testing_utils.compile_problem(numeric_problem)
        )
        encoder = Encoder(
            ground_problem,
            lifted_problem,
            map_back_action_instance,
            symmetry_breaking=False,
            compression_safe_actions=False,
            relevance_analysis=True,
        )
        disabled_encoder = Encoder(
            ground_problem,
            lifted_problem,
            map_back_action_instance,
            symmetry_breaking=False,
            compression_safe_actions=False,
            relevance_analysis=True,
            relevant_equality=False,
        )
        assert set(encoder.fluents) == set(disabled_encoder.fluents)

        # Solve the temporal problem end to end under weak_equality=True,
        # exercising `WeakEqState`'s `todo` comparison over the (now
        # already-compacted) encoding.
        search = tamerlite.SearchParams(
            search="wastar",
            heuristic="hff",
            weight=0.8,
            compression_safe_actions=False,
            relevance_analysis=True,
            weak_equality=True,
        )
        with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
            planner: tamerlite.engine.TamerLite
            res: PlanGenerationResult = planner.solve(temporal, timeout=None)
            assert res.status == ResultStatus.SOLVED_SATISFICING
            with PlanValidator(problem_kind=temporal.kind) as v:
                assert v.validate(temporal, res.plan)


def test_relevance_analysis_keeps_definedness_of_dropped_effects():
    """An undefined effect makes its action inapplicable, so compaction may
    drop a fluent that nothing reads only if the definedness of the values
    written to it survives: `get_problem_undefined_unread_effect`'s `f`, `c`
    and `p` are dropped, `g` (their values' divisor) is kept, `h` (read only
    by `f`'s value, outside any divisor) is dropped too, and `a` waits for
    `set_g` exactly as it does without compaction."""
    problem = problems_generator.get_problem_undefined_unread_effect()
    lifted_problem, ground_problem, map_back_action_instance = (
        testing_utils.compile_problem(problem)
    )
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)

        encoder = Encoder(
            ground_problem,
            lifted_problem,
            map_back_action_instance,
            symmetry_breaking=False,
            compression_safe_actions=False,
            relevance_analysis=True,
        )
        assert set(encoder.fluents) == {"g", "done"}

        for relevant_equality in [True, False]:
            search = tamerlite.SearchParams(relevant_equality=relevant_equality)
            with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
                res: PlanGenerationResult = planner.solve(problem, timeout=None)
            assert res.status == ResultStatus.SOLVED_SATISFICING
            assert isinstance(res.plan, SequentialPlan)
            assert [a.action.name for a in res.plan.actions] == ["set_g", "a"]
            with PlanValidator(problem_kind=problem.kind) as v:
                assert v.validate(problem, res.plan)


@pytest.mark.parametrize("disable_rustamer", [True, False])
@pytest.mark.parametrize("relevance_analysis", [True, False])
@pytest.mark.parametrize("relevant_equality", [True, False])
def test_definedness_of_discarded_bool_effect_values(
    disable_rustamer, relevance_analysis, relevant_equality
):
    """A bool assignment value that `_convert_effects` folds away still makes
    its action inapplicable where it is undefined, whatever the relevance
    settings: `get_problem_undefined_discarded_bool_effect`'s `a` waits for
    `set_g`. Relevance analysis must not prune `set_g` either, which it would
    if it only saw the folded `p := True`."""
    reload_tamerlite(disable_rustamer)
    problem = problems_generator.get_problem_undefined_discarded_bool_effect()
    search = tamerlite.SearchParams(
        relevance_analysis=relevance_analysis, relevant_equality=relevant_equality
    )
    with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
        res: PlanGenerationResult = planner.solve(problem, timeout=None)
    assert res.status == ResultStatus.SOLVED_SATISFICING
    assert isinstance(res.plan, SequentialPlan)
    assert [a.action.name for a in res.plan.actions] == ["set_g", "a"]
    with PlanValidator(problem_kind=problem.kind) as v:
        assert v.validate(problem, res.plan)


@pytest.mark.parametrize("disable_rustamer", [True, False])
@pytest.mark.parametrize("relevance_analysis", [True, False])
@pytest.mark.parametrize("relevant_equality", [True, False])
def test_relevance_keeps_definedness_of_unread_timed_effects(
    disable_rustamer, relevance_analysis, relevant_equality
):
    """The timed action always runs, so an undefined timed effect blocks the
    plan even when nothing reads its target: in
    `get_problem_timed_unread_division_by_zero`, relevance analysis must keep
    `set_d`, which makes the timed effect's divisor nonzero, and every
    setting must start it before the timed effect at time 3."""
    reload_tamerlite(disable_rustamer)
    problem = problems_generator.get_problem_timed_unread_division_by_zero()
    search = tamerlite.SearchParams(
        relevance_analysis=relevance_analysis, relevant_equality=relevant_equality
    )
    with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
        res: PlanGenerationResult = planner.solve(problem, timeout=None)
    assert res.status == ResultStatus.SOLVED_SATISFICING
    assert isinstance(res.plan, TimeTriggeredPlan)
    starts = {a.action.name: s for s, a, _ in res.plan.timed_actions}
    assert starts["set_d"] < 3
    with PlanValidator(problem_kind=problem.kind) as v:
        assert v.validate(problem, res.plan)


def test_custom_heuristic_get_value_respects_relevant_equality():
    """`StateWrapper.get_value` (`engine.py`) lets a user-supplied custom
    heuristic read any fluent by name. Once `relevant_equality` compacts the
    encoding, a fluent nothing in the problem reads -- like
    `get_problem_bookkeeping_fluent_classical`'s bookkeeping `cost` fluent (see
    its docstring) -- has no slot in `state.assignments` at all, so reading
    it must raise `UPStateMissingFluentError`, the same exception `get_value`
    already raises for a genuinely unknown fluent, rather than crash some
    other way or silently return a stale value. `relevant_equality=False`
    restores the pre-compaction behavior: every fluent stays readable.
    """
    problem = problems_generator.get_problem_bookkeeping_fluent_classical()
    cost = problem.fluent("cost")

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)

        outcomes: list[bool] = []  # True if reading `cost` raised

        def read_cost(state: State, outcomes: list[bool] = outcomes) -> float:
            try:
                state.get_value(cost())
            except UPStateMissingFluentError:
                outcomes.append(True)
            else:
                outcomes.append(False)
            return 1.0

        search = tamerlite.SearchParams(search="wastar", heuristic="custom")
        with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
            planner: tamerlite.engine.TamerLite
            res: PlanGenerationResult = planner.solve(
                problem, heuristic=read_cost, timeout=None
            )
            assert res.status == ResultStatus.SOLVED_SATISFICING
        assert outcomes and all(outcomes), (
            "reading a relevant_equality-dropped fluent must raise "
            "UPStateMissingFluentError"
        )

        outcomes.clear()
        search = tamerlite.SearchParams(
            search="wastar", heuristic="custom", relevant_equality=False
        )
        with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
            planner: tamerlite.engine.TamerLite
            res = planner.solve(problem, heuristic=read_cost, timeout=None)
            assert res.status == ResultStatus.SOLVED_SATISFICING
        assert outcomes and not any(outcomes), (
            "relevant_equality=False must keep every fluent readable"
        )


def test_weak_equality_warns_on_non_temporal_problem():
    """`weak_equality` only changes dedup behavior on temporal problems --
    `WeakEqState`'s extra `todo` comparison (`core.search.WeakEqState.__eq__`)
    is a guaranteed no-op on a classical problem, since `SearchSpace._open_action`
    only ever populates `todo` inside its `is_temporal` branch. Setting
    `weak_equality=True` on a non-temporal problem is therefore always a no-op,
    most plausibly a leftover from reusing params built for a temporal problem
    -- worth a warning, unlike the `is_temporal and not weak_equality` case
    (`test_relevant_equality_excludes_bookkeeping_fluents_from_encoding`), which is
    the default for every temporal solve and would make the warning pure noise.

    Covers both `SearchParams` and `MultiqueueParams`, since the check lives once
    in `_solve_ground_problem`, common to both branches, rather than duplicated
    inside `_get_search` (which `MultiqueueParams` never calls).
    """
    classical = problems_generator.get_problem_bookkeeping_fluent_classical()
    temporal = problems_generator.get_problem_bookkeeping_fluent_temporal()

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)

        param_cases: list[tuple[type, dict[str, Any]]] = [
            (tamerlite.SearchParams, {"search": "wastar", "heuristic": "hff"}),
            (
                tamerlite.engine.MultiqueueParams,
                {"queues": [tamerlite.HeuristicParams(heuristic="hff")]},
            ),
        ]
        for params_cls, extra_kwargs in param_cases:
            # weak_equality=True on a non-temporal problem: warns.
            search = params_cls(
                weak_equality=True, compression_safe_actions=False, **extra_kwargs
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with OneshotPlanner(name="tamerlite", params={"search": search}) as p:
                    res: PlanGenerationResult = p.solve(classical, timeout=None)
                    assert res.status == ResultStatus.SOLVED_SATISFICING
            messages = [str(w.message) for w in caught]
            assert any("weak_equality" in m for m in messages)

            # weak_equality=False (default) on the same non-temporal problem: silent.
            search = params_cls(compression_safe_actions=False, **extra_kwargs)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with OneshotPlanner(name="tamerlite", params={"search": search}) as p:
                    res = p.solve(classical, timeout=None)
                    assert res.status == ResultStatus.SOLVED_SATISFICING
            messages = [str(w.message) for w in caught]
            assert not any("weak_equality" in m for m in messages)

            # weak_equality=True on a temporal problem: silent -- this is where
            # the flag actually does something.
            search = params_cls(
                weak_equality=True, compression_safe_actions=False, **extra_kwargs
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with OneshotPlanner(name="tamerlite", params={"search": search}) as p:
                    res = p.solve(temporal, timeout=None)
                    assert res.status == ResultStatus.SOLVED_SATISFICING
            messages = [str(w.message) for w in caught]
            assert not any("weak_equality" in m for m in messages)


def test_temporal_no_start_event():
    """Every durative action must own an event at its start timepoint.

    The search opens an action when its first event fires and reads the
    duration bounds from that state, so an action whose first event sits
    elsewhere -- `finish`, which only has an `at end` condition/effect, or
    the degenerate `noop`, which has no conditions and no effects at all --
    would be sized from the wrong state. `finish`'s duration reads a fluent
    that `setup` overwrites at its end, so an encoding that loses the start
    event emits a 10-long `finish` that the validator rejects.
    """
    problem = problems_generator.get_problem_temporal_no_start_event()

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.encoder import Encoder

        lifted_problem, ground_problem, map_back_action_instance = (
            testing_utils.compile_problem(problem)
        )
        encoder = Encoder(
            ground_problem,
            lifted_problem,
            map_back_action_instance,
            symmetry_breaking=False,
            compression_safe_actions=False,
            relevance_analysis=False,
        )
        for name in ["noop", "setup", "finish"]:
            events = encoder.events[encoder.action_by_name[name]]
            assert events, f"{name} has no events"
            timing, _ = events[0]
            assert timing.is_from_start() and timing.delay == 0, (
                f"{name}'s first event is not at the start timepoint"
            )

        noop = encoder.action_by_name["noop"]
        assert noop in encoder.applicable_actions

        ss: SearchSpaceABC = encoder.search_space
        init_state = ss.initial_state()
        assert init_state is not None
        succ_state = ss.get_successor_state(init_state, noop)
        assert succ_state is not None

        scheduled = ss.build_plan([noop])
        assert len(scheduled) == 1
        start, scheduled_action, duration = scheduled[0]
        # `scheduled_action` is reconstructed by `build_plan`, so it may not
        # be `noop` itself -- but both backends' `Action` hash/eq by value,
        # so this is a real equality check, not merely an index comparison.
        assert scheduled_action == noop
        assert start == 0
        assert duration == Fraction(2)

        # Opening `finish` after `setup`'s end event reads `d == 10`, so the
        # scheduler must keep it there: the duration fluents are read at the
        # start event, which makes it mutex with the event writing them.
        setup = encoder.action_by_name["setup"]
        finish = encoder.action_by_name["finish"]
        scheduled = ss.build_plan([setup, setup, finish, finish])
        by_idx = {a.idx: (start, duration) for start, a, duration in scheduled}
        assert by_idx[setup.idx] == (Fraction(0), Fraction(20))
        finish_start, finish_duration = by_idx[finish.idx]
        assert finish_duration == Fraction(10)
        assert finish_start is not None and finish_start > Fraction(20)

        with OneshotPlanner(name="tamerlite") as planner:
            planner: tamerlite.engine.TamerLite
            res: PlanGenerationResult = planner.solve(problem, timeout=None)
            assert res.status == ResultStatus.SOLVED_SATISFICING

            with PlanValidator(problem_kind=problem.kind) as v:
                assert v.validate(problem, res.plan)

            assert isinstance(res.plan, TimeTriggeredPlan)


def test_applicable_actions_quantified_precondition():
    """The applicability filter in `Encoder._build_events` must remove
    quantifiers before simplifying, not simplify the raw precondition.

    `unified_planning`'s `Simplifier` can never fold a surviving quantified
    variable to a bool constant (`walk_exists`/`walk_forall` just rebuild the
    quantifier), so simplifying a quantified precondition without first
    removing quantifiers can never detect it as statically false -- even
    though the very same expression, once quantifiers are removed, *does*
    collapse to `false` (and is exactly what the converted event condition
    ends up being).

    `get_problem_quantified_false_precondition`'s `connected` chain
    (`l1 -> l2 -> l3 -> l4`) gives `move_via` a real midpoint for exactly two
    of its 12 groundings -- `(l1, l3)` via `l2`, and `(l2, l4)` via `l3` --
    so only those two may end up in `applicable_actions`; the other 10's
    `Exists` has no satisfying midpoint and reduces to `false` once
    quantifiers are removed.
    """
    problem = problems_generator.get_problem_quantified_false_precondition()
    applicable_names = {"move_via_l1_l3", "move_via_l2_l4"}

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.encoder import Encoder

        lifted_problem, ground_problem, map_back_action_instance = (
            testing_utils.compile_problem(problem)
        )
        assert {a.name for a in ground_problem.actions} == applicable_names | {
            "move_via_l1_l2",
            "move_via_l1_l4",
            "move_via_l2_l1",
            "move_via_l2_l3",
            "move_via_l3_l1",
            "move_via_l3_l2",
            "move_via_l3_l4",
            "move_via_l4_l1",
            "move_via_l4_l2",
            "move_via_l4_l3",
        }

        encoder = Encoder(
            ground_problem,
            lifted_problem,
            map_back_action_instance,
            symmetry_breaking=False,
            compression_safe_actions=False,
            relevance_analysis=False,
        )

        applicable = {encoder.get_action_name(a) for a in encoder.applicable_actions}
        assert applicable == applicable_names


def test_temporal_condition_before_start_is_rejected():
    """An event the ICE fold maps before the action's own start would sort
    ahead of the start event and defeat the invariant that event 0 is the
    start, so the encoder must reject the action instead of encoding it.
    """
    problem = problems_generator.get_problem_temporal_condition_before_start()
    lifted_problem, ground_problem, map_back_action_instance = (
        testing_utils.compile_problem(problem)
    )

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.encoder import Encoder

        with pytest.raises(
            unified_planning.exceptions.UPUnsupportedProblemTypeError,
            match="before the start of a durative action",
        ):
            Encoder(
                ground_problem,
                lifted_problem,
                map_back_action_instance,
                symmetry_breaking=False,
                compression_safe_actions=False,
                relevance_analysis=False,
            )


@pytest.mark.parametrize("disable_rustamer", [True, False])
@pytest.mark.parametrize("heuristic", HEURISTICS)
def test_timed_effects_goal_undone_after_last_action(disable_rustamer, heuristic):
    """UP checks the goal only after every timed effect has fired, including
    the ones after the last action, so a goal that a late timed effect undoes
    for good is unreachable."""
    reload_tamerlite(disable_rustamer)
    problem = problems_generator.get_problem_timed_effects_goal_undone()
    search = tamerlite.SearchParams(heuristic=heuristic)
    with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
        res = planner.solve(problem, timeout=60)
    assert res.status == ResultStatus.UNSOLVABLE_INCOMPLETELY


@pytest.mark.parametrize("disable_rustamer", [True, False])
def test_timed_effects_are_not_replayed_by_heuristics(disable_rustamer):
    """Once every timed effect has fired, the relaxation must not fire them
    again. In `timed_effects_window`, letting the dock open and close without
    delivering anything is a dead end, which a relaxation that could reopen
    the dock would miss."""
    reload_tamerlite(disable_rustamer)
    from tamerlite.core import HFF, HAdd, HMax, HMaxExplicit
    from tamerlite.encoder import Encoder

    problem = problems_generator.get_problem_timed_effects_window()
    lifted_problem, ground_problem, map_back_action_instance = (
        testing_utils.compile_problem(problem)
    )
    encoder = Encoder(
        ground_problem,
        lifted_problem,
        map_back_action_instance,
        symmetry_breaking=False,
        compression_safe_actions=False,
        relevance_analysis=False,
    )
    ss = encoder.search_space
    timed_action = encoder.timed_action
    assert timed_action is not None

    init_state = ss.initial_state()
    assert init_state is not None
    state = init_state
    while timed_action in state.todo:
        succ_state = ss.get_successor_state(state, timed_action)
        assert succ_state is not None
        state = succ_state
    # Its events have all fired, and it can't be opened again.
    assert ss.get_successor_state(state, timed_action) is None

    assert encoder.goal is not None
    heuristic_classes: list[Callable[..., Heuristic]] = [HFF, HAdd, HMax, HMaxExplicit]
    for heuristic_class in heuristic_classes:
        heuristic: Heuristic = heuristic_class(
            encoder.actions,
            encoder.fluent_domains,
            encoder.events,
            encoder.goal,
            internal_caching=False,
            cache_value_in_state=False,
            inadmissible_numeric_heuristic_variant=False,
            timed_action=timed_action,
        )
        assert heuristic.eval(init_state, ss) is not None
        assert heuristic.eval(state, ss) is None


def test_timed_effects_disable_compression_safe_actions():
    """A compressed action runs from start to end with nothing in between,
    so it could not straddle a timed effect: timed effects turn compression
    off even for actions that are otherwise compression-safe."""
    problem = problems_generator.get_problem_temporal_flight()
    timed_problem = problem.clone()
    connected = timed_problem.fluent("connected")
    A = timed_problem.object("A")
    B = timed_problem.object("B")
    timed_problem.add_timed_effect(GlobalStartTiming(100), connected(A, B), False)

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.encoder import Encoder

        compression_safe = []
        for p in [problem, timed_problem]:
            lifted_problem, ground_problem, map_back_action_instance = (
                testing_utils.compile_problem(p)
            )
            encoder = Encoder(
                ground_problem,
                lifted_problem,
                map_back_action_instance,
                symmetry_breaking=False,
                compression_safe_actions=True,
                relevance_analysis=False,
            )
            compression_safe.append(encoder.is_any_action_compression_safe())
        assert compression_safe == [True, False]


def test_conditional_timed_effects_are_not_supported():
    problem = problems_generator.get_problem_timed_effects_at_zero()
    assert tamerlite.engine.TamerLite.supports(problem.kind)
    ready = problem.fluent("ready")
    bought = problem.fluent("bought")
    problem.add_timed_effect(GlobalStartTiming(1), ready, False, condition=bought)
    assert not tamerlite.engine.TamerLite.supports(problem.kind)


@pytest.mark.parametrize("disable_rustamer", [True, False])
@pytest.mark.parametrize("heuristic", HEURISTICS)
@pytest.mark.parametrize(
    "problem_factory, expected_status",
    [
        (
            problems_generator.get_problem_timed_goal_at_start_unsatisfied,
            ResultStatus.UNSOLVABLE_PROVEN,
        ),
        (
            problems_generator.get_problem_timed_goal_window_too_early,
            ResultStatus.UNSOLVABLE_INCOMPLETELY,
        ),
        (
            partial(
                problems_generator.get_problem_timed_effects_undefined_initial_value,
                measurable=False,
            ),
            ResultStatus.UNSOLVABLE_INCOMPLETELY,
        ),
        (
            partial(
                problems_generator.get_problem_timed_division_by_zero, at_zero=True
            ),
            ResultStatus.UNSOLVABLE_PROVEN,
        ),
    ],
    ids=[
        "at_start_unsatisfied",
        "window_too_early",
        "undefined_unmeasurable",
        "at_start_undefined",
    ],
)
def test_timed_goals_unsatisfiable(
    disable_rustamer, heuristic, problem_factory, expected_status
):
    """Timed goals that no plan can satisfy: one checked at time 0 against an
    initial state that falsifies it (no valid initial state, with a single-event
    timed action, so proven unsolvable), a window opening before the goal can
    possibly hold, the timed goal `UndefinedInitialNumericRemover` adds for
    a fluent that never gets a value, and one checked at time 0 that is
    undefined there (see `evaluate_defined`), so doesn't hold either."""
    reload_tamerlite(disable_rustamer)
    problem = problem_factory()
    assert tamerlite.engine.TamerLite.supports(problem.kind)
    search = tamerlite.SearchParams(heuristic=heuristic)
    with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
        res = planner.solve(problem, timeout=60)
    assert res.status == expected_status


@pytest.mark.parametrize("disable_rustamer", [True, False])
def test_no_initial_state_when_a_goal_at_time_0_fails(disable_rustamer):
    """A timed goal checked at time 0 that the initial state falsifies leaves
    no valid initial state: `initial_state` returns `None`, and the planner
    proves the problem unsolvable without expanding anything."""
    reload_tamerlite(disable_rustamer)
    from tamerlite.encoder import Encoder

    problem = problems_generator.get_problem_timed_goal_at_start_unsatisfied()
    lifted_problem, ground_problem, map_back_action_instance = (
        testing_utils.compile_problem(problem)
    )
    encoder = Encoder(
        ground_problem,
        lifted_problem,
        map_back_action_instance,
        symmetry_breaking=False,
        compression_safe_actions=False,
        relevance_analysis=False,
    )
    assert encoder.search_space.initial_state() is None

    with OneshotPlanner(name="tamerlite") as planner:
        res = planner.solve(problem, timeout=60)
    assert res.status == ResultStatus.UNSOLVABLE_PROVEN
    assert res.metrics["expanded_states"] == "0"


@pytest.mark.parametrize("disable_rustamer", [True, False])
@pytest.mark.parametrize("search_kind", ["wastar", "ehc"])
def test_timed_effects_makespan_proven_optimal(disable_rustamer, search_kind):
    """Every plan of this problem ends at the last timed effect, so the
    anytime improvement step's deadline leaves no valid initial state: that
    proves the first plan optimal, even with an incomplete search."""
    reload_tamerlite(disable_rustamer)
    problem = problems_generator.get_problem_timed_effects_window_minimize_makespan()
    search = tamerlite.SearchParams(search=search_kind)
    with AnytimePlanner(name="tamerlite", params={"search": search}) as planner:
        results = list(planner.get_solutions(problem, timeout=60))
    assert results[-1].status == ResultStatus.SOLVED_OPTIMALLY
    assert results[-1].plan is not None


def _assert_unsupported_on_both_backends(
    problem: Problem, match: str, anytime_only: bool = False
) -> None:
    """Solves `problem` on both backends, oneshot (unless `anytime_only`) and
    anytime, and asserts each reports `UNSUPPORTED_PROBLEM` with a log message
    matching `match` instead of raising, releasing the interpreted-function
    scope it entered."""
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        search = tamerlite.SearchParams(search="gbfs", heuristic="blind")
        live_scopes = tamerlite.converter._live_if_scopes
        results: list[PlanGenerationResult] = []
        if not anytime_only:
            with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
                results.append(planner.solve(problem, timeout=None))
        with AnytimePlanner(name="tamerlite", params={"search": search}) as planner:
            anytime_results = list(planner.get_solutions(problem, timeout=None))
        assert len(anytime_results) == 1
        results.extend(anytime_results)
        for res in results:
            assert res.status == ResultStatus.UNSUPPORTED_PROBLEM
            assert res.plan is None
            assert [m.message for m in res.log_messages or []]
            assert all(re.search(match, m.message) for m in res.log_messages or [])
        assert tamerlite.converter._live_if_scopes == live_scopes


@pytest.mark.parametrize(
    "make_problem, match, anytime_only",
    [
        pytest.param(
            problems_generator.get_problem_multiple_bool_assignments,
            "multiple non-constant boolean assignment",
            False,
            id="multiple_bool_assignments",
        ),
        pytest.param(
            problems_generator.get_problem_ice_from_start_and_end,
            "ICE from start and from end",
            False,
            id="ice_from_start_and_end",
        ),
        pytest.param(
            partial(problems_generator.get_problem_ice_fold_conflict, False),
            "different assignment effects on the same fluent",
            False,
            id="ice_fold_two_assignments",
        ),
        pytest.param(
            partial(problems_generator.get_problem_ice_fold_conflict, True),
            "increase/decrease and assignment effects on the same fluent",
            False,
            id="ice_fold_increase_and_assignment",
        ),
        pytest.param(
            problems_generator.get_problem_temporal_condition_before_start,
            "before the start of a durative action",
            False,
            id="condition_before_start",
        ),
        pytest.param(
            problems_generator.get_problem_multiple_quality_metrics,
            "multiple quality metrics",
            True,
            id="multiple_quality_metrics",
        ),
        pytest.param(
            problems_generator.get_problem_plan_length_with_durative_actions,
            "plan length metric only with instantaneous actions",
            True,
            id="plan_length_with_durative_actions",
        ),
        pytest.param(
            problems_generator.get_problem_classical_makespan,
            "makespan metric only on temporal problems",
            True,
            id="classical_makespan",
        ),
    ],
)
def test_unsupported_problem_status(
    make_problem: Callable[[], Problem], match: str, anytime_only: bool
):
    """A problem `supports` accepts but whose features TamerLite can't
    handle is reported as `UNSUPPORTED_PROBLEM` rather than raised. The
    metric cases are anytime-only: a oneshot solve ignores the metrics."""
    _assert_unsupported_on_both_backends(make_problem(), match, anytime_only)


def test_unsupported_timed_goal_starting_at_the_end_status():
    """The encoder's timed-goal rejection reaches the caller as
    `UNSUPPORTED_PROBLEM` too."""
    problem = problems_generator.get_problem_timed_goal_point()
    problem.add_timed_goal(GlobalEndTiming(), problem.fluent("shipped"))
    _assert_unsupported_on_both_backends(problem, "starting at the end of the plan")


@pytest.mark.parametrize(
    "make_params, match",
    [
        pytest.param(
            lambda: tamerlite.SearchParams(search="nope"),
            "Unknown search 'nope'",
            id="search",
        ),
        pytest.param(
            lambda: tamerlite.SearchParams(heuristic="nope"),
            "Unknown heuristic 'nope'",
            id="heuristic",
        ),
        pytest.param(
            lambda: tamerlite.MultiqueueParams(
                queues=[
                    tamerlite.HeuristicParams(heuristic="hff"),
                    tamerlite.HeuristicParams(heuristic="nope"),
                ]
            ),
            "Unknown heuristic 'nope'",
            id="multiqueue_heuristic",
        ),
    ],
)
def test_unknown_names_are_usage_errors(make_params: Callable[[], Any], match: str):
    """An unknown search or heuristic name is a usage error, raised when the
    planner is built rather than after encoding a problem. The params are
    built inside the test: another test may have reloaded `tamerlite`."""
    with pytest.raises(unified_planning.exceptions.UPUsageError, match=match):
        tamerlite.engine.TamerLite(search=make_params())


def test_custom_heuristic_without_callable_is_a_usage_error():
    """`heuristic="custom"` without a callable passed to `solve` is a usage
    error, on both backends."""
    problem = problems_generator.get_problem_multiple_quality_metrics()
    problem.clear_quality_metrics()
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        search = tamerlite.SearchParams(heuristic="custom")
        with (
            OneshotPlanner(name="tamerlite", params={"search": search}) as planner,
            pytest.raises(
                unified_planning.exceptions.UPUsageError,
                match="needs a heuristic callable",
            ),
        ):
            planner.solve(problem, timeout=None)


@pytest.mark.parametrize("value", [-1.0, float("nan")])
def test_novbfs_negative_custom_heuristic_is_a_value_error(value: float):
    """novbfs partitions on `floor(h)`, so a custom heuristic returning a
    negative value (or NaN) is the caller's error: a `ValueError` on both
    backends, not an internal assertion or a Rust panic."""
    problem = problems_generator.get_problem_multiple_quality_metrics()
    problem.clear_quality_metrics()
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        search = tamerlite.SearchParams(search="novbfs_hg")
        with (
            OneshotPlanner(name="tamerlite", params={"search": search}) as planner,
            pytest.raises(ValueError, match="must never return a negative value"),
        ):
            planner.solve(problem, heuristic=lambda _: value, timeout=None)


def _encode_on_both_backends(
    problem: Problem,
    raises: type[Exception] | None = None,
    match: str | None = None,
) -> list[Encoder]:
    """Encodes `problem` on both backends; with `raises`, asserts that the
    encoder raises it, with a message matching `match`. Returns the encoders
    built."""
    lifted_problem, ground_problem, map_back_action_instance = (
        testing_utils.compile_problem(problem)
    )
    encoders = []
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.encoder import Encoder

        with (
            pytest.raises(raises, match=match)
            if raises is not None
            else contextlib.nullcontext()
        ):
            encoders.append(
                Encoder(
                    ground_problem,
                    lifted_problem,
                    map_back_action_instance,
                    symmetry_breaking=False,
                    compression_safe_actions=False,
                    relevance_analysis=False,
                )
            )
    return encoders


def test_timed_goals_starting_at_the_end_are_rejected():
    """A timed goal whose interval starts at the end of the plan is not
    supported (UP's own validator can't check one either): it is just a
    goal."""
    problem = problems_generator.get_problem_timed_goal_point()
    problem.add_timed_goal(GlobalEndTiming(), problem.fluent("shipped"))
    _encode_on_both_backends(
        problem,
        unified_planning.exceptions.UPUnsupportedProblemTypeError,
        "starting at the end of the plan",
    )


@pytest.mark.parametrize(
    "interval, raises, match",
    [
        pytest.param(
            OpenTimeInterval(GlobalStartTiming(3), GlobalStartTiming(3)),
            unified_planning.exceptions.UPProblemDefinitionError,
            "is empty",
            id="empty_open",
        ),
        pytest.param(
            LeftOpenTimeInterval(GlobalStartTiming(3), GlobalStartTiming(3)),
            unified_planning.exceptions.UPProblemDefinitionError,
            "is empty",
            id="empty_left_open",
        ),
        pytest.param(
            RightOpenTimeInterval(GlobalStartTiming(3), GlobalStartTiming(3)),
            unified_planning.exceptions.UPProblemDefinitionError,
            "is empty",
            id="empty_right_open",
        ),
        pytest.param(
            ClosedTimeInterval(GlobalStartTiming(5), GlobalStartTiming(3)),
            unified_planning.exceptions.UPProblemDefinitionError,
            "is empty",
            id="reversed",
        ),
    ],
)
def test_timed_goals_with_invalid_intervals_are_rejected(interval, raises, match):
    """An empty timed-goal interval -- `(t, t)`, `(t, t]`, `[t, t)` or one
    ending before it starts -- is a malformed problem: the encoder rejects it
    instead of encoding a point goal."""
    problem = problems_generator.get_problem_timed_goal_point()
    problem.add_timed_goal(interval, problem.fluent("shipped"))
    _encode_on_both_backends(problem, raises, match)


@pytest.mark.parametrize(
    "time",
    [Fraction(1, 200), 5 + Fraction(1, 200)],
    ids=["near_zero", "near_another"],
)
def test_timed_events_closer_than_epsilon_are_rejected(time):
    """The search keeps the timed action's events at least `epsilon` apart,
    so two timed instants closer than that (or one closer than that to time
    0) are rejected rather than leaving the problem unsolvable -- and accepted
    once `Problem.epsilon` is smaller than their gap."""
    problem = problems_generator.get_problem_timed_effects_window()
    problem.add_timed_effect(
        GlobalStartTiming(time), problem.fluent("crane_free"), True
    )
    _encode_on_both_backends(
        problem,
        unified_planning.exceptions.UPUnsupportedProblemTypeError,
        "closer than epsilon",
    )
    problem.epsilon = Fraction(1, 1000)
    _encode_on_both_backends(problem)


@pytest.mark.parametrize(
    "interval, empty",
    [
        pytest.param(OpenTimeInterval(StartTiming(2), StartTiming(2)), True, id="open"),
        pytest.param(
            LeftOpenTimeInterval(StartTiming(2), StartTiming(2)), True, id="left_open"
        ),
        pytest.param(
            RightOpenTimeInterval(EndTiming() - 2, EndTiming() - 2),
            True,
            id="right_open_from_end",
        ),
        pytest.param(
            ClosedTimeInterval(StartTiming(5), StartTiming(3)), True, id="reversed"
        ),
        pytest.param(
            ClosedTimeInterval(EndTiming() - 1, EndTiming() - 3),
            True,
            id="reversed_from_end",
        ),
        pytest.param(
            ClosedTimeInterval(StartTiming(2), StartTiming(2)), False, id="point"
        ),
        pytest.param(
            OpenTimeInterval(StartTiming(), EndTiming()), False, id="over_all"
        ),
        pytest.param(
            ClosedTimeInterval(StartTiming(5), EndTiming() - 3),
            False,
            id="mixed_bounds",
        ),
    ],
)
def test_empty_durative_condition_intervals_are_dropped(interval, empty):
    """A durative action's condition over an empty interval -- both bounds
    from the start, or both from the end, with `upper < lower` or equal
    bounds and an open side -- constrains no time point, so it holds
    vacuously and is dropped, instead of being encoded as a point condition:
    with `ready` false, `act` is still applicable. `[t, t]` is a point
    condition, and an interval with one bound from each end can't be decided
    without the duration, so both are kept and leave the problem
    unsolvable."""
    problem = problems_generator.get_problem_durative_condition(interval)
    problem.set_initial_value(problem.fluent("ready"), False)
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        with OneshotPlanner(name="tamerlite") as planner:
            res: PlanGenerationResult = planner.solve(problem, timeout=None)
        assert (res.plan is not None) == empty


_EPS = Fraction(1, 100)


@pytest.mark.parametrize(
    "start_delays, end_delays, lower, upper, right_open, dropped",
    [
        pytest.param([0], [0], _EPS / 2, _EPS / 2, False, True, id="short_fixed"),
        pytest.param([0], [0], 0, _EPS / 2, False, True, id="short_interval"),
        pytest.param([0], [0], 0, _EPS, True, True, id="right_open_at_epsilon"),
        pytest.param([0, _EPS / 2], [], 1, 1, False, True, id="close_from_start"),
        pytest.param([0], [_EPS / 2, 0], 10, 10, False, True, id="close_from_end"),
        pytest.param([0], [0], 0, _EPS, False, False, id="closed_at_epsilon"),
        pytest.param([0], [0], 0, 10, False, False, id="long_interval"),
        pytest.param([0], [], _EPS / 2, _EPS / 2, False, False, id="no_end_event"),
        pytest.param([0], [0], None, None, False, False, id="non_constant"),
    ],
)
def test_durative_events_closer_than_epsilon_are_dropped(
    start_delays, end_delays, lower, upper, right_open, dropped
):
    """The search keeps a durative action's events at least `epsilon` apart,
    so an action whose events can't be, for any duration it allows, could
    never be applied: the encoder leaves it out of the applicable actions,
    with a warning naming it, instead of keeping it silently. The problem
    isn't rejected, since the plan may not need such an action. A duration
    that isn't constant can't be checked."""
    problem = problems_generator.get_problem_durative_event_gaps(
        start_delays, end_delays, lower, upper, right_open
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        encoders = _encode_on_both_backends(problem)
    messages = [str(w.message) for w in caught if "never be applied" in str(w.message)]
    assert len(messages) == (2 if dropped else 0)
    assert all("`act`" in m for m in messages)
    for encoder in encoders:
        names = {
            encoder.get_action_name(a)
            for a in encoder.applicable_actions
            if a != encoder.timed_action
        }
        assert ("act" not in names) == dropped


def test_symmetry_breaking_object_valued_fluents():
    """
    Symmetry breaking must not conflate two objects that are only distinguished by
    appearing as the *value* of an object-valued fluent (as opposed to a fluent
    argument), whether in the initial state (explicit or default) or in the goal.
    """

    problems = [
        problems_generator.get_problem_object_value_symmetry_initial(),
        problems_generator.get_problem_object_value_symmetry_goal(),
    ]
    for problem in problems:
        for disable_rustamer in [True, False]:
            reload_tamerlite(disable_rustamer)

            for symmetry_breaking in [True, False]:
                search = tamerlite.SearchParams(
                    search="wastar",
                    heuristic="hadd",
                    symmetry_breaking=symmetry_breaking,
                    compression_safe_actions=False,
                )
                with OneshotPlanner(
                    name="tamerlite", params={"search": search}
                ) as planner:
                    planner: tamerlite.engine.TamerLite
                    res: PlanGenerationResult = planner.solve(problem, timeout=None)
                    assert res.status == ResultStatus.SOLVED_SATISFICING
                    with PlanValidator(problem_kind=problem.kind) as v:
                        assert v.validate(problem, res.plan)


def test_symmetry_breaking_retains_legitimate_symmetry():
    """
    Complement to `test_symmetry_breaking_object_valued_fluents`: objects that
    are genuinely symmetric via an object-valued fluent (swapping them
    preserves the initial state) must still be grouped together.
    """

    problem = problems_generator.get_problem_object_value_symmetry_retained()
    assert {"a", "b"} in _equivalence_groups(problem)


def test_symmetry_breaking_default_value_objects():
    """
    An object used as a fluent's *default* value is not automatically
    non-equivalent to everything else: if every other grounding of that
    fluent is consistent with the swap, the objects are still symmetric
    (e.g. with only two objects of that type, `f` defaulting to `o1` and
    `f(o2)` explicitly set to `o2` is a genuine symmetry). But a default that
    is also shared by some *other*, unrelated object's grounding does break
    the symmetry (a third object silently falling through to the same
    default is enough to distinguish the pair).
    """

    problem = problems_generator.get_problem_default_value_object_symmetry()
    assert {"o1", "o2"} in _equivalence_groups(problem)

    asymmetric_problem = problems_generator.get_problem_default_value_object_asymmetry()
    assert _equivalence_groups(asymmetric_problem) == [{"x"}, {"y"}, {"z"}]


def test_symmetry_breaking_goal_taint_is_per_object():
    """
    A goal conjunct that tells two objects apart must only keep those two
    apart, not every object in the problem: the swap test only looks at the
    conjuncts that mention the swapped objects. This is what makes symmetry
    breaking still useful when the goal contains e.g. an injected
    quality-bound literal that doesn't mention the objects being compared, as
    happens on every re-solve of TamerLite's anytime loop (e.g.
    LT(plan_length, v) for the auto-added MinimizeSequentialPlanLength
    metric).
    """

    # Or(f(p1), g(p4)) swapped is not a goal conjunct, so p1 and p4 (and any
    # other object swapped with one of them) stay apart, but p2/p3, which only
    # appear in h(p2)/h(p3), remain genuinely symmetric.
    groups = _equivalence_groups(problems_generator.get_problem_goal_taint_partial())
    assert {"p2", "p3"} in groups
    assert {"p1"} in groups
    assert {"p4"} in groups

    # Equals(fl(a), fr(b)) is compared as a whole: swapped, it becomes
    # Equals(fl(b), fr(a)), which is not a goal conjunct, so a and b stay
    # apart. (It only requires the two values to match, e.g. both zero; it
    # does not require either to hold any specific value on its own.)
    groups = _equivalence_groups(
        problems_generator.get_problem_goal_taint_equals_fluent_fluent()
    )
    assert groups == [{"a"}, {"b"}]

    # End-to-end regression: TamerLite's anytime loop injects a quality-bound
    # literal into the goal on every re-solve after the first. Verify the
    # equivalence classes for genuinely symmetric objects survive across a
    # real anytime re-solve.
    orig_compute_equivalent_objects = (
        tamerlite.encoder.Encoder._compute_equivalent_objects
    )
    observed_groups: list[list[set[str]]] = []

    def instrumented(self):
        result = orig_compute_equivalent_objects(self)
        observed_groups.append([{obj.name for obj in group} for group in result])
        return result

    tamerlite.encoder.Encoder._compute_equivalent_objects = (  # type: ignore[method-assign]
        instrumented
    )
    try:
        anytime_problem = problems_generator.get_problem_anytime_symmetric_delivery()
        search = tamerlite.SearchParams(
            search="wastar",
            heuristic="hadd",
            symmetry_breaking=True,
            compression_safe_actions=False,
        )
        planner = tamerlite.engine.TamerLite(search)
        for i, _ in enumerate(planner.get_solutions(anytime_problem, timeout=None)):
            if i >= 1:
                break
    finally:
        tamerlite.encoder.Encoder._compute_equivalent_objects = (  # type: ignore[method-assign]
            orig_compute_equivalent_objects
        )

    assert len(observed_groups) >= 2
    for pkg_groups in observed_groups[:2]:
        assert {"p1", "p2", "p3"} in pkg_groups


def test_symmetry_breaking_goal_non_object_arguments():
    """
    Goal fluents are compared on all their arguments, not just the objects:
    `o1` and `o2` below have goals that differ only in an int argument of `f`,
    so they are not interchangeable, and treating them as such makes the
    first-use ordering prune the only plans (which must use `o2` first).
    The same goals without the extra `f(o2, 2)` keep the symmetry.
    """

    asymmetric = problems_generator.get_problem_goal_int_argument(symmetric=False)
    assert tamerlite.engine.TamerLite.supports(asymmetric.kind)
    assert _equivalence_groups(asymmetric) == [{"o1"}, {"o2"}]
    assert {"o1", "o2"} in _equivalence_groups(
        problems_generator.get_problem_goal_int_argument(symmetric=True)
    )

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)

        for symmetry_breaking in [True, False]:
            search = tamerlite.SearchParams(
                search="wastar",
                heuristic="hadd",
                symmetry_breaking=symmetry_breaking,
                compression_safe_actions=False,
            )
            with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
                res: PlanGenerationResult = planner.solve(asymmetric, timeout=None)
                assert res.status == ResultStatus.SOLVED_SATISFICING
                with PlanValidator(problem_kind=asymmetric.kind) as v:
                    assert v.validate(asymmetric, res.plan)


def test_symmetry_breaking_general_goal_shapes():
    """
    The goal is checked by applying the swap to each conjunct, whatever its
    shape: numeric comparisons, disjunctions and sums keep two objects
    interchangeable when swapping them leaves the set of conjuncts unchanged,
    up to the order of commutative arguments (`fuel(t1) + fuel(t2)` becomes
    `fuel(t2) + fuel(t1)`). Goals that tell the objects apart still do.
    """

    symmetric = [
        (problems_generator.get_problem_goal_numeric_symmetry(), {"t1", "t2", "t3"}),
        (problems_generator.get_problem_goal_commutative_sum_symmetry(), {"t1", "t2"}),
        (problems_generator.get_problem_goal_disjunction_symmetry(), {"t1", "t2"}),
    ]
    for problem, expected in symmetric:
        assert expected in _equivalence_groups(problem), problem.name
    assert _equivalence_groups(
        problems_generator.get_problem_goal_numeric_asymmetry()
    ) == [{"t1"}, {"t2"}]

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        search = tamerlite.SearchParams(
            search="wastar",
            heuristic="hadd",
            symmetry_breaking=True,
            compression_safe_actions=False,
        )
        for problem, _ in symmetric:
            with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
                res: PlanGenerationResult = planner.solve(problem, timeout=None)
                assert res.status == ResultStatus.SOLVED_SATISFICING, problem.name
                with PlanValidator(problem_kind=problem.kind) as v:
                    assert v.validate(problem, res.plan), problem.name


def test_symmetry_breaking_repeated_goal_conjuncts():
    """
    A goal condition stated twice, identically or with commutative arguments
    reordered, counts once: `t1` and `t2` stay interchangeable.
    """

    for reordered in [False, True]:
        problem = problems_generator.get_problem_goal_repeated_conjunct_symmetry(
            reordered
        )
        assert {"t1", "t2"} in _equivalence_groups(problem), problem.name


def test_symmetry_breaking_compression_safe_prunes_witness_fluent():
    """
    Regression test for a real-world solve regression on Driverlog pfile1
    (`problems_generator.get_problem_driverlog_pfile1`): with
    `symmetry_breaking=True` and `compression_safe_actions=True` together,
    `TamerLite._solve_ground_problem` builds a second `Encoder` over the
    problem after `TimedToSequential` has compiled it -- and that compiler
    prunes any fluent left unreferenced by the compiled (instantaneous)
    actions. `path`/`link` are static, so grounding already simplified their
    conditions away everywhere they held, leaving them unreferenced and
    therefore pruned -- taking with them the only facts that distinguish the
    connector locations `p1-0` and `p1-2` (each is only linked to a
    different pair of the problem's hub locations). `_are_equivalent_objects`
    only ever inspects goal + initial state, so with those facts gone it
    wrongly judged the two locations interchangeable; the resulting
    ordering constraint then required an action on `p1-0` before any action
    on `p1-2`, deadlocking every driver at its start location and making a
    solvable problem report UNSOLVABLE.

    First reproduces the bug directly (bypassing the fix) by handing
    `_are_equivalent_objects` the pruned problem's own initial state instead
    of `self._lifted_problem`'s, confirming this fixture actually exercises
    the failure. Then checks the equivalence classes `Encoder` computes as
    the engine really would, and finally solves end to end.
    """

    problem = problems_generator.get_problem_driverlog_pfile1()
    lifted_problem, ground_problem, map_back_action_instance = (
        testing_utils.compile_problem(problem)
    )

    t2s_compiler = TimedToSequential()
    t2s_compiler.skip_checks = True
    compilation_res = t2s_compiler.compile(ground_problem)
    ground_problem_actions = {a.name: a for a in ground_problem.actions}

    def t2s_map_back_action_instance(ai):
        action = ground_problem_actions.get(ai.action.name)
        if action is not None:
            return map_back_action_instance(action())
        return None

    compiled_problem = cast(Problem, compilation_res.problem)

    # Confirm the fixture reproduces the bug: an `Encoder` that reads the
    # *compiled* problem's own (pruned) initial state, as it did before the
    # fix, must wrongly merge p1-0/p1-2.
    orig_assignments_map = Encoder._compute_obj_to_assignments_map

    def pre_fix_assignments_map(assignments):
        return orig_assignments_map(compiled_problem.initial_values.items())

    Encoder._compute_obj_to_assignments_map = staticmethod(  # type: ignore[method-assign]
        pre_fix_assignments_map
    )
    try:
        pre_fix_encoder = Encoder(
            compiled_problem,
            lifted_problem,
            t2s_map_back_action_instance,
            symmetry_breaking=False,
            compression_safe_actions=False,
            relevance_analysis=False,
        )
        pre_fix_groups = [
            {obj.name for obj in group}
            for group in pre_fix_encoder._compute_equivalent_objects()
        ]
    finally:
        Encoder._compute_obj_to_assignments_map = staticmethod(  # type: ignore[method-assign]
            orig_assignments_map
        )
    assert {"p1-0", "p1-2"} in pre_fix_groups

    # With the fix, the same compiled problem's equivalence classes must
    # keep p1-0/p1-2 apart (package1/package2 are genuinely symmetric and
    # should still be merged).
    encoder = Encoder(
        compiled_problem,
        lifted_problem,
        t2s_map_back_action_instance,
        symmetry_breaking=False,
        compression_safe_actions=False,
        relevance_analysis=False,
    )
    groups = [
        {obj.name for obj in group} for group in encoder._compute_equivalent_objects()
    ]
    assert {"p1-0", "p1-2"} not in groups
    assert {"package1", "package2"} in groups

    # End to end: the exact parameter combination that used to report
    # UNSOLVABLE_INCOMPLETELY on this instance must solve.
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)

        search = tamerlite.SearchParams(
            search="wastar",
            heuristic="hff",
            weight=0.8,
            weak_equality=True,
            symmetry_breaking=True,
            compression_safe_actions=True,
        )
        with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
            planner: tamerlite.engine.TamerLite
            res: PlanGenerationResult = planner.solve(problem, timeout=None)
            assert res.status == ResultStatus.SOLVED_SATISFICING
            with PlanValidator(problem_kind=problem.kind) as v:
                assert v.validate(problem, res.plan)


# --- Interpreted-function tests --------------------------------------------


def test_interpreted_functions_supported_kind():
    """`_build_problems()` only picks up UP's IF example problems because
    `TamerLite.supported_kind()` declares all five IF feature flags -- pin
    that declaration directly instead of re-deriving it indirectly through
    which problems happen to get filtered in."""
    kind = tamerlite.engine.TamerLite.supported_kind()
    assert kind.has_interpreted_functions_in_conditions()
    assert kind.has_interpreted_functions_in_boolean_assignments()
    assert kind.has_interpreted_functions_in_numeric_assignments()
    assert kind.has_interpreted_functions_in_object_assignments()
    assert kind.has_interpreted_functions_in_durations()


def test_converter_shares_interpreted_function_wrapper():
    """Two calls to the *same* interpreted function -- even with different
    argument expressions -- must share one wrapper callable, built once by
    `Converter._get_interpreted_function_wrapper` and reused for every
    occurrence."""

    reload_tamerlite(True)
    from tamerlite.converter import Converter
    from tamerlite.core.search_space import Fluent as TLFluent
    from tamerlite.core.search_space import (
        InterpretedFunctionNode,
        MultiSet,
        ObjectNode,
        State,
        evaluate,
    )
    from tamerlite.core.search_space import Object as TLObject

    Loc = UserType("Loc")
    l1 = Object("l1", Loc)
    l2 = Object("l2", Loc)

    def is_l1(loc):
        return loc == l1

    IF_is_l1 = InterpretedFunction("is_l1", BoolType(), OrderedDict(loc=Loc), is_l1)

    at1 = Fluent("at1", Loc)
    at2 = Fluent("at2", Loc)
    problem = Problem("shared_if")
    problem.add_fluent(at1)
    problem.add_fluent(at2)
    problem.add_object(l1)
    problem.add_object(l2)

    exp1 = IF_is_l1(at1())
    exp2 = IF_is_l1(at2())
    assert exp1 is not exp2

    converter = Converter(
        problem,
        fluent_ids={"at1": TLFluent(0), "at2": TLFluent(1)},
        object_ids={"l1": TLObject(0), "l2": TLObject(1)},
        objects_by_id=[l1, l2],
    )
    converted1 = converter.convert(exp1)
    converted2 = converter.convert(exp2)

    node1 = converted1[-1]
    node2 = converted2[-1]
    assert isinstance(node1, InterpretedFunctionNode)
    assert isinstance(node2, InterpretedFunctionNode)
    assert node1.function is node2.function

    state = State(
        [ObjectNode(TLObject(0)), ObjectNode(TLObject(1))], None, {}, MultiSet(), 0, []
    )
    assert evaluate(converted1, state) is True
    assert evaluate(converted2, state) is False


def test_converter_shares_if_cache_across_converters_with_different_object_tables():
    """`Converter._if_cache` -- unlike `_if_wrappers`, see
    `Converter._get_interpreted_function_wrapper`'s docstring -- is safe to
    share across Converters even when their object numbering differs: it's
    keyed by the already-unwrapped, table-agnostic real argument (an
    `Object`, never an internal id), and the id<->`Object` translation always
    runs against the *calling* Converter's own tables, never a stale one
    baked into a shared closure. The two Converters below deliberately
    number `l1`/`l2` oppositely to exercise exactly that."""

    reload_tamerlite(True)
    from tamerlite.converter import Converter
    from tamerlite.core.search_space import Fluent as TLFluent
    from tamerlite.core.search_space import MultiSet, ObjectNode, State, evaluate
    from tamerlite.core.search_space import Object as TLObject

    Loc = UserType("Loc")
    l1 = Object("l1", Loc)
    l2 = Object("l2", Loc)

    calls = []

    def is_l1(loc):
        calls.append(loc)
        return loc == l1

    IF_is_l1 = InterpretedFunction("is_l1", BoolType(), OrderedDict(loc=Loc), is_l1)

    at = Fluent("at", Loc)
    problem = Problem("shared_if_cache")
    problem.add_fluent(at)
    problem.add_object(l1)
    problem.add_object(l2)

    exp = IF_is_l1(at())

    if_cache: dict = {}
    converter_a = Converter(
        problem,
        fluent_ids={"at": TLFluent(0)},
        object_ids={"l1": TLObject(0), "l2": TLObject(1)},
        objects_by_id=[l1, l2],
        if_cache=if_cache,
    )
    converter_b = Converter(
        problem,
        fluent_ids={"at": TLFluent(0)},
        object_ids={"l1": TLObject(1), "l2": TLObject(0)},
        objects_by_id=[l2, l1],
        if_cache=if_cache,
    )

    converted_a = converter_a.convert(exp)
    converted_b = converter_b.convert(exp)

    # Same real object (l1), opposite internal ids under each converter.
    state_a_l1 = State(
        [ObjectNode(TLObject(0))], None, {}, MultiSet(), 0, []
    )  # a: 0 -> l1
    state_b_l1 = State(
        [ObjectNode(TLObject(1))], None, {}, MultiSet(), 0, []
    )  # b: 1 -> l1

    assert evaluate(converted_a, state_a_l1) is True
    assert evaluate(converted_b, state_b_l1) is True
    # The second call hit the cache populated by the first -- the real
    # callable ran exactly once, despite the two converters' opposite
    # numbering.
    assert calls == [l1]

    # A different real object (l2) must not collide with l1's cache entry.
    state_a_l2 = State(
        [ObjectNode(TLObject(1))], None, {}, MultiSet(), 0, []
    )  # a: 1 -> l2
    assert evaluate(converted_a, state_a_l2) is False
    assert calls == [l1, l2]


def test_interpreted_function_receives_real_argument_types():
    """The wrapped callable always receives real Python/`up.model` values --
    an `int`, a `Fraction`, a `bool`, and a real `up.model.Object` -- never an
    internal node (`FluentNode`, `ObjectNode`, ...), regardless of the
    argument's declared type. `test_converter_shares_interpreted_function_
    wrapper`/`..._if_cache_across_converters...` already exercise the object
    case implicitly (via `loc == l1`); this pins all four argument shapes at
    once and asserts their exact Python types, not just their values."""

    reload_tamerlite(True)
    from tamerlite.converter import Converter
    from tamerlite.core.search_space import Fluent as TLFluent
    from tamerlite.core.search_space import MultiSet, ObjectNode, State, evaluate
    from tamerlite.core.search_space import Object as TLObject

    Loc = UserType("Loc")
    l1 = Object("l1", Loc)

    received = {}

    def record(i, r, b, o):
        received["i"] = i
        received["r"] = r
        received["b"] = b
        received["o"] = o
        return True

    IF_record = InterpretedFunction(
        "record",
        BoolType(),
        OrderedDict(i=IntType(), r=RealType(), b=BoolType(), o=Loc),
        record,
    )

    fi = Fluent("fi", IntType())
    fr = Fluent("fr", RealType())
    fb = Fluent("fb", BoolType())
    fo = Fluent("fo", Loc)
    problem = Problem("if_arg_types")
    problem.add_fluent(fi)
    problem.add_fluent(fr)
    problem.add_fluent(fb)
    problem.add_fluent(fo)
    problem.add_object(l1)

    exp = IF_record(fi(), fr(), fb(), fo())
    converter = Converter(
        problem,
        fluent_ids={
            "fi": TLFluent(0),
            "fr": TLFluent(1),
            "fb": TLFluent(2),
            "fo": TLFluent(3),
        },
        object_ids={"l1": TLObject(0)},
        objects_by_id=[l1],
    )
    converted = converter.convert(exp)

    state = State(
        [3, Fraction(1, 2), True, ObjectNode(TLObject(0))],
        None,
        {},
        MultiSet(),
        0,
        [],
    )
    assert evaluate(converted, state) is True
    assert received["i"] == 3 and type(received["i"]) is int
    assert received["r"] == Fraction(1, 2) and isinstance(received["r"], Fraction)
    assert received["b"] is True
    assert received["o"] is l1


def test_interpreted_function_registry_reuses_func_id_for_shared_wrapper():
    """Rust registers each distinct wrapper callable once, deduped by
    `function.as_ptr()` (`crates/rustamer-base/src/interpreted_functions.rs::
    register_interpreted_function`), and only ever frees an entry once
    `tamerlite.converter.interpreted_function_scope`'s live-scope count
    returns to zero (none of this test's three `Encoder(...)` calls opens
    one, so nothing gets freed here) -- the registry's strong `Py<PyAny>`
    reference is exactly what keeps a still-registered pointer from being
    recycled and silently aliasing a different callable's `func_id`.
    Encoding the same problem twice (as TamerLite's anytime loop does on
    every re-solve) must therefore still evaluate correctly: the second
    `Encoder`'s IF nodes have to resolve through whichever `func_id` the
    registry assigns *this* time, not silently reuse a stale id from the
    first encoding.

    None of the three `Encoder(...)` calls below pass `if_wrappers`, so each
    gets a fresh, unshared dict and therefore a fresh `func_id` every time --
    the same behavior `TamerLite.engine.py` relies on across *unrelated*
    solves, as opposed to the shared-`if_wrappers` path it uses within one
    top-level solve."""

    reload_tamerlite(False)
    problem = problems_generator.get_problem_if_bool_condition()
    for _ in range(3):
        lifted_problem, ground_problem, map_back_action_instance = (
            testing_utils.compile_problem(problem)
        )
        encoder = Encoder(
            ground_problem,
            lifted_problem,
            map_back_action_instance,
            symmetry_breaking=False,
            compression_safe_actions=False,
            relevance_analysis=False,
        )
        ss: SearchSpaceABC = encoder.search_space
        state = ss.initial_state()
        assert state is not None
        # `f` reads `IF_int_to_int(ithree)`, evaluated once per encoding;
        # if a stale/aliased `func_id` were ever resolved this would raise
        # or evaluate against the wrong callable instead of quietly working.
        states = generate_states(ss, state, num_states=10)
        assert len(states) >= 1


def test_interpreted_function_unsupported_return_type_is_unsupported():
    """`Converter.walk_interpreted_function_exp`'s return-type dispatch
    (bool/int/real/user-type) has no reachable fifth case through the public
    `InterpretedFunction` API -- `InterpretedFunction.__init__` only asserts
    the type is registered with the environment, not that it's one of those
    four. Simulate an unsupported return type the same way: build a normal,
    validly-constructed `InterpretedFunction` and then swap its declared
    return type for UP's own `TIME` type, which none of the four
    `is_*_type()` checks recognize (a hand-rolled fake type won't survive
    UP's own type-checker, which needs the *full* `Type` interface -- `TIME`
    is a real, fully-formed one that just isn't bool/int/real/user).
    `counter` is written by `bump`, so it isn't static and UP's Grounder
    can't constant-fold `IF_broken(counter)` away before it ever reaches
    TamerLite (same reasoning as `test_interpreted_function_in_fluent_
    argument_is_unsupported`)."""
    from unified_planning.model.types import TIME

    counter = Fluent("counter", IntType())
    IF_broken = InterpretedFunction(
        "broken", IntType(), OrderedDict(x=IntType()), lambda x: x
    )
    IF_broken._return_type = TIME

    bump = InstantaneousAction("bump")
    bump.add_effect(counter, Plus(counter, 1))
    act = InstantaneousAction("act")
    act.add_precondition(GE(IF_broken(counter), 1))

    problem = Problem("if_unsupported_return_type")
    problem.add_fluent(counter)
    problem.add_action(bump)
    problem.add_action(act)
    problem.set_initial_value(counter, 1)
    problem.add_goal(GE(counter, 1))

    _assert_unsupported_on_both_backends(
        problem, "Unsupported interpreted function return type"
    )


def test_interpreted_function_bad_return_value_raises():
    """A callable declared to return an object but that actually returns
    something else (a user bug, not a modeling error) must fail loudly on
    both backends: the wrapper both backends share
    (`Converter._get_interpreted_function_wrapper`) checks the raw result is
    an object of the problem before wrapping it, and raises a `TypeError`
    naming the function otherwise. `counter` is written by `bump`, so it
    isn't static and UP's own Grounder/Simplifier can't constant-fold
    `IF_broken(counter)` away first -- without that, the bad return would
    instead surface as an `AttributeError` from UP's own
    `Simplifier.walk_interpreted_function_exp` during grounding, one layer
    before TamerLite ever sees it."""
    Loc = UserType("Loc")
    l1 = Object("l1", Loc)
    l2 = Object("l2", Loc)

    def broken(x):
        return "not an object"

    IF_broken = InterpretedFunction(
        "broken_object_return", Loc, OrderedDict(x=IntType()), broken
    )

    counter = Fluent("counter", IntType())
    at = Fluent("at", Loc)
    bump = InstantaneousAction("bump")
    bump.add_effect(counter, Plus(counter, 1))
    act = InstantaneousAction("act")
    act.add_precondition(GE(counter, 0))
    act.add_effect(at, IF_broken(counter))

    problem = Problem("if_bad_return_value")
    problem.add_fluent(counter)
    problem.add_fluent(at)
    problem.add_object(l1)
    problem.add_object(l2)
    problem.add_action(bump)
    problem.add_action(act)
    problem.set_initial_value(counter, 0)
    # `at` starts at `l2`, so reaching the goal requires actually applying
    # `act` -- if it started at `l1` already, the goal would be trivially
    # true and `act`'s broken effect would never get evaluated at all.
    problem.set_initial_value(at, l2)
    problem.add_goal(Equals(at, l1))

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        search = tamerlite.SearchParams(search="gbfs", heuristic="blind")
        with (
            OneshotPlanner(name="tamerlite", params={"search": search}) as planner,
            pytest.raises(TypeError, match="must return an object of the problem"),
        ):
            planner.solve(problem, timeout=None)


def test_hmax_explicit_partial_callable_can_raise():
    """`hmax_explicit` cross-products an effect's argument fluents'
    already-reachable values and evaluates the interpreted function on every
    combination (`heuristics.py`'s `HMaxExplicit` docstring;
    `crates/rustamer-base/src/heuristics.rs::for_each_new_value`/
    `exp_can_be_true`) -- including
    combinations that never jointly occur in any real reachable state. A
    *partial* callable (one that's only defined for some inputs) can
    therefore be called out-of-domain and raise, purely as an artifact of the
    cross-product -- documented in `TODO.txt` as an open question, not a bug
    to silently swallow. hff/hadd/hmax, by contrast, evaluate an IF effect as
    an opaque `complex_numeric_effect` and never call the callable during
    heuristic computation at all, so they must NOT raise here.

    The out-of-domain call is only reachable once `allowed` actually varies
    *and* the goal sits beyond the round in which it varies -- with only
    `move`/two locations (as an earlier version of this problem had),
    `allowed` never leaves `{True}` and the goal is reached at depth 1 before
    any widened value is ever used, so neither backend calls the callable at
    all. `block` widens `allowed` to `{True, False}`; the third location
    pushes the goal one round further out so `move`'s effect gets
    re-evaluated against the widened set."""

    Loc = UserType("Loc")
    l1 = Object("l1", Loc)
    l2 = Object("l2", Loc)
    l3 = Object("l3", Loc)

    def partial_next(loc, allowed):
        # Only defined when `allowed` is `True` -- `hmax_explicit`'s
        # reachable-value cross-product doesn't know that constraint and may
        # call this with `allowed=False` regardless.
        if not allowed:
            raise ValueError("next_loc is undefined when not allowed")
        return {l1: l2, l2: l3, l3: l3}[loc]

    IF_partial_next = InterpretedFunction(
        "partial_next", Loc, OrderedDict(loc=Loc, allowed=BoolType()), partial_next
    )

    at = Fluent("at", Loc)
    allowed = Fluent("allowed", BoolType())
    move = InstantaneousAction("move")
    move.add_precondition(allowed)
    move.add_effect(at, IF_partial_next(at, allowed))
    block = InstantaneousAction("block")
    block.add_effect(allowed, False)

    problem = Problem("if_hmax_explicit_partial_callable")
    problem.add_fluent(at)
    problem.add_fluent(allowed)
    problem.add_object(l1)
    problem.add_object(l2)
    problem.add_object(l3)
    problem.add_action(move)
    problem.add_action(block)
    problem.set_initial_value(at, l1)
    problem.set_initial_value(allowed, True)
    problem.add_goal(Equals(at, l3))

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import HFF, HAdd, HMax, HMaxExplicit

        lifted_problem, ground_problem, map_back_action_instance = (
            testing_utils.compile_problem(problem)
        )
        encoder = Encoder(
            ground_problem,
            lifted_problem,
            map_back_action_instance,
            symmetry_breaking=False,
            compression_safe_actions=False,
            relevance_analysis=False,
        )
        ss: SearchSpaceABC = encoder.search_space
        init_state = ss.initial_state()
        assert init_state is not None

        heuristic_classes: list[Callable[..., Heuristic]] = [HFF, HAdd, HMax]
        for heuristic_class in heuristic_classes:
            heuristic: Heuristic = heuristic_class(
                encoder.actions,
                encoder.fluent_domains,
                encoder.events,
                encoder.goal,
                internal_caching=True,
                cache_value_in_state=False,
                inadmissible_numeric_heuristic_variant=False,
            )
            # Must not raise: the IF effect is opaque to these heuristics.
            heuristic.eval(init_state, ss)

        # Must raise: `hmax_explicit` calls the callable on the cross-product
        # of `at`'s and `allowed`'s reachable values, including
        # `(l1, False)`, which `partial_next` doesn't support.
        assert encoder.goal is not None
        hmax_explicit: Heuristic = HMaxExplicit(
            encoder.actions,
            encoder.fluent_domains,
            encoder.events,
            encoder.goal,
            internal_caching=True,
            cache_value_in_state=False,
            inadmissible_numeric_heuristic_variant=False,
        )
        with pytest.raises(ValueError, match="next_loc is undefined"):
            hmax_explicit.eval(init_state, ss)


def test_interpreted_functions_compression_safe_actions_reached():
    """`get_problem_if_temporal_compression_safe` exists specifically to be
    solved with `compression_safe_actions=True` -- exercising `Encoder.
    _compute_compression_safe_actions` and the `TimedToSequential` recompile
    on an IF problem, per its own docstring -- but nothing calls it with that
    flag directly; `test_search_algorithms`/`test_heuristics` only reach it
    via the generic `_compression_flags` matrix, indistinguishable from any
    other flag combination. Pin the specific case this problem was built
    for."""
    problem = problems_generator.get_problem_if_temporal_compression_safe()
    assert testing_utils.is_temporal_problem(problem)

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        search = tamerlite.SearchParams(
            search="wastar", heuristic="hff", compression_safe_actions=True
        )
        with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
            planner: tamerlite.engine.TamerLite
            res: PlanGenerationResult = planner.solve(problem, timeout=None)
            assert res.status == ResultStatus.SOLVED_SATISFICING
            with PlanValidator(problem_kind=problem.kind) as v:
                assert v.validate(problem, res.plan)


def test_interpreted_functions_problem_not_picklable():
    """`InterpretedFunction.__getstate__` deliberately nulls out `_function`
    before pickling instead of letting the pickler raise on it (its own
    comment: "removing the function here so that pickler does not get mad at
    us... interpreted functions in parallel problems won't work") -- so
    `pickle.dumps` itself succeeds, but a round-tripped `InterpretedFunction`
    comes back with no callable at all. That's the real shape of "`Parallel`
    is off the table for any IF problem" (see `interpreted-functions-
    report.md`): the break surfaces the first time something tries to call
    the function, not at pickle time."""
    import pickle

    def double_it(x):
        return x * 2

    IF_double = InterpretedFunction(
        "double_it", IntType(), OrderedDict(x=IntType()), double_it
    )
    assert IF_double.function is double_it

    restored: InterpretedFunction = pickle.loads(pickle.dumps(IF_double))
    assert restored.function is None


def test_bounded_types_examples_supported():
    """`BOUNDED_TYPES` is supported, so every UP example that sets it is
    supported unless something else rules it out: continuous effects
    (`robot_continuous`, `robot_conditional_effects`,
    `robot_non_linear_continuous_1`) or scheduling (`sched:*`). Pinned so a
    change to either set is visible."""
    examples = unified_planning.test.examples.get_example_problems()
    excluded = {
        name
        for name, test_case in examples.items()
        if test_case.problem.kind.has_bounded_types()
        and not tamerlite.engine.TamerLite.supports(test_case.problem.kind)
    }
    assert excluded == {
        "robot_continuous",
        "robot_conditional_effects",
        "robot_non_linear_continuous_1",
        "sched:basic",
        "sched:resource_set",
        "sched:optional_activities_effects",
        "sched:jobshop-ft06-operators",
    }


def test_interpreted_functions_real_return_backend_normalization():
    """Both backends turn an integral real-typed IF return into an `int`/
    `Int`: Rust's `interpreted_function_result`
    (`crates/rustamer-base/src/interpreted_functions.rs`, via
    `rational_node`) and Python's `InterpretedFunctionNode.call`
    (`src/tamerlite/core/search_space.py`, via `_canonical_rational`). The
    Rust dedup compares values structurally, so a stray `Rational(4/1)`
    would be a different state from `Int(4)`. This test's own `to_int` deliberately
    returns an integral value (`4`) so that's actually exercised --
    `get_problem_if_signature_shapes`'s real-return case just needs to prove
    the solve path works at all, not pin this specific rule.

    Observed through `evaluate()`, not `State.get_value()`: the latter
    returns the Rust backend's raw internal `ExpressionNode` wrapper, which
    doesn't compare equal to a plain Python `int`/`Fraction` at all --
    `evaluate()` is what actually normalizes a fluent read down to a native
    Python value on both backends."""

    def to_int(x):
        return Fraction(x)

    IF_to_int = InterpretedFunction(
        "to_int", RealType(), OrderedDict(x=IntType()), to_int
    )

    n = Fluent("n", IntType())
    problem = Problem("if_real_return_integral_probe")
    problem.add_fluent(n)
    problem.set_initial_value(n, 4)
    exp = IF_to_int(n())

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.converter import Converter
        from tamerlite.core import evaluate

        lifted_problem, ground_problem, map_back_action_instance = (
            testing_utils.compile_problem(problem)
        )
        encoder = Encoder(
            ground_problem,
            lifted_problem,
            map_back_action_instance,
            symmetry_breaking=False,
            compression_safe_actions=False,
            relevance_analysis=False,
            # This problem has no actions and no goal, so `relevant_equality`'s
            # default would compact away every fluent -- nothing in the
            # problem reads `n`, since the only place it appears is the probe
            # expression `exp` converted below, standalone, outside the
            # search graph relevance analysis looks at.
            relevant_equality=False,
        )
        init_state = encoder.search_space.initial_state()
        assert init_state is not None
        converter = Converter(
            ground_problem,
            fluent_ids=encoder.fluent_ids,
            object_ids={},
            objects_by_id=[],
        )
        converted = converter.convert(exp)
        value = evaluate(converted, init_state)
        assert value == 4 and type(value) is int


def test_simplify_with_interpreted_functions():
    """`simplify(..., evaluate_interpreted_functions=True)` is implemented in
    both backends (`src/tamerlite/core/search_space.py`,
    `crates/rustamer-base/src/expressions_utils.rs`) but called from nowhere
    in `src/tamerlite/` and, before this test, from nowhere in the test suite
    either -- `TODO.txt` records this gap explicitly ("test simplify with
    interpreted functions"). `testing_utils.parse_expression` has no syntax
    for an IF node, so this builds the postfix expression tuple directly with
    the real internal constructors, the same ones `Converter` itself uses.
    With the flag off (the default), a fully-constant IF call is still opaque
    data and must be left alone; with it on, it must fold away into its
    actual return value."""

    def double_it(x):
        return x * 2

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import (
            IfReturnType,
            make_int_constant_node,
            make_interpreted_function_node,
            simplify,
        )

        five = make_int_constant_node(5)
        if_node = make_interpreted_function_node(double_it, IfReturnType.INT, (0,))
        exp = (five, if_node)

        # Without the flag, the IF node is untouched: still length 2, its
        # operand (`5`) still live. (Comparing the raw element to a plain
        # `5` isn't portable -- unlike `evaluate()`, `simplify()`'s raw
        # output elements are the Rust backend's internal `ExpressionNode`
        # wrapper on that side, which doesn't support `==` against a plain
        # Python `int`; the shape check is the meaningful assertion here.)
        not_evaluated = tuple(simplify(exp, {}))
        assert len(not_evaluated) == 2

        # With it, the call folds away into its result and the now-dead
        # operand is dropped by simplify's reachable-node rebuild -- the
        # whole expression collapses to a single node holding `10`. (Same
        # portability note as above: compare the repr, not the raw value.)
        evaluated = tuple(simplify(exp, {}, evaluate_interpreted_functions=True))
        assert len(evaluated) == 1
        assert "10" in str(evaluated[0])


def test_interpreted_function_cache_avoids_python_call():
    """The Rust backend now memoizes interpreted-function results in
    `IF_RESULTS` (`crates/rustamer-base/src/interpreted_functions.rs`), keyed on
    `(func_id, return_type, args)`, in front of `call_interpreted_function` --
    so a second, identical call never touches Python at all. This registers
    the raw counting callable directly (no `Converter`, hence no
    `Converter._if_cache`), so any dedup observed here provably comes from
    the new Rust-side cache and not the pre-existing Python-side one.

    This is a deliberate, call-count-only divergence between backends: the
    pure-Python `evaluate`/`simplify` has no memo of its own
    (`InterpretedFunctionNode.call`, `src/tamerlite/core/search_space.py`),
    so it calls the raw callable every time. In production, both backends
    memoize -- Python via `Converter._if_cache`, Rust via `IF_RESULTS` -- this
    difference is only visible when a raw callable bypasses the wrapper, as
    in this test."""

    calls = []

    def double_it(x):
        calls.append(x)
        return x * 2

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import (
            IfReturnType,
            make_int_constant_node,
            make_interpreted_function_node,
            simplify,
        )

        calls.clear()
        five = make_int_constant_node(5)
        if_node = make_interpreted_function_node(double_it, IfReturnType.INT, (0,))
        exp = (five, if_node)

        simplify(exp, {}, evaluate_interpreted_functions=True)
        simplify(exp, {}, evaluate_interpreted_functions=True)

        if disable_rustamer:
            assert calls == [5, 5]
        else:
            assert calls == [5]


def test_interpreted_function_cache_memoizes_undefined():
    """A call that raises `ZeroDivisionError` is undefined, an expected
    outcome, so `IF_RESULTS` memoizes it too: a second, identical call
    raises again without touching Python. Any other error is never cached.
    Like `test_interpreted_function_cache_avoids_python_call`, this
    registers the raw callable, bypassing `Converter._if_cache`, so the
    pure-Python core calls it every time."""

    calls = []

    def ten_over(x):
        calls.append(x)
        return Fraction(10, x)

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import (
            IfReturnType,
            make_int_constant_node,
            make_interpreted_function_node,
            simplify,
        )

        calls.clear()
        zero = make_int_constant_node(0)
        if_node = make_interpreted_function_node(ten_over, IfReturnType.REAL, (0,))
        exp = (zero, if_node)

        for _ in range(2):
            with pytest.raises(ZeroDivisionError):
                simplify(exp, {}, evaluate_interpreted_functions=True)

        assert calls == ([0, 0] if disable_rustamer else [0])


@pytest.mark.parametrize("heuristic", ["hff", "hmax_explicit"])
@pytest.mark.parametrize("disable_rustamer", [True, False])
def test_undefined_interpreted_function_calls_are_memoized(disable_rustamer, heuristic):
    """Within one solve, an interpreted function is called at most once per
    argument value, also where it is undefined: in
    `get_problem_if_undefined_counting`, `ten_over(0)` raises
    `ZeroDivisionError` on the initial state, which the search and the
    heuristic (HMaxExplicit re-probes it on every evaluation) evaluate
    again and again."""
    reload_tamerlite(disable_rustamer)
    calls: list = []
    problem = problems_generator.get_problem_if_undefined_counting(calls)
    search = tamerlite.SearchParams(heuristic=heuristic)
    with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
        res: PlanGenerationResult = planner.solve(problem, timeout=None)
    assert res.status == ResultStatus.SOLVED_SATISFICING
    solve_calls = list(calls)
    with PlanValidator(problem_kind=problem.kind) as v:
        assert v.validate(problem, res.plan)
    assert 0 in solve_calls
    assert max(Counter(solve_calls).values()) == 1, solve_calls


def test_interpreted_function_cache_distinguishes_return_type():
    """`make_interpreted_function_node` is a public constructor that can
    register the same raw callable under two different `IfReturnType`s (as
    this test does) -- something `Converter._get_interpreted_function_wrapper`
    never does in production, since one `InterpretedFunction` always has one
    declared `return_type`. `register_interpreted_function` dedups by pointer
    identity alone, so both registrations resolve to the same `func_id`; the
    Rust cache's key must still include `return_type`, or the two calls below
    would collide and the second would wrongly return the first's cached,
    differently-coerced result. `half_up` returns a non-integral value so the
    two coercions (`int()` truncates, `Fraction()` doesn't) actually produce
    different results -- if the cache ever collided on `func_id` alone, the
    second (real) call would wrongly come back truncated like the first."""

    def half_up(x):
        return x + Fraction(1, 2)

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import (
            IfReturnType,
            make_int_constant_node,
            make_interpreted_function_node,
            simplify,
        )

        three = make_int_constant_node(3)
        int_node = make_interpreted_function_node(half_up, IfReturnType.INT, (0,))
        real_node = make_interpreted_function_node(half_up, IfReturnType.REAL, (0,))

        int_result = tuple(
            simplify((three, int_node), {}, evaluate_interpreted_functions=True)
        )
        real_result = tuple(
            simplify((three, real_node), {}, evaluate_interpreted_functions=True)
        )
        assert len(int_result) == 1
        assert len(real_result) == 1
        assert str(int_result[0]) != str(real_result[0])


def test_interpreted_function_cache_is_scoped_to_object_table():
    """Rust counterpart of `test_converter_shares_if_cache_across_converters_
    with_different_object_tables`, which pins the same invariant for the
    pre-existing Python-side `_if_cache` (Python-only, via `reload_
    tamerlite(True)`). Here two `Converter`s number `l1`/`l2` oppositely and
    do NOT share an `if_cache`, so a correct result can only come from each
    Converter's own wrapper closure -- and therefore its own `func_id` in the
    Rust-side `IF_RESULTS` cache underneath it. `is_l1` discriminates on the
    real object's identity, not just round-trips it, so a leak between the
    two converters' cache entries would flip one result's boolean rather than
    silently agreeing. This is the regression test for the *default*
    (unshared) case: `_if_wrappers` may now be explicitly shared across
    Converters when the caller guarantees identical object numbering (see
    `TamerLite.engine.py`, and `_get_interpreted_function_wrapper`'s
    docstring for when that's sound) -- but absent that opt-in, each
    Converter still gets its own, independently-scoped wrapper/`func_id`,
    which is exactly what these two (neither passes `if_wrappers`) pin.

    Built directly from the wrapper + the real node constructors (as
    `test_simplify_with_interpreted_functions` does) and evaluated via
    `simplify`, not `evaluate`/`State`: Rust's `State` has no Python
    constructor, so tests can't build one directly for the Rust backend."""

    reload_tamerlite(False)
    from tamerlite.converter import Converter
    from tamerlite.core import (
        IfReturnType,
        make_interpreted_function_node,
        make_object_node,
        simplify,
    )
    from tamerlite.core import Object as TLObject

    Loc = UserType("Loc")
    l1 = Object("l1", Loc)
    l2 = Object("l2", Loc)

    def is_l1(loc):
        return loc == l1

    IF_is_l1 = InterpretedFunction("is_l1", BoolType(), OrderedDict(loc=Loc), is_l1)

    problem = Problem("if_cache_object_table_scoping")
    problem.add_object(l1)
    problem.add_object(l2)

    converter_a = Converter(
        problem,
        fluent_ids={},
        object_ids={"l1": TLObject(0), "l2": TLObject(1)},
        objects_by_id=[l1, l2],
    )
    converter_b = Converter(
        problem,
        fluent_ids={},
        object_ids={"l1": TLObject(1), "l2": TLObject(0)},
        objects_by_id=[l2, l1],
    )

    wrapper_a = converter_a._get_interpreted_function_wrapper(IF_is_l1)
    wrapper_b = converter_b._get_interpreted_function_wrapper(IF_is_l1)
    node_a = make_interpreted_function_node(wrapper_a, IfReturnType.BOOL, (0,))
    node_b = make_interpreted_function_node(wrapper_b, IfReturnType.BOOL, (0,))

    # oid 0 means l1 under converter_a and l2 under converter_b -- correct
    # results must diverge accordingly.
    obj0 = make_object_node(TLObject(0))

    result_a = tuple(simplify((obj0, node_a), {}, evaluate_interpreted_functions=True))
    result_b = tuple(simplify((obj0, node_b), {}, evaluate_interpreted_functions=True))
    assert len(result_a) == 1 and len(result_b) == 1
    # Compare the repr, not the raw value -- same portability note as
    # `test_simplify_with_interpreted_functions`: `simplify()`'s raw output
    # elements are the Rust backend's internal `ExpressionNode` wrapper here,
    # which doesn't support `==` against a plain Python `bool`.
    assert "true" in str(result_a[0])
    assert "false" in str(result_b[0])


def test_clear_interpreted_function_cache_drops_memoized_results():
    """`clear_interpreted_function_cache` (`crates/rustamer-base/src/
    interpreted_functions.rs` on Rust, a no-op stub in
    `src/tamerlite/core/search_space.py` on Python)
    drops every entry of `IF_RESULTS` *and* resets the callable registry
    (`INTERPRETED_FUNCTIONS`/`IF_IDS_BY_PTR`) -- so a node built before the
    clear must never be reused afterward; only a freshly-built node (fresh
    registration) is safe post-clear. Registers the raw counting callable
    directly (no `Converter`), so there is no `Converter._if_cache` to
    confound the count: on Rust, the second `simplify` call (pre-clear) is a
    hit (no append); the fresh post-clear node is always a miss (an append)
    on both backends -- on Python, which has no memo of its own, every call
    is a miss regardless, proving the stub is importable, callable, and
    inert."""

    calls = []

    def double_it(x):
        calls.append(x)
        return x * 2

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import (
            IfReturnType,
            clear_interpreted_function_cache,
            make_int_constant_node,
            make_interpreted_function_node,
            simplify,
        )

        calls.clear()
        five = make_int_constant_node(5)
        if_node = make_interpreted_function_node(double_it, IfReturnType.INT, (0,))
        exp = (five, if_node)

        simplify(exp, {}, evaluate_interpreted_functions=True)
        simplify(exp, {}, evaluate_interpreted_functions=True)
        # Python has no memo: every call is a miss. Rust: the second call is
        # a cache hit.
        before_clear = 2 if disable_rustamer else 1
        assert len(calls) == before_clear

        clear_interpreted_function_cache()

        # A *fresh* node (fresh registration) for the post-clear call --
        # `if_node` above must never be reused now that the registry itself
        # gets reset too.
        fresh_if_node = make_interpreted_function_node(
            double_it, IfReturnType.INT, (0,)
        )
        simplify((five, fresh_if_node), {}, evaluate_interpreted_functions=True)
        # Clearing forces this call back to a miss on both backends (a
        # genuine miss on Rust, an unconditional miss on Python).
        assert len(calls) == before_clear + 1


def test_clear_interpreted_function_cache_resets_for_fresh_use():
    """`clear_interpreted_function_cache` resets the callable registry
    (`INTERPRETED_FUNCTIONS`/`IF_IDS_BY_PTR`), not just `IF_RESULTS` -- so
    anything built *before* a clear (a wrapper, a node) must never be
    evaluated again afterward; only freshly-built wrappers/nodes are safe.
    Clears first, then builds two Converters with opposite object numbering
    entirely *after* the reset (mirroring
    `test_interpreted_function_cache_is_scoped_to_object_table`), and
    confirms both still evaluate correctly and independently -- proving the
    reset leaves the registry in a clean, working state for subsequent,
    correctly-scoped use, not that pre-reset state survives (which it no
    longer does)."""

    reload_tamerlite(False)
    from tamerlite.converter import Converter
    from tamerlite.core import (
        IfReturnType,
        clear_interpreted_function_cache,
        make_interpreted_function_node,
        make_object_node,
        simplify,
    )
    from tamerlite.core import Object as TLObject

    clear_interpreted_function_cache()

    Loc = UserType("Loc")
    l1 = Object("l1", Loc)
    l2 = Object("l2", Loc)

    def is_l1(loc):
        return loc == l1

    IF_is_l1 = InterpretedFunction("is_l1", BoolType(), OrderedDict(loc=Loc), is_l1)

    problem = Problem("if_clear_resets_for_fresh_use")
    problem.add_object(l1)
    problem.add_object(l2)

    converter_a = Converter(
        problem,
        fluent_ids={},
        object_ids={"l1": TLObject(0), "l2": TLObject(1)},
        objects_by_id=[l1, l2],
    )
    converter_b = Converter(
        problem,
        fluent_ids={},
        object_ids={"l1": TLObject(1), "l2": TLObject(0)},
        objects_by_id=[l2, l1],
    )

    wrapper_a = converter_a._get_interpreted_function_wrapper(IF_is_l1)
    wrapper_b = converter_b._get_interpreted_function_wrapper(IF_is_l1)
    node_a = make_interpreted_function_node(wrapper_a, IfReturnType.BOOL, (0,))
    node_b = make_interpreted_function_node(wrapper_b, IfReturnType.BOOL, (0,))
    obj0 = make_object_node(TLObject(0))

    result_a = tuple(simplify((obj0, node_a), {}, evaluate_interpreted_functions=True))
    assert "true" in str(result_a[0])

    result_b = tuple(simplify((obj0, node_b), {}, evaluate_interpreted_functions=True))
    assert "false" in str(result_b[0])


def test_shared_if_wrappers_reuse_rust_cache_across_converters():
    """The core new behavior: sharing one `if_wrappers` dict between two
    Converters (exactly what `TamerLite.engine.py` now does across every
    re-encode of one top-level solve) makes them resolve to the *identical*
    wrapper closure for the same `InterpretedFunction` -- and therefore the
    *same* Rust `func_id` -- so a result cached via `converter_a` is served
    to `converter_b` without a second Python-callable invocation. Contrast
    with `test_interpreted_function_cache_is_scoped_to_object_table`, which
    pins the opposite (default, unshared) behavior."""

    reload_tamerlite(False)
    from tamerlite.converter import Converter
    from tamerlite.core import (
        IfReturnType,
        make_int_constant_node,
        make_interpreted_function_node,
        simplify,
    )

    calls = []

    def double_it(x):
        calls.append(x)
        return x * 2

    IF_double = InterpretedFunction(
        "double_it", IntType(), OrderedDict(x=IntType()), double_it
    )

    problem = Problem("if_shared_wrappers")
    if_wrappers: dict = {}

    converter_a = Converter(
        problem, fluent_ids={}, object_ids={}, objects_by_id=[], if_wrappers=if_wrappers
    )
    converter_b = Converter(
        problem, fluent_ids={}, object_ids={}, objects_by_id=[], if_wrappers=if_wrappers
    )

    wrapper_a = converter_a._get_interpreted_function_wrapper(IF_double)
    wrapper_b = converter_b._get_interpreted_function_wrapper(IF_double)
    assert wrapper_a is wrapper_b

    five = make_int_constant_node(5)
    node_a = make_interpreted_function_node(wrapper_a, IfReturnType.INT, (0,))
    node_b = make_interpreted_function_node(wrapper_b, IfReturnType.INT, (0,))

    result_a = tuple(simplify((five, node_a), {}, evaluate_interpreted_functions=True))
    assert len(calls) == 1
    assert "10" in str(result_a[0])

    # Same logical call through converter_b's node: must be a Rust cache hit
    # (the wrapper is the same object, hence the same func_id), not a second
    # invocation of the real callable.
    result_b = tuple(simplify((five, node_b), {}, evaluate_interpreted_functions=True))
    assert len(calls) == 1
    assert "10" in str(result_b[0])


def test_encoder_threads_if_wrappers_to_converter():
    """`Encoder.__init__` must thread a caller-supplied `if_wrappers` dict
    through to `Converter` unchanged, by identity, not just by value -- this
    is the wiring that lets `TamerLite.engine.py` share wrapper closures
    (hence `func_id`s) across every re-encode of one solve. Builds two
    Encoders for the same problem sharing one `if_wrappers` dict and
    confirms both Converters hold that exact object, and that it actually
    got populated."""

    reload_tamerlite(False)
    problem = problems_generator.get_problem_if_bool_condition()
    if_cache: dict = {}
    if_wrappers: dict = {}
    for _ in range(2):
        lifted_problem, ground_problem, map_back_action_instance = (
            testing_utils.compile_problem(problem)
        )
        encoder = Encoder(
            ground_problem,
            lifted_problem,
            map_back_action_instance,
            symmetry_breaking=False,
            compression_safe_actions=False,
            relevance_analysis=False,
            if_cache=if_cache,
            if_wrappers=if_wrappers,
        )
        assert encoder._converter._if_wrappers is if_wrappers
        assert encoder._converter._if_cache is if_cache
    assert len(if_wrappers) > 0


def test_interpreted_function_cache_does_not_cache_errors():
    """A `PyErr` result must never be memoized: a replayed error would carry a
    stale traceback and could permanently poison a callable that raises once
    and later succeeds. Calling the same failing IF twice must raise both
    times, and the callable must actually run both times (`raises == 2`), not
    just once with the second call replaying a cached exception."""

    raises = []

    def always_fails(x):
        raises.append(x)
        raise ValueError("nope")

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import (
            IfReturnType,
            make_int_constant_node,
            make_interpreted_function_node,
            simplify,
        )

        raises.clear()
        five = make_int_constant_node(5)
        if_node = make_interpreted_function_node(always_fails, IfReturnType.INT, (0,))
        exp = (five, if_node)

        for _ in range(2):
            with pytest.raises(ValueError):
                simplify(exp, {}, evaluate_interpreted_functions=True)
        assert len(raises) == 2


def test_interpreted_function_reentrant_callable():
    """The Rust cache probes/inserts into a `thread_local! RefCell` around
    the actual Python call (`IF_RESULTS` in `interpreted_functions.rs`) -- the borrow
    must never be held while that call runs, since the callable is arbitrary
    Python and can re-enter `evaluate`/`simplify`, which can call back into
    `call_interpreted_function` for a *different* IF node. If the two borrow
    scopes (probe, insert) were ever merged into one, this would panic with
    "already borrowed" instead of returning a value."""

    def outer(x):
        from tamerlite.core import (
            IfReturnType,
            make_int_constant_node,
            make_interpreted_function_node,
            simplify,
        )

        def inner(y):
            return y + 1

        one = make_int_constant_node(1)
        inner_node = make_interpreted_function_node(inner, IfReturnType.INT, (0,))
        result = tuple(
            simplify((one, inner_node), {}, evaluate_interpreted_functions=True)
        )
        assert "2" in str(result[0])
        return x * 10

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import (
            IfReturnType,
            make_int_constant_node,
            make_interpreted_function_node,
            simplify,
        )

        five = make_int_constant_node(5)
        outer_node = make_interpreted_function_node(outer, IfReturnType.INT, (0,))
        result = tuple(
            simplify((five, outer_node), {}, evaluate_interpreted_functions=True)
        )
        assert len(result) == 1
        assert "50" in str(result[0])


def test_interpreted_function_real_arg_int_normalization():
    """An integral real-typed argument reaches the callable as a Python
    `int` on both backends, however it was built -- an `int` constant or a
    denominator-1 rational constant alike. `make_rational_constant_node`
    turns the latter into an `int`/`Int` at construction (Rust's
    `rational_node`, Python's `_canonical_rational`), so the callable never
    sees a `Fraction(3, 1)` on one backend and an `int` on the other, and the
    Rust memo (keyed on the raw `ExpressionNode`) can't split one value into
    two cache entries.

    Uses `evaluate()`, not `simplify()`: `simplify`'s own node-rebuild
    normalizes integral values as a general simplification rule, which
    would hide a construction-time regression. `evaluate()` needs a real
    `State`, which the two expressions below never read (they contain no
    `Fluent` node) -- it exists only because Rust's `State` has no Python
    constructor, so one has to come from a real (otherwise irrelevant)
    `Encoder`."""

    problem = Problem("if_real_arg_int_normalization_dummy")
    received_types: list[type] = []

    def record_type(x):
        received_types.append(type(x))
        return True

    for disable_rustamer in [True, False]:
        received_types.clear()
        reload_tamerlite(disable_rustamer)
        from tamerlite.core import (
            IfReturnType,
            evaluate,
            make_int_constant_node,
            make_interpreted_function_node,
            make_rational_constant_node,
        )

        lifted_problem, ground_problem, map_back_action_instance = (
            testing_utils.compile_problem(problem)
        )
        encoder = Encoder(
            ground_problem,
            lifted_problem,
            map_back_action_instance,
            symmetry_breaking=False,
            compression_safe_actions=False,
            relevance_analysis=False,
        )
        state = encoder.search_space.initial_state()
        assert state is not None

        three_int = make_int_constant_node(3)
        three_real = make_rational_constant_node(3, 1)
        if_node_for_int = make_interpreted_function_node(
            record_type, IfReturnType.BOOL, (0,)
        )
        if_node_for_real = make_interpreted_function_node(
            record_type, IfReturnType.BOOL, (0,)
        )

        evaluate((three_int, if_node_for_int), state)
        evaluate((three_real, if_node_for_real), state)

        assert received_types, "record_type was never called"
        assert set(received_types) == {int}, (
            f"{'python' if disable_rustamer else 'rust'} backend: {received_types}"
        )


def test_interpreted_functions_duration():
    problem = problems_generator.get_problem_if_duration()
    assert problem.kind.has_interpreted_functions_in_durations()

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)

        search = tamerlite.SearchParams(
            search="wastar",
            heuristic="blind",
            weight=0.8,
            compression_safe_actions=False,
        )

        with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
            planner: tamerlite.engine.TamerLite
            res: PlanGenerationResult = planner.solve(problem, timeout=None)
            assert res.status == ResultStatus.SOLVED_SATISFICING

            with PlanValidator(problem_kind=problem.kind) as v:
                assert v.validate(problem, res.plan)

            assert isinstance(res.plan, TimeTriggeredPlan)
            timed_actions = res.plan.timed_actions
            assert len(timed_actions) == 1
            _, _, duration = timed_actions[0]
            # charge_time(battery=4) == 10 - 4 == 6
            assert duration == Fraction(6)


def test_interpreted_function_in_fluent_argument_is_unsupported():
    """`value(choose(sel))` addresses `value` through an interpreted-function
    call rather than a plain object -- no such grounded fluent exists in
    `problem.initial_values` (only `value(l1)`/`value(l2)` do), so the solve
    must report `UNSUPPORTED_PROBLEM` instead of crashing with a bare
    `KeyError`. `sel` is
    written by `pick`'s effect, so it stays non-static and `choose(sel)`
    survives grounding instead of being constant-folded away."""
    Loc = UserType("Loc")
    l1 = Object("l1", Loc)
    l2 = Object("l2", Loc)

    def choose(loc):
        return l2 if loc == l1 else l1

    IF_choose = InterpretedFunction("choose", Loc, OrderedDict(loc=Loc), choose)

    value = Fluent("value", IntType(), loc=Loc)
    sel = Fluent("sel", Loc)

    check = InstantaneousAction("check")
    check.add_precondition(GE(value(IF_choose(sel)), 2))
    pick = InstantaneousAction("pick")
    pick.add_effect(sel, l2)

    problem = Problem("if_in_fluent_argument")
    problem.add_fluent(value)
    problem.add_fluent(sel)
    problem.add_object(l1)
    problem.add_object(l2)
    problem.add_action(check)
    problem.add_action(pick)
    problem.set_initial_value(value(l1), 1)
    problem.set_initial_value(value(l2), 5)
    problem.set_initial_value(sel, l1)
    problem.add_goal(GE(value(l2), 2))

    _assert_unsupported_on_both_backends(
        problem, "interpreted functions in its arguments"
    )


def test_nested_fluent_in_fluent_argument_is_unsupported():
    """`value(sel)` addresses `value` through another fluent rather than a
    plain object -- nothing in UP forbids this on the read side (only
    `Effect.__init__` rejects it, and only for effect *targets*), so it
    reaches TamerLite's encoder unchecked. No grounded `value(sel)` instance
    exists in `problem.initial_values` (only `value(l1)`/`value(l2)` do), so
    the solve must report `UNSUPPORTED_PROBLEM` rather than crash with a bare
    `KeyError`. `sel` is
    written by `pick`'s effect, so it stays non-static and survives
    grounding instead of being constant-folded away."""
    Loc = UserType("Loc")
    l1 = Object("l1", Loc)
    l2 = Object("l2", Loc)

    value = Fluent("value", IntType(), loc=Loc)
    sel = Fluent("sel", Loc)

    check = InstantaneousAction("check")
    check.add_precondition(GE(value(sel), 2))
    pick = InstantaneousAction("pick")
    pick.add_effect(sel, l2)

    problem = Problem("nested_fluent_in_fluent_argument")
    problem.add_fluent(value)
    problem.add_fluent(sel)
    problem.add_object(l1)
    problem.add_object(l2)
    problem.add_action(check)
    problem.add_action(pick)
    problem.set_initial_value(value(l1), 1)
    problem.set_initial_value(value(l2), 5)
    problem.set_initial_value(sel, l1)
    problem.add_goal(GE(value(l2), 2))

    _assert_unsupported_on_both_backends(problem, "other fluents in its arguments")


def test_symmetry_breaking_interpreted_function_numeric_is_retained():
    """A numeric-only interpreted function (signature and return type both
    plain numbers) must not defeat symmetry breaking: `{s1, s2}` stays a
    legitimate equivalence class."""

    problem = problems_generator.get_problem_if_numeric_symmetry_retained()
    assert {"s1", "s2"} in _equivalence_groups(problem)


def test_symmetry_breaking_interpreted_function_object_argument_taint():
    """An interpreted function taking an object-typed argument must taint
    every object of that type: `l1`/`l2` must come back as singletons, not
    grouped together.

    This is also the soundness regression: before
    `Encoder._extract_interpreted_function_tainted_objects`, `{l1, l2}` were
    wrongly grouped (their initial state and goal are symmetric; the IF's
    distinguishing logic lives entirely in a Python closure invisible to
    `_extract_domain_objects`), which made `enter(l2)`/`finish(l2)` require
    an `l1`-using action already on the plan prefix -- but `enter(l1)` can
    never fire, so the goal became unreachable even though
    `enter(l2); finish(l2)` is a trivial valid plan. Solving with
    `symmetry_breaking=True` must still find and validate that plan.
    """

    problem = problems_generator.get_problem_if_object_argument_symmetry_unsound()
    group_sets = _equivalence_groups(problem)
    assert {"l1"} in group_sets
    assert {"l2"} in group_sets
    assert {"l1", "l2"} not in group_sets

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        search = tamerlite.SearchParams(
            search="wastar", heuristic="blind", symmetry_breaking=True
        )
        with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
            planner: tamerlite.engine.TamerLite
            res: PlanGenerationResult = planner.solve(problem, timeout=None)
            assert res.status == ResultStatus.SOLVED_SATISFICING
            with PlanValidator(problem_kind=problem.kind) as v:
                assert v.validate(problem, res.plan)


def test_symmetry_breaking_interpreted_function_metric_action_cost_taint():
    """Same soundness bug as
    `test_symmetry_breaking_interpreted_function_object_argument_taint`, but
    the IF call lives only inside a `MinimizeActionCosts` quality metric
    (`Encoder._iter_metric_expressions`) rather than an action precondition:
    `l1`/`l2` are otherwise fully symmetric (same default-initial `visited`,
    a goal that doesn't mention either), so
    `_extract_interpreted_function_tainted_objects` must also scan
    quality-metric expressions for IF calls, or it wrongly groups
    `{l1, l2}` as equivalent."""

    problem = (
        problems_generator.get_problem_if_metric_action_cost_object_argument_taint()
    )
    group_sets = _equivalence_groups(problem)
    assert {"l1"} in group_sets
    assert {"l2"} in group_sets
    assert {"l1", "l2"} not in group_sets


def test_symmetry_breaking_metric_objects_excluded():
    """
    An object named in a quality metric is not interchangeable with the
    others, even when the initial state and the goal can't tell them apart --
    wherever in the metric it appears: a `MinimizeExpressionOnFinalState`
    expression, the `default` of `MinimizeActionCosts`, or one of its `costs`.
    Treating `t1` and `t2` as interchangeable makes first-use ordering refuel
    `t1` first, which prunes every zero-valued plan, and the anytime loop then
    reports a worse plan as optimal.
    """

    for problem in [
        problems_generator.get_problem_metric_object_taint(),
        problems_generator.get_problem_metric_action_cost_object(in_default=True),
        problems_generator.get_problem_metric_action_cost_object(in_default=False),
    ]:
        groups = _equivalence_groups(problem)
        assert {"t1"} in groups
        assert {"t2"} in groups
        assert {"t1", "t2"} not in groups

        for disable_rustamer in [True, False]:
            reload_tamerlite(disable_rustamer)
            search = tamerlite.SearchParams(
                search="wastar",
                heuristic="hadd",
                symmetry_breaking=True,
                compression_safe_actions=False,
            )
            with AnytimePlanner(name="tamerlite", params={"search": search}) as planner:
                results = list(planner.get_solutions(problem, timeout=None))
            assert results[-1].status == ResultStatus.SOLVED_OPTIMALLY
            with PlanValidator(problem_kind=problem.kind) as v:
                val_res: ValidationResult = v.validate(problem, results[-1].plan)
                assert val_res
                assert val_res.metric_evaluations is not None
                assert list(val_res.metric_evaluations.values()) == [0]


def test_symmetry_breaking_interpreted_function_object_return_taint():
    """An object-returning interpreted function must taint every object of
    its return type (`{l1, l2}` become singletons), while leaving a second,
    unrelated type's genuine symmetry untouched (`{i1, i2}` stays grouped) --
    the taint must be scoped to the types an IF can actually observe or
    produce, not a blanket effect on the whole problem."""

    problem = problems_generator.get_problem_if_object_return_symmetry()
    group_sets = _equivalence_groups(problem)
    assert {"l1"} in group_sets
    assert {"l2"} in group_sets
    assert {"i1", "i2"} in group_sets


def test_symmetry_breaking_interpreted_function_hierarchical_type_argument_taint():
    """An interpreted function's tainted-type scan taints subtype instances
    too, not just objects declared exactly as the argument's declared
    (super)type: `is_heavy(vehicle: Vehicle)` must taint `v1` (a `Van`,
    a subtype of `Vehicle`) the same way it taints `c1` (a plain `Vehicle`)."""

    problem = problems_generator.get_problem_if_hierarchical_type_argument()
    group_sets = _equivalence_groups(problem)
    assert {"c1"} in group_sets
    assert {"v1"} in group_sets
    assert {"c1", "v1"} not in group_sets


def test_interpreted_functions_symmetry_breaking_and_relevance_analysis_not_disabled():
    problem = problems_generator.get_problem_if_bool_condition()
    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        search = tamerlite.SearchParams(
            search="gbfs",
            heuristic="blind",
            symmetry_breaking=True,
            relevance_analysis=True,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
                planner: tamerlite.engine.TamerLite
                res: PlanGenerationResult = planner.solve(problem, timeout=None)
                assert res.status == ResultStatus.SOLVED_SATISFICING

        messages = [str(w.message) for w in caught]
        assert not any("relevance_analysis" in m for m in messages)
        assert not any("symmetry_breaking" in m for m in messages)


def test_out_of_range_func_id_raises_instead_of_panicking():
    """`get_interpreted_function` (`interpreted_functions.rs`) used to index the
    registry unchecked (`registry[func_id]`), so a `func_id` past the current
    registry length aborted the whole process with a Rust panic surfaced as
    `pyo3_runtime.PanicException`. Registers two callables (ids 0 and 1),
    clears (which also empties the registry), then registers only *one*
    callable post-clear -- so the retained id-1 node's `func_id` is now out
    of range -- and asserts evaluating it raises an ordinary `RuntimeError`
    instead of panicking.

    Note this only exercises the *out-of-range* half of a stale `func_id`. An
    *in-range* stale id (recycled by the next epoch to a genuinely different
    callable) resolves silently to that callable by design -- pointer dedup,
    not id-range checking, is what keeps `func_id`s honest within one epoch,
    and nothing on the Rust side can tell "recycled" apart from "still
    mine". That's why `tamerlite.converter.interpreted_function_scope` (the
    live-solve counter gating when `clear_interpreted_function_cache`
    actually runs) is the real guard against stale-id resolution, not this
    error path."""

    reload_tamerlite(False)
    from tamerlite.core import (
        IfReturnType,
        clear_interpreted_function_cache,
        make_int_constant_node,
        make_interpreted_function_node,
        simplify,
    )

    def fn_x(v):
        return v

    def fn_y(v):
        return v

    five = make_int_constant_node(5)
    make_interpreted_function_node(fn_x, IfReturnType.INT, (0,))  # func_id 0
    node_y = make_interpreted_function_node(fn_y, IfReturnType.INT, (0,))  # func_id 1

    clear_interpreted_function_cache()

    def fn_z(v):
        return v

    make_interpreted_function_node(fn_z, IfReturnType.INT, (0,))  # fresh func_id 0

    with pytest.raises(RuntimeError, match="no longer registered"):
        simplify((five, node_y), {}, evaluate_interpreted_functions=True)


def _drive_if_counting_problem(name: str) -> list:
    """Drives `problems_generator.get_problem_if_counting_chain(name, ...)`
    through two anytime `next()` calls in isolation (no other solve ever in
    flight) and returns the resulting call log -- the baseline
    `test_interleaved_anytime_runs_keep_if_cache_warm` compares an
    interleaved run against. Needed because this problem's own
    heuristic/relevance-analysis machinery re-probes some interpreted-function
    values on every re-encode regardless of any caching bug (each solve calls
    the IF once per value the search actually needs to check reachability
    for), so a plain "must be exactly N calls" assertion can't distinguish
    that inherent, pre-existing cost from extra cost caused by interleaving
    -- only a same-problem, solo-vs-interleaved comparison can."""

    calls: list = []
    problem = problems_generator.get_problem_if_counting_chain(name, calls)
    search = tamerlite.SearchParams(search="gbfs", heuristic="hff")
    with AnytimePlanner(name="tamerlite", params={"search": search}) as planner:
        gen = planner.get_solutions(problem, timeout=None)
        next(gen)
        next(gen, None)
        gen.close()
    return calls


def test_interleaved_anytime_runs_keep_if_cache_warm():
    """Interleaving two anytime `get_solutions()` runs must not cost either
    one its own warm `IF_RESULTS` (Rust side): before this change,
    `clear_interpreted_function_cache()` ran unconditionally at the start of
    *every* top-level solve (`engine.py`, both the anytime and the oneshot
    path), so starting B's run while A's generator merely sat suspended
    between `yield`s wiped A's callable registry and result cache out from
    under it -- forcing A's next re-encode to recompute values that were
    already cached from its *own* first solve (confirmed empirically:
    pre-fix, an uninterrupted solo run of `get_problem_if_counting_chain`
    logs `[0, 1, 2, 3, 0, 1, 2]` -- the trailing `2` is as far as the second
    encode's own relevance probing needs to go, `3` stays a hit from the
    first solve -- while the same run interleaved with an unrelated anytime
    solve over a second such problem logs `[0, 1, 2, 3, 0, 1, 2, 3]`: the
    unrelated solve's start wiped the cache entry for `3`, forcing an extra,
    otherwise-unnecessary recompute).

    Builds two `get_problem_if_counting_chain`s, drives A interleaved with an
    entire unrelated anytime run over B, and asserts A's call log is
    *identical* to the solo baseline `_drive_if_counting_problem` produces
    for the same problem run alone -- i.e. interleaving added zero extra
    interpreted-function calls. Rust only -- the pure-Python backend has no
    registry for interleaving to disturb."""

    reload_tamerlite(False)

    baseline_calls = _drive_if_counting_problem("if_warm_baseline")

    calls_a: list = []
    calls_b: list = []
    problem_a = problems_generator.get_problem_if_counting_chain("if_warm_a", calls_a)
    problem_b = problems_generator.get_problem_if_counting_chain("if_warm_b", calls_b)
    search = tamerlite.SearchParams(search="gbfs", heuristic="hff")

    with (
        AnytimePlanner(name="tamerlite", params={"search": search}) as planner_a,
        AnytimePlanner(name="tamerlite", params={"search": search}) as planner_b,
    ):
        gen_a = planner_a.get_solutions(problem_a, timeout=None)
        res_a1 = next(gen_a)
        assert res_a1.status == ResultStatus.INTERMEDIATE
        assert calls_a == baseline_calls[: len(calls_a)]

        gen_b = planner_b.get_solutions(problem_b, timeout=None)
        res_b1 = next(gen_b)
        assert res_b1.status == ResultStatus.INTERMEDIATE

        res_a2 = next(gen_a, None)
        assert res_a2 is not None

        # An entire unrelated anytime solve ran to its first yield while A's
        # generator was merely suspended (not executing) in between -- A's
        # call log must come out identical to the uninterrupted baseline.
        assert calls_a == baseline_calls

        gen_a.close()
        gen_b.close()


def test_if_registrations_released_when_last_scope_exits():
    """`interpreted_function_scope` (`tamerlite.converter`) reclaims a run's
    IF registrations as soon as the live-scope count returns to zero --
    sooner than the old unconditional-clear-at-start design, which pinned a
    finished run's registrations until some later, unrelated solve happened
    to start. Registers a raw callable that captures a sentinel object via a
    default argument, exits the scope that registered it, drops every other
    reference, and asserts the sentinel is collected -- proving the Rust
    registry actually released its `Py<PyAny>` strong ref on the callable,
    not just that the Python side dropped its own.

    Deliberately bypasses the full engine/UP pipeline and calls
    `make_interpreted_function_node` directly: going through a real
    `InterpretedFunction`/`Problem` would confound the measurement, since
    UP's global expression manager permanently memoizes every `FNode` it
    ever builds (including one wrapping this callable) for the life of the
    process -- keeping the callable, and hence the sentinel, alive
    regardless of anything this change does."""

    reload_tamerlite(False)
    from tamerlite.converter import interpreted_function_scope
    from tamerlite.core import IfReturnType, make_interpreted_function_node

    class Sentinel:
        pass

    def register_and_discard() -> weakref.ReferenceType:
        # `sentinel`'s only binding lives in this frame -- once it returns,
        # nothing but the Rust registry (if it still holds `fn`) keeps the
        # sentinel alive.
        sentinel = Sentinel()
        sentinel_ref = weakref.ref(sentinel)

        def make_fn():
            def fn(x, _keep=sentinel):
                return x

            return fn

        with interpreted_function_scope():
            make_interpreted_function_node(make_fn(), IfReturnType.INT, (0,))

        return sentinel_ref

    sentinel_ref = register_and_discard()
    gc.collect()

    assert sentinel_ref() is None


def test_abandoned_anytime_generator_exits_its_scope():
    """`interpreted_function_scope`'s decrement runs in a `finally`, so it
    fires on `GeneratorExit` too -- not just on normal exhaustion -- which is
    what makes abandoning a suspended anytime generator (rather than
    explicitly `close()`-ing or draining it, the common real-world pattern)
    still release its live-scope count. Suspends a generator mid-run,
    abandons it without `close()`, forces GC, then runs a second, unrelated
    solve and confirms it isn't blocked or corrupted by anything the first
    left behind -- which would only be possible if the first's scope had
    actually exited."""

    reload_tamerlite(False)

    calls_a: list = []
    calls_b: list = []
    problem_a = problems_generator.get_problem_if_counting_chain(
        "if_abandoned_a", calls_a
    )
    problem_b = problems_generator.get_problem_if_counting_chain(
        "if_abandoned_b", calls_b
    )
    search = tamerlite.SearchParams(search="gbfs", heuristic="hff")

    with AnytimePlanner(name="tamerlite", params={"search": search}) as planner_a:
        gen_a = planner_a.get_solutions(problem_a, timeout=None)
        res_a1 = next(gen_a)
        assert res_a1.status == ResultStatus.INTERMEDIATE
        del gen_a  # abandoned mid-run, not closed

    gc.collect()

    with AnytimePlanner(name="tamerlite", params={"search": search}) as planner_b:
        gen_b = planner_b.get_solutions(problem_b, timeout=None)
        res_b1 = next(gen_b)
        assert res_b1.status == ResultStatus.INTERMEDIATE
        gen_b.close()


def test_interleaved_anytime_if_runs_produce_valid_plans():
    """End-to-end guard on the new plumbing (both backends): two anytime
    planners over the two IF fixtures, interleaved `next()` calls, every
    non-`None` plan validated against the original problem. This does *not*
    catch the original bug on its own (interleaving was already safe at the
    engine level, see `interpreted_function_scope`'s docstring) -- its job is
    to catch the opposite mistake this change could introduce: a scope that
    releases *too early*. If that happened, A's resumed `next()` would raise
    ("no longer registered") instead of returning a plan."""

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        problem_a = problems_generator.get_problem_if_bool_condition()
        problem_b = problems_generator.get_problem_if_numeric_effect()
        search = tamerlite.SearchParams(
            search="gbfs", heuristic="hff", compression_safe_actions=False
        )

        with (
            AnytimePlanner(name="tamerlite", params={"search": search}) as planner_a,
            AnytimePlanner(name="tamerlite", params={"search": search}) as planner_b,
        ):
            gen_a = planner_a.get_solutions(problem_a, timeout=None)
            gen_b = planner_b.get_solutions(problem_b, timeout=None)

            results = [
                next(gen_a),
                next(gen_b),
                next(gen_a, None),
                next(gen_b, None),
            ]
            gen_a.close()
            gen_b.close()

        for problem, res in [
            (problem_a, results[0]),
            (problem_b, results[1]),
            (problem_a, results[2]),
            (problem_b, results[3]),
        ]:
            if res is None:
                continue
            assert res.status in {
                ResultStatus.INTERMEDIATE,
                ResultStatus.SOLVED_SATISFICING,
                ResultStatus.SOLVED_OPTIMALLY,
            }
            if res.plan is not None:
                with PlanValidator(problem_kind=problem.kind) as v:
                    val_res: ValidationResult = v.validate(problem, res.plan)
                    assert val_res


def test_oneshot_solve_during_suspended_anytime_run():
    """The scope must cover oneshot `solve()` too, not just anytime
    generators: a `solve()` call while an anytime generator sits suspended is
    exactly the second case the old unconditional-clear-at-start design
    could corrupt (`_solve_ground_problem` cleared unconditionally whenever
    it wasn't handed an existing `if_wrappers`, i.e. on every standalone
    oneshot call, regardless of what else was in flight). Suspends an
    anytime generator over one IF problem, runs a full, independent oneshot
    `solve()` over another, then resumes the suspended generator and asserts
    it still produces a valid plan instead of raising."""

    for disable_rustamer in [True, False]:
        reload_tamerlite(disable_rustamer)
        problem_a = problems_generator.get_problem_if_bool_condition()
        problem_b = problems_generator.get_problem_if_numeric_effect()
        search = tamerlite.SearchParams(
            search="gbfs", heuristic="hff", compression_safe_actions=False
        )

        with AnytimePlanner(name="tamerlite", params={"search": search}) as planner_a:
            gen_a = planner_a.get_solutions(problem_a, timeout=None)
            res_a1 = next(gen_a)
            assert res_a1.status == ResultStatus.INTERMEDIATE

            with OneshotPlanner(
                name="tamerlite", params={"search": search}
            ) as planner_b:
                res_b = planner_b.solve(problem_b, timeout=None)
                assert res_b.status == ResultStatus.SOLVED_SATISFICING

            res_a2 = next(gen_a, None)
            if res_a2 is not None and res_a2.plan is not None:
                with PlanValidator(problem_kind=problem_a.kind) as v:
                    val_res: ValidationResult = v.validate(problem_a, res_a2.plan)
                    assert val_res

            gen_a.close()


def test_long_path_is_freed_without_recursion():
    """Freeing a long plan's states must not recurse once per step.

    A state's `path` (and each STN node's edge list) is an `Arc`-linked chain
    in the Rust core, so a compiler-generated drop frees a uniquely owned chain
    of N nodes N frames deep. `bfs` releases such a chain all at once, which
    overflowed a small thread stack (SIGSEGV, no Python exception) at about 15k
    steps. Rust core only: the Python core copies `path` per state, so it never
    recursed, and a plan this long would be quadratic there.
    """

    reload_tamerlite(False)
    if not tamerlite.core.use_rustamer:
        pytest.skip("rustamer is not available")

    n = 50_000
    problem = Problem("counter")
    x = Fluent("x", IntType())
    problem.add_fluent(x, default_initial_value=0)
    inc = InstantaneousAction("inc")
    inc.add_increase_effect(x, 1)
    problem.add_action(inc)
    problem.add_goal(GE(x, n))

    outcome: dict[str, Any] = {}

    def solve():
        try:
            with OneshotPlanner(
                name="tamerlite",
                params={"search": tamerlite.SearchParams(search="bfs")},
            ) as planner:
                outcome["result"] = planner.solve(problem)
        except BaseException as e:
            outcome["error"] = e

    previous_stack_size = threading.stack_size(512 * 1024)
    try:
        thread = threading.Thread(target=solve)
        thread.start()
        thread.join()
    finally:
        threading.stack_size(previous_stack_size)

    if "error" in outcome:
        raise outcome["error"]
    result = outcome["result"]
    assert result.status == ResultStatus.SOLVED_SATISFICING
    assert len(result.plan.actions) == n


def _plan_action_names(plan) -> list[str]:
    if isinstance(plan, SequentialPlan):
        return [ai.action.name for ai in plan.actions]
    return [ai.action.name for _, ai, _ in plan.timed_actions]


@pytest.mark.parametrize("disable_rustamer", [True, False])
@pytest.mark.parametrize(
    "problem_factory,required_action",
    [
        (problems_generator.get_problem_bounded_counter, "reset"),
        (problems_generator.get_problem_bounded_battery, "charge"),
        (problems_generator.get_problem_bounded_mixed_fold, "drain"),
        (problems_generator.get_problem_bounded_timed_effect, "drain"),
    ],
    ids=["counter", "battery", "mixed_fold", "timed_effect"],
)
def test_bounded_types_constrain_plans(
    disable_rustamer, problem_factory, required_action
):
    """Only a bound makes `required_action` necessary in each problem (see
    their docstrings), so a plan without it would leave the bound. The
    sequential validator checks bounds itself; the timed one doesn't, which
    is why the action is asserted too."""
    reload_tamerlite(disable_rustamer)
    problem = problem_factory()
    assert tamerlite.engine.TamerLite.supports(problem.kind)
    with OneshotPlanner(name="tamerlite") as planner:
        res = planner.solve(problem, timeout=60)
    assert res.status == ResultStatus.SOLVED_SATISFICING
    assert required_action in _plan_action_names(res.plan)
    with PlanValidator(problem_kind=problem.kind, plan_kind=res.plan.kind) as v:
        assert v.validate(problem, res.plan)


@pytest.mark.parametrize("disable_rustamer", [True, False])
def test_unbounded_counter_needs_no_reset(disable_rustamer):
    """The control for `test_bounded_types_constrain_plans`' counter: with
    `c` unbounded, five `add`s reach the goal and nothing resets."""
    reload_tamerlite(disable_rustamer)
    problem = problems_generator.get_problem_bounded_counter(bounded=False)
    assert not problem.kind.has_bounded_types()
    with OneshotPlanner(name="tamerlite") as planner:
        res = planner.solve(problem, timeout=60)
    assert _plan_action_names(res.plan) == ["add"] * 5


@pytest.mark.parametrize("disable_rustamer", [True, False])
@pytest.mark.parametrize("compression_safe", [False, True])
def test_bounded_types_temporal(disable_rustamer, compression_safe):
    """Bounds hold along a temporal plan, also through the compression and
    `TimedToSequential` path (`compression_safe`). UP's timed validator
    doesn't check bounds, so `level` is replayed here: every fill raises it by
    3 at its start and every `empty` resets it, so it must stay within
    `[0, 5]` at every start, in time order."""
    reload_tamerlite(disable_rustamer)
    problem = problems_generator.get_problem_bounded_temporal(compression_safe)
    with OneshotPlanner(name="tamerlite") as planner:
        res = planner.solve(problem, timeout=60)
    assert res.status == ResultStatus.SOLVED_SATISFICING
    with PlanValidator(problem_kind=problem.kind, plan_kind=res.plan.kind) as v:
        assert v.validate(problem, res.plan)
    level = 0
    for _, ai, _ in sorted(res.plan.timed_actions, key=lambda t: t[0]):
        level = 0 if ai.action.name == "empty" else level + 3
        assert 0 <= level <= 5
    assert _plan_action_names(res.plan).count("empty") == 2


@pytest.mark.parametrize("disable_rustamer", [True, False])
def test_bounded_timed_effect_overflow_is_unsolvable(disable_rustamer):
    """A timed effect that always leaves a bound makes its timed event
    inapplicable, and since the timed action must fire every event, no plan
    exists."""
    reload_tamerlite(disable_rustamer)
    problem = problems_generator.get_problem_bounded_timed_effect(drainable=False)
    with OneshotPlanner(name="tamerlite") as planner:
        res = planner.solve(problem, timeout=60)
    assert res.plan is None
    assert res.status in (
        ResultStatus.UNSOLVABLE_INCOMPLETELY,
        ResultStatus.UNSOLVABLE_PROVEN,
    )


@pytest.mark.parametrize("disable_rustamer", [True, False])
@pytest.mark.parametrize(
    "problem_factory",
    [
        problems_generator.get_problem_bounded_counter,
        problems_generator.get_problem_bounded_assignment,
    ],
    ids=["counter", "assignment"],
)
def test_bounded_types_relevant_equality_parity(disable_rustamer, problem_factory):
    """A bounded fluent nothing else reads still constrains the plan with
    compaction on: `c` in the counter is kept because its own bound reads it,
    and `x` in the assignment problem is dropped while the bound on the value
    `y` it is assigned stays on `copy`. Either way the result is the one
    without compaction."""
    reload_tamerlite(disable_rustamer)
    results = []
    for relevant_equality in [True, False]:
        search = tamerlite.SearchParams(relevant_equality=relevant_equality)
        with OneshotPlanner(name="tamerlite", params={"search": search}) as planner:
            res = planner.solve(problem_factory(), timeout=60)
        assert res.status == ResultStatus.SOLVED_SATISFICING
        results.append(res)
    assert _plan_action_names(results[0].plan) == _plan_action_names(results[1].plan)
    assert (
        results[0].metrics["expanded_states"] == results[1].metrics["expanded_states"]
    )


@pytest.mark.parametrize("disable_rustamer", [True, False])
def test_bounded_initial_violation_is_proven_unsolvable(disable_rustamer):
    """An initial value outside its fluent's bound leaves no valid state to
    start from: `UNSOLVABLE_PROVEN` without expanding anything, oneshot and
    anytime."""
    reload_tamerlite(disable_rustamer)
    problem = problems_generator.get_problem_bounded_initial_violation()
    with OneshotPlanner(name="tamerlite") as planner:
        res = planner.solve(problem, timeout=60)
    assert res.status == ResultStatus.UNSOLVABLE_PROVEN
    assert res.metrics["expanded_states"] == "0"
    with AnytimePlanner(name="tamerlite") as planner:
        results = list(planner.get_solutions(problem, timeout=60))
    assert [r.status for r in results] == [ResultStatus.UNSOLVABLE_PROVEN]


@pytest.mark.parametrize("all_explicit", [True, False])
def test_bounded_default_counts_only_if_used(all_explicit):
    """An out-of-bounds default makes the initial state invalid only if some
    grounding of its fluent has no explicit initial value."""
    problem = problems_generator.get_problem_bounded_default_violation(all_explicit)
    with OneshotPlanner(name="tamerlite") as planner:
        res = planner.solve(problem, timeout=60)
    if all_explicit:
        assert res.status == ResultStatus.SOLVED_SATISFICING
        with PlanValidator(problem_kind=problem.kind) as v:
            assert v.validate(problem, res.plan)
    else:
        assert res.status == ResultStatus.UNSOLVABLE_PROVEN


@pytest.mark.parametrize("disable_rustamer", [True, False])
def test_bounded_undefined_initial_value_is_not_a_violation(disable_rustamer):
    """An undefined initial value has no value to violate a bound: `set_x`
    defines it, then `bump` raises it."""
    reload_tamerlite(disable_rustamer)
    problem = problems_generator.get_problem_bounded_undefined_initial()
    assert problem.kind.has_undefined_initial_numeric()
    with OneshotPlanner(name="tamerlite") as planner:
        res = planner.solve(problem, timeout=60)
    assert res.status == ResultStatus.SOLVED_SATISFICING
    assert _plan_action_names(res.plan) == ["set_x", "bump"]
    with PlanValidator(problem_kind=problem.kind) as v:
        assert v.validate(problem, res.plan)


def test_bound_conditions_skip_implied_sides():
    """`Encoder._bound_conditions` leaves out a side every reachable state
    already satisfies: a constant non-negative increase only needs the upper
    bound and a decrease only the lower one, both stated on the fluent, while
    a folded increase and decrease or a non-constant assignment needs both. A
    constant assignment UP accepts is within the type already, and an
    unbounded fluent has no bound."""
    problem = Problem("bound_conditions")
    c = Fluent("c", IntType(0, 10))
    g = Fluent("g", IntType())
    problem.add_fluent(c, default_initial_value=0)
    problem.add_fluent(g, default_initial_value=0)
    expected: dict[str, int] = {}

    def add(name: str, n_conditions: int, *effects) -> None:
        a = InstantaneousAction(name)
        for kind, fluent, value in effects:
            getattr(a, kind)(fluent, value)
        problem.add_action(a)
        expected[name] = n_conditions

    add("inc", 1, ("add_increase_effect", c, 2))
    add("dec", 1, ("add_decrease_effect", c, 2))
    add("mixed", 2, ("add_increase_effect", c, 3), ("add_decrease_effect", c, 1))
    add("copy", 2, ("add_effect", c, g))
    add("constant", 0, ("add_effect", c, 4))
    add("unbounded", 0, ("add_increase_effect", g, 1))
    problem.add_goal(GE(g, 1))

    lifted_problem, ground_problem, map_back_action_instance = (
        testing_utils.compile_problem(problem)
    )
    encoder = Encoder(
        ground_problem,
        lifted_problem,
        map_back_action_instance,
        symmetry_breaking=False,
        compression_safe_actions=False,
        relevance_analysis=False,
    )
    for name, n_conditions in expected.items():
        action = ground_problem.action(name)
        _, conditions, _ = encoder._convert_effects(list(action.effects))
        assert len(conditions) == n_conditions, (name, [str(c) for c in conditions])
    _, inc_conditions, _ = encoder._convert_effects(
        list(ground_problem.action("inc").effects)
    )
    _, dec_conditions, _ = encoder._convert_effects(
        list(ground_problem.action("dec").effects)
    )
    # Stated on the fluent, the shape of a guard precondition.
    assert [str(c) for c in inc_conditions] == ["(c <= 8)"]
    assert [str(c) for c in dec_conditions] == ["(2 <= c)"]


def test_only_tighter_of_guard_and_bound_is_kept():
    """Of a guard precondition and the bound condition of an effect, an event
    keeps only the one that implies the other, if any: on an int fluent
    `i > 2` implies `3 <= i`, on a real one `3 <= r` implies `r > 2`."""
    problem = problems_generator.get_problem_bounded_guards()
    lifted_problem, ground_problem, map_back_action_instance = (
        testing_utils.compile_problem(problem)
    )
    encoder = Encoder(
        ground_problem,
        lifted_problem,
        map_back_action_instance,
        symmetry_breaking=False,
        compression_safe_actions=False,
        relevance_analysis=False,
    )
    em = ground_problem.environment.expression_manager
    assert len(ground_problem.actions) == len(problem.actions)
    for action in ground_problem.actions:
        _, bounds, _ = encoder._convert_effects(list(action.effects))
        assert len(bounds) == 1, action.name
        guards = [encoder._normalize_expression(c) for c in action.preconditions]
        expected = {
            "implied": guards,
            "weaker": bounds,
            "kept": guards + bounds,
        }[action.name.split("_")[0]]
        assert encoder._convert_conditions(
            guards, bounds
        ) == encoder._converter.convert(em.And(expected)), action.name


@pytest.mark.parametrize("disable_rustamer", [True, False])
def test_merged_guards_and_bounds_keep_plans_valid(disable_rustamer):
    """With only the tighter of a guard and a bound on each event, a plan
    still respects both."""
    reload_tamerlite(disable_rustamer)
    problem = problems_generator.get_problem_bounded_guards()
    with OneshotPlanner(name="tamerlite") as planner:
        res = planner.solve(problem, timeout=60)
    assert res.status == ResultStatus.SOLVED_SATISFICING
    with PlanValidator(problem_kind=problem.kind) as v:
        assert v.validate(problem, res.plan)


@pytest.mark.parametrize(
    "c_type, expected",
    [
        (IntType(0, 3), None),
        (RealType(0, Fraction(7, 2)), None),
        (IntType(), 5),
    ],
    ids=["int", "real", "unbounded"],
)
@pytest.mark.parametrize("disable_rustamer", [True, False])
def test_hmax_explicit_respects_bounds(c_type, expected, disable_rustamer):
    """`HMaxExplicit` enumerates an effect on every reachable value, also
    those its event's bound condition excludes, and discards the results
    outside the fluent's bounds. With `c <= 3`, the goal `c >= 5` is a dead
    end and the value set of `c` stays finite; unbounded, the goal is 5
    increases away."""
    reload_tamerlite(disable_rustamer)
    from tamerlite.core import HMaxExplicit

    c = Fluent("c", c_type)
    add = InstantaneousAction("add")
    add.add_increase_effect(c, 1)
    problem = Problem("hmax_explicit_bounds")
    problem.add_fluent(c, default_initial_value=0)
    problem.add_action(add)
    problem.add_goal(GE(c, 5))

    lifted_problem, ground_problem, map_back_action_instance = (
        testing_utils.compile_problem(problem)
    )
    encoder = Encoder(
        ground_problem,
        lifted_problem,
        map_back_action_instance,
        symmetry_breaking=False,
        compression_safe_actions=False,
        relevance_analysis=False,
    )
    ss = encoder.search_space
    init_state = ss.initial_state()
    assert init_state is not None
    assert encoder.goal is not None
    heuristic = HMaxExplicit(
        encoder.actions,
        encoder.fluent_domains,
        encoder.events,
        encoder.goal,
        internal_caching=False,
        cache_value_in_state=False,
        inadmissible_numeric_heuristic_variant=False,
    )
    assert heuristic.eval(init_state, ss) == expected
