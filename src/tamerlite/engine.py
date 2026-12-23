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

import logging
import time
import warnings
import weakref
from collections.abc import Callable, Iterator, MutableMapping
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from typing import IO, Any, Protocol, cast

import unified_planning as up
import unified_planning.engines
import unified_planning.engines.mixins
from unified_planning.engines.compilers.grounder import Grounder
from unified_planning.engines.compilers.timed_to_sequential import TimedToSequential
from unified_planning.engines.compilers.undefined_initial_numeric_remover import (
    UndefinedInitialNumericRemover,
)
from unified_planning.engines.compilers.utils import get_fresh_name
from unified_planning.engines.mixins.heuristic import HeuristicGuarantee
from unified_planning.engines.plan_validator import (
    SequentialPlanValidator,
    TimeTriggeredPlanValidator,
)
from unified_planning.exceptions import (
    UPStateMissingFluentError,
    UPUnsupportedProblemTypeError,
    UPUsageError,
)
from unified_planning.model import FNode, InterpretedFunction, ProblemKind, StartTiming
from unified_planning.model.state import State
from unified_planning.plans import ActionInstance, PlanKind

from tamerlite.converter import interpreted_function_scope, new_if_cache
from tamerlite.core import (
    HFF,
    Action,
    CustomHeuristic,
    ExpansionLimitReached,
    HAdd,
    HMax,
    HMaxExplicit,
    NumericNovelty,
    astar_search,
    astar_search_memory_bounded,
    bfs_search,
    dfs_search,
    ehc_search,
    gbfs_search,
    gbfs_search_memory_bounded,
    get_fluent_value,
    multiqueue_search,
    novbfs_search,
    novbfs_search_memory_bounded,
    search_space,
    wastar_search,
    wastar_search_enumerate,
    wastar_search_memory_bounded,
)
from tamerlite.core.heuristics import Heuristic
from tamerlite.encoder import Encoder, has_interpreted_functions

logger = logging.getLogger(__name__)

credits = up.engines.Credits(
    "TamerLite",
    "FBK PSO Unit",
    "pso-tools@fbk.eu",
    "https://github.com/fbk-pso/tamerlite",
    "GPLv3",
    "Heuristic search-based temporal planner.",
    "Heuristic search-based temporal planner designed to address planning "
    "problems with rich temporal dynamics.",
)


class StateWrapper(State):
    def __init__(self, encoder: Encoder, state: search_space.State):
        self.encoder = encoder
        self.state = state
        self.problem = encoder.problem
        self.em = self.problem.environment.expression_manager

    def get_value(self, fluent: FNode) -> FNode:
        try:
            tl_fluent = self.encoder.fluent_ids[str(fluent)]
        except KeyError:
            # Either an unknown fluent, or one `relevant_equality` dropped
            # from the encoding as irrelevant -- a custom heuristic reading
            # it gets the same error either way; pass `relevant_equality=False`
            # to keep every fluent in the state.
            raise UPStateMissingFluentError(
                f"The state {self.state} does not have a value for the fluent {fluent}"
            ) from None
        v = get_fluent_value(tl_fluent, self.state)
        if fluent.type.is_bool_type():
            return self.em.Bool(cast(bool, v))
        elif fluent.type.is_int_type():
            return self.em.Int(cast(int, v))
        elif fluent.type.is_real_type():
            # `v` is not necessarily a `Fraction`: both backends normalize an
            # integral real value down to a plain `int`, and `em.Real` requires a
            # `Fraction`.
            return self.em.Real(Fraction(cast("int | Fraction", v)))
        elif fluent.type.is_user_type():
            obj = cast(search_space.ObjectNode, v).object
            return self.em.ObjectExp(
                self.problem.object(self.encoder.object_names[obj.idx])
            )
        else:
            # The encoder only gives bool, int, real and user-typed fluents a slot.
            raise AssertionError(f"Unknown value type for expression {fluent}")

    @classmethod
    def wrap_heuristic(
        cls,
        encoder: Encoder,
        heuristic: Callable[[State], float | None],
    ) -> Callable[[search_space.State], float | None]:
        """Wrap heuristic so it receives a StateWrapper instead of a State."""
        return lambda state: heuristic(cls(encoder, state))


# The names `HeuristicParams.heuristic` and `SearchParams.search` accept, as
# dispatched by `TamerLite._get_heuristic`/`TamerLite._get_search`.
_HEURISTIC_NAMES = (
    "custom",
    "blind",
    "hff",
    "hadd",
    "hmax",
    "hmax_explicit",
    "hff_no_numbers",
    "hadd_no_numbers",
    "hmax_no_numbers",
)
_SEARCH_NAMES = (
    "wastar",
    "astar",
    "gbfs",
    "dfs",
    "bfs",
    "ehc",
    "novbfs_hg",
    "novbfs_lg",
)


@dataclass(frozen=True)
class HeuristicModeParams:
    """Configures the TamerLite heuristic (UP's `Heuristic` operation mode),
    passed as `TamerLite`'s `heuristic` argument, e.g. through
    `Heuristic(problem, name="tamerlite", params={"heuristic": ...})`."""

    heuristic: str = "hff"
    inadmissible_numeric_heuristic_variant: bool = False
    disable_numeric_reasoning: bool = False
    internal_heuristic_cache: bool = False


@dataclass(frozen=True)
class HeuristicParams:
    heuristic: str | None = None
    weight: float | None = None


@dataclass(frozen=True)
class SearchParams(HeuristicParams):
    search: str = "wastar"
    internal_heuristic_cache: bool = True
    inadmissible_numeric_heuristic_variant: bool = False
    early_termination: bool = False
    weak_equality: bool = False
    relevant_equality: bool = True
    symmetry_breaking: bool = True
    compression_safe_actions: bool = True
    relevance_analysis: bool = True
    incomplete_memory_bounded_search: bool = False
    # Plan enumeration for dataset generation: every plan with at most `max_len`
    # events goes to `metrics["plans"]`; `inf` bounds by the first plan found.
    # Visited states are deduped as in the oneshot search on classical problems
    # (or with `weak_equality`), so distinct paths to equal states are not all kept.
    max_len: float | None = None
    # With max_len: keep only the shortest plans found (the search is unchanged).
    keep_only_shortest_plans: bool = False
    # With max_len: store at most this many plans, shortest first, earliest found on ties.
    max_plans: int | None = None
    # With max_len and incomplete_memory_bounded_search: False dedups through an
    # exact visited set instead of the Bloom filter (no false positives; memory
    # grows with the visited states, the open list stays bounded).
    bloom_dedup: bool = True
    # With max_len: lower the bound to the length of each shorter plan found.
    tighten_bound: bool = False


@dataclass(frozen=True)
class MultiqueueParams:
    queues: list[HeuristicParams]
    internal_heuristic_cache: bool = True
    inadmissible_numeric_heuristic_variant: bool = False
    early_termination: bool = False
    weak_equality: bool = False
    relevant_equality: bool = True
    symmetry_breaking: bool = True
    compression_safe_actions: bool = True
    relevance_analysis: bool = True


class _SearchCallable(Protocol):
    """Call signature shared by the search functions bound (via `partial`) in
    `TamerLite._get_search`; a plain `Callable[[...], ...]` can't express the
    keyword-only `weak_equality` param, which `dfs`/`bfs` don't accept."""

    def __call__(
        self,
        ss: search_space.SearchSpaceABC,
        timeout: float | None = ...,
        max_expanded_states: int | None = ...,
        early_termination: bool = ...,
        weak_equality: bool = ...,
    ) -> tuple[list[Action] | None, dict[str, str]]: ...


class _HeuristicCallable(Protocol):
    """Call signature shared by the heuristic constructors in `hh_map`
    (`_get_heuristic`): a mix of plain functions, a class, and `partial`-bound
    variants, which a plain `Callable[[...], ...]` can't unify (their join
    widens to `object`, which isn't callable)."""

    def __call__(
        self,
        actions: list[Action],
        fluent_domains: list[search_space.FluentDomain],
        events: dict[Action, list[tuple[search_space.Timing, search_space.Event]]],
        goals: search_space.Expression,
        *,
        internal_caching: bool,
        cache_value_in_state: bool,
        inadmissible_numeric_heuristic_variant: bool,
        timed_action: Action | None,
    ) -> Heuristic: ...


class _HeuristicEvaluator:
    """The state behind `TamerLite`'s Heuristic operation mode: one encoding
    of `problem` and one core heuristic over it, evaluated on UP states.

    The encoding runs without symmetry breaking, compression-safe detection,
    relevance analysis or `relevant_equality` compaction: relevance analysis
    prunes actions unreachable from the *initial* state, which would make a
    dead end of a state from which the goal is reachable only through them.

    A UP state only exposes fluent values, so it is evaluated as a state with
    no durative action in progress (`Encoder.search_state_of`).
    """

    def __init__(
        self,
        problem: "up.model.Problem",
        params: HeuristicModeParams,
    ):
        dnr = params.disable_numeric_reasoning
        constructors: dict[str, _HeuristicCallable] = {
            "hff": partial(HFF, disable_numeric_reasoning=dnr),
            "hadd": partial(HAdd, disable_numeric_reasoning=dnr),
            "hmax": partial(HMax, disable_numeric_reasoning=dnr),
        }
        if params.heuristic not in constructors:
            raise UPUsageError(
                f"Unknown heuristic '{params.heuristic}'. "
                f"Supported values are: {', '.join(constructors)}."
            )
        kind = problem.kind
        if kind.has_undefined_initial_numeric():
            raise UPUnsupportedProblemTypeError(
                "The TamerLite heuristic does not support numeric fluents with "
                "undefined initial values."
            )
        if kind.has_timed_effects() or kind.has_timed_goals():
            # A UP state can't express how far the timed effects and goals
            # have progressed (`Encoder.timed_action`).
            raise UPUnsupportedProblemTypeError(
                "The TamerLite heuristic does not support timed effects or timed goals."
            )
        # The encoding registers interpreted-function callables, whose
        # `func_id`s must stay valid for as long as `value()` can be called:
        # the scope stays open until `release_interpreted_functions()`, or
        # until this object is garbage-collected (see
        # `interpreted_function_scope`).
        self._finalizer: weakref.finalize | None = None
        if has_interpreted_functions(kind):
            scope = interpreted_function_scope()
            scope.__enter__()
            self._finalizer = weakref.finalize(self, scope.__exit__, None, None, None)
        try:
            ground_problem, map_back_action_instance = _ground(problem)
            encoder = Encoder(
                ground_problem,
                problem,
                map_back_action_instance,
                symmetry_breaking=False,
                compression_safe_actions=False,
                relevance_analysis=False,
                relevant_equality=False,
                if_cache=new_if_cache(),
                if_wrappers={},
            )
            assert encoder.goal is not None
            actions = encoder.considered_actions
            self._heuristic = constructors[params.heuristic](
                actions,
                encoder.fluent_domains,
                {a: encoder.events[a] for a in actions},
                encoder.goal,
                internal_caching=params.internal_heuristic_cache,
                cache_value_in_state=False,
                inadmissible_numeric_heuristic_variant=(
                    params.inadmissible_numeric_heuristic_variant
                ),
                timed_action=None,
            )
        except BaseException:
            self.release_interpreted_functions()
            raise
        self._encoder = encoder
        self._search_space = encoder.search_space

    def value(self, state: State) -> float | None:
        ss = self._search_space
        return self._heuristic.eval(self._encoder.search_state_of(state), ss)

    def release_interpreted_functions(self) -> None:
        if self._finalizer is not None:
            self._finalizer()


class TamerLite(
    unified_planning.engines.Engine,
    unified_planning.engines.mixins.OneshotPlannerMixin,
    unified_planning.engines.mixins.AnytimePlannerMixin,
    unified_planning.engines.mixins.HeuristicMixin,
):
    """TamerLite planner (`OneshotPlanner`/`AnytimePlanner`, configured by
    `search`) and heuristic (`Heuristic`, built when `problem` is given and
    configured by `heuristic`). One instance can be both, and `value` and
    `solve` can be interleaved, including `solve(problem, heuristic=self.value)`:
    each solve builds its own encoding, and the heuristic's open
    `interpreted_function_scope` keeps its `func_id`s valid across solves.

    As a heuristic, `value(state)` is the delete-relaxation estimate
    (`heuristic`: `hff`, `hadd` or `hmax`) of the number of remaining actions
    -- events, on a temporal problem -- regardless of the quality metric, or
    `None` when the relaxation proves the goal unreachable. `hmax` is also
    admissible in that count, which `guarantees` cannot express since it is
    the same for every configuration."""

    def __init__(
        self,
        search: SearchParams | MultiqueueParams | None = None,
        heuristic: HeuristicModeParams | None = None,
        problem: "up.model.AbstractProblem | None" = None,
        error_on_failed_checks: bool = True,
    ):
        unified_planning.engines.Engine.__init__(self)
        up.engines.mixins.OneshotPlannerMixin.__init__(self)
        if search is not None and not isinstance(
            search, (SearchParams, MultiqueueParams)
        ):
            raise UPUsageError("search must be a SearchParams or a MultiqueueParams.")
        if heuristic is not None and not isinstance(heuristic, HeuristicModeParams):
            raise UPUsageError("heuristic must be a HeuristicModeParams.")
        self._params = search if search is not None else SearchParams()
        self._check_names(self._params)
        self._heuristic_evaluator: _HeuristicEvaluator | None = None
        if problem is None:
            if heuristic is not None:
                raise UPUsageError(
                    "heuristic configures the TamerLite heuristic, which needs a "
                    "problem."
                )
            return
        if not isinstance(problem, up.model.Problem):
            raise UPUsageError("The TamerLite heuristic only supports a Problem.")
        up.engines.mixins.HeuristicMixin.__init__(self, problem, error_on_failed_checks)
        self._heuristic_evaluator = _HeuristicEvaluator(
            problem, heuristic if heuristic is not None else HeuristicModeParams()
        )

    @property
    def name(self) -> str:
        return "TamerLite"

    @staticmethod
    def get_credits(**kwargs) -> up.engines.Credits | None:
        return credits

    @staticmethod
    def supported_kind() -> ProblemKind:
        supported_kind = ProblemKind()
        supported_kind.set_problem_class("ACTION_BASED")
        supported_kind.set_time("CONTINUOUS_TIME")
        supported_kind.set_time("INTERMEDIATE_CONDITIONS_AND_EFFECTS")
        supported_kind.set_time("DURATION_INEQUALITIES")
        supported_kind.set_time("TIMED_EFFECTS")
        supported_kind.set_time("TIMED_GOALS")
        supported_kind.set_expression_duration("STATIC_FLUENTS_IN_DURATIONS")
        supported_kind.set_expression_duration("FLUENTS_IN_DURATIONS")
        supported_kind.set_expression_duration("INT_TYPE_DURATIONS")
        supported_kind.set_expression_duration("REAL_TYPE_DURATIONS")
        supported_kind.set_numbers("DISCRETE_NUMBERS")
        supported_kind.set_numbers("CONTINUOUS_NUMBERS")
        supported_kind.set_problem_type("SIMPLE_NUMERIC_PLANNING")
        supported_kind.set_problem_type("GENERAL_NUMERIC_PLANNING")
        supported_kind.set_typing("FLAT_TYPING")
        supported_kind.set_typing("HIERARCHICAL_TYPING")
        supported_kind.set_parameters("BOOL_FLUENT_PARAMETERS")
        supported_kind.set_parameters("BOUNDED_INT_FLUENT_PARAMETERS")
        supported_kind.set_parameters("BOOL_ACTION_PARAMETERS")
        supported_kind.set_parameters("BOUNDED_INT_ACTION_PARAMETERS")
        supported_kind.set_effects_kind("INCREASE_EFFECTS")
        supported_kind.set_effects_kind("DECREASE_EFFECTS")
        supported_kind.set_effects_kind("STATIC_FLUENTS_IN_BOOLEAN_ASSIGNMENTS")
        supported_kind.set_effects_kind("FLUENTS_IN_BOOLEAN_ASSIGNMENTS")
        supported_kind.set_effects_kind("STATIC_FLUENTS_IN_NUMERIC_ASSIGNMENTS")
        supported_kind.set_effects_kind("FLUENTS_IN_NUMERIC_ASSIGNMENTS")
        supported_kind.set_effects_kind("STATIC_FLUENTS_IN_OBJECT_ASSIGNMENTS")
        supported_kind.set_effects_kind("FLUENTS_IN_OBJECT_ASSIGNMENTS")
        supported_kind.set_conditions_kind("NEGATIVE_CONDITIONS")
        supported_kind.set_conditions_kind("DISJUNCTIVE_CONDITIONS")
        supported_kind.set_conditions_kind("EQUALITIES")
        supported_kind.set_conditions_kind("EXISTENTIAL_CONDITIONS")
        supported_kind.set_conditions_kind("UNIVERSAL_CONDITIONS")
        supported_kind.set_conditions_kind("INTERPRETED_FUNCTIONS_IN_CONDITIONS")
        supported_kind.set_effects_kind("INTERPRETED_FUNCTIONS_IN_BOOLEAN_ASSIGNMENTS")
        supported_kind.set_effects_kind("INTERPRETED_FUNCTIONS_IN_NUMERIC_ASSIGNMENTS")
        supported_kind.set_effects_kind("INTERPRETED_FUNCTIONS_IN_OBJECT_ASSIGNMENTS")
        supported_kind.set_expression_duration("INTERPRETED_FUNCTIONS_IN_DURATIONS")
        supported_kind.set_fluents_type("NUMERIC_FLUENTS")
        supported_kind.set_fluents_type("OBJECT_FLUENTS")
        supported_kind.set_fluents_type("INT_FLUENTS")
        supported_kind.set_fluents_type("REAL_FLUENTS")
        supported_kind.set_quality_metrics("ACTIONS_COST")
        supported_kind.set_quality_metrics("FINAL_VALUE")
        supported_kind.set_quality_metrics("MAKESPAN")
        supported_kind.set_quality_metrics("PLAN_LENGTH")
        supported_kind.set_actions_cost_kind("INT_NUMBERS_IN_ACTIONS_COST")
        supported_kind.set_actions_cost_kind("REAL_NUMBERS_IN_ACTIONS_COST")
        supported_kind.set_actions_cost_kind("STATIC_FLUENTS_IN_ACTIONS_COST")
        supported_kind.set_actions_cost_kind("FLUENTS_IN_ACTIONS_COST")
        supported_kind.set_initial_state("UNDEFINED_INITIAL_NUMERIC")
        return supported_kind

    @staticmethod
    def supports(problem_kind: "up.model.ProblemKind") -> bool:
        return bool(problem_kind <= TamerLite.supported_kind())

    @staticmethod
    def satisfies(optimality_guarantee: up.engines.OptimalityGuarantee) -> bool:
        return bool(optimality_guarantee == up.engines.OptimalityGuarantee.SATISFICING)

    @staticmethod
    def ensures(anytime_guarantee: up.engines.AnytimeGuarantee) -> bool:
        return bool(anytime_guarantee == up.engines.AnytimeGuarantee.INCREASING_QUALITY)

    @staticmethod
    def guarantees(heuristic_guarantee: HeuristicGuarantee) -> bool:
        """`GOAL_AWARE | SAFE`, for every configuration (this is static).

        - GOAL_AWARE: in a goal state every goal leaf costs 0.
        - SAFE: only a relaxed-unreachable goal yields `None`; a false complex
          numeric or interpreted-function condition costs 1, never `inf`.
        - Not ADMISSIBLE: hff/hadd overestimate (hmax does not, in actions).
        """
        return heuristic_guarantee in (
            HeuristicGuarantee.GOAL_AWARE | HeuristicGuarantee.SAFE
        )

    def _value(self, state: State) -> float | None:
        if self._heuristic_evaluator is None:
            raise UPUsageError(
                "This TamerLite instance was not built as a heuristic (no problem "
                "was given), or it was destroyed."
            )
        return self._heuristic_evaluator.value(state)

    def destroy(self) -> None:
        if self._heuristic_evaluator is not None:
            self._heuristic_evaluator.release_interpreted_functions()
            self._heuristic_evaluator = None

    @staticmethod
    def _check_names(params: SearchParams | MultiqueueParams) -> None:
        """Raises `UPUsageError` for a heuristic or search name `params`
        selects but TamerLite doesn't know."""
        queues = params.queues if isinstance(params, MultiqueueParams) else [params]
        for q in queues:
            if q.heuristic is not None and q.heuristic not in _HEURISTIC_NAMES:
                raise UPUsageError(
                    f"Unknown heuristic '{q.heuristic}'. "
                    f"Supported values are: {', '.join(_HEURISTIC_NAMES)}."
                )
        if isinstance(params, SearchParams) and params.search not in _SEARCH_NAMES:
            raise UPUsageError(
                f"Unknown search '{params.search}'. "
                f"Supported values are: {', '.join(_SEARCH_NAMES)}."
            )

    @staticmethod
    def _heuristic_name(
        params: HeuristicParams, heuristic: Callable[[State], float | None] | None
    ) -> str:
        """The heuristic `params` selects: its explicit name, else `custom`
        when a heuristic callable is given, else `hff`."""
        if params.heuristic is None:
            return "custom" if heuristic is not None else "hff"
        return params.heuristic

    def _get_heuristic(
        self,
        params: HeuristicParams,
        heuristic: Callable[[State], float | None] | None,
        encoder: Encoder,
        inadmissible_numeric_heuristic_variant: bool,
        internal_heuristic_cache: bool,
        cache_heuristic_in_state: bool = False,
    ) -> tuple[Heuristic, float]:
        assert encoder.goal is not None
        h_name = self._heuristic_name(params, heuristic)

        if h_name == "custom":
            if heuristic is None:
                raise UPUsageError(
                    "heuristic='custom' needs a heuristic callable passed to solve()."
                )
            h: Heuristic = CustomHeuristic(
                StateWrapper.wrap_heuristic(encoder, heuristic),
                cache_heuristic_in_state,
            )
            w = 1.0 if params.weight is None else params.weight

        elif h_name == "blind":
            h = CustomHeuristic(lambda x: 0.0, cache_heuristic_in_state)
            w = 0.0

        else:
            hh_map: dict[str, _HeuristicCallable] = {
                "hff": HFF,
                "hadd": HAdd,
                "hmax": HMax,
                "hmax_explicit": HMaxExplicit,
                "hff_no_numbers": partial(HFF, disable_numeric_reasoning=True),
                "hadd_no_numbers": partial(HAdd, disable_numeric_reasoning=True),
                "hmax_no_numbers": partial(HMax, disable_numeric_reasoning=True),
            }
            # `_check_names` rejected any other name when `TamerLite` was built.
            assert h_name in hh_map, f"Unknown heuristic '{h_name}'"

            # `considered_actions` is the same action set the search will
            # actually expand: `relevant_actions` if relevance analysis
            # narrowed it, else `applicable_actions`.
            # `encoder.fluent_domains`/`encoder.goal` already describe the
            # (possibly `relevant_equality`-compacted) encoding, so no
            # separate fluent restriction is needed here.
            # Every considered action has an `events` entry (`SearchSpace`
            # checks it), and both follow `Encoder._actions` order, so this
            # is the considered-only slice of `events`, in its own order.
            considered_actions = encoder.considered_actions
            events = {a: encoder.events[a] for a in considered_actions}
            h = hh_map[h_name](
                considered_actions,
                encoder.fluent_domains,
                events,
                encoder.goal,
                internal_caching=internal_heuristic_cache,
                cache_value_in_state=cache_heuristic_in_state,
                inadmissible_numeric_heuristic_variant=inadmissible_numeric_heuristic_variant,
                timed_action=encoder.timed_action,
            )
            w = 0.8 if params.weight is None else params.weight

        return h, w

    def _get_search(
        self,
        params: SearchParams,
        encoder: Encoder,
        heuristic: Callable[[State], float | None] | None,
    ) -> tuple[str, _SearchCallable]:
        """Selects and binds the search callable for `params.search`,
        building the heuristic it needs along the way (`dfs`/`bfs` build one
        too and just never read it).

        `heuristic` is the optional custom heuristic *callable* passed to
        `solve()`/`get_solutions()` -- `params.heuristic` is the separate
        heuristic *name* string `_get_heuristic` dispatches on."""
        search_name = params.search
        internal_heuristic_cache = (
            params.internal_heuristic_cache and encoder.search_space.is_temporal
        )
        incomplete_memory_bounded_search = params.incomplete_memory_bounded_search

        h, weight = self._get_heuristic(
            params,
            heuristic,
            encoder,
            params.inadmissible_numeric_heuristic_variant,
            internal_heuristic_cache,
        )

        if search_name == "wastar":
            if incomplete_memory_bounded_search:
                search = partial(
                    wastar_search_memory_bounded, heuristic=h, weight=weight
                )
            else:
                search = partial(wastar_search, heuristic=h, weight=weight)
        elif search_name == "astar":
            if incomplete_memory_bounded_search:
                search = partial(astar_search_memory_bounded, heuristic=h)
            else:
                search = partial(astar_search, heuristic=h)
        elif search_name == "gbfs":
            if incomplete_memory_bounded_search:
                search = partial(gbfs_search_memory_bounded, heuristic=h)
            else:
                search = partial(gbfs_search, heuristic=h)
        elif search_name == "dfs":
            search = partial(dfs_search)
        elif search_name == "bfs":
            search = partial(bfs_search)
        elif search_name == "ehc":
            search = partial(ehc_search, heuristic=h)
        elif search_name in ("novbfs_hg", "novbfs_lg"):
            # novbfs uses the raw heuristic value both as its novelty
            # partition (`floor(h)`) and as the tie-break after novelty, so a
            # weight has nothing to scale.
            if params.weight is not None:
                warnings.warn(
                    "novbfs_hg/novbfs_lg do not use a heuristic weight; the "
                    "configured weight is ignored.",
                    stacklevel=2,
                )
            assert encoder.goal is not None
            novelty_tracker = NumericNovelty(
                {a: encoder.events[a] for a in encoder.considered_actions},
                encoder.goal,
                encoder.fluent_domains,
            )
            search = partial(
                novbfs_search_memory_bounded
                if incomplete_memory_bounded_search
                else novbfs_search,
                heuristic=h,
                novelty=novelty_tracker,
                prefer_higher_g=(search_name == "novbfs_hg"),
            )
        else:
            # `_check_names` rejected any other name when `TamerLite` was built.
            raise AssertionError(f"Unknown search '{search_name}'")

        return search_name, search

    def _make_search_space(self, encoder: Encoder) -> search_space.SearchSpaceABC:
        """Return the search space the search runs on.

        Returning anything other than the encoder's `SearchSpace` while the
        Rust core is in use requires changing `rustamer` to accept it.
        """
        return encoder.search_space

    def _compile_problem(
        self, problem: "up.model.Problem"
    ) -> tuple[
        "up.model.Problem",
        "up.model.Problem",
        Callable[[ActionInstance], ActionInstance | None],
    ]:
        kind = problem.kind
        undefined_map_back_action_instance: Callable[
            [ActionInstance], ActionInstance | None
        ]
        if kind.has_undefined_initial_numeric():
            undefined_initial_numeric_remover = UndefinedInitialNumericRemover()
            compilation_res = undefined_initial_numeric_remover.compile(problem)
            assert compilation_res.map_back_action_instance is not None
            undefined_map_back_action_instance = (
                compilation_res.map_back_action_instance
            )
            problem = cast("up.model.Problem", compilation_res.problem)
        else:

            def undefined_map_back_action_instance(
                ai: ActionInstance,
            ) -> ActionInstance | None:
                return ai

        ground_problem, ground_map_back_action_instance = _ground(problem)
        lifted_problem = problem

        def map_back_action_instance(
            ai: ActionInstance,
        ) -> ActionInstance | None:
            lifted_ai = ground_map_back_action_instance(ai)
            if lifted_ai is None:
                return None
            return undefined_map_back_action_instance(lifted_ai)

        return lifted_problem, ground_problem, map_back_action_instance

    @staticmethod
    def _check_anytime_metrics(problem: "up.model.Problem") -> None:
        """Raises `UPUnsupportedProblemTypeError` for quality metrics the
        anytime improvement loop can't bound."""
        metrics = problem.quality_metrics
        if len(metrics) == 0:
            return
        if len(metrics) > 1:
            raise UPUnsupportedProblemTypeError(
                "TamerLite does not support multiple quality metrics."
            )
        metric = metrics[0]
        if metric.is_minimize_sequential_plan_length() and any(
            not isinstance(a, up.model.InstantaneousAction) for a in problem.actions
        ):
            raise UPUnsupportedProblemTypeError(
                "TamerLite supports the plan length metric only with "
                "instantaneous actions."
            )
        if (
            metric.is_minimize_makespan()
            and all(
                isinstance(a, up.model.InstantaneousAction) for a in problem.actions
            )
            and not problem.timed_effects
            and not problem.timed_goals
        ):
            # The plan is sequential, and UP's validator gives a sequential
            # plan no makespan to improve on.
            raise UPUnsupportedProblemTypeError(
                "TamerLite supports the makespan metric only on temporal problems."
            )
        if not any(
            (
                metric.is_minimize_expression_on_final_state(),
                metric.is_maximize_expression_on_final_state(),
                metric.is_minimize_sequential_plan_length(),
                metric.is_minimize_action_costs(),
                metric.is_minimize_makespan(),
            )
        ):
            raise UPUnsupportedProblemTypeError(
                f"TamerLite does not support the quality metric {metric}."
            )

    def _unsupported_result(
        self, error: UPUnsupportedProblemTypeError
    ) -> up.engines.PlanGenerationResult:
        """The result reporting that `error` names a feature of the problem
        TamerLite doesn't support."""
        logger.info("Unsupported problem: %s", error)
        return up.engines.PlanGenerationResult(
            up.engines.PlanGenerationResultStatus.UNSUPPORTED_PROBLEM,
            None,
            self.name,
            log_messages=[up.engines.LogMessage(up.engines.LogLevel.ERROR, str(error))],
        )

    def _get_solutions_with_params(
        self,
        problem: "up.model.AbstractProblem",
        timeout: float | None = None,
        output_stream: IO[str] | None = None,
        warm_start_plan: up.plans.Plan | None = None,
        **kwargs,
    ) -> Iterator["up.engines.results.PlanGenerationResult"]:
        assert isinstance(problem, up.model.Problem)
        try:
            self._check_anytime_metrics(problem)
        except UPUnsupportedProblemTypeError as e:
            yield self._unsupported_result(e)
            return

        # Brackets this whole run -- including every suspension between
        # `yield`s below, not just the synchronous work in between -- so
        # `clear_interpreted_function_cache` never runs while this generator
        # could still resume and evaluate a `func_id` it registered. See
        # `interpreted_function_scope`'s docstring (converter.py).
        with interpreted_function_scope():
            yield from self._anytime_solutions(
                problem, timeout=timeout, output_stream=output_stream
            )

    def _anytime_solutions(
        self,
        problem: "up.model.Problem",
        timeout: float | None = None,
        output_stream: IO[str] | None = None,
    ) -> Iterator["up.engines.results.PlanGenerationResult"]:
        start_time = time.monotonic()
        em = problem.environment.expression_manager
        tm = problem.environment.type_manager

        try:
            lifted_problem, ground_problem, map_back_action_instance = (
                self._compile_problem(problem)
            )
        except UPUnsupportedProblemTypeError as e:
            yield self._unsupported_result(e)
            return
        original_problem = problem

        # Share one interpreted functions cache across every `_solve_ground_problem`
        # call in this anytime run (see `Converter._if_cache`) instead of recomputing
        # from scratch each time.
        if_cache: MutableMapping[tuple[InterpretedFunction, tuple], Any] = (
            new_if_cache()
        )
        # Likewise for the wrapper closures themselves (`Converter._if_wrappers`) --
        # safe because object numbering never changes across this run's re-encodes.
        # Sharing them is what lets the Rust backend's own IF_RESULTS cache persist
        # across re-encodes too, since its `func_id`s are keyed on wrapper identity.
        if_wrappers: dict[InterpretedFunction, Callable] = {}

        # `lifted_problem` is the same object across every `_solve_ground_problem`
        # call this run makes (the loop below only ever mutates/clones the
        # *ground* problem), so compute this once here rather than paying for
        # `Problem.kind`'s from-scratch full-problem scan on every iteration --
        # and skip it entirely when symmetry breaking (its only consumer) is off.
        lifted_problem_kind = (
            lifted_problem.kind if self._params.symmetry_breaking else None
        )

        logger.info(
            "Solving '%s' (anytime): actions=%d fluents=%d",
            ground_problem.name,
            len(list(ground_problem.actions)),
            len(list(ground_problem.fluents)),
        )
        elapsed_time = time.monotonic() - start_time
        # Only the first solve is guarded: each improvement step re-encodes the
        # same problem plus a quality bound, so an unsupported feature there
        # would be a bug in that bound's encoding.
        try:
            res, _, _ = self._solve_ground_problem(
                lifted_problem,
                ground_problem,
                map_back_action_instance,
                timeout=timeout - elapsed_time if timeout is not None else None,
                output_stream=output_stream,
                lifted_problem_kind=lifted_problem_kind,
                is_intermediate_solution=True,
                if_cache=if_cache,
                if_wrappers=if_wrappers,
            )
        except UPUnsupportedProblemTypeError as e:
            yield self._unsupported_result(e)
            return
        if res.plan is not None:
            logger.info(
                "Initial solution found in %.3fs: %s",
                time.monotonic() - start_time,
                res.metrics,
            )
        else:
            logger.info(
                "No initial solution found in %.3fs", time.monotonic() - start_time
            )
        yield res
        if res.plan is None:
            return

        quality_metric: up.model.metrics.PlanQualityMetric | None
        if len(ground_problem.quality_metrics) == 0:
            if res.plan.kind == PlanKind.SEQUENTIAL_PLAN:
                quality_metric = up.model.metrics.MinimizeSequentialPlanLength()
            elif res.plan.kind == PlanKind.TIME_TRIGGERED_PLAN:
                quality_metric = up.model.metrics.MinimizeMakespan()
            else:
                raise AssertionError(f"Unknown plan type {res.plan.kind}")

            ground_problem.add_quality_metric(quality_metric)
        else:
            quality_metric = None

        validator: SequentialPlanValidator | TimeTriggeredPlanValidator
        if res.plan.kind == PlanKind.SEQUENTIAL_PLAN:
            validator = SequentialPlanValidator()
        elif res.plan.kind == PlanKind.TIME_TRIGGERED_PLAN:
            validator = TimeTriggeredPlanValidator()
        else:
            raise AssertionError(f"Unknown plan type {res.plan.kind}")

        def validate_plan(
            problem: "up.model.Problem", plan: up.plans.Plan
        ) -> up.engines.results.ValidationResult:
            if quality_metric is not None:
                problem.add_quality_metric(quality_metric)
                res = validator.validate(problem, plan)
                problem.clear_quality_metrics()
            else:
                res = validator.validate(problem, plan)
            return res

        prev_res = up.engines.PlanGenerationResult(
            res.status, res.plan, res.engine_name, res.metrics, res.log_messages
        )
        ground_problem_actions = {a.name: a for a in ground_problem.actions}
        while res.status == up.engines.PlanGenerationResultStatus.INTERMEDIATE:
            val_res = validate_plan(original_problem, res.plan)
            assert val_res
            assert (
                val_res.metric_evaluations is not None
                and len(val_res.metric_evaluations) == 1
            ), "Expected metric evaluations for plan validation result"

            problem = cast("up.model.Problem", ground_problem.clone())
            exp = None
            deadline = None
            m, v = next(iter(val_res.metric_evaluations.items()))
            logger.info("Searching for improvement over current quality: %s", v)
            if m.is_minimize_expression_on_final_state():
                exp = em.LT(
                    cast(up.model.metrics.MinimizeExpressionOnFinalState, m).expression,
                    v,
                )
            elif m.is_maximize_expression_on_final_state():
                exp = em.GT(
                    cast(up.model.metrics.MaximizeExpressionOnFinalState, m).expression,
                    v,
                )
            elif m.is_minimize_sequential_plan_length():
                plan_length = up.model.Fluent(
                    get_fresh_name(problem, "plan_length"), tm.IntType(0)
                )
                problem.add_fluent(plan_length, default_initial_value=0)
                for a in problem.actions:
                    # `_check_anytime_metrics` rejects a declared plan-length
                    # metric with durative actions, and the implicit one is only
                    # added for a sequential plan.
                    assert isinstance(a, up.model.InstantaneousAction), (
                        "Only instantaneous actions supported for plan length metric"
                    )
                    a.add_increase_effect(plan_length, 1)
                exp = em.LT(plan_length, v)
            elif m.is_minimize_action_costs():
                m = cast(
                    up.model.metrics.MinimizeActionCosts,
                    next(iter(problem.quality_metrics)),
                )
                actions_cost = up.model.Fluent(
                    get_fresh_name(problem, "actions_cost"),
                    tm.RealType(lower_bound=0.0),
                )
                problem.add_fluent(actions_cost, default_initial_value=0)
                for a in problem.actions:
                    cost = m.costs.get(a, m.default)
                    if cost is None:
                        continue
                    if isinstance(a, up.model.InstantaneousAction):
                        a.add_increase_effect(actions_cost, cost)
                    elif isinstance(a, up.model.DurativeAction):
                        a.add_increase_effect(StartTiming(), actions_cost, cost)
                    else:
                        raise AssertionError(f"Unknown action type {type(a)}")
                exp = em.LT(actions_cost, v)
            elif m.is_minimize_makespan():
                deadline = Fraction(v)
            else:
                # `_check_anytime_metrics` rejects any other metric.
                raise AssertionError(f"Unknown metric type for metric {m}")

            if exp is not None:
                for a in problem.actions:
                    if isinstance(a, up.model.InstantaneousAction):
                        a.add_precondition(exp)
                    elif isinstance(a, up.model.DurativeAction):
                        a.add_condition(StartTiming(), exp)
                problem.add_goal(exp)
            else:
                assert deadline is not None

            def new_map_back_action_instance(
                ai: ActionInstance,
            ) -> ActionInstance | None:
                action = ground_problem_actions.get(ai.action.name)
                if action is not None:
                    return map_back_action_instance(action())
                return None

            elapsed_time = time.monotonic() - start_time
            res, solution_might_exist, is_any_action_compression_safe = (
                self._solve_ground_problem(
                    lifted_problem,
                    problem,
                    new_map_back_action_instance,
                    timeout=timeout - elapsed_time if timeout is not None else None,
                    output_stream=output_stream,
                    deadline=deadline,
                    is_intermediate_solution=True,
                    if_cache=if_cache,
                    if_wrappers=if_wrappers,
                    lifted_problem_kind=lifted_problem_kind,
                )
            )
            if res.status in (
                up.engines.PlanGenerationResultStatus.UNSOLVABLE_INCOMPLETELY,
                up.engines.PlanGenerationResultStatus.UNSOLVABLE_PROVEN,
            ):
                # A proven-unsolvable improvement step means no better plan
                # exists at all, whatever the search or compression.
                if len(lifted_problem.quality_metrics) == 0 or (
                    res.status
                    == up.engines.PlanGenerationResultStatus.UNSOLVABLE_INCOMPLETELY
                    and (
                        solution_might_exist
                        or (m.is_minimize_makespan() and is_any_action_compression_safe)
                    )
                ):
                    prev_res.status = (
                        up.engines.PlanGenerationResultStatus.SOLVED_SATISFICING
                    )
                else:
                    prev_res.status = (
                        up.engines.PlanGenerationResultStatus.SOLVED_OPTIMALLY
                    )
                logger.info(
                    "No further improvement found, terminating with status: %s",
                    prev_res.status,
                )
                yield prev_res
            elif res.status == up.engines.PlanGenerationResultStatus.TIMEOUT:
                prev_res.status = up.engines.PlanGenerationResultStatus.TIMEOUT
                logger.info("Search timed out during improvement")
                yield prev_res
            else:
                assert res.plan is not None
                logger.info("Improved solution found: %s", res.metrics)
                yield res

            prev_res = up.engines.PlanGenerationResult(
                res.status, res.plan, res.engine_name, res.metrics, res.log_messages
            )

    def _get_solutions(
        self,
        problem: "up.model.AbstractProblem",
        timeout: float | None = None,
        output_stream: IO[str] | None = None,
    ) -> Iterator[up.engines.results.PlanGenerationResult]:
        return self._get_solutions_with_params(problem, timeout, output_stream)

    def _solve(
        self,
        problem: "up.model.AbstractProblem",
        heuristic: Callable[[State], float | None] | None = None,
        timeout: float | None = None,
        output_stream: IO[str] | None = None,
    ) -> "up.engines.results.PlanGenerationResult":
        return self._solve_with_params(problem, heuristic, timeout, output_stream)

    def _solve_with_params(
        self,
        problem: "up.model.AbstractProblem",
        heuristic: Callable[[State], float | None] | None = None,
        timeout: float | None = None,
        output_stream: IO[str] | None = None,
        warm_start_plan: up.plans.Plan | None = None,
        max_expanded_states: int | None = None,
        **kwargs,
    ) -> "up.engines.results.PlanGenerationResult":
        """Oneshot solve. `max_expanded_states` caps how many states each
        search run may expand (`None`: unlimited); hitting it returns an
        `UNSOLVABLE_INCOMPLETELY` result whose `expanded_states` metric is the
        limit. The `weak_equality` retry is a separate run with its own
        budget."""
        if kwargs:
            raise TypeError(
                f"Unexpected keyword arguments for {self.name}: {sorted(kwargs)}"
            )
        if warm_start_plan is not None:
            warnings.warn(
                f"{self.name} does not support warm_start_plan; it is ignored.",
                stacklevel=3,
            )
        if max_expanded_states is not None:
            if isinstance(max_expanded_states, bool) or not isinstance(
                max_expanded_states, int
            ):
                raise TypeError(
                    "max_expanded_states must be an int or None, got "
                    f"{type(max_expanded_states).__name__}"
                )
            if max_expanded_states < 0:
                raise ValueError(
                    f"max_expanded_states must be >= 0, got {max_expanded_states}"
                )
        assert isinstance(problem, up.model.Problem)
        start_time = time.monotonic()
        try:
            lifted_problem, ground_problem, map_back_action_instance = (
                self._compile_problem(problem)
            )
            elapsed_time = time.monotonic() - start_time
            logger.info(
                "Solving '%s': actions=%d fluents=%d",
                ground_problem.name,
                len(list(ground_problem.actions)),
                len(list(ground_problem.fluents)),
            )
            # See `interpreted_function_scope`'s docstring (converter.py):
            # brackets this standalone solve so `clear_interpreted_function_cache`
            # never runs while it -- or a concurrently suspended anytime
            # generator -- could still resume and evaluate a `func_id` it
            # registered.
            with interpreted_function_scope():
                res, _, _ = self._solve_ground_problem(
                    lifted_problem,
                    ground_problem,
                    map_back_action_instance,
                    heuristic=heuristic,
                    timeout=timeout - elapsed_time if timeout is not None else None,
                    max_expanded_states=max_expanded_states,
                    output_stream=output_stream,
                    is_intermediate_solution=False,
                )
        except UPUnsupportedProblemTypeError as e:
            return self._unsupported_result(e)
        if res.plan is not None:
            logger.info(
                "Solution found in %.3fs: %s",
                time.monotonic() - start_time,
                res.metrics,
            )
        else:
            logger.info(
                "No solution found in %.3fs: %s",
                time.monotonic() - start_time,
                res.metrics,
            )
        return res

    def _heuristic_may_prune_solvable(
        self,
        params: HeuristicParams,
        heuristic: Callable[[State], float | None] | None,
    ) -> bool:
        """Whether the heuristic `params` selects can return `None` -- a dead
        end, which every search prunes -- on a state a plan exists from.

        Only a custom heuristic can: it is an arbitrary callable, free to
        return `None`. The built-in ones report a dead end only when the goal
        is unreachable in their relaxation, under either numeric variant.
        """
        return self._heuristic_name(params, heuristic) == "custom"

    def _search_is_complete(
        self,
        search_name: str,
        heuristic: Callable[[State], float | None] | None,
    ) -> bool:
        """Whether `search_name`, run with `self._params`, proves that no plan
        exists when it returns none -- what lets `_anytime_solutions` report
        the incumbent as `SOLVED_OPTIMALLY` after an empty improvement search.

        - `dfs`/`bfs` read no heuristic and neither bound nor dedup their
          open list, so they only give up once the space is exhausted.
        - A heuristic that may prune a solvable state
          (`_heuristic_may_prune_solvable`) makes any other search
          incomplete. For multiqueue it takes just one such queue:
          `multiqueue_search` stops as soon as any queue runs empty, so a
          state that queue pruned can be left unexpanded in the others.
        - `ehc` discards its open list whenever a successor improves the best
          heuristic value, so states it dropped are never revisited.
        - `incomplete_memory_bounded_search` evicts open-list items once the
          queue is full and dedups through a Bloom filter, whose false
          positives drop unvisited states (`dfs`/`bfs`/`ehc` ignore it).
        """
        if search_name in ("dfs", "bfs"):
            return True
        if isinstance(self._params, MultiqueueParams):
            return not any(
                self._heuristic_may_prune_solvable(q, heuristic)
                for q in self._params.queues
            )
        if self._heuristic_may_prune_solvable(self._params, heuristic):
            return False
        return (
            search_name != "ehc" and not self._params.incomplete_memory_bounded_search
        )

    def _enumerate_plans(
        self,
        encoder: Encoder,
        original_encoder: Encoder,
        expand_compressed: bool,
        ss: search_space.SearchSpaceABC,
        heuristic: Callable[[State], float | None] | None,
        timeout: float | None,
    ) -> "up.engines.results.PlanGenerationResult":
        """Runs `wastar_search_enumerate` and stores every plan in
        `metrics["plans"]` as ground action names, one name per event (the
        format of the `rust_anytime` branch). Visited states are deduped as in
        the oneshot search on classical problems (or with `weak_equality`), and
        not at all otherwise. Status is TIMEOUT when the timeout stopped the
        enumeration, UNSOLVABLE_INCOMPLETELY when the open list emptied; `plan`
        is always None."""
        params = self._params
        assert isinstance(params, SearchParams) and params.max_len is not None
        if params.search != "wastar" or params.early_termination:
            raise ValueError(
                "max_len requires search='wastar' and early_termination=False"
            )
        h, weight = self._get_heuristic(
            params,
            heuristic,
            encoder,
            params.inadmissible_numeric_heuristic_variant,
            params.internal_heuristic_cache and encoder.search_space.is_temporal,
        )
        paths, metrics, timed_out = wastar_search_enumerate(
            ss,
            h,
            weight,
            float(params.max_len),
            timeout=timeout,
            memory_bounded=params.incomplete_memory_bounded_search,
            keep_only_shortest=params.keep_only_shortest_plans,
            max_plans=params.max_plans,
            weak_equality=params.weak_equality,
            bloom_dedup=params.bloom_dedup,
            tighten_bound=params.tighten_bound,
        )
        timed_idx = encoder.timed_action.idx if encoder.timed_action else None
        plans = []
        for path in paths:
            names: list[str] = []
            for action in path:
                if action.idx == timed_idx:
                    continue
                name = encoder.action_names[action.idx]
                if expand_compressed:
                    # The classical compilation has one step per action; the
                    # original encoding has one entry per event.
                    n_events = len(original_encoder.events[original_encoder.get_action(name)])
                    names.extend([name] * n_events)
                else:
                    names.append(name)
            plans.append(names)
        metrics = dict(metrics)
        metrics["plans"] = plans  # type: ignore[assignment]
        status = (
            up.engines.PlanGenerationResultStatus.TIMEOUT
            if timed_out
            else up.engines.PlanGenerationResultStatus.UNSOLVABLE_INCOMPLETELY
        )
        return up.engines.PlanGenerationResult(status, None, self.name, metrics)

    def _solve_ground_problem(
        self,
        problem: "up.model.Problem",
        ground_problem: "up.model.Problem",
        map_back_action_instance: Callable[[ActionInstance], ActionInstance | None],
        heuristic: Callable[[State], float | None] | None = None,
        timeout: float | None = None,
        max_expanded_states: int | None = None,
        output_stream: IO[str] | None = None,
        deadline: Fraction | None = None,
        is_intermediate_solution: bool = False,
        if_cache: MutableMapping[tuple[InterpretedFunction, tuple], Any] | None = None,
        if_wrappers: dict[InterpretedFunction, Callable] | None = None,
        lifted_problem_kind: ProblemKind | None = None,
    ) -> tuple["up.engines.results.PlanGenerationResult", bool, bool]:
        # Default to one fresh pair shared by both `Encoder(...)` sites below.
        # This path only ever runs for a standalone oneshot `_solve()` call --
        # `_anytime_solutions` always supplies its own `if_cache`/`if_wrappers`
        # -- so it's the caller's job to have opened an `interpreted_function_scope`
        # around this call (as `_solve` does); a caller that reaches this
        # branch outside any scope gets no reclamation at all, ever.
        if if_cache is None:
            if_cache = new_if_cache()
        if if_wrappers is None:
            if_wrappers = {}
        # `problem` (the lifted problem) never changes across this call's two
        # possible `Encoder(...)` sites below, nor across `_anytime_solutions`'
        # repeated calls for the same solve -- `Problem.kind` is a from-scratch
        # full-problem scan, so compute this once and let callers that already
        # know it (`_anytime_solutions`), or that don't need it at all
        # (symmetry breaking off, `Encoder`'s only consumer), skip it entirely.
        if lifted_problem_kind is None and self._params.symmetry_breaking:
            lifted_problem_kind = problem.kind
        try:
            # Compression-safe-action detection and the TimedToSequential
            # recompile below are unaffected by interpreted functions: they
            # are carried through both as opaque sub-expressions (see UP's
            # TimedToSequential docstring) and TamerLite's own
            # `_compute_compression_safe_actions` only inspects
            # fluents/objects via generic expression-argument traversal.
            # Relevance analysis (`Encoder._compute_relevant_actions`, which
            # runs `HMax` reachability) is interpreted-function-safe too.
            encoder = Encoder(
                ground_problem,
                problem,
                map_back_action_instance,
                self._params.symmetry_breaking,
                self._params.compression_safe_actions,
                self._params.relevance_analysis,
                self._params.relevant_equality,
                deadline=deadline,
                if_cache=if_cache,
                if_wrappers=if_wrappers,
                lifted_problem_kind=lifted_problem_kind,
            )

            original_encoder = encoder
            are_all_actions_compression_safe = (
                not is_intermediate_solution
                and encoder.are_all_actions_compression_safe()
            )
            is_any_action_compression_safe = (
                are_all_actions_compression_safe
                or encoder.is_any_action_compression_safe()
            )
            if are_all_actions_compression_safe:
                # Compile a temporal planning problem, where all actions are
                # safe to compress, into an equivalent classical planning problem.
                # `TimedToSequential.supported_kind()` doesn't declare
                # MAKESPAN, but a fully compression-safe problem can still
                # carry a minimize-makespan metric, which would make
                # the kind check reject it.
                t2s_compiler = TimedToSequential()
                t2s_compiler.skip_checks = True
                compilation_res = t2s_compiler.compile(ground_problem)
                ground_problem_actions = {a.name: a for a in ground_problem.actions}

                def new_map_back_action_instance(
                    ai: ActionInstance,
                ) -> ActionInstance | None:
                    action = ground_problem_actions.get(ai.action.name)
                    if action is not None:
                        return map_back_action_instance(action())
                    return None

                encoder = Encoder(
                    cast("up.model.Problem", compilation_res.problem),
                    problem,
                    new_map_back_action_instance,
                    self._params.symmetry_breaking,
                    self._params.compression_safe_actions,
                    self._params.relevance_analysis,
                    self._params.relevant_equality,
                    deadline=deadline,
                    if_cache=if_cache,
                    if_wrappers=if_wrappers,
                    lifted_problem_kind=lifted_problem_kind,
                )

            if not encoder.has_initial_state:
                # Nothing can happen before time 0, so no plan exists,
                # whatever the search.
                return (
                    up.engines.PlanGenerationResult(
                        up.engines.PlanGenerationResultStatus.UNSOLVABLE_PROVEN,
                        None,
                        self.name,
                        {"expanded_states": str(0)},
                    ),
                    False,
                    is_any_action_compression_safe,
                )

            ss = self._make_search_space(encoder)

            if getattr(self._params, "max_len", None) is not None:
                return (
                    self._enumerate_plans(
                        encoder,
                        original_encoder,
                        are_all_actions_compression_safe,
                        ss,
                        heuristic,
                        timeout,
                    ),
                    True,
                    is_any_action_compression_safe,
                )

            if self._params.weak_equality and not encoder.search_space.is_temporal:
                warnings.warn(
                    "weak_equality has no effect on non-temporal problems.",
                    stacklevel=2,
                )

            if isinstance(self._params, MultiqueueParams):
                search_name = "multiqueue"
                internal_heuristic_cache = (
                    self._params.internal_heuristic_cache
                    and encoder.search_space.is_temporal
                )
                heuristics = []
                for p in self._params.queues:
                    h, w = self._get_heuristic(
                        p,
                        heuristic,
                        encoder,
                        self._params.inadmissible_numeric_heuristic_variant,
                        internal_heuristic_cache,
                    )
                    heuristics.append((h, w))

                start = time.monotonic()
                path, metrics = multiqueue_search(
                    ss,
                    heuristics,
                    timeout,
                    max_expanded_states=max_expanded_states,
                    early_termination=self._params.early_termination,
                    weak_equality=self._params.weak_equality,
                )
                if (
                    self._params.weak_equality
                    and encoder.search_space.is_temporal
                    and path is None
                ):
                    updated_timeout = _remaining_timeout(timeout, start)
                    logger.info(
                        "Weak-equality multiqueue search found no plan; retrying "
                        "with weak_equality=False and timeout=%s",
                        updated_timeout,
                    )
                    path, metrics = multiqueue_search(
                        ss,
                        heuristics,
                        updated_timeout,
                        max_expanded_states=max_expanded_states,
                        early_termination=self._params.early_termination,
                        weak_equality=False,
                    )
            else:
                search_name, search = self._get_search(
                    self._params,
                    encoder,
                    heuristic,
                )

                if self._params.weak_equality and search_name not in ("dfs", "bfs"):
                    start = time.monotonic()
                    path, metrics = search(
                        ss,
                        timeout=timeout,
                        max_expanded_states=max_expanded_states,
                        early_termination=self._params.early_termination,
                        weak_equality=True,
                    )
                    if encoder.search_space.is_temporal and path is None:
                        updated_timeout = _remaining_timeout(timeout, start)
                        logger.info(
                            "Weak-equality search found no plan; retrying "
                            "with weak_equality=False and timeout=%s",
                            updated_timeout,
                        )
                        path, metrics = search(
                            ss,
                            timeout=updated_timeout,
                            max_expanded_states=max_expanded_states,
                            early_termination=self._params.early_termination,
                            weak_equality=False,
                        )
                else:
                    path, metrics = search(
                        ss,
                        timeout=timeout,
                        max_expanded_states=max_expanded_states,
                        early_termination=self._params.early_termination,
                    )

            if path is not None:
                if are_all_actions_compression_safe:
                    compressed_path = path
                    path = []
                    for action in compressed_path:
                        action = original_encoder.get_action(
                            encoder.action_names[action.idx]
                        )
                        for _ in original_encoder.events[action]:
                            path.append(action)

                plan = original_encoder.build_plan(path)
                plan = plan.replace_action_instances(map_back_action_instance)
                status = (
                    up.engines.PlanGenerationResultStatus.INTERMEDIATE
                    if is_intermediate_solution
                    else up.engines.PlanGenerationResultStatus.SOLVED_SATISFICING
                )
                solution_might_exist = True
            else:
                plan = None
                status = up.engines.PlanGenerationResultStatus.UNSOLVABLE_INCOMPLETELY
                solution_might_exist = not self._search_is_complete(
                    search_name, heuristic
                )
            return (
                up.engines.PlanGenerationResult(status, plan, self.name, metrics),
                solution_might_exist,
                is_any_action_compression_safe,
            )
        except ExpansionLimitReached:
            logger.info("Search reached max_expanded_states=%s", max_expanded_states)
            return (
                up.engines.PlanGenerationResult(
                    up.engines.PlanGenerationResultStatus.UNSOLVABLE_INCOMPLETELY,
                    None,
                    self.name,
                    {"expanded_states": str(max_expanded_states)},
                ),
                True,
                is_any_action_compression_safe,
            )
        except TimeoutError:
            status = up.engines.PlanGenerationResultStatus.TIMEOUT
            return (
                up.engines.PlanGenerationResult(status, None, self.name),
                True,
                is_any_action_compression_safe,
            )


def _ground(
    problem: "up.model.Problem",
) -> tuple["up.model.Problem", Callable[[ActionInstance], ActionInstance | None]]:
    """Grounds `problem`, returning the ground problem and its action map-back."""
    compilation_res = Grounder().compile(problem)
    assert compilation_res.map_back_action_instance is not None
    return (
        cast("up.model.Problem", compilation_res.problem),
        compilation_res.map_back_action_instance,
    )


def _remaining_timeout(timeout: float | None, start_time: float) -> float | None:
    """Return the non-negative timeout left after a completed search phase."""
    if timeout is None:
        return None
    return max(0.0, timeout - (time.monotonic() - start_time))
