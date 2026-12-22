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

import math
import warnings
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Iterator, MutableMapping
from fractions import Fraction
from functools import cached_property
from itertools import pairwise
from typing import Any, cast

import unified_planning as up
from unified_planning.model import Fluent as UPFluent
from unified_planning.model import (
    FNode,
    InterpretedFunction,
    Problem,
    TimepointKind,
    Type,
)
from unified_planning.model import Object as UPObject
from unified_planning.model.types import _RealType, _UserType
from unified_planning.model.walkers import ExpressionQuantifiersRemover, Nnf
from unified_planning.model.walkers.identitydag import IdentityDagWalker
from unified_planning.plans import (
    ActionInstance,
    Plan,
    SequentialPlan,
    TimeTriggeredPlan,
)

from tamerlite.converter import Converter
from tamerlite.core import (
    Action,
    Effect,
    Event,
    Expression,
    Fluent,
    HMax,
    Object,
    SearchSpace,
    State,
    Timing,
    get_fluents,
)
from tamerlite.core.search_space import (
    DEFAULT_EPSILON,
    ConstantNode,
    FluentDomain,
    FluentKind,
    SearchSpaceABC,
)


def _fluent_bound(
    condition: FNode,
) -> tuple[tuple[FNode, bool], tuple[Fraction | int, bool]] | None:
    """Reads a comparison of a numeric fluent with a constant (`k <= f`,
    `k < f`, `f <= k`, `f < k`), or the negation of one, as
    `(side, tightness)`, or returns `None` for any other condition. `side` is
    the fluent and whether the bound is an upper one; of two conditions with
    the same `side`, the one with the greater or equal `tightness` implies the
    other. On an int fluent the constant becomes the first integer that
    satisfies the comparison, so `2 < f` and `3 <= f` are equally tight."""
    negated = condition.is_not()
    if negated:
        condition = condition.arg(0)
    if not (condition.is_le() or condition.is_lt()):
        return None
    left, right = condition.args
    strict = condition.is_lt()
    if negated:
        # `not (a <= b)` is `b < a`, and `not (a < b)` is `b <= a`.
        left, right, strict = right, left, not strict
    is_upper = left.is_fluent_exp()
    fluent, constant = (left, right) if is_upper else (right, left)
    if not fluent.is_fluent_exp() or not (
        constant.is_int_constant() or constant.is_real_constant()
    ):
        return None
    # An upper bound is negated, so that greater is tighter on both sides.
    limit = -constant.constant_value() if is_upper else constant.constant_value()
    if fluent.fluent().type.is_int_type():
        limit = math.floor(limit) + 1 if strict else math.ceil(limit)
        strict = False
    return (fluent, is_upper), (limit, strict)


def _tightest_bounds(
    conditions: Iterable[FNode],
) -> dict[tuple[FNode, bool], tuple[Fraction | int, bool]]:
    """The greatest tightness of `conditions` on each side (`_fluent_bound`)."""
    tightest: dict[tuple[FNode, bool], tuple[Fraction | int, bool]] = {}
    for condition in conditions:
        bound = _fluent_bound(condition)
        if bound is not None:
            side, tightness = bound
            tightest[side] = max(tightest.get(side, tightness), tightness)
    return tightest


def _is_implied(
    condition: FNode,
    tightest: dict[tuple[FNode, bool], tuple[Fraction | int, bool]],
) -> bool:
    """Whether one of the conditions `tightest` was built from
    (`_tightest_bounds`) implies `condition`."""
    bound = _fluent_bound(condition)
    if bound is None:
        return False
    side, tightness = bound
    return side in tightest and tightest[side] >= tightness


def _format_timing(timing: Timing) -> str:
    """`timing` as UP writes it, e.g. `start + 1/2` or `end - 1`."""
    base = "start" if timing.is_from_start() else "end"
    delay = timing.delay
    if delay == 0:
        return base
    return f"{base} {'+' if delay > 0 else '-'} {abs(delay)}"


def has_interpreted_functions(kind: up.model.ProblemKind) -> bool:
    return bool(
        kind.has_interpreted_functions_in_conditions()
        or kind.has_interpreted_functions_in_boolean_assignments()
        or kind.has_interpreted_functions_in_numeric_assignments()
        or kind.has_interpreted_functions_in_object_assignments()
        or kind.has_interpreted_functions_in_durations()
    )


def extract_objects(exp: FNode) -> Iterable[UPObject]:
    stack: list[FNode] = [exp]
    while len(stack) > 0:
        exp = stack.pop()
        if exp.is_object_exp():
            yield exp.object()
        else:
            stack.extend(exp.args)


def extract_fluents(exp: FNode) -> Iterable[UPFluent]:
    stack: list[FNode] = [exp]
    while len(stack) > 0:
        exp = stack.pop()
        if exp.is_fluent_exp():
            yield exp.fluent()
        else:
            stack.extend(exp.args)


def definedness_conditions(exp: FNode) -> Iterator[FNode]:
    """Yields conditions that all hold exactly where `exp` is defined, in
    walk order and possibly repeated (`1 / g + 2 / g` yields `g != 0` twice;
    a caller that keeps them deduplicates). Only a division by zero,
    including one inside an interpreted function, makes an expression
    undefined, so there is one condition per possible source:
    `not (b == 0)` for each `a / b` whose divisor isn't a constant, and a
    self-comparison for each interpreted-function call. Undefinedness is
    strict (`evaluate_defined`), so a condition is also false where its own
    operand is undefined: the walk doesn't descend into a divisor or into a
    call's arguments. A constant divisor is never zero here: UP's simplifier
    already rejects a constant division by zero when grounding, where it also
    folds static fluents and interpreted-function calls with constant
    arguments. Any other divisor is guarded, including one without fluents
    on an expression that wasn't simplified, e.g. `1 / IF(3)` with
    `IF(3) = 0`. The conditions must be converted without
    `Encoder._normalize_expression`, whose simplifier could fold a
    self-comparison to True."""
    em = exp.environment.expression_manager
    stack: list[FNode] = [exp]
    while len(stack) > 0:
        exp = stack.pop()
        if exp.is_interpreted_function_exp():
            if exp.type.is_bool_type():
                yield em.Or(exp, em.Not(exp))
            elif exp.type.is_user_type():
                yield em.Equals(exp, exp)
            else:
                yield em.LE(exp, exp)
        elif exp.is_div() and not exp.arg(1).is_constant():
            yield em.Not(em.Equals(exp.arg(1), 0))
            stack.append(exp.arg(0))
        else:
            stack.extend(exp.args)


def extract_and_arguments(expressions: list[FNode]) -> Iterable[FNode]:
    stack: list[FNode] = list(expressions)
    while len(stack) > 0:
        exp = stack.pop()
        if exp.is_and():
            stack.extend(exp.args)
        else:
            yield exp


class _CommutativeCanonicalizer(IdentityDagWalker):
    """Rebuilds an expression with the arguments of every commutative operator
    sorted by node id, so that two expressions differing only in the order of
    those arguments get the same node."""

    def walk_and(self, expression: FNode, args: list[FNode], **kwargs) -> FNode:
        return self.manager.And(_canonical_order(args))

    def walk_or(self, expression: FNode, args: list[FNode], **kwargs) -> FNode:
        return self.manager.Or(_canonical_order(args))

    def walk_plus(self, expression: FNode, args: list[FNode], **kwargs) -> FNode:
        return self.manager.Plus(_canonical_order(args))

    def walk_times(self, expression: FNode, args: list[FNode], **kwargs) -> FNode:
        return self.manager.Times(_canonical_order(args))

    def walk_equals(self, expression: FNode, args: list[FNode], **kwargs) -> FNode:
        left, right = _canonical_order(args)
        return self.manager.Equals(left, right)

    def walk_iff(self, expression: FNode, args: list[FNode], **kwargs) -> FNode:
        left, right = _canonical_order(args)
        return self.manager.Iff(left, right)


def _canonical_order(args: list[FNode]) -> list[FNode]:
    return sorted(args, key=lambda arg: arg.node_id)


class Encoder:
    """
    This class takes in input a Problem and builds its search space.
    If full is True, the initial and goal states are already initialized
    in the search space.
    """

    def __init__(
        self,
        problem: Problem,
        lifted_problem: Problem,
        map_back_action_instance: Callable[[ActionInstance], ActionInstance | None],
        symmetry_breaking: bool,
        compression_safe_actions: bool,
        relevance_analysis: bool,
        relevant_equality: bool = True,
        full: bool = True,
        deadline: Fraction | None = None,
        if_cache: MutableMapping[tuple[InterpretedFunction, tuple], Any] | None = None,
        if_wrappers: dict[InterpretedFunction, Callable] | None = None,
        lifted_problem_kind: up.model.ProblemKind | None = None,
    ):
        self._problem = problem
        self._lifted_problem = lifted_problem
        self._map_back_action_instance = map_back_action_instance
        self._lifted_problem_kind = lifted_problem_kind
        if full:
            self._simplifier = up.model.walkers.Simplifier(problem.environment, problem)
        else:
            self._simplifier = problem.environment.simplifier
        self._qrm = ExpressionQuantifiersRemover(problem.environment)
        self._nnf = Nnf(problem.environment)
        self._if_cache = if_cache
        self._if_wrappers = if_wrappers
        # A structural property of `problem`, unaffected by fluent numbering -- computed
        # once and handed to every `Converter` `_encode` builds (one per pass), instead
        # of letting each fresh `Converter` recompute it from scratch.
        self._static_fluents = problem.get_static_fluents()
        # Both caches below persist across `_encode`'s two possible passes (discovery,
        # then compaction) -- populated lazily by `_convert_fluent`/
        # `_normalize_expression`, never cleared or rebuilt by `_encode` itself, since
        # neither result depends on fluent numbering.
        self._fluent_name_cache: dict[FNode, str] = {}
        self._normalized_expression_cache: dict[FNode, FNode] = {}

        self._problem_initial_values = problem.initial_values

        # The object and action universes never change with fluent
        # numbering, so they're built once, up front -- `self._objects` in
        # particular must exist before `_encode`'s first call, since
        # `_compute_relevant_actions` (invoked between the two `_encode`
        # passes below) reads it while building its own `HMax` heuristic.
        self._objects_by_id = sorted(problem.all_objects, key=lambda o: o.name)
        self._object_names: list[str] = [o.name for o in self._objects_by_id]
        self._object_ids = {
            name: Object(i) for i, name in enumerate(self._object_names)
        }
        self._objects: dict[str, list[Object]] = {}
        for ut in problem.user_types:
            self._objects[cast(_UserType, ut).name] = [
                self._object_ids[o.name] for o in problem.objects(ut)
            ]

        self._action_names: list[str] = sorted(
            action.name for action in problem.actions
        )
        self._action_by_name: dict[str, Action] = {
            name: Action(index) for index, name in enumerate(self._action_names)
        }
        self._actions: list[Action] = [
            self._action_by_name[name] for name in self._action_names
        ]

        # The problem's timed effects and timed goals become the events of one
        # synthetic action, numbered after every real one. It has no UP
        # counterpart, so it is in `_actions` but not in
        # `_action_names`/`_action_by_name`.
        # The minimal separation the search keeps between two mutex events
        # (`SearchSpace`'s `epsilon`), for the encoding-time checks below.
        self._epsilon: Fraction = (
            problem.epsilon if problem.epsilon is not None else DEFAULT_EPSILON
        )
        self._timed_buckets, self._timed_final_goals = self._group_timed_events(
            problem, self._epsilon
        )
        self._timed_action: Action | None = None
        if self._timed_buckets:
            self._timed_action = Action(len(self._action_names))
            self._actions.append(self._timed_action)

        # Pass 1 (discovery): every fluent gets a slot, exactly like `full`
        # being off would still do below. Needed unconditionally --
        # `_compute_relevant_fluents` (which decides what pass 2, if any,
        # keeps) has to run over *some* numbering, and `full=False` callers
        # (map-back-only encoders) just stop here.
        self._encode(relevant_fluents=None)

        initial_state = None
        self._goal = None
        action_objects = None
        obj_to_prev_actions_map = None
        self._compression_safe_actions = None
        if full:
            initial_state = self.initial_state(self._problem_initial_values)
            self._goal = self.goals(problem.goals + self._timed_final_goals)

            # Symmetry breaking and compression-safe detection only ever
            # inspect the raw UP model (`self._problem`/`self._lifted_problem`),
            # never a converted `Expression` -- unaffected by fluent
            # numbering, so computed once here rather than repeated around a
            # possible pass-2 re-encode below.
            if symmetry_breaking:
                action_objects, obj_to_prev_actions_map = (
                    self._compute_obj_to_prev_actions_map()
                )
                if not any(obj_to_prev_actions_map):
                    # Symmetry breaking is not beneficial because there are no
                    # equivalent objects
                    action_objects = None
                    obj_to_prev_actions_map = None

            # A compressed action runs start to end with nothing in between,
            # so it could never straddle a timed effect.
            if compression_safe_actions and self._timed_action is None:
                self._compression_safe_actions = (
                    self._compute_compression_safe_actions()
                )
                if not any(self._compression_safe_actions):
                    # No actions are safe for compression
                    self._compression_safe_actions = None

        # Builds the encoding's `SearchSpace` -- tentatively final, unless
        # compaction below forces a rebuild. Built with pass 1's (possibly
        # uncompacted) `_actions_duration`/`_events`, but already carrying
        # every fluent-numbering-independent setting computed above, so the
        # common case (no compaction, or `relevant_equality=False`) needs
        # only this one construction.
        self._search_space = SearchSpace(
            self._actions_duration,
            self._events,
            self._actions,
            self._compression_safe_actions,
            action_objects,
            obj_to_prev_actions_map,
            initial_state,
            self._goal,
            self._applicable_actions,
            deadline,
            problem.epsilon,
            self._timed_action,
        )

        self._relevant_actions = None
        # Left `None` without `full`: the search space then has no initial
        # state of its own, the caller passes one to `initial_state`.
        self._has_initial_state: bool | None = None
        if full:
            # Only the timed action's first event can leave no initial state
            # (see `SearchSpace.initial_state`), and compaction below can't
            # change whether it does.
            init = None
            self._has_initial_state = True
            if relevance_analysis or self._timed_action is not None:
                init = self._search_space.initial_state()
                self._has_initial_state = init is not None
            narrow_relevant_actions = False
            if relevance_analysis:
                # Needs a `State` to run `HMax.reachable_actions` against --
                # `self._search_space` above already provides one, regardless
                # of whether compaction ends up rebuilding it below.
                self._relevant_actions = self._compute_relevant_actions(init)
                narrow_relevant_actions = len(self._relevant_actions) < len(
                    self.applicable_actions
                )
                if narrow_relevant_actions:
                    self._search_space.relevant_actions = self._relevant_actions

            # Compact the encoding to the fluents that can affect search
            # outcome. Seeded from `considered_actions`, not every action in
            # the problem -- `_encode`'s pass 2 (via `_build_events`/
            # `_build_actions_duration`) restricts its own conversion to
            # exactly `considered_actions` too (see those methods), so the
            # seed set and the conversion set always match: a fluent read
            # only by a pruned action's precondition is safe to drop, because
            # that pruned action's precondition is never converted under the
            # new numbering either. Gated on `relevant_equality`: off keeps
            # every fluent, exactly like `main`.
            if relevant_equality:
                relevant_fluents = self._compute_relevant_fluents(
                    self.considered_actions
                )
                if len(relevant_fluents) < len(self._fluents):
                    # Pass 2 (final): re-encode restricted to `relevant_fluents`
                    # (indices in pass 1's numbering). Sound by construction of
                    # `_compute_relevant_fluents`'s fixpoint -- a fluent read by a
                    # condition, a goal, a duration bound, or the RHS of an effect
                    # targeting a kept fluent is always itself in
                    # `relevant_fluents`, so conversion never hits a missing id;
                    # only an effect whose *target* wasn't kept gets dropped
                    # (see `_convert_effects`), since nothing reads it anymore,
                    # leaving its definedness conditions on its event.
                    self._encode(relevant_fluents)
                    initial_state = self.initial_state(self._problem_initial_values)
                    self._goal = self.goals(problem.goals + self._timed_final_goals)
                    # Renumbering changed `_actions_duration`/`_events`, so
                    # the mutex/precedence analysis the `SearchSpace` above
                    # ran is now stale over the new numbering and must be
                    # redone -- `_compression_safe_actions`/`action_objects`/
                    # `obj_to_prev_actions_map` don't depend on fluent
                    # numbering at all, so they're reused as-is.
                    self._search_space = SearchSpace(
                        self._actions_duration,
                        self._events,
                        self._actions,
                        self._compression_safe_actions,
                        action_objects,
                        obj_to_prev_actions_map,
                        initial_state,
                        self._goal,
                        self.considered_actions,
                        deadline,
                        problem.epsilon,
                        self._timed_action,
                    )

        self._initial_assignments: list[ConstantNode] | None = initial_state

    def _encode(self, relevant_fluents: set[Fluent] | None) -> None:
        """(Re)builds everything whose numbering depends on which fluents
        exist: `_fluents`/`_fluent_ids`/`_fluent_domains`, the `Converter` (a
        fresh instance every call -- `DagWalker` memoizes conversions per
        `FNode`, so an instance that already saw the previous numbering
        can't be reused), `_actions_duration`, and (via `_build_events`)
        `_events`/`_applicable_actions`.

        `relevant_fluents=None` means every fluent gets a slot -- pass 1
        (discovery), or the whole encoding when compaction never runs.
        Otherwise `relevant_fluents` is a set of *pass 1* fluent indices (as
        returned by `_compute_relevant_fluents`) and only those get a slot;
        see `__init__`'s pass-2 call for why every *read* is guaranteed to
        still resolve.
        """
        self._build_fluents(relevant_fluents)

        self._converter = Converter(
            self._problem,
            self._fluent_ids,
            self._object_ids,
            self._objects_by_id,
            self._if_cache,
            self._if_wrappers,
            self._static_fluents,
        )

        self._build_actions_duration(relevant_fluents)
        self._build_events(
            self.considered_actions if relevant_fluents is not None else None
        )

    def _build_fluents(self, relevant_fluents: set[Fluent] | None) -> None:
        """Sets `_fluents`/`_fluent_ids`/`_fluent_domains`. See `_encode` for what
        `relevant_fluents` means.

        Skips a full rescan on pass 2, when nothing renumbering could touch
        would actually change: `relevant_fluents` is always a subset of the
        fluents pass 1 (the only possible prior call) already numbered and
        typed, so pass 2 just filters those results by their pass-1 index
        instead of rescanning `self._problem_initial_values` and redoing FNode
        type inference for names it has already resolved.
        """
        if relevant_fluents is None:
            # Pass 1 (or a full, uncompacted encode): only place that ever needs to
            # scan `self._problem_initial_values`/infer each fluent's type from its
            # UP `FNode`.
            #
            # Resolving each fluent's kind *and* its object domain here, while
            # the UP `Type` is still in hand, is what keeps the type name out
            # of everything downstream -- see `FluentDomain`. The heuristics
            # used to be handed the name and re-derive both from it, which
            # they cannot do unambiguously: `UserType("int")` is legal in UP
            # and collides with the builtin name.
            fluent_domains = {}
            for f in self._problem_initial_values:
                name = self._convert_fluent(f)
                d: FluentDomain
                if f.type.is_bool_type():
                    d = FluentDomain(FluentKind.BOOL)
                elif f.type.is_int_type() or f.type.is_real_type():
                    numeric_type = cast(_RealType, f.type)
                    d = FluentDomain(
                        FluentKind.INT if f.type.is_int_type() else FluentKind.REAL,
                        lower=numeric_type.lower_bound,
                        upper=numeric_type.upper_bound,
                    )
                elif f.type.is_user_type():
                    d = FluentDomain(
                        FluentKind.OBJECT,
                        tuple(self._objects[cast(_UserType, f.type).name]),
                    )
                else:
                    raise up.exceptions.UPUnsupportedProblemTypeError(
                        f"TamerLite does not support the type {f.type} of fluent "
                        f"`{name}`."
                    )
                fluent_domains[name] = d
            self._fluents: list[str] = sorted(fluent_domains.keys())
            self._fluent_ids = {f: Fluent(i) for i, f in enumerate(self._fluents)}
            self._fluent_domains = [fluent_domains[f] for f in self._fluents]
        else:
            # Pass 2: filter by pass-1 index rather than converting indices to
            # names first -- cheaper (Fluent-set membership, no intermediate
            # `set[str]`) and skips the name lookup entirely. `self._fluents`
            # stays sorted since it's a subsequence of a sorted list.
            old_fluent_domains = dict(
                zip(self._fluents, self._fluent_domains, strict=True)
            )
            self._fluents = [
                f for i, f in enumerate(self._fluents) if Fluent(i) in relevant_fluents
            ]
            self._fluent_ids = {f: Fluent(i) for i, f in enumerate(self._fluents)}
            self._fluent_domains = [old_fluent_domains[f] for f in self._fluents]

    def _build_actions_duration(self, relevant_fluents: set[Fluent] | None) -> None:
        """Sets `_actions_duration`/`_is_temporal`. See `_encode` for what
        `relevant_fluents` means.

        Reuses pass 1's `_actions_duration` verbatim on pass 2 whenever no
        duration bound reads a fluent at all: renumbering fluents can't
        possibly change a duration bound's converted `Expression` if there's
        no `FluentNode` in it to renumber. That check only matters for this
        (pass 2) decision, so it's made here, on demand, from pass 1's
        already-built `self._actions_duration` -- not tracked eagerly as an
        attribute during pass 1 (which would pay for it even on a
        `relevant_equality=False` encode, or a `relevant_equality=True` one
        where pass 2 never runs at all, that never consults it).

        Otherwise, pass 2 only reconverts durative actions in
        `self.considered_actions` -- matching `_build_events`'s restriction --
        and reuses pass 1's already-converted (possibly stale-numbered) tuple
        verbatim for a non-considered durative action instead. That's safe
        for the same reason `_build_events`'s restriction is: nothing
        dereferences a non-considered action's `_actions_duration[a.idx]`
        content (only actions with an `_events` entry are ever opened, and
        `_build_events` restricts those to this same `considered_actions`
        set). `_is_temporal` itself stays unrestricted (a cheap `isinstance`
        check, no conversion) so its meaning -- "does *any* action in the
        problem have a duration" -- doesn't shift with which actions happen
        to be considered.
        """
        if relevant_fluents is not None and not any(
            # `next(iter(...), None) is not None`, not a bare
            # `bool(get_fluents(...))`/bare `any(...)` over the fluents
            # themselves: `get_fluents` returns a plain `list[Fluent]` on the
            # Rust backend but an `Iterator[Fluent]` on the Python one, and an
            # `Iterator` has no `__bool__` at all, so that shape has to hold
            # regardless of whether `Fluent(0)` itself is truthy (it is --
            # unlike the raw `int` id `0` this replaced, a `Fluent` is a
            # regular object with no `__bool__`/`__len__` override).
            entry is not None
            and (
                next(iter(get_fluents(entry[0])), None) is not None
                or next(iter(get_fluents(entry[1])), None) is not None
            )
            for entry in self._actions_duration
        ):
            # Pass 2, and no duration bound (from pass 1) reads a fluent at
            # all -- `_actions_duration`/`_is_temporal` from pass 1 are still
            # exactly correct; skip reconverting every action's duration
            # bounds a second time.
            return

        restrict = relevant_fluents is not None
        considered_names = (
            {
                self.get_action_name(a)
                for a in self.considered_actions
                if a != self._timed_action
            }
            if restrict
            else None
        )
        actions_duration_map: dict[
            str, tuple[Expression, Expression, bool, bool] | None
        ] = {}
        self._is_temporal = False
        for a in self._problem.actions:
            if isinstance(a, up.model.DurativeAction):
                self._is_temporal = True
                if considered_names is not None and a.name not in considered_names:
                    actions_duration_map[a.name] = self._actions_duration[
                        self.action_by_name[a.name].idx
                    ]
                    continue
                actions_duration_map[a.name] = (
                    self._convert_expression(a.duration.lower),
                    self._convert_expression(a.duration.upper),
                    a.duration.is_left_open(),
                    a.duration.is_right_open(),
                )
            else:
                actions_duration_map[a.name] = None
        self._actions_duration: list[
            tuple[Expression, Expression, bool, bool] | None
        ] = [actions_duration_map[a] for a in self._action_names]
        if self._timed_action is not None:
            # The timed action lasts until its last event, so the
            # plan's makespan covers every timed effect and timed goal, as UP's
            # does.
            last = self._convert_expression(
                self._problem.environment.expression_manager.Real(
                    max(self._timed_buckets)
                )
            )
            self._actions_duration.append((last, last, False, False))
            self._is_temporal = True

    def initial_state(self, initial_values: dict[FNode, FNode]) -> list[ConstantNode]:
        initial_state_values = {}
        for f, v in initial_values.items():
            initial_state_values[self._convert_fluent(f)] = self._convert_expression(v)[
                0
            ]

        initial_state = [initial_state_values[f] for f in self._fluents]
        # Initial values are always constants (no OperatorNode/FluentNode), so
        # narrowing the wider ExpressionNode element type to ConstantNode is safe.
        return cast(list[ConstantNode], initial_state)

    def _action_read_fluents(self, action: Action) -> set[Fluent]:
        """The fluents an action reads outside of its own effect values: its
        event conditions and its duration bounds.

        `Event.start_conditions` is deliberately not walked. `_build_events`
        pushes an interval condition into the `start_conditions` and
        `end_conditions` buckets unconditionally and as a pair, with the same
        expression, so the `end_conditions` pass below already covers every
        fluent a `start_conditions` pass would -- the two entries sit on
        different events of this same action, and this method unions across
        all of them. If that pairing in `_build_events` ever becomes
        conditional, this method must start walking `start_conditions` too, or
        both relevance analyses below will silently under-approximate. The
        timed action's goals that hold until the end of the plan are the one
        unpaired case: they are also final goals (`_group_timed_events`), which
        both analyses seed from.

        Effect *values* are excluded because the two callers route them
        differently: `_compute_relevant_actions` folds them into the same
        dependency set as conditions, while `_compute_relevant_fluents` needs
        them keyed by the fluent the effect writes, to close over "an
        effect's RHS matters only if its target matters".
        """
        fluents: set[Fluent] = set()
        for _, e in self.events[action]:
            fluents.update(get_fluents(e.conditions))
            for c in e.end_conditions:
                fluents.update(get_fluents(c))

        # An action's duration bounds are arbitrary expressions evaluated
        # against the pre-action state (see `SearchSpace._open_action`), so a
        # fluent read only there is still a genuine read.
        duration = self._actions_duration[action.idx]
        if duration is not None:
            fluents.update(get_fluents(duration[0]))
            fluents.update(get_fluents(duration[1]))
        return fluents

    def _compute_relevant_actions(self, init: State | None) -> list[Action]:
        """Computes the actions that are relevant for reaching the goal.

        This is a two-pass over-approximation, used to prune the search space
        to actions that could actually matter:

        1. **Forward reachability.** Builds an `HMax` heuristic over the
        applicable actions and runs its relaxed reachability analysis from
        the initial state. An action is *reachable* only if all of its
        events got a finite cost during the fixpoint (see
        `DeleteRelaxationHeuristic.reachable_actions`) -- i.e. it could ever
        be applied, start to finish, in the delete relaxation.
        2. **Backward goal-dependency walk.** Starting from the fluents in
        the goal, an action is *relevant* if it writes (via an effect) a
        fluent already known to be relevant. Once an action is marked
        relevant, the fluents it *depends on* -- those read by
        `_action_read_fluents` (its own conditions and duration bounds), plus
        those read by its own effect value expressions -- are added to the
        goal-dependency set and the walk continues from there. The timed
        action, which always runs, also seeds the walk with what its timed
        goals and its timed effects' definedness read.

        Both passes only ever narrow the search space (an action never
        pruned this way stays available), so this cannot make a solvable
        problem appear unsolvable through under-approximation.

        Args:
            init: The search space's initial state, `None` if it has none.

        Returns:
            The subset of `self._actions` that are reachable and relevant;
            actions outside this set can never contribute to a plan.
        """
        if init is None:
            # No initial state, so no plan: nothing is relevant beyond the
            # timed action, which every encoding with one keeps. Only the
            # timed action's first event can fail to make an initial state
            # (see `SearchSpace.initial_state`), so it exists.
            assert self._timed_action is not None
            return [self._timed_action]
        assert self.goal is not None
        applicable_actions = set(self.applicable_actions)
        events = {a: e for a, e in self.events.items() if a in applicable_actions}
        heuristic = HMax(
            self.actions,
            self.fluent_domains,
            events,
            self.goal,
            internal_caching=False,
            cache_value_in_state=False,
            inadmissible_numeric_heuristic_variant=False,
            timed_action=self._timed_action,
        )
        reachable_actions = heuristic.reachable_actions(init)

        actions_affecting_fluent: dict[Fluent, set[int]] = {}
        action_to_dependency_fluents: dict[int, set[Fluent]] = {}
        for ra in reachable_actions:
            a = self._actions[ra.idx]
            action_to_dependency_fluents[a.idx] = self._action_read_fluents(a)

            for _, e in events[a]:
                for eff in e.effects:
                    actions_affecting_fluent.setdefault(eff.fluent, set()).add(a.idx)

                    # An effect's value expression can read other fluents
                    # (e.g. `g := mid_value`) with no corresponding
                    # precondition tying the two together -- those fluents
                    # must count as a dependency too, or the action that
                    # writes them is never pulled in as relevant.
                    action_to_dependency_fluents[a.idx].update(get_fluents(eff.value))

        checked_fluents = [False] * len(self._fluents)
        stack = list(get_fluents(self.goal))
        if self._timed_action is not None:
            # The timed action always runs, so what its timed goals read
            # matters whatever the final goal is, and so does what its timed
            # effects' definedness reads: an undefined timed effect makes its
            # event inapplicable even when nothing reads its target.
            stack.extend(self._action_read_fluents(self._timed_action))
            for condition in self._effect_definedness[self._timed_action]:
                stack.extend(get_fluents(self._converter.convert(condition)))
        for f in stack:
            checked_fluents[f.idx] = True

        relevant_actions: set[int] = set()
        while len(stack) > 0 and len(relevant_actions) < len(
            action_to_dependency_fluents
        ):
            f = stack.pop()
            relevant_actions.update(actions_affecting_fluent.get(f, set()))
            for action_idx in actions_affecting_fluent.get(f, set()):
                for f in action_to_dependency_fluents[action_idx]:
                    if not checked_fluents[f.idx]:
                        checked_fluents[f.idx] = True
                        stack.append(f)

        # The timed effects happen, and the timed goals are checked, whether or
        # not they help, so their action is always kept: the search has to fire
        # every one of its events.
        return [
            a
            for a in self._actions
            if a.idx in relevant_actions or a == self._timed_action
        ]

    def _compute_relevant_fluents(self, actions: list[Action]) -> set[Fluent]:
        """Fluents that can affect search outcome: the least fixpoint of a
        backward slice from what search actually reads, over `actions`.

        Seeds are the fluents read directly by the goal, or by
        `_action_read_fluents` for an action (its conditions -- instantaneous
        or start/end-interval -- and its duration bounds). The closure rule
        is that an effect's RHS only matters if the fluent it writes
        matters: for every effect `f := expr`, once `f` is relevant every
        fluent read by `expr` becomes relevant too. A self-referencing
        assignment (`increase`/`decrease` desugars to e.g. `cost := cost +
        1`) only pulls `cost` in when it's already relevant, so a pure
        bookkeeping fluent read nowhere else, or one that only feeds another
        bookkeeping fluent transitively, is never seeded and never added.

        The fluents read by the definedness conditions of an effect value
        (`_effect_definedness`, recorded by `_convert_effects` from the
        uncompacted encoding) are seeds too, whether or not the effect's
        target is relevant: an undefined effect makes its event inapplicable,
        so its definedness matters even when nothing reads the target. If the
        target is dropped, `_convert_effects` attaches these same conditions to
        the event of the compacted encoding, so they read exactly these
        fluents: a divisor's, or an interpreted-function call's, never the
        rest of the value.

        `__init__` calls this with `self.considered_actions`, matching what
        `_encode`'s pass 2 (`_build_events`/`_build_actions_duration`)
        restricts its own conversion to -- see those methods. Seeding from
        anything narrower than what gets converted would drop a fluent a
        still-converted action's precondition reads, and conversion would
        then fail to resolve it; seeding from anything broader (e.g. every
        action in the problem, including ones pruned from
        `considered_actions`) would keep fluents nothing converted ever
        reads.

        The result -- indices in pass 1's (uncompacted) numbering -- decides
        what `__init__`'s pass 2 keeps: every fluent outside it is dropped
        from the encoding entirely (`_encode`'s `relevant_fluents` parameter),
        so `state.assignments` only ever holds fluents that can affect search
        outcome. There is no separate consumer left to restrict after the
        fact -- dedup and the heuristics both just operate on the
        (potentially already-compacted) state.
        """
        relevant_fluents: set[Fluent] = set(get_fluents(self.goal))  # type: ignore[arg-type]
        # Adjacency for the closure: fluent -> fluents read by the RHS of any
        # effect that writes it.
        written_from: dict[Fluent, set[Fluent]] = {}
        for a in actions:
            for condition in self._effect_definedness[a]:
                relevant_fluents.update(get_fluents(self._converter.convert(condition)))
            relevant_fluents.update(self._action_read_fluents(a))
            for _, e in self.events[a]:
                for eff in e.effects:
                    written_from.setdefault(eff.fluent, set()).update(
                        get_fluents(eff.value)
                    )

        # Closure: propagate relevance backward through effects.
        stack = list(relevant_fluents)
        while stack:
            for f in written_from.get(stack.pop(), ()):
                if f not in relevant_fluents:
                    relevant_fluents.add(f)
                    stack.append(f)
        return relevant_fluents

    def _compute_obj_to_prev_actions_map(
        self,
    ) -> tuple[list[list[Object]], list[set[Action]]]:
        """
        This method produces two outputs:
            1. A list of lists of object ids, where each inner list corresponds
                to the objects used as parameters for the action.
            2. A list, indexed by object id, of the set of actions that include
                the previous equivalent object as a parameter (empty set if the
                object has no such constraint).

        Returns:
            Tuple[List[List[Object]], List[Set[Action]]]:
                - List of object id lists for each action.
                - List, indexed by object id, of the set of actions.
        """

        equivalent_objects = self._compute_equivalent_objects()
        prev_equivalent_object = {}
        for group in equivalent_objects:
            for i, obj in enumerate(group):
                prev_equivalent_object[obj] = None if i == 0 else group[i - 1]

        obj_to_actions_map: dict[UPObject, set[Action]] = {}
        action_objects: list[list[Object]] = [[] for _ in range(len(self.actions))]
        for action in self._problem.actions:
            ai = self._map_back_action_instance(action())
            assert ai is not None
            objects = [p.object() for p in ai.actual_parameters if p.is_object_exp()]
            action_objects[self.action_by_name[action.name].idx] = [
                self._object_ids[obj.name] for obj in objects
            ]
            for obj in objects:
                if obj not in obj_to_actions_map:
                    obj_to_actions_map[obj] = set()
                obj_to_actions_map[obj].add(self._action_by_name[action.name])

        obj_to_prev_actions_map: list[set[Action]] = [
            set() for _ in range(len(self._object_names))
        ]
        for obj, prev_obj in prev_equivalent_object.items():
            if prev_obj is not None and prev_obj in obj_to_actions_map:
                obj_to_prev_actions_map[self._object_ids[obj.name].idx] = (
                    obj_to_actions_map[prev_obj]
                )

        return action_objects, obj_to_prev_actions_map

    def _compute_equivalent_objects(self) -> list[list[UPObject]]:
        """
        Compute the classes of interchangeable objects.

        Two objects of the same type are equivalent if swapping them
        everywhere leaves both the goal and the initial state unchanged, and
        neither is excluded (`_extract_domain_objects`,
        `_extract_interpreted_function_tainted_objects`,
        `_extract_timed_objects`). Swaps that preserve
        a structure compose, so this is an equivalence relation and each
        object only needs to be compared with one representative per class.
        Objects with different signatures (`_object_signature`) can't be
        equivalent, so they are never compared.

        Returns:
            List[List[UPObject]]: The equivalence classes, grouped by type in
            the order types first appear in the problem's objects, and by
            first member within a type. Each class is sorted by name.
        """

        excluded = (
            self._extract_domain_objects()
            | self._extract_interpreted_function_tainted_objects()
            | self._extract_timed_objects()
        )
        canonicalizer = _CommutativeCanonicalizer(self._problem.environment)
        # The goal's distinct conjuncts in canonical form: a conjunct stated
        # twice, possibly with commutative arguments reordered, counts once.
        goal = {
            canonicalizer.walk(c)
            for c in extract_and_arguments(list(self._problem.goals))
        }
        obj_to_conjuncts: dict[UPObject, list[FNode]] = {}
        for c in goal:
            for obj in set(extract_objects(c)):
                obj_to_conjuncts.setdefault(obj, []).append(c)
        # An explicit assignment to the fluent's default value is left out: it
        # is indistinguishable from an implicit one.
        explicit = self._lifted_problem.explicit_initial_values
        defaults = self._lifted_problem.fluents_defaults
        obj_to_init_assignments = self._compute_obj_to_assignments_map(
            (fluent_exp, value_exp)
            for fluent_exp, value_exp in explicit.items()
            if defaults.get(fluent_exp.fluent()) != value_exp
        )
        # The explicit non-default assignments are enough to compare two
        # objects unless one of them is some fluent's default value: an
        # implicit assignment's value is the default, which the swap leaves
        # unchanged only if neither object is that default. Otherwise every
        # grounding is compared, from a map built on first use.
        default_objects = {d.object() for d in defaults.values() if d.is_object_exp()}
        obj_to_all_init_assignments: (
            dict[UPObject, list[tuple[FNode, FNode]]] | None
        ) = None

        objects: dict[Type, list[UPObject]] = {}
        for obj in self._problem.all_objects:
            objects.setdefault(obj.type, []).append(obj)

        groups: list[list[UPObject]] = []
        for objs in objects.values():
            bucketed = not any(obj in default_objects for obj in objs)
            # signature -> indices in `groups` of the classes with it
            buckets: dict[Hashable, list[int]] = {}
            for obj in objs:
                if obj in excluded:
                    groups.append([obj])
                    continue
                signature = (
                    self._object_signature(
                        obj, obj_to_init_assignments, obj_to_conjuncts
                    )
                    if bucketed
                    else None
                )
                candidates = buckets.setdefault(signature, [])
                for i in candidates:
                    representative = groups[i][0]
                    if representative in default_objects or obj in default_objects:
                        if obj_to_all_init_assignments is None:
                            obj_to_all_init_assignments = (
                                self._compute_obj_to_assignments_map(
                                    self._lifted_problem.initial_values.items()
                                )
                            )
                        init_assignments = obj_to_all_init_assignments
                    else:
                        init_assignments = obj_to_init_assignments
                    if self._are_equivalent_objects(
                        representative,
                        obj,
                        goal,
                        obj_to_conjuncts,
                        canonicalizer,
                        init_assignments,
                    ):
                        groups[i].append(obj)
                        break
                else:
                    candidates.append(len(groups))
                    groups.append([obj])

        for group in groups:
            group.sort(key=lambda obj: obj.name)
        return groups

    def _object_signature(
        self,
        obj: UPObject,
        obj_to_init_assignments: dict[UPObject, list[tuple[FNode, FNode]]],
        obj_to_conjuncts: dict[UPObject, list[FNode]],
    ) -> Hashable:
        """
        A summary of how `obj` appears in the initial state and the goal,
        with `obj` itself as `SELF` and every other object replaced by its
        type. A swap of two objects that preserves both maps each one's
        appearances onto the other's, so equivalent objects always have equal
        signatures.
        """

        def abstract(exp: FNode) -> Hashable:
            if exp.is_object_exp():
                other = exp.object()
                return "SELF" if other == obj else other.type
            return exp

        features: list[Hashable] = [
            (
                fluent_exp.fluent().name,
                tuple(abstract(arg) for arg in fluent_exp.args),
                abstract(value_exp),
            )
            for fluent_exp, value_exp in obj_to_init_assignments.get(obj, [])
        ]
        features.extend(
            tuple(sorted(f.name for f in extract_fluents(c)))
            for c in obj_to_conjuncts.get(obj, [])
        )
        return frozenset(Counter(features).items())

    def _iter_lifted_action_expressions(self) -> Iterable[FNode]:
        """
        Yield every expression appearing in a lifted action's preconditions,
        conditions, effect conditions/fluents/values, or duration bounds.
        """

        for a in self._lifted_problem.actions:
            if isinstance(a, up.model.InstantaneousAction):
                yield from a.preconditions
                for e in a.effects:
                    if e.is_conditional():
                        yield e.condition
                    yield e.fluent
                    yield e.value
            elif isinstance(a, up.model.DurativeAction):
                yield a.duration.lower
                yield a.duration.upper
                for cl in a.conditions.values():
                    yield from cl
                for el in a.effects.values():
                    for e in el:
                        if e.is_conditional():
                            yield e.condition
                        yield e.fluent
                        yield e.value

    def _iter_metric_expressions(self) -> Iterable[FNode]:
        """
        Yield every expression appearing in the problem's quality metrics.
        """

        for qm in self._lifted_problem.quality_metrics:
            if isinstance(
                qm,
                (
                    up.model.metrics.MinimizeExpressionOnFinalState,
                    up.model.metrics.MaximizeExpressionOnFinalState,
                ),
            ):
                yield qm.expression
            elif isinstance(qm, up.model.metrics.MinimizeActionCosts):
                for cost in (*qm.costs.values(), qm.default):
                    if cost is not None:
                        yield cost

    def _extract_domain_objects(self) -> set[UPObject]:
        """
        Extract all objects that appear in the problem's domain.

        Returns:
            Set[UPObject]: A set of all objects that appear in the domain.
        """

        return set(self._lifted_problem.domain_constants)

    def _extract_timed_objects(self) -> set[UPObject]:
        """
        Extract all objects that appear in a timed effect (as a fluent
        argument or in the assigned value) or in a timed goal. Those happen or
        are checked at a fixed time whatever the plan does, so swapping such
        an object for an otherwise equivalent one changes the problem.

        Returns:
            Set[UPObject]: A set of all objects that appear in a timed effect
            or a timed goal.
        """

        objects: set[UPObject] = set()
        for effects in self._problem.timed_effects.values():
            for e in effects:
                objects.update(extract_objects(e.fluent))
                objects.update(extract_objects(e.value))
        for goals in self._problem.timed_goals.values():
            for g in goals:
                objects.update(extract_objects(g))
        return objects

    def _extract_interpreted_function_tainted_objects(self) -> set[UPObject]:
        """
        Extract objects that an interpreted function (IF) call could observe
        or produce, and which must therefore be excluded from equivalence.

        An IF is opaque: we can't reason about its behavior, only require its
        inputs be swap-invariant. Numeric/boolean values are swap-invariant by
        construction. Object-typed arguments or return values are not and they
        can change under the swap, and the IF is free to react to that
        difference however it wants. So for every IF call reachable from the
        lifted problem, every object compatible with an object-typed parameter
        or the return type (i.e. that type and its subtypes, matching how objects
        could actually be substituted in) is tainted.

        Returns:
            Set[UPObject]: A set of objects that must be treated as
            non-equivalent because of an interpreted function.
        """

        if not has_interpreted_functions(self.lifted_problem_kind):
            return set()

        ifun_calls: set[FNode] = set()
        extractor = self._lifted_problem.environment.interpreted_functions_extractor
        expressions: list[FNode] = list(self._iter_lifted_action_expressions())
        expressions.extend(self._iter_metric_expressions())
        expressions.extend(self._lifted_problem.goals)
        for goals in self._lifted_problem.timed_goals.values():
            expressions.extend(goals)
        for effects in self._lifted_problem.timed_effects.values():
            for e in effects:
                if e.is_conditional():
                    expressions.append(e.condition)
                expressions.append(e.fluent)
                expressions.append(e.value)
        for (
            fluent_exp,
            value_exp,
        ) in self._lifted_problem.explicit_initial_values.items():
            expressions.append(fluent_exp)
            expressions.append(value_exp)
        for exp in expressions:
            ifun_calls.update(extractor.get(exp))

        tainted_objects: set[UPObject] = set()
        for call in ifun_calls:
            ifun = call.interpreted_function()
            for param in ifun.signature:
                if param.type.is_user_type():
                    tainted_objects.update(self._problem.objects(param.type))
            if ifun.return_type.is_user_type():
                tainted_objects.update(self._problem.objects(ifun.return_type))
        return tainted_objects

    @staticmethod
    def _compute_obj_to_assignments_map(
        assignments: Iterable[tuple[FNode, FNode]],
    ) -> dict[UPObject, list[tuple[FNode, FNode]]]:
        """
        Build a mapping from each object to the initial-value assignments it
        participates in, either as a fluent argument or as the assigned value.

        Args:
            assignments (Iterable[Tuple[FNode, FNode]]): The (fluent
                expression, value expression) assignments to index.

        Returns:
            Dict[UPObject, List[Tuple[FNode, FNode]]]: Mapping from objects to
            the list of assignments they appear in.
        """

        obj_to_assignments: dict[UPObject, list[tuple[FNode, FNode]]] = {}
        for fluent_exp, value_exp in assignments:
            objs = {arg.object() for arg in fluent_exp.args if arg.is_object_exp()}
            if value_exp.is_object_exp():
                objs.add(value_exp.object())
            for obj in objs:
                obj_to_assignments.setdefault(obj, []).append((fluent_exp, value_exp))
        return obj_to_assignments

    def _are_equivalent_objects(
        self,
        obj1: UPObject,
        obj2: UPObject,
        goal: set[FNode],
        obj_to_conjuncts: dict[UPObject, list[FNode]],
        canonicalizer: _CommutativeCanonicalizer,
        obj_to_init_assignments: dict[UPObject, list[tuple[FNode, FNode]]],
    ) -> bool:
        """
        Determine whether swapping `obj1` and `obj2` everywhere (as fluent
        arguments and as object values) leaves the goal and the initial state
        unchanged.

        The goal holds if every conjunct mentioning either object, swapped,
        is again a conjunct of the goal. Conjuncts are compared in canonical
        form (`_CommutativeCanonicalizer`), so the order of commutative
        arguments doesn't matter; any other difference in form only makes the
        objects look different.

        The initial state holds if every assignment in
        `obj_to_init_assignments` involving either object, swapped, is again
        an assignment of the initial state.

        Args:
            obj1 (UPObject): The first object to compare.
            obj2 (UPObject): The second object to compare.
            goal (Set[FNode]): The canonical forms of the goal's conjuncts.
            obj_to_conjuncts (Dict[UPObject, List[FNode]]): The canonical
                forms in `goal` mentioning each object.
            canonicalizer (_CommutativeCanonicalizer): The walker that built
                `goal`.
            obj_to_init_assignments (Dict[UPObject, List[Tuple[FNode, FNode]]]):
                Mapping from objects to the initial-value assignments they
                appear in (as an argument or as the value). It must include
                every assignment the swap could change: the explicit
                non-default ones, plus the implicit ones if either object is
                some fluent's default value.

        Returns:
            bool: True if the objects are equivalent; False otherwise.
        """

        # The goal comes from the grounded problem, the initial state from the
        # lifted one: each half swaps with its own problem's substituter.
        problem_em = self._problem.environment.expression_manager
        goal_substituter = self._problem.environment.substituter
        swap_goal = goal_substituter.normalize_substitutions(
            {
                problem_em.ObjectExp(obj1): problem_em.ObjectExp(obj2),
                problem_em.ObjectExp(obj2): problem_em.ObjectExp(obj1),
            }
        )
        for c in obj_to_conjuncts.get(obj1, []) + obj_to_conjuncts.get(obj2, []):
            swapped_c = goal_substituter.substitute_normalized(c, swap_goal)
            if canonicalizer.walk(swapped_c) not in goal:
                return False

        lifted_problem_em = self._lifted_problem.environment.expression_manager
        init_substituter = self._lifted_problem.environment.substituter
        swap_init = init_substituter.normalize_substitutions(
            {
                lifted_problem_em.ObjectExp(obj1): lifted_problem_em.ObjectExp(obj2),
                lifted_problem_em.ObjectExp(obj2): lifted_problem_em.ObjectExp(obj1),
            }
        )

        seen_fluent_exps: set[FNode] = set()
        for fluent_exp, value_exp in obj_to_init_assignments.get(
            obj1, []
        ) + obj_to_init_assignments.get(obj2, []):
            if fluent_exp in seen_fluent_exps:
                continue
            seen_fluent_exps.add(fluent_exp)
            swapped_fluent_exp, swapped_value_exp = (
                init_substituter.substitute_normalized(exp, swap_init)
                for exp in (fluent_exp, value_exp)
            )
            initial_value = self._lifted_problem.initial_value(swapped_fluent_exp)
            if initial_value != swapped_value_exp:
                return False

        return True

    def _compute_compression_safe_actions(self) -> list[bool]:
        actions = [False] * len(self.action_names)
        fluent_to_conditions, complex_condition_fluents = self._extract_conditions()
        for action in self._problem.actions:
            if (
                isinstance(action, up.model.DurativeAction)
                and not self._has_intermediate_conditions(action)
                and self._end_conditions_contained_in_overall_conditions(action)
                and not self._effects_interfere_with_conditions(
                    action, fluent_to_conditions, complex_condition_fluents
                )
            ):
                actions[self.action_by_name[action.name].idx] = True

        return actions

    def _extract_conditions(self) -> tuple[dict[UPFluent, set[bool]], set[UPFluent]]:
        fluent_to_conditions: dict[UPFluent, set[bool]] = {}
        complex_condition_fluents: set[UPFluent] = set()
        for action in self._problem.actions:
            action_conditions: list[list[FNode]]
            if isinstance(action, up.model.DurativeAction):
                action_conditions = list(action.conditions.values())
            else:
                assert isinstance(action, up.model.InstantaneousAction)
                action_conditions = [action.preconditions]
            for conds in action_conditions:
                for c in extract_and_arguments(conds):
                    f = None
                    if c.is_fluent_exp():
                        f = c.fluent()
                        v = True
                    elif c.is_not() and c.arg(0).is_fluent_exp():
                        f = c.arg(0).fluent()
                        v = False
                    else:
                        complex_condition_fluents.update(extract_fluents(c))

                    if f is not None:
                        if f not in fluent_to_conditions:
                            fluent_to_conditions[f] = set()
                        fluent_to_conditions[f].add(v)

        return fluent_to_conditions, complex_condition_fluents

    def _has_intermediate_conditions(self, action: "up.model.DurativeAction") -> bool:
        return any(
            interval.lower.delay != 0 or interval.upper.delay != 0
            for interval in action.conditions
        )

    def _end_conditions_contained_in_overall_conditions(
        self, action: "up.model.DurativeAction"
    ) -> bool:
        end_conditions: set[FNode] = set()
        overall_conditions: set[FNode] = set()
        for interval, conditions in action.conditions.items():
            if (
                interval.lower == interval.upper
                and interval.lower.timepoint.kind == TimepointKind.END
                and interval.lower.delay == 0
            ):
                end_conditions.update(extract_and_arguments(conditions))

            elif (
                interval.lower.timepoint.kind == TimepointKind.START
                and interval.upper.timepoint.kind == TimepointKind.END
                and interval.lower.delay == 0
                and interval.upper.delay == 0
            ):
                overall_conditions.update(extract_and_arguments(conditions))

        return all(condition in overall_conditions for condition in end_conditions)

    def _effects_interfere_with_conditions(
        self,
        action: "up.model.DurativeAction",
        fluent_to_conditions: dict[UPFluent, set[bool]],
        complex_condition_fluents: set[UPFluent],
    ) -> bool:
        for timing, effects in action.effects.items():
            if timing.timepoint.kind == TimepointKind.START and timing.delay == 0:
                continue

            for eff in effects:
                f = eff.fluent.fluent()
                # Besides interference, this keeps every value after the start
                # defined: the compression chain in
                # `get_successor_state_with_compression` (both cores) never
                # checks the conditions of the events after the first, where
                # `_convert_effects` puts a value's `definedness_conditions`.
                # Allowing a value that can be undefined here needs the action
                # to be rejected in that case too.
                if not eff.value.is_bool_constant():
                    return True

                negated_value = not eff.value.bool_constant_value()
                if (
                    f in complex_condition_fluents
                    or negated_value in fluent_to_conditions.get(f, set())
                ):
                    return True

        return False

    def goals(self, goals: list[FNode]) -> Expression:
        return self._convert_expression(
            self._problem.environment.expression_manager.And(goals)
        )

    @property
    def problem(self) -> Problem:
        return self._problem

    @property
    def lifted_problem(self) -> Problem:
        return self._lifted_problem

    @property
    def lifted_problem_kind(self) -> up.model.ProblemKind:
        """
        Lazily resolve and cache `_lifted_problem.kind`. `Problem.kind` is a
        from-scratch full-problem scan, so it's computed on first use here
        (instead of unconditionally in `__init__`) rather than paying for it
        in encoders that never need it -- unless a caller already has it and
        supplied it via the constructor.
        """

        if self._lifted_problem_kind is None:
            self._lifted_problem_kind = self._lifted_problem.kind
        return self._lifted_problem_kind

    @property
    def search_space(self) -> SearchSpaceABC:
        return self._search_space

    @property
    def fluents(self) -> list[str]:
        """The fluents this encoding has a slot for, in id order.

        Not necessarily every fluent of the problem: with `relevant_equality`
        on (the default) `__init__` compacts the encoding down to the fluents
        that can affect search outcome, so a fluent nothing reads has no id
        here at all -- see `_compute_relevant_fluents`. Build the encoder with
        `relevant_equality=False` to get a slot for every fluent, which is
        what a consumer that resolves fluents the search itself never looks at
        needs (a custom heuristic reading a bookkeeping fluent, or a
        `Converter` built externally over `fluent_ids` to convert an
        expression outside the search graph).
        """
        return self._fluents

    @property
    def fluent_ids(self) -> dict[str, Fluent]:
        """`str(fluent) -> id`, over exactly the fluents in `fluents` -- so a
        lookup raises `KeyError` both for a fluent the problem never defined and
        for one compaction dropped as irrelevant (see `fluents`)."""
        return self._fluent_ids

    @property
    def fluent_domains(self) -> list[FluentDomain]:
        return self._fluent_domains

    @property
    def object_ids(self) -> dict[str, Object]:
        return self._object_ids

    @property
    def object_names(self) -> list[str]:
        return self._object_names

    @property
    def events(self) -> dict[Action, list[tuple[Timing, Event]]]:
        """Timed events per action.

        Not necessarily keyed by every action of the problem: when
        `relevant_equality` compacts the encoding, `_build_events`' pass 2 only
        converts `considered_actions`, and anything outside that set is absent
        rather than empty (see `_build_events`). Sound because a non-considered
        action is never expanded -- but a consumer that must cover every action
        needs `relevant_equality=False`.
        """
        return self._events

    @property
    def actions(self) -> list[Action]:
        return self._actions

    @property
    def action_names(self) -> list[str]:
        return self._action_names

    @property
    def action_by_name(self) -> dict[str, Action]:
        return self._action_by_name

    @property
    def applicable_actions(self) -> list[Action]:
        return self._applicable_actions

    @property
    def relevant_actions(self) -> list[Action] | None:
        return self._relevant_actions

    @property
    def considered_actions(self) -> list[Action]:
        """The action set the search will actually expand: `relevant_actions`
        if relevance analysis narrowed it, else `applicable_actions`. Consumed
        by `TamerLite._get_heuristic` to narrow the heuristics' operator set,
        and by `_compute_relevant_fluents`/`_build_events`/
        `_build_actions_duration`, which all restrict themselves to exactly
        this same set (see their docstrings) so the relevance fixpoint's seed
        set always matches what pass 2 actually converts."""
        return (
            self._relevant_actions
            if self._relevant_actions is not None
            else self._applicable_actions
        )

    @property
    def compression_safe_actions(self) -> list[Action]:
        if self._compression_safe_actions is None:
            return []
        return [a for a in self._actions if self._compression_safe_actions[a.idx]]

    @property
    def has_initial_state(self) -> bool:
        """Whether the search space has an initial state. It has none when
        the timed action's first event fails (see `SearchSpace.initial_state`):
        then no plan exists. Only defined for a `full` encoding."""
        assert self._has_initial_state is not None, "not a full encoding"
        return self._has_initial_state

    @property
    def timed_action(self) -> Action | None:
        """The synthetic action carrying the problem's timed effects, or
        `None` if it has none. Not a UP action: it never appears in a plan."""
        return self._timed_action

    @property
    def goal(self) -> Expression | None:
        return self._goal

    def get_action(self, name: str) -> Action:
        return self.action_by_name[name]

    def get_action_name(self, action: Action) -> str:
        return self.action_names[action.idx]

    def are_all_actions_compression_safe(self) -> bool:
        return self._compression_safe_actions is not None and all(
            self._compression_safe_actions
        )

    def is_any_action_compression_safe(self) -> bool:
        return self._compression_safe_actions is not None and any(
            self._compression_safe_actions
        )

    def build_plan(self, path: list[Action]) -> Plan:
        plan = self.search_space.build_plan(path)
        if self._is_temporal:
            actions = []
            for s, a, d in plan:
                assert s is not None
                actions.append((s, self._problem.action(self.get_action_name(a))(), d))
            return TimeTriggeredPlan(actions)
        else:
            return SequentialPlan(
                [self._problem.action(self.get_action_name(a))() for _, a, _ in plan]
            )

    @cached_property
    def _non_static_fluents(self) -> list[tuple[int, FNode]]:
        """The slot and UP fluent expression of every non-static fluent, built
        on first use, after `__init__` has fixed the slots."""
        fluent_exp_by_name = {
            self._convert_fluent(f): f for f in self._problem_initial_values
        }
        return [
            (i, f)
            for i, f in enumerate(fluent_exp_by_name[name] for name in self._fluents)
            if f.fluent() not in self._static_fluents
        ]

    def search_state_of(self, state: "up.model.State") -> State:
        """The search state of `state`, a UP state of the problem, with no
        durative action in progress, since a UP state cannot express one.

        Only non-static fluents are read, through `state.get_value`; a static
        one keeps its initial value, which no action changes. Values are
        converted by `Converter.convert_constant`, which memoizes nothing, so
        evaluating many states doesn't grow any per-`FNode` cache."""

        assert self._initial_assignments is not None
        assignments = list(self._initial_assignments)
        for i, f in self._non_static_fluents:
            assignments[i] = cast(
                ConstantNode, self._converter.convert_constant(state.get_value(f))
            )
        search_state = self._search_space.initial_state(assignments)
        # Only a timed action can make `initial_state` fail, and the heuristic
        # mode rejects problems that have one.
        assert search_state is not None
        return search_state

    def _convert_fluent(self, fluent_exp: FNode) -> str:
        # Purely structural (`str(FNode)`), independent of fluent numbering, so the
        # same string is reused verbatim across both `_encode` passes and every
        # call site (`_encode`'s fluent-type loop, `_convert_effects`, `initial_state`).
        cached = self._fluent_name_cache.get(fluent_exp)
        if cached is None:
            cached = str(fluent_exp)
            self._fluent_name_cache[fluent_exp] = cached
        return cached

    def _normalize_expression(self, expression: FNode) -> FNode:
        """Quantifier removal + simplification + NNF conversion -- everything
        `_convert_expression` does before handing off to `self._converter`, which is
        the only fluent-numbering-dependent part. Independent of fluent numbering (a
        pure function of `expression` and `self._problem`, neither of which changes
        between `_encode` passes), so cached across both passes instead of re-running
        this from scratch on every action's preconditions/conditions/effects/duration
        bounds a second time when pass 2 (compaction) runs.
        """
        cached = self._normalized_expression_cache.get(expression)
        if cached is None:
            cached = self._qrm.remove_quantifiers(expression, self._problem)
            cached = self._simplifier.simplify(cached)
            cached = self._nnf.get_nnf_expression(cached)
            self._normalized_expression_cache[expression] = cached
        return cached

    def _convert_expression(self, expression: FNode) -> Expression:
        return self._converter.convert(self._normalize_expression(expression))

    def _convert_timing(self, timing: "up.model.Timing") -> Timing:
        return Timing(timing.is_from_start(), Fraction(timing.delay))

    def _convert_conditions(
        self, conditions: list[FNode], definedness_conditions: list[FNode]
    ) -> Expression:
        """The conjunction of `conditions` and of the event conditions
        returned by `_convert_effects` (`definedness_conditions` and
        `_bound_conditions`), converted, without those already among the
        normalized `conditions` or implied by one of them, and without the
        `conditions` implied by one of those left (`_fluent_bound`). Only
        `conditions` is normalized (see the module-level function
        `definedness_conditions`)."""
        em = self._problem.environment.expression_manager
        if len(definedness_conditions) == 0:
            return self._convert_expression(em.And(conditions))
        normalized = self._normalize_expression(em.And(conditions))
        if normalized.is_true():
            parts = []
        elif normalized.is_and():
            parts = list(normalized.args)
        else:
            parts = [normalized]
        # A bound condition and a guard precondition that limit the same side of
        # one fluent would give the delete-relaxation heuristics two separately
        # costed conditions for the same fact, so only the tighter one is kept
        # (the guard if they are equally tight). This is not a full
        # deduplication: a guard that isn't a comparison of the fluent with a
        # constant or its negation (`f == 5`, `0 <= f - 3`) stays next to the
        # bound, and guards are not compared with each other.
        present = set(parts)
        guards = _tightest_bounds(parts)
        extra = [
            c
            for c in definedness_conditions
            if c not in present and not _is_implied(c, guards)
        ]
        bounds = _tightest_bounds(extra)
        parts = [c for c in parts if not _is_implied(c, bounds)]
        return self._converter.convert(em.And(parts + extra))

    def _convert_effects(
        self, effects: list["up.model.Effect"]
    ) -> tuple[list[Effect], list[FNode], list[FNode]]:
        """The converted effects; the conditions the event must also satisfy;
        and the `definedness_conditions` of every effect value, which
        `_compute_relevant_fluents` seeds from. The event's conditions are the
        `definedness_conditions` of every value no converted effect carries:
        a value whose target compaction dropped, and a bool assignment value
        that folding discards. Every value is evaluated when the event fires,
        so an undefined one makes the event inapplicable even when it isn't
        the one assigned. They also include the `_bound_conditions` of every
        value assigned to a fluent of a bounded type, whether or not its
        target is kept."""
        env = self._problem.environment
        em = env.expression_manager
        fluent_to_effects: dict[FNode, list[list[FNode]]] = {}
        for effect in effects:
            if effect.fluent not in fluent_to_effects:
                fluent_to_effects[effect.fluent] = [[], [], []]

            if effect.is_increase():
                fluent_to_effects[effect.fluent][0].append(effect.value)
            elif effect.is_decrease():
                fluent_to_effects[effect.fluent][1].append(effect.value)
            else:
                fluent_to_effects[effect.fluent][2].append(effect.value)

        converted_effects = []
        event_conditions: dict[FNode, None] = {}
        effect_definedness: dict[FNode, None] = {}
        for fluent, (
            inc_effects,
            dec_effects,
            assign_effects,
        ) in fluent_to_effects.items():
            some_inc_dec_effects = len(inc_effects) > 0 or len(dec_effects) > 0
            some_assign_effects = len(assign_effects) > 0
            is_bool_type = fluent.fluent().type.is_bool_type()
            # UP rejects both conflicts below within one timing, but not
            # across two timings the encoder merges onto the same instant (an
            # ICE fold, or `StartTiming(t)`/`GlobalStartTiming(t)` timed effects).
            if some_inc_dec_effects and some_assign_effects:
                raise up.exceptions.UPUnsupportedProblemTypeError(
                    "TamerLite does not support increase/decrease and assignment "
                    f"effects on the same fluent `{fluent}` at the same time."
                )

            if some_assign_effects:
                if len(assign_effects) == 1:
                    value = assign_effects[0]
                elif not is_bool_type:
                    value = assign_effects[0]
                    if any(v != value for v in assign_effects):
                        raise up.exceptions.UPUnsupportedProblemTypeError(
                            "TamerLite does not support different assignment "
                            f"effects on the same fluent `{fluent}` at the same time."
                        )
                else:
                    value = assign_effects[0]
                    non_constant_assignments = 0
                    for v in assign_effects:
                        if v.is_bool_constant():
                            if v.bool_constant_value():
                                value = v
                                non_constant_assignments = 0
                                break
                        else:
                            value = v
                            non_constant_assignments += 1

                    if non_constant_assignments > 1:
                        raise up.exceptions.UPUnsupportedProblemTypeError(
                            "TamerLite does not support multiple non-constant "
                            "boolean assignment effects on the same fluent."
                        )
            else:
                if len(inc_effects) > 0:
                    if len(dec_effects) > 0:
                        value = em.Minus(
                            em.Plus([fluent, *inc_effects]), em.Plus(dec_effects)
                        )
                    else:
                        value = em.Plus([fluent, *inc_effects])
                else:
                    value = em.Minus(fluent, em.Plus(dec_effects))

            # The values folding discarded: only bool assignments, since
            # multiple numeric assignments are identical.
            for v in assign_effects:
                if v is not value:
                    for c in definedness_conditions(self._normalize_expression(v)):
                        event_conditions[c] = None
                        effect_definedness[c] = None

            normalized = self._normalize_expression(value)
            value_definedness = list(definedness_conditions(normalized))
            effect_definedness.update(dict.fromkeys(value_definedness))
            # Kept whether or not compaction keeps the target: the effect
            # itself doesn't enforce them, and as event conditions they are
            # read by both relevance analyses (`_action_read_fluents`).
            event_conditions.update(
                dict.fromkeys(
                    self._bound_conditions(
                        fluent, normalized, inc_effects, dec_effects, assign_effects
                    )
                )
            )
            tl_fluent = self.fluent_ids.get(self._convert_fluent(fluent))
            if tl_fluent is None:
                # Compaction dropped this fluent as irrelevant: nothing reads
                # it, so the effect's value can't matter. Whether the value
                # is defined still can, so that survives as conditions. Their
                # fluents were seeded by `_compute_relevant_fluents`.
                event_conditions.update(dict.fromkeys(value_definedness))
                continue

            converted_effects.append(
                Effect(tl_fluent, self._converter.convert(normalized))
            )

        return converted_effects, list(event_conditions), list(effect_definedness)

    def _bound_conditions(
        self,
        fluent: FNode,
        value: FNode,
        inc_effects: list[FNode],
        dec_effects: list[FNode],
        assign_effects: list[FNode],
    ) -> list[FNode]:
        """The conditions, on the state before the event, under which
        assigning the normalized `value` to `fluent` leaves it within the
        bounds of its type (`IntType(l, u)`/`RealType(l, u)`): `l <= value`
        and `value <= u`, normalized, without those that normalize to True.
        For a constant increase `c` the upper side is stated on the fluent,
        `f <= u - c`, and for a constant decrease the lower one, `l + c <= f`.
        UP checks a bound as a state invariant, on every state, and the only
        way to leave one is an effect on the bounded fluent, so checking every
        effect's value suffices. The initial state is checked by the engine,
        before compilation (`_initial_values_violate_bounds`).

        A side that every reachable state already satisfies is left out: that
        every defined value is within bounds is an invariant (each write is
        checked here, the initial state by the engine), so `f + c` with
        constant increases `c >= 0` can't go below the lower bound, nor `f - c`
        above the upper one. An undefined initial value doesn't break it:
        `UndefinedInitialNumericRemover` replaces it with a default within the
        bounds, and makes every increase and decrease of such a fluent require
        its value to be defined."""
        fluent_type = fluent.fluent().type
        if not (fluent_type.is_int_type() or fluent_type.is_real_type()):
            return []
        lower = cast(_RealType, fluent_type).lower_bound
        upper = cast(_RealType, fluent_type).upper_bound
        if lower is None and upper is None:
            return []

        def constant_sum(values: list[FNode]) -> Fraction | int | None:
            """The sum of `values` if each is a non-negative constant."""
            total: Fraction | int = 0
            for v in values:
                n = self._normalize_expression(v)
                if not (n.is_int_constant() or n.is_real_constant()):
                    return None
                if n.constant_value() < 0:
                    return None
                total += n.constant_value()
            return total

        em = self._problem.environment.expression_manager
        conditions = []
        inc = None if assign_effects or dec_effects else constant_sum(inc_effects)
        dec = None if assign_effects or inc_effects else constant_sum(dec_effects)
        if inc is not None:
            # Stated on the fluent itself, `f <= u - c`, the shape of a guard
            # precondition the action may already have, which
            # `_convert_conditions` then doesn't repeat.
            if upper is not None:
                conditions.append(em.LE(fluent, upper - inc))
        elif dec is not None:
            if lower is not None:
                conditions.append(em.LE(lower + dec, fluent))
        else:
            if lower is not None:
                conditions.append(em.LE(lower, value))
            if upper is not None:
                conditions.append(em.LE(value, upper))
        normalized = [self._normalize_expression(c) for c in conditions]
        return [c for c in normalized if not c.is_true()]

    def _build_events(self, considered_actions: list[Action] | None = None) -> None:
        """Sets `_events`/`_effect_definedness` (and, when unrestricted,
        `_applicable_actions`).

        `considered_actions=None` means every action gets an `_events` entry
        (pass 1, or an unrestricted encode), and `_applicable_actions` is
        (re)computed from this same full scan. Otherwise (pass 2) only
        actions in `considered_actions` get converted and get an `_events`
        entry at all -- both `SearchSpace` implementations only ever
        dereference an action's events for actions in
        `SearchSpace.relevant_actions` (which the encoder sets to
        `considered_actions`'s content), so a missing entry for anything else
        is never read. `_applicable_actions` is left untouched in this case:
        it's a public, whole-problem property (`Encoder.applicable_actions`)
        that must not shrink to match a restricted pass -- and since
        applicability never depends on fluent numbering, pass 1's value is
        still exactly correct, so the (otherwise redundant) `simplify()`
        calls that would recompute it are skipped entirely too.
        """
        env = self._problem.environment
        em = env.expression_manager
        self._events: dict[Action, list[tuple[Timing, Event]]] = {}
        # Durative actions whose events can't be `epsilon` apart, with why.
        unplaceable: list[str] = []
        # The `definedness_conditions` of each action's effect values (see
        # `_convert_effects`), as FNodes, so independent of fluent numbering.
        self._effect_definedness: dict[Action, list[FNode]] = {}
        restrict = considered_actions is not None
        considered_names = (
            None
            if considered_actions is None
            else {
                self.get_action_name(a)
                for a in considered_actions
                if a != self._timed_action
            }
        )
        applicable_actions = set()
        for a in self._problem.actions:
            if considered_names is not None and a.name not in considered_names:
                continue
            action = self.get_action(a.name)
            if isinstance(a, up.model.DurativeAction):
                from_start: dict[Any, Any] = {}
                from_end: dict[Any, Any] = {}
                action_events: list[
                    tuple[int | Fraction, up.model.Timing, int, list]
                ] = []
                is_applicable = True
                for i, lc in a.conditions.items():
                    lower = i.lower
                    upper = i.upper
                    # A condition over an empty interval constrains no time
                    # point, so it holds vacuously and is dropped. Decided only
                    # when both bounds are from the same timepoint: one from
                    # the start and one from the end is empty or not depending
                    # on the duration, known only in a state.
                    if lower.is_from_start() == upper.is_from_start() and (
                        lower.delay > upper.delay
                        or (
                            lower.delay == upper.delay
                            and (i.is_left_open() or i.is_right_open())
                        )
                    ):
                        continue
                    if lower == upper:  # conditions
                        action_events.append((lower.delay, lower, 1, lc))
                    else:
                        # lower: start conditions
                        if not i.is_left_open():
                            action_events.append((lower.delay, lower, 1, lc))
                        action_events.append((lower.delay, lower, 2, [em.And(lc)]))
                        # upper: end conditions
                        if not i.is_right_open():
                            action_events.append((upper.delay, upper, 1, lc))
                        action_events.append((upper.delay, upper, 3, [em.And(lc)]))
                    if not restrict:
                        is_applicable = (
                            is_applicable
                            and not self._normalize_expression(em.And(lc)).is_false()
                        )
                if not restrict and is_applicable:
                    applicable_actions.add(self.get_action(a.name))

                for t, le in a.effects.items():
                    action_events.append((t.delay, t, 4, le))

                has_ice_from_start = False
                has_ice_from_end = False
                for d, t, p, e in action_events:
                    if t.is_from_start():
                        from_start.setdefault(d, (t, [], [], [], []))
                        from_start[d][p].extend(e)
                        if d > 0:
                            has_ice_from_start = True
                    else:
                        from_end.setdefault(d, (t, [], [], [], []))
                        from_end[d][p].extend(e)
                        if d < 0:
                            has_ice_from_end = True

                if has_ice_from_start and has_ice_from_end:
                    dur_lower, dur_upper = a.duration.lower, a.duration.upper
                    if (
                        dur_lower.is_constant()
                        and dur_upper.is_constant()
                        and dur_lower.constant_value() == dur_upper.constant_value()
                    ):
                        duration = dur_lower.constant_value()
                        for d in from_end:
                            t, lc, lsc, lec, le = from_end[d]
                            d_from_start = duration + d
                            from_start.setdefault(d_from_start, (t, [], [], [], []))
                            from_start[d_from_start][1].extend(lc)
                            from_start[d_from_start][2].extend(lsc)
                            from_start[d_from_start][3].extend(lec)
                            from_start[d_from_start][4].extend(le)
                        from_end.clear()
                    else:
                        raise up.exceptions.UPUnsupportedProblemTypeError(
                            "TamerLite does not support ICE from start and from "
                            "end inside the same action!"
                        )

                if from_start and min(from_start) < 0:
                    # Either a directly authored negative `StartTiming`, or an
                    # end-relative timing that the fold above mapped before the
                    # action's own start. Such an event would sort ahead of the
                    # start event below and break the invariant it establishes.
                    raise up.exceptions.UPUnsupportedProblemTypeError(
                        "TamerLite does not support conditions or effects placed "
                        f"before the start of a durative action (action `{a.name}`)!"
                    )

                if 0 not in from_start:
                    # Every durative action must own an event at its start
                    # timepoint. The search opens an action when its *first*
                    # event fires and reads the duration bounds from that
                    # state (`SearchSpace._open_action`), so an action whose
                    # first event sits at the end -- or at an intermediate
                    # `start + delay` -- would be sized from the wrong state.
                    # A trivially-true, effect-less event restores the
                    # invariant without changing the action's semantics; it
                    # also covers the degenerate action with no conditions
                    # and no effects at all, which would otherwise end up
                    # with an empty event list.
                    from_start[0] = (up.model.StartTiming(), [], [], [], [])

                self._events[action] = self._events_from_buckets(
                    action, from_start, from_end
                )

                if not restrict:
                    # Decided on the unrestricted pass, like applicability: an
                    # action whose events can't be `epsilon` apart could never
                    # be applied, so it isn't applicable, and the user is told.
                    reason = self._event_separation_problem(a, self._events[action])
                    if reason is not None:
                        applicable_actions.discard(action)
                        unplaceable.append(f"`{a.name}` ({reason})")
            else:
                assert isinstance(a, up.model.InstantaneousAction)
                conv_t = Timing(True, Fraction(0))
                effects, conditions, definedness = self._convert_effects(a.effects)
                self._effect_definedness[action] = definedness
                self._events[action] = [
                    (
                        conv_t,
                        Event(
                            action,
                            0,
                            self._convert_conditions(a.preconditions, conditions),
                            (),
                            (),
                            tuple(effects),
                        ),
                    )
                ]
                if (
                    not restrict
                    and not self._normalize_expression(
                        em.And(a.preconditions)
                    ).is_false()
                ):
                    applicable_actions.add(action)

        if self._timed_action is not None:
            self._events[self._timed_action] = self._events_from_buckets(
                self._timed_action, self._timed_buckets
            )
            applicable_actions.add(self._timed_action)

        if not restrict:
            self._applicable_actions = [
                a for a in self._actions if a in applicable_actions
            ]

        if unplaceable:
            shown = ", ".join(unplaceable[:5])
            more = f", and {len(unplaceable) - 5} more" if len(unplaceable) > 5 else ""
            warnings.warn(
                "TamerLite keeps the events of a durative action at least epsilon "
                f"apart (epsilon = {self._epsilon}), so these actions can never be "
                f"applied and are ignored: {shown}{more}. Set a smaller "
                "`Problem.epsilon`, or model them as instantaneous actions, to "
                "allow them.",
                stacklevel=2,
            )

    def _event_separation_problem(
        self,
        a: "up.model.DurativeAction",
        events: list[tuple[Timing, Event]],
    ) -> str | None:
        """Why the search can never place a durative action's `events` (as
        `_events_from_buckets` numbers them), or `None` if it can.

        The search keeps consecutive events of one action at least `epsilon`
        apart (two events of the same action are mutex). Two consecutive
        from-start events, or two consecutive from-end ones, closer than that
        can't be fixed by any duration. The one pair that crosses over, the
        last from-start event and the first from-end one, needs a duration of
        at least their delays' gap plus `epsilon`; that is checked only
        against a constant upper bound on the duration (minus `epsilon` if
        right-open, as `SearchSpace` does), since any other bound is only
        known in a state.

        Such an action is never applicable rather than a reason to reject the
        problem: the plan may well not need it. UP already rejects a duration
        whose constant upper bound is not positive (and grounding drops a
        grounding whose duration simplifies to one), so what reaches here is a
        positive duration too short for the action's events."""
        epsilon = self._epsilon
        for (t1, _), (t2, _) in pairwise(events):
            if t1.is_from_start() == t2.is_from_start():
                if t2.delay - t1.delay < epsilon:
                    return (
                        f"events at {_format_timing(t1)} and {_format_timing(t2)} "
                        "are closer than epsilon"
                    )
                continue
            # A cache hit: `_build_actions_duration` normalized this bound
            # earlier on the same pass, and it is what the search evaluates.
            upper = self._normalize_expression(a.duration.upper)
            if not upper.is_constant():
                continue
            max_duration = Fraction(upper.constant_value())
            if a.duration.is_right_open():
                max_duration -= epsilon
            needed = t1.delay - t2.delay + epsilon
            if max_duration < needed:
                return (
                    f"events at {_format_timing(t1)} and {_format_timing(t2)} "
                    f"need a duration of at least {needed}, but it is {a.duration}"
                )
        return None

    def _events_from_buckets(
        self, action: Action, *buckets: dict[Any, Any]
    ) -> list[tuple[Timing, Event]]:
        """Converts an action's buckets into its events, numbered in order:
        each bucket maps a delay to `(timing, conditions, start_conditions,
        end_conditions, effects)` over UP expressions, and is taken in delay
        order, one bucket after the other. Records the `definedness_conditions`
        of the action's effect values in `_effect_definedness` (see
        `_convert_effects`)."""
        events: list[tuple[Timing, Event]] = []
        effect_definedness: dict[FNode, None] = {}
        for bucket in buckets:
            for d in sorted(bucket):
                t, lc, lsc, lec, le = bucket[d]
                conv_t = self._convert_timing(t)
                effects, conditions, definedness = self._convert_effects(le)
                effect_definedness.update(dict.fromkeys(definedness))
                c = self._convert_conditions(lc, conditions)
                tsc = tuple([self._convert_expression(sc) for sc in lsc])
                tec = tuple([self._convert_expression(ec) for ec in lec])
                te = tuple(effects)
                events.append((conv_t, Event(action, len(events), c, tsc, tec, te)))
        self._effect_definedness[action] = list(effect_definedness)
        return events

    @staticmethod
    def _group_timed_events(
        problem: Problem, epsilon: Fraction
    ) -> tuple[dict[Fraction, Any], list[FNode]]:
        """Buckets the problem's timed effects and timed goals by the absolute
        time they refer to, for the timed action's events (see
        `_events_from_buckets`).

        A timed goal is bucketed as `_build_events` buckets a durative
        action's interval condition: over `[l, u]`, a condition at `l`
        (unless left-open) and at `u` (unless right-open), and an active
        condition from `l` to `u`; a point goal `[t, t]` is just a condition.
        Those are exactly the states UP's validator checks: the one before
        `l`, every one up to `u`, but not the one after `u`'s effects. An empty
        interval -- `u < l`, or `l == u` with an open side -- is rejected.

        A goal holding until the end of the plan (`[l, end]`) has no event to
        end on: its active condition is never removed, and it is also returned
        as a final goal, so the goal check, the heuristics and relevance
        analysis all see it. `[l, end)` is encoded the same way: UP's validator
        checks it like `[l, end]`, final state included.

        The timed action's events are those of one action, which the search
        always keeps at least `epsilon` apart (two events of the same action
        are mutex). Two distinct instants closer than that, or one closer than
        that to time 0, could never both happen, so they are rejected instead
        of making the problem unsolvable.

        UP keys timed effects and goals by `Timing`, and the same instant can
        appear under two keys: problems built in Python use
        `GlobalStartTiming(t)`, while the PDDL reader uses `StartTiming(t)`.
        Both are offsets from the start of the plan, so they share a bucket.

        Returns:
            The buckets, with one at time 0 when there are any, and the extra
            final goals.
        """
        em = problem.environment.expression_manager
        buckets: dict[Fraction, Any] = {}

        def bucket(timing: "up.model.Timing") -> Any:
            if not timing.is_from_start() or timing.delay < 0:
                raise up.exceptions.UPProblemDefinitionError(
                    "Timed effects and timed goals must be at a non-negative "
                    f"time from the start of the plan, not at {timing}."
                )
            delay = Fraction(timing.delay)
            return buckets.setdefault(
                delay, (up.model.GlobalStartTiming(delay), [], [], [], [])
            )

        for timing, effects in problem.timed_effects.items():
            bucket(timing)[4].extend(effects)

        final_goals: list[FNode] = []
        for interval, goals in problem.timed_goals.items():
            lower, upper = interval.lower, interval.upper
            if lower.is_from_end():
                raise up.exceptions.UPUnsupportedProblemTypeError(
                    "TamerLite does not support timed goals starting at the end "
                    f"of the plan ({interval}); use a goal instead."
                )
            if upper.is_from_end():
                if not interval.is_left_open():
                    bucket(lower)[1].extend(goals)
                bucket(lower)[2].append(em.And(goals))
                final_goals.extend(goals)
            elif lower.delay > upper.delay or (
                lower.delay == upper.delay
                and (interval.is_left_open() or interval.is_right_open())
            ):
                raise up.exceptions.UPProblemDefinitionError(
                    f"Timed goal interval {interval} is empty."
                )
            elif lower.delay == upper.delay:
                bucket(lower)[1].extend(goals)
            else:
                if not interval.is_left_open():
                    bucket(lower)[1].extend(goals)
                bucket(lower)[2].append(em.And(goals))
                if not interval.is_right_open():
                    bucket(upper)[1].extend(goals)
                bucket(upper)[3].append(em.And(goals))

        if buckets:
            # Like any action, the timed action must own an event at its start
            # (see `_build_events`); `SearchSpace.initial_state` fires it.
            bucket(up.model.GlobalStartTiming())
            for t1, t2 in pairwise(sorted(buckets)):
                if t2 - t1 < epsilon:
                    raise up.exceptions.UPUnsupportedProblemTypeError(
                        "TamerLite keeps the instants of timed effects and timed "
                        "goals at least epsilon apart, from each other and from "
                        f"time 0, but {t1} and {t2} are closer than epsilon = "
                        f"{epsilon}; set a smaller `Problem.epsilon`."
                    )
        return buckets, final_goals
