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

import heapq
import itertools
import math
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import cast

from tamerlite.core.search_space import (
    Action,
    ConstantNode,
    Effect,
    Event,
    Expression,
    ExpressionNode,
    Fluent,
    FluentDomain,
    FluentKind,
    FluentNode,
    Object,
    ObjectNode,
    SearchSpaceABC,
    State,
    Timing,
    evaluate_condition,
    evaluate_defined,
    extract_sub_expression,
    has_interpreted_function,
    is_object_typed_operand,
    shift_expression,
    split_expression,
)
from tamerlite.core.search_space import OperatorNode as Op


@dataclass(eq=True, frozen=True)
class AndNode:
    num_operands: int


@dataclass(eq=True, frozen=True)
class OrNode:
    num_operands: int


@dataclass(eq=True, frozen=True)
class LeafNode:
    expression: Expression


HeuristicExpressionNode = AndNode | OrNode | LeafNode
HeuristicExpression = tuple[HeuristicExpressionNode, ...]

# A `HeuristicExpression` with its leaves replaced by dense condition ids
# ("cids"), so evaluating it indexes a list instead of hashing an
# `Expression`. A node is `(_LEAF, cid)`, `(_AND, num_operands)` or
# `(_OR, num_operands)`.
_LEAF = 0
_AND = 1
_OR = 2
IndexedHeuristicExpression = tuple[tuple[int, int], ...]


def _conjunction(*parts: IndexedHeuristicExpression) -> IndexedHeuristicExpression:
    """The conjunction of `parts`, skipping empty ones."""
    non_empty = [p for p in parts if len(p) > 0]
    nodes = tuple(n for p in non_empty for n in p)
    if len(non_empty) > 1:
        nodes += ((_AND, len(non_empty)),)
    return nodes


def _expression_cost(
    expr: IndexedHeuristicExpression, costs: list[float], hmax: bool
) -> float:
    """Cost of `expr` given the cost of each cid: AND is the sum (`max` for
    hmax) and OR the minimum of its operands. `math.inf` means unreached and
    propagates through both."""
    if len(expr) == 0:
        return 0.0
    kind, v = expr[-1]
    if kind == _LEAF:
        return costs[v]

    stack: list[float] = []
    for kind, v in expr:
        if kind == _LEAF:
            stack.append(costs[v])
        elif kind == _AND:
            r = 0.0
            for _ in range(v):
                x = stack.pop()
                r = max(r, x) if hmax else r + x
            stack.append(r)
        else:
            r = math.inf
            for _ in range(v):
                x = stack.pop()
                if x < r:
                    r = x
            stack.append(r)
    assert len(stack) == 1
    return stack[0]


def _supporting_conditions(
    expr: IndexedHeuristicExpression, costs: list[float]
) -> list[int]:
    """The cids supporting the hff cost of `expr`, i.e. the subgoals
    relaxed-plan extraction backchains on: every operand of an AND, and only
    the cheapest operand of an OR (the first one popped, on ties)."""
    stack: list[tuple[float, list[int]]] = []
    for kind, v in expr:
        if kind == _LEAF:
            stack.append((costs[v], [v]))
        elif kind == _AND:
            r = 0.0
            leaves: list[int] = []
            for _ in range(v):
                x, ol = stack.pop()
                r += x
                leaves.extend(ol)
            stack.append((r, leaves))
        else:
            r = math.inf
            min_leaves: list[int] = []
            for _ in range(v):
                x, ol = stack.pop()
                if x < r:
                    r = x
                    min_leaves = ol
            stack.append((r, min_leaves))
    assert len(stack) == 1
    return stack[0][1]


@dataclass(eq=True, frozen=True)
class Operator:
    id: int
    action: Action = field(compare=False)
    # the index, among the events of `action`, of the one this operator relaxes
    event_index: int = field(compare=False)
    effects: tuple[tuple[Fluent, bool | ObjectNode], ...] = field(compare=False)
    constant_increase_effects: dict[Fluent, int | Fraction] = field(compare=False)
    constant_assign_effects: dict[Fluent, int | Fraction] = field(compare=False)
    complex_numeric_effects: dict[Fluent, Expression] = field(compare=False)
    cost: float = field(compare=False)


@dataclass(eq=True, frozen=True)
class OperatorHmax:
    action: Action
    conditions: tuple[Expression, ...]
    effects: tuple[tuple[Fluent, Expression | ConstantNode], ...]
    cost: float
    effect_fluents: tuple[tuple[Fluent, ...], ...]


_CacheKey = tuple[tuple[ConstantNode, ...], tuple[tuple[Action, int], ...]]


def _cache_key(state: State) -> _CacheKey:
    """`state.assignments` plus the `(action, next event index)` pairs of
    `state.todo`, sorted so that equal maps give equal keys whatever their
    insertion order (as `todo_key` in the Rust core). It tells states apart
    exactly as one index per heuristic action (`None` when absent) did: indices
    in `todo` are always >= 1, and in search every `todo` action is one of the
    heuristic's own (both are `relevant_actions`)."""
    return tuple(state.assignments), tuple(
        sorted((a, j) for a, (j, _) in state.todo.items())
    )


class HeuristicKind(Enum):
    HFF = 1
    HADD = 2
    HMAX = 3


class Heuristic(ABC):
    def __init__(self, cache_value_in_state: bool = False):
        self.cache_value_in_state = cache_value_in_state

    def eval(self, state: State, ss: SearchSpaceABC) -> float | None:
        if self.cache_value_in_state and self.name in state.heuristic_cache:
            return state.heuristic_cache[self.name]

        h = self._eval(state, ss)
        if self.cache_value_in_state:
            state.heuristic_cache[self.name] = h
        return h

    def eval_gen(
        self, states: Iterable[State], ss: SearchSpaceABC
    ) -> Iterable[tuple[State, float | None]]:
        """
        This function is used to evaluate multiple states at once.
        """
        for state in states:
            yield state, self.eval(state, ss)

    @abstractmethod
    def _eval(self, state: State, ss: SearchSpaceABC) -> float | None:
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        pass


class CustomHeuristic(Heuristic):
    def __init__(
        self,
        callable: Callable[[State], float | None],
        cache_value_in_state: bool = False,
    ):
        super().__init__(cache_value_in_state)
        self.callable = callable

    def _eval(self, state: State, ss: SearchSpaceABC) -> float | None:
        return self.callable(state)

    @property
    def name(self) -> str:
        return "custom"


def get_event_conditions(event: Event) -> list[Expression]:
    conditions_set = set()
    conditions = []
    for c in split_expression(event.conditions) + event.end_conditions:
        if c not in conditions_set:
            conditions.append(c)
            conditions_set.add(c)
    return conditions


class DeleteRelaxationHeuristic(Heuristic):
    """The delete-relaxation heuristics hmax, hadd and hff, computed by a
    Dijkstra fix-point over the operators.

    Every leaf condition read by an operator or by the goal gets a dense cid
    at construction; `_eval_core` initializes the cost of each cid from the
    state, then pops operators from a min-heap in order of precondition cost,
    expanding each one and updating the cost of the conditions it achieves.
    The goal is a pseudo-operator `_goal_op`, and the search stops as soon as
    it is popped -- except for hmax when some simple numeric condition has
    two or more numeric achievers (`_drain_heap`). There, the
    condition's cost (`rep * cost` plus the cheapest precondition cost among
    the achievers expanded so far) can be lower than the cost of the operator
    being expanded, so an operator popped after the goal can still lower the
    goal's cost, and the heap is drained instead; an operator already
    expanded whose precondition gets cheaper is reopened and expanded again.
    With a single achiever, the cheapest precondition cost is the achiever's
    own, so its offer is never below it. Without such conditions every
    operator is expanded exactly once: every relaxed cost exceeds its
    achiever's, costs pop in non-decreasing order, and stopping at the goal
    is exact. Reachability analysis always drains the heap, but never
    reopens: only whether an operator's cost is finite matters there, and
    expanding it again can only lower costs that are already finite.

    A precondition without OR nodes costs `math.inf` while any of its leaves
    is unreached, so its cost is only computed once `unreached` (per
    operator, counting distinct leaves) drops to 0; a precondition with an OR
    node is recomputed whenever one of its leaves gets cheaper.

    hff is the number of events in the relaxed plan extracted from these
    costs, plus the events left to the durative actions in progress. Each
    action counts once. With `count_repetitions` (hff_repetitions), it counts
    once per application it needs, i.e. the most any single condition it
    achieves takes: several applications for a simple numeric condition, one
    for anything else. Unlike in hadd, it doesn't count again for each
    condition that needs it.
    """

    def __init__(
        self,
        actions: list[Action],
        fluent_domains: list[FluentDomain],
        events: dict[Action, list[tuple[Timing, Event]]],
        goals: Expression,
        heuristic_kind: HeuristicKind,
        internal_caching: bool,
        cache_value_in_state: bool,
        inadmissible_numeric_heuristic_variant: bool,
        disable_numeric_reasoning: bool,
        timed_action: Action | None = None,
        count_repetitions: bool = False,
    ):
        super().__init__(cache_value_in_state)
        self._heuristic_kind = heuristic_kind
        self._count_repetitions = count_repetitions
        self._events = events
        self._operators: list[Operator] = []
        self._extra_fluents: dict[Action, list[Fluent]] = {}
        self._num_real_fluents = len(fluent_domains)
        self._num_fluents = len(fluent_domains)
        # Every bookkeeping fluent allocated below is a plain bool flag.
        # Giving them domains up front keeps `_object_domain` a *total*
        # lookup, so no caller has to know where the real fluents end.
        self._fluent_domains = fluent_domains + [
            FluentDomain(FluentKind.BOOL)
            for a in actions
            if a in events
            for _ in events[a]
        ]
        self._inadmissible_numeric_heuristic_variant = (
            inadmissible_numeric_heuristic_variant
        )
        self._disable_numeric_reasoning = disable_numeric_reasoning

        # Precondition of each operator, by operator id. Only used here, to
        # build `_op_conditions`.
        operator_conditions: list[HeuristicExpression] = []
        for a in actions:
            if a not in events:
                continue
            le = events[a]
            self._extra_fluents[a] = []
            f_cond = Fluent(self._num_fluents + len(le) - 1)
            cond = FluentNode(f_cond)
            for i, (_, e) in enumerate(le):
                effects: list[tuple[Fluent, bool | ObjectNode]] = []
                constant_increase_effects: dict[Fluent, int | Fraction] = {}
                constant_assign_effects: dict[Fluent, int | Fraction] = {}
                complex_numeric_effects: dict[Fluent, Expression] = {}
                f = Fluent(self._num_fluents)
                self._num_fluents += 1
                self._extra_fluents[a].append(f)
                effects.append((f, True))
                for eff in e.effects:
                    domain = self._fluent_domains[eff.fluent.idx]
                    if domain.kind is FluentKind.BOOL:
                        if len(eff.value) == 1 and isinstance(eff.value[0], bool):
                            effects.append((eff.fluent, eff.value[0]))
                        else:
                            effects.append((eff.fluent, True))
                            effects.append((eff.fluent, False))
                    elif (
                        domain.kind is FluentKind.INT or domain.kind is FluentKind.REAL
                    ):
                        assert (
                            eff.fluent not in constant_increase_effects
                            and eff.fluent not in constant_assign_effects
                            and eff.fluent not in complex_numeric_effects
                        )
                        self._update_numeric_effects(
                            eff,
                            constant_increase_effects,
                            constant_assign_effects,
                            complex_numeric_effects,
                        )
                    else:
                        assert domain.kind is FluentKind.OBJECT
                        if len(eff.value) == 1 and isinstance(eff.value[0], ObjectNode):
                            # eff.value[0] is an object
                            effects.append((eff.fluent, eff.value[0]))
                        else:
                            effects.extend(
                                (eff.fluent, ObjectNode(obj)) for obj in domain.objects
                            )
                is_applicable, conditions = self._build_operator_condition(
                    get_event_conditions(e), cond
                )
                if is_applicable and not (i == 0 and a == timed_action):
                    self._operators.append(
                        Operator(
                            len(self._operators),
                            a,
                            i,
                            tuple(effects),
                            constant_increase_effects,
                            constant_assign_effects,
                            complex_numeric_effects,
                            1.0,
                        )
                    )
                    operator_conditions.append(conditions)
                cond = FluentNode(f)
        goal_conditions = self._simplify_condition(
            self._convert_to_heuristic_expression(goals)
        )
        extra_goals: Expression = tuple(
            FluentNode(fe[-1]) for fe in self._extra_fluents.values()
        )
        extra_goals += (Op("and", tuple(range(len(extra_goals)))),)
        extra_goal_conditions = self._convert_to_heuristic_expression(extra_goals)

        self._simple_numeric_conds: dict[
            Expression, tuple[list[Fluent], list[float]]
        ] = {}
        self._lt_simple_numeric_conds: set[Expression] = set()
        self._complex_numeric_conds: set[Expression] = set()
        self._if_conds: set[Expression] = set()
        for conditions in operator_conditions:
            for node in conditions:
                if isinstance(node, LeafNode):
                    if has_interpreted_function(node.expression):
                        self._if_conds.add(node.expression)
                    elif self._is_numeric_leaf_expression(node):
                        self._update_numeric_conditions(node)

        for node in goal_conditions:
            if isinstance(node, LeafNode):
                if has_interpreted_function(node.expression):
                    self._if_conds.add(node.expression)
                elif self._is_numeric_leaf_expression(node):
                    self._update_numeric_conditions(node)

        self._max_net_effect = float("-inf")
        self._achieved_simple_numeric_conds: list[list[Expression]] = [
            [] for _ in self._operators
        ]
        for o in self._operators:
            for c in self._simple_numeric_conds:
                if self._achieves(o, c):
                    self._achieved_simple_numeric_conds[o.id].append(c)

        epsilon = -self._max_net_effect / 2
        for simple_cond in self._lt_simple_numeric_conds:
            _, weights = self._simple_numeric_conds[simple_cond]
            weights[-1] += epsilon

        self._build_indexed_structures(
            operator_conditions, goal_conditions, extra_goal_conditions
        )

        self._internal_caching: dict[_CacheKey, float | None] | None = (
            {} if internal_caching else None
        )

    def _build_indexed_structures(
        self,
        operator_conditions: list[HeuristicExpression],
        goal_conditions: HeuristicExpression,
        extra_goal_conditions: HeuristicExpression,
    ) -> None:
        """Assign every leaf condition read by an operator or by the goal a
        dense cid, and build the structures `_eval_core` indexes by it.

        Args:
            operator_conditions: The precondition of each operator, by id.
            goal_conditions: The goal.
            extra_goal_conditions: The bookkeeping goal of completing every
                started durative action.
        """
        cids: dict[Expression, int] = {}
        leaves: list[Expression] = []
        cond_to_ops: list[list[int]] = []

        def intern(e: Expression) -> int:
            cid = cids.get(e)
            if cid is None:
                cid = len(leaves)
                cids[e] = cid
                leaves.append(e)
                cond_to_ops.append([])
            return cid

        def add_reader(cid: int, op: int) -> None:
            readers = cond_to_ops[cid]
            # A leaf repeated within one expression registers its reader
            # once: all of an expression's leaves are registered consecutively.
            if len(readers) == 0 or readers[-1] != op:
                readers.append(op)

        def index_expression(
            expr: HeuristicExpression, owner: int | None
        ) -> IndexedHeuristicExpression:
            nodes: list[tuple[int, int]] = []
            for n in expr:
                if isinstance(n, LeafNode):
                    cid = intern(n.expression)
                    if owner is not None:
                        add_reader(cid, owner)
                    nodes.append((_LEAF, cid))
                elif isinstance(n, AndNode):
                    nodes.append((_AND, n.num_operands))
                else:
                    nodes.append((_OR, n.num_operands))
            return tuple(nodes)

        # Precondition of every operator, plus the goal pseudo-operator's:
        # the goal for hff, and the goal AND the bookkeeping goal of
        # completing every started durative action for hadd/hmax.
        self._op_conditions: list[IndexedHeuristicExpression] = [
            index_expression(conditions, op)
            for op, conditions in enumerate(operator_conditions)
        ]
        self._goal_op = len(self._operators)
        self._indexed_goals = index_expression(goal_conditions, None)
        extra_goals = index_expression(extra_goal_conditions, None)
        if self._heuristic_kind == HeuristicKind.HFF:
            goal_condition = self._indexed_goals
        else:
            goal_condition = _conjunction(self._indexed_goals, extra_goals)
        for kind, v in goal_condition:
            if kind == _LEAF:
                add_reader(v, self._goal_op)
        self._op_conditions.append(goal_condition)

        # Per operator, the cids of its effects that some precondition reads.
        self._op_effects: list[list[int]] = []
        for o in self._operators:
            effects = []
            for f, e in o.effects:
                if e is True:
                    k: Expression = (FluentNode(f),)
                elif e is False:
                    k = (FluentNode(f), Op("not", (0,)))
                else:
                    k = (FluentNode(f), e, Op("==", (0, 1)))
                if k in cids:
                    effects.append(cids[k])
            self._op_effects.append(effects)

        # Per operator, `(cid, fluents, weights)` of every simple numeric
        # condition it achieves.
        self._op_numeric_conds: list[list[tuple[int, list[Fluent], list[float]]]] = [
            [(cids[c], *self._simple_numeric_conds[c]) for c in conds]
            for conds in self._achieved_simple_numeric_conds
        ]
        # Whether `_eval_core` drains the heap instead of stopping at
        # `_goal_op`: hmax with some simple numeric condition achieved by two
        # or more operators. Each operator lists a cid at most once, so a cid
        # seen twice has two distinct achievers.
        self._drain_heap = False
        if self._heuristic_kind == HeuristicKind.HMAX:
            achieved: set[int] = set()
            for conds in self._op_numeric_conds:
                for cid, _, _ in conds:
                    if cid in achieved:
                        self._drain_heap = True
                        break
                    achieved.add(cid)
                if self._drain_heap:
                    break

        # Per action with events, the cid of each of its bookkeeping fluents:
        # the one matching the action's progress in `state.todo` has cost 0.
        self._extra_fluent_cids: list[tuple[Action, list[int]]] = [
            (a, [intern((FluentNode(f),)) for f in fluents])
            for a, fluents in self._extra_fluents.items()
        ]

        # Classify each cid by how its initial cost is computed from the
        # state. Bookkeeping fluents are initialized from `state.todo`
        # instead, and any other cid is reached only through effects.
        self._evaluated_conds: list[tuple[int, Expression, float]] = []
        self._true_fluent_conds: list[tuple[int, int]] = []
        self._false_fluent_conds: list[tuple[int, int]] = []
        self._equality_conds: list[tuple[int, int, ExpressionNode]] = []
        for cid, leaf in enumerate(leaves):
            if leaf in self._if_conds or leaf in self._complex_numeric_conds:
                self._evaluated_conds.append((cid, leaf, 1.0))
            elif leaf in self._simple_numeric_conds:
                self._evaluated_conds.append((cid, leaf, math.inf))
            elif (
                isinstance(leaf[0], FluentNode)
                and leaf[0].fluent.idx < self._num_real_fluents
            ):
                idx = leaf[0].fluent.idx
                if len(leaf) == 1:
                    self._true_fluent_conds.append((cid, idx))
                elif len(leaf) == 2 and leaf[1] == Op("not", (0,)):
                    self._false_fluent_conds.append((cid, idx))
                elif len(leaf) == 3 and leaf[2] == Op("==", (0, 1)):
                    self._equality_conds.append((cid, idx, leaf[1]))

        self._cond_to_ops = cond_to_ops
        self._num_conds = len(leaves)
        # Per operator (including `_goal_op`): the number of distinct leaves
        # of its precondition -- `add_reader` registers each (cid, operator)
        # pair once -- and whether the precondition has an OR node.
        self._op_distinct_leaves = [0] * len(self._op_conditions)
        for readers in cond_to_ops:
            for op in readers:
                self._op_distinct_leaves[op] += 1
        self._op_contains_or_node = [
            any(kind == _OR for kind, _ in conditions)
            for conditions in self._op_conditions
        ]

    @property
    def name(self) -> str:
        if self._heuristic_kind == HeuristicKind.HFF:
            name = "hff_repetitions" if self._count_repetitions else "hff"
        if self._heuristic_kind == HeuristicKind.HADD:
            name = "hadd"
        if self._heuristic_kind == HeuristicKind.HMAX:
            name = "hmax"

        if self._disable_numeric_reasoning:
            name += "_no_numbers"
        return name

    def _simplify_condition(
        self, condition: HeuristicExpression
    ) -> HeuristicExpression:
        """Simplify leaf expressions in a condition.

        Each `LeafNode` in the condition is rewritten when possible, via
        `_simplify_leaf` -- see there for the rules and their order. Non-leaf
        nodes, and leaf nodes no rule matches, are left unchanged.

        Args:
            condition: A heuristic expression.

        Returns:
            A new heuristic expression with simplified leaf nodes.
        """

        new_condition: list[HeuristicExpressionNode] = []
        for node in condition:
            new_nodes = (
                self._simplify_leaf(node) if isinstance(node, LeafNode) else None
            )
            if new_nodes is None:
                new_condition.append(node)
            else:
                new_condition.extend(new_nodes)

        return tuple(new_condition)

    def _simplify_leaf(self, node: LeafNode) -> HeuristicExpression | None:
        """Try each leaf-rewrite rule in turn; the first one whose shape
        matches `node` wins.

        - A leaf containing an interpreted-function call matches no rule --
        the callable is opaque, evaluated at search time.
        - A numeric leaf (equality/`<=`/`<` over a linear expression, or its
        negation) is simplified, unless numeric reasoning is disabled, in
        which case it's left as-is. Either way, no other rule is tried: this
        is what keeps `_simplify_object_equality` below from ever firing on a
        numeric `n1 == n2` leaf, since a bare `"=="` root can't otherwise be
        told apart from object equality (see `search_space.is_object_typed_operand`).
        - Otherwise, a `fluent != object` expression is rewritten into a
        disjunction of equalities.
        - Otherwise, an object-equality expression between two fluents
        (`fluent1 == fluent2`, `not(fluent1 == fluent2)`) is rewritten into an
        equivalent disjunction of `fluent == object` facts.

        Returns:
            The rewritten expression, or `None` if no rule matches (`node`
            should be kept as-is).
        """

        if has_interpreted_function(node.expression):
            return None

        if self._is_numeric_leaf_expression(node):
            if self._disable_numeric_reasoning:
                return None
            return self._simplify_numeric_leaf_node(node)

        for simplify in (
            self._simplify_fluent_not_equals_object_expression,
            self._simplify_object_equality,
        ):
            new_nodes = simplify(node)
            if new_nodes is not None:
                return new_nodes

        return None

    def _simplify_numeric_leaf_node(self, node: LeafNode) -> HeuristicExpression | None:
        """Simplify a simple numeric leaf node expression.

        This method rewrites numeric leaf expressions containing logical negation
        (`not`) or equality (`==`) into simpler equivalent expressions suitable for
        heuristic evaluation. Specifically, it transforms:

        - `a == b` into `a <= b and b <= a`.
        - `not(a == b)` into `a < b or b < a`
        - `not(a < b)` into `b <= a`
        - `not(a <= b)` into `b < a`

        Args:
            node: A `LeafNode` containing a numeric expression.

        Returns:
            A new `HeuristicExpression` if simplification is possible; otherwise,
            `None`.
        """

        def inverted_operands(exp: Expression, op: Op):
            op1, op2 = op.operands
            op1_exp = exp[: op1 + 1]
            op2_exp = exp[op1 + 1 : op2 + 1]
            return shift_expression(op2_exp, -len(op1_exp)), shift_expression(
                op1_exp, len(op2_exp)
            )

        nodes: HeuristicExpression | None = None
        exp = node.expression
        if isinstance(exp[-1], Op):
            if exp[-1].kind == "==":
                exp1 = (*exp[:-1], Op("<=", exp[-1].operands))
                op1, op2 = inverted_operands(exp, exp[-1])
                exp2 = op1 + op2 + (Op("<=", (len(op1) - 1, len(op1) + len(op2) - 1)),)
                nodes = (LeafNode(exp1), LeafNode(exp2), AndNode(2))
            elif exp[-1].kind == "not":
                negated = exp[exp[-1].operands[0]]
                if isinstance(negated, Op):
                    if negated.kind == "==":
                        exp1 = (*exp[:-2], Op("<", negated.operands))
                        op1, op2 = inverted_operands(exp, negated)
                        exp2 = (
                            op1
                            + op2
                            + (Op("<", (len(op1) - 1, len(op1) + len(op2) - 1)),)
                        )
                        nodes = (LeafNode(exp1), LeafNode(exp2), OrNode(2))
                    elif negated.kind == "<":
                        op1, op2 = inverted_operands(exp, negated)
                        nodes = (
                            LeafNode(
                                op1
                                + op2
                                + (Op("<=", (len(op1) - 1, len(op1) + len(op2) - 1)),)
                            ),
                        )
                    elif negated.kind == "<=":
                        op1, op2 = inverted_operands(exp, negated)
                        nodes = (
                            LeafNode(
                                op1
                                + op2
                                + (Op("<", (len(op1) - 1, len(op1) + len(op2) - 1)),)
                            ),
                        )

        if nodes is not None:
            # Check whether the leaf node represents a simple numeric expression
            first_node = nodes[0]
            assert isinstance(first_node, LeafNode)
            exp = first_node.expression
            last = exp[-1]
            assert isinstance(last, Op)
            polynomial_exp = (*exp[:-1], Op("-", last.operands))
            try:
                self._to_linear_polynomial(polynomial_exp)
            except ValueError:
                return None

        return nodes

    def _simplify_fluent_not_equals_object_expression(
        self, node: LeafNode
    ) -> HeuristicExpression | None:
        """Simplify a leaf expression of the form `fluent != object`.

        This method rewrites inequality expressions between a fluent and a specific
        object into an equivalent disjunction of equalities:

            `fluent != objX` into `fluent == obj1 or fluent == obj2 or ...`

        where `obj1, obj2, ...` are all objects of the fluent's type except `objX`.

        Args:
            node: A `LeafNode` potentially representing a `fluent != object` expression.

        Returns:
            A new `HeuristicExpression` representing the disjunction of equality
            expressions if simplification is possible; otherwise, `None`.
        """

        exp = node.expression
        if (
            len(exp) == 4
            and isinstance(exp[0], FluentNode)
            and isinstance(exp[1], ObjectNode)
            and isinstance(exp[2], Op)
            and exp[2].kind == "=="
            and isinstance(exp[3], Op)
            and exp[3].kind == "not"
        ):
            # exp[1] is a literal object, and UP's `==` requires
            # type-compatible operands, so exp[0] must be object-typed too.
            objs = self._object_domain(exp[0])
            assert objs is not None, "fluent compared to an object must be object-typed"
            nodes: list[HeuristicExpressionNode] = [
                LeafNode((exp[0], ObjectNode(obj), Op("==", (0, 1))))
                for obj in objs
                if obj != exp[1].object
            ]
            if len(nodes) == 0:
                return (LeafNode((False,)),)
            if len(nodes) > 1:
                nodes.append(OrNode(len(nodes)))
            return tuple(nodes)
        return None

    def _simplify_object_equality(self, node: LeafNode) -> HeuristicExpression | None:
        """Simplify an equality (or its negation) between two object-typed
        fluents.

        The delete relaxation's cost table only ever holds `fluent == object`
        facts -- seeded from the state and achieved by operator effects, see
        `_eval_core` -- so a leaf comparing two fluents to each other has
        nothing to match against and would otherwise dead-end every state
        that needs it. Both polarities are expanded exactly:

            `fluent1 == fluent2` into
                `(fluent1 == o and fluent2 == o) or ...`
            for `o` ranging over the objects both fluents can hold (the
            intersection of their domains -- hierarchical types mean the two
            fluents can be declared at different type names while still
            sharing objects).

            `not(fluent1 == fluent2)` into
                `(fluent1 == o1 and fluent2 == o2) or ...`
            for every ordered pair `(o1, o2)` with `o1 != o2`, one from each
            fluent's domain.

        Iteration order (fluent1's domain outer, fluent2's inner, fluent1's
        atom before fluent2's in each conjunct) must match the Rust core's
        `simplify_object_equality` exactly -- `_cost`'s `OrNode` handling
        breaks ties by operand order, so a different order can change the
        relaxed plan and, with it, `expanded_states`.

        The shape this matches (`fluent1 == fluent2`, or its negation) would
        also match a *numeric* fluent-vs-fluent equality -- what keeps this
        from ever firing on one is `_simplify_leaf`'s numeric-first ordering,
        which never calls this method for a leaf `_is_numeric_leaf_expression`
        already claimed. The `_object_domain` lookups below consult the same
        oracle that classifier does, so the two cannot disagree.

        Args:
            node: A `LeafNode` potentially representing `fluent1 == fluent2`
                or its negation.

        Returns:
            A new `HeuristicExpression` representing the expanded disjunction
            if simplification is possible; otherwise, `None`.
        """

        exp = node.expression
        is_equality_shape = (
            len(exp) >= 3
            and isinstance(exp[0], FluentNode)
            and isinstance(exp[1], FluentNode)
            and isinstance(exp[2], Op)
            and exp[2].kind == "=="
            and exp[2].operands == (0, 1)
        )
        positive = is_equality_shape and len(exp) == 3
        negative = (
            is_equality_shape
            and len(exp) == 4
            and isinstance(exp[3], Op)
            and exp[3].kind == "not"
            and exp[3].operands == (2,)
        )
        if not positive and not negative:
            return None

        f1, f2 = exp[0], exp[1]
        assert isinstance(f1, FluentNode) and isinstance(f2, FluentNode)
        objs1 = self._object_domain(f1)
        objs2 = self._object_domain(f2)
        if objs1 is None or objs2 is None:
            return None

        nodes: list[HeuristicExpressionNode] = []
        if positive:
            objs2_set = set(objs2)
            for o in objs1:
                if o not in objs2_set:
                    continue
                nodes.append(LeafNode((f1, ObjectNode(o), Op("==", (0, 1)))))
                nodes.append(LeafNode((f2, ObjectNode(o), Op("==", (0, 1)))))
                nodes.append(AndNode(2))
        else:
            for o1 in objs1:
                for o2 in objs2:
                    if o1 == o2:
                        continue
                    nodes.append(LeafNode((f1, ObjectNode(o1), Op("==", (0, 1)))))
                    nodes.append(LeafNode((f2, ObjectNode(o2), Op("==", (0, 1)))))
                    nodes.append(AndNode(2))

        num_disjuncts = len(nodes) // 3
        if num_disjuncts == 0:
            return (LeafNode((False,)),)
        if num_disjuncts > 1:
            nodes.append(OrNode(num_disjuncts))
        return tuple(nodes)

    def _build_operator_condition(
        self, conditions: list[Expression], extra_fluent: FluentNode
    ) -> tuple[bool, HeuristicExpression]:
        """
        Build the operator condition as a `HeuristicExpression`.

        This method takes the operator conditions and add the `extra_fluent`.
        The final result is converted into a `HeuristicExpression`.

        Args:
            conditions (Expression): The conditions of the operator.
            extra_fluent (FluentNode): The additional fluent to include in the
                condition.

        Returns:
            Tuple[bool, HeuristicExpression]: A tuple where:
                - The first element is a boolean indicating whether the operator
                is applicable (i.e., the condition is not explicitly False)
                - The second element is the resulting `HeuristicExpression`.
        """

        condition: list[ExpressionNode] = []
        operands = []
        for c in conditions:
            if c == (False,):
                # If the condition is explicitly False, the operator is not applicable
                return False, ()
            elif len(c) > 0 and c != (True,):
                condition.extend(shift_expression(c, len(condition)))
                operands.append(len(condition) - 1)
        condition.append(extra_fluent)
        operands.append(len(condition) - 1)
        if len(operands) > 1:
            condition.append(Op("and", tuple(operands)))

        return True, self._simplify_condition(
            self._convert_to_heuristic_expression(tuple(condition))
        )

    def _convert_to_heuristic_expression(self, exp: Expression) -> HeuristicExpression:
        """
        Convert an expression into a `HeuristicExpression`.

        A `HeuristicExpression` represents the input expression where:
        - Only `AND` and `OR` operations are internal nodes.
        - All other elements are represented as `LeafNode`s.

        Args:
            exp (Expression): The input expression to convert.

        Returns:
            HeuristicExpression: A tuple representing the converted expression
                with `AndNode`, `OrNode`, and `LeafNode` elements.
        """

        result: list[HeuristicExpressionNode] = []
        stack = [(len(exp) - 1, False)]
        while len(stack) > 0:
            idx, processed = stack.pop()
            e = exp[idx]

            if e is True:
                # `True` is not a fact the cost table can hold, so as a leaf it
                # would cost `None`: it is the empty conjunction (cost 0). A
                # `False` leaf is never in the table either, which is correct.
                result.append(AndNode(0))
            elif isinstance(e, (bool, int, Fraction, ObjectNode, FluentNode)):
                result.append(LeafNode((e,)))
            elif isinstance(e, Op) and e.kind == "and":
                if not processed:
                    stack.append((idx, True))
                    stack.extend((i, False) for i in e.operands)
                else:
                    result.append(AndNode(len(e.operands)))
            elif isinstance(e, Op) and e.kind == "or":
                if not processed:
                    stack.append((idx, True))
                    stack.extend((i, False) for i in e.operands)
                else:
                    result.append(OrNode(len(e.operands)))
            else:
                result.append(LeafNode(extract_sub_expression(exp, idx)))

        return tuple(result)

    def _update_numeric_effects(
        self,
        effect: Effect,
        constant_increase_effects: dict[Fluent, int | Fraction],
        constant_assign_effects: dict[Fluent, int | Fraction],
        complex_numeric_effects: dict[Fluent, Expression],
    ):
        """Processes a numeric effect and categorizes it into one of three
        types:

        1. **Constant assignment:** If the effect is a single numeric value, it is
        stored in `constant_assign_effects`.
        2. **Constant increase:** If the effect represents a linear increase of a
        fluent by a constant amount, it is stored in `constant_increase_effects`.
        3. **Complex numeric effect:** If the effect is non-linear or cannot be
        simplified to a constant increase, it is stored in `complex_numeric_effects`.

        Args:
            effect: The numeric effect to process.
            constant_increase_effects: Mapping from fluent to constant increase
                values, updated if the effect is a simple increase.
            constant_assign_effects: Mapping from fluent to constant assignment
                values, updated if the effect is a constant numeric assignment.
            complex_numeric_effects: Mapping from fluent to expressions for
                effects that are complex.
        """

        if len(effect.value) == 1 and isinstance(effect.value[0], (int, Fraction)):
            constant_assign_effects[effect.fluent] = effect.value[0]
            return

        try:
            polynomial = self._to_linear_polynomial(effect.value)
        except ValueError:
            complex_numeric_effects[effect.fluent] = effect.value
            return

        k = polynomial.pop(None, 0)
        if len(polynomial) == 1 and polynomial.get(effect.fluent, 0) == 1:
            constant_increase_effects[effect.fluent] = k
        else:
            complex_numeric_effects[effect.fluent] = effect.value

    def _object_domain(self, node: FluentNode) -> tuple[Object, ...] | None:
        """The objects a fluent can hold, or `None` if it isn't object-typed.

        Single oracle for both questions the object-equality handling asks:
        "is this operand object-typed?" (`search_space.is_object_typed_operand`)
        and "what does it range over?" (`_simplify_object_equality`,
        `_simplify_fluent_not_equals_object_expression`). Those two must
        agree exactly -- the numeric-first dispatch in `_simplify_leaf` only
        keeps the object rewrite off numeric leaves if the predicate that
        gates entry is the same one that resolves the domains -- and must
        match Rust's `object_domain` just as exactly, since a disagreement
        changes which leaves get rewritten and so `expanded_states`.

        Args:
            node: The fluent to resolve.

        Returns:
            The fluent's object domain, or `None` if it is not object-typed.
        """

        domain = self._fluent_domains[node.fluent.idx]
        return domain.objects if domain.kind is FluentKind.OBJECT else None

    def _is_numeric_leaf_expression(self, node: LeafNode) -> bool:
        """
        Determine if a leaf expression represents a numeric expression.
        A leaf expression is assumed to contain no AND or OR nodes.

        Args:
            node (LeafNode): The leaf node to check.

        Returns:
            bool: True if the expression is numeric, False otherwise.
        """

        exp = node.expression
        if isinstance(exp[-1], Op):
            i = -1
            if exp[-1].kind == "not":
                i = exp[-1].operands[0]

            exp_node = exp[i]
            if isinstance(exp_node, Op):
                if exp_node.kind != "==":
                    return True

                op1, op2 = exp_node.operands
                if not is_object_typed_operand(
                    exp[op1], self._fluent_domains
                ) and not is_object_typed_operand(exp[op2], self._fluent_domains):
                    return True

        return False

    def _update_numeric_conditions(self, numeric_condition: LeafNode):
        """Processes a numeric condition represented as a `LeafNode` and
        classifies it as either **simple** or **complex**:

        - If numeric reasoning is disabled, the condition is always treated as complex.
        - If the condition can be represented as a simple linear numeric expression,
        it is stored in `_simple_numeric_conds` along with its fluents and weights.
        - Conditions that cannot be simplified are stored in `_complex_numeric_conds`.

        Args:
            numeric_condition: A `LeafNode` representing a numeric condition.
        """

        if self._disable_numeric_reasoning:
            self._complex_numeric_conds.add(numeric_condition.expression)
            return

        fluents_weights = self._extract_fluents_weights_simple_numeric_condition(
            numeric_condition
        )
        if fluents_weights is None:
            self._complex_numeric_conds.add(numeric_condition.expression)
        else:
            fluents, weights, is_lt = fluents_weights
            self._simple_numeric_conds[numeric_condition.expression] = (
                fluents,
                weights,
            )
            if is_lt:
                self._lt_simple_numeric_conds.add(numeric_condition.expression)

    def _extract_fluents_weights_simple_numeric_condition(
        self, node: LeafNode
    ) -> tuple[list[Fluent], list[float], bool] | None:
        """Extracts fluents and weights from a simple numeric condition.

        This method attempts to interpret a numeric condition of the form
        `linear-expression < constant` or `linear-expression <= constant` as a
        linear polynomial and extract its components:

        - `fluents`: List of fluents appearing in the expression.
        - `weights`: Corresponding coefficients of the fluents, with the constant
        term appended as the last element.
        - `is_lt`: True if the original operator was `<`, False if `<=`.

        Args:
            node: A `LeafNode` representing a condition.

        Returns:
            A tuple `(fluents, weights, is_lt)` if the condition is a simple linear
            numeric condition; otherwise, `None`.
        """

        exp = node.expression
        if not (isinstance(exp[-1], Op) and exp[-1].kind in ("<", "<=")):
            return None

        polynomial_exp = (*exp[:-1], Op("-", exp[-1].operands))
        try:
            polynomial = self._to_linear_polynomial(polynomial_exp)
        except ValueError:
            return None

        k = float(polynomial.pop(None, 0))
        fluents: list[Fluent] = [f for f in polynomial if f is not None]
        weights: list[float] = [float(polynomial[f]) for f in fluents] + [k]
        return fluents, weights, exp[-1].kind == "<"

    def _to_linear_polynomial(
        self, exp: Expression
    ) -> dict[Fluent | None, int | Fraction]:
        """Converts an expression into a linear polynomial representation.

        This method attempts to represent a numeric expression as a linear
        polynomial of the form:

            w1 * f1 + w2 * f2 + ... + k

        where `fi` are fluents, `wi` are their coefficients, and `k` is a constant
        term.

        Supported operations in the expression are `+`, `-`, `*`, and `/`, provided
        they maintain linearity. If the expression is non-linear (e.g., product of
        two fluents, division by a fluent), a `ValueError` is raised.

        Args:
            exp: The numeric expression.

        Returns:
            A dictionary mapping fluents to coefficients and `None` to the constant
            term.

        Raises:
            ValueError: If the expression is non-linear or contains unsupported
                operations.
        """

        def is_constant(polynomial: dict[Fluent | None, int | Fraction]):
            return len(polynomial) == 1 and None in polynomial

        def simplify(polynomial: dict[Fluent | None, int | Fraction]):
            return {k: v for k, v in polynomial.items() if v != 0 or k is None}

        res: list[dict[Fluent | None, int | Fraction]] = []
        for node in exp:
            if isinstance(node, (int, Fraction)):
                res.append({None: node})

            elif isinstance(node, FluentNode):
                res.append({node.fluent: 1})

            elif isinstance(node, Op) and node.kind in ("-", "+", "/", "*"):
                operands = [res.pop() for _ in node.operands]

                if node.kind == "-":
                    result = operands[1]
                    for f, w in operands[0].items():
                        result[f] = result.get(f, 0) - w
                    result = simplify(result)

                elif node.kind == "+":
                    result = {}
                    for operand in operands:
                        for f, w in operand.items():
                            result[f] = result.get(f, 0) + w
                    result = simplify(result)

                elif node.kind == "/":
                    dividend = operands[1]
                    divisor = operands[0]
                    if not is_constant(divisor):
                        raise ValueError("non-linear polynomial")

                    try:
                        result = {
                            f: Fraction(w) / divisor[None] for f, w in dividend.items()
                        }
                    except ZeroDivisionError:
                        raise ValueError("zero-division error") from None

                elif node.kind == "*":
                    const_multiplier: Fraction = Fraction(1)
                    polynomial = None
                    for operand in operands:
                        if is_constant(operand):
                            const_multiplier *= operand[None]
                        elif polynomial is not None:
                            raise ValueError("non-linear polynomial")
                        else:
                            polynomial = operand

                    if polynomial is None or const_multiplier == 0:
                        result = {None: const_multiplier}
                    else:
                        for f in polynomial:
                            polynomial[f] *= const_multiplier
                        result = polynomial

                res.append(result)

            else:
                raise ValueError("non-linear polynomial")

        assert len(res) == 1
        return res[-1]

    def reachable_actions(self, state: State) -> set[Action]:
        _, reachable_operators = self._eval_core(state, reachability_analysis=True)
        assert reachable_operators is not None

        action_operators = {}
        for o in self._operators:
            if o.action not in action_operators:
                action_operators[o.action] = 1
            else:
                action_operators[o.action] += 1

        action_reachable_operators = {}
        for op in reachable_operators:
            o = self._operators[op]
            if o.action not in action_reachable_operators:
                action_reachable_operators[o.action] = 1
            else:
                action_reachable_operators[o.action] += 1

        reachable_actions = {
            a
            for a in action_reachable_operators
            if action_reachable_operators[a] == action_operators[a]
        }
        return reachable_actions

    def _eval(self, state: State, ss: SearchSpaceABC) -> float | None:
        if self._internal_caching is not None:
            key = _cache_key(state)
            if key in self._internal_caching:
                return self._internal_caching[key]

            res, _ = self._eval_core(state)
            self._internal_caching[key] = res
        else:
            res, _ = self._eval_core(state)

        return res

    def _eval_core(
        self, state: State, reachability_analysis: bool = False
    ) -> tuple[float | None, list[int] | None]:
        """Compute the heuristic value for a given state.

        This method evaluates the state using the selected delete-relaxation heuristic,
        which can be one of `hmax`, `hadd`, or `hff`. The returned value estimates
        the cost to reach the goal from the given state.

        If `reachability_analysis` is enabled, the method performs reachability
        analysis instead of computing the heuristic value and returns the set of
        reachable operators: the heap is then drained instead of stopping at
        the goal.

        Args:
            state: The state to evaluate.
            reachability_analysis: If True, perform reachability analysis and return
                the reachable operators instead of the heuristic value.

        Returns:
            A tuple containing:
                - heuristic: The heuristic value as a float, or `None` if not computed.
                - reachable_operators: The indices of the reachable operators if
                    `reachability_analysis` is True; otherwise `None`.
        """

        hmax = self._heuristic_kind == HeuristicKind.HMAX
        hff = self._heuristic_kind == HeuristicKind.HFF
        cond_cost = self._initial_condition_costs(state)
        num_ops = self._goal_op + 1
        op_cost = [math.inf] * num_ops
        closed = [False] * num_ops
        # hmax only: per cid, the minimum precondition cost among the
        # operators expanded so far that achieve it numerically.
        min_achiever_pre_cost = [math.inf] * self._num_conds if hmax else []
        # hff only: per cid, the operator that achieved its current cost.
        reached_by = [-1] * self._num_conds if hff else []

        # Ordered by `(cost, op)`, a total order, so the pop sequence depends
        # only on the entries pushed.
        heap: list[tuple[float, int]] = []
        # Per operator, how many distinct leaves of its precondition are
        # still unreached.
        unreached = self._op_distinct_leaves.copy()
        for cid, readers in enumerate(self._cond_to_ops):
            if cond_cost[cid] < math.inf:
                for reader in readers:
                    unreached[reader] -= 1
        for op, conditions in enumerate(self._op_conditions):
            if not self._op_contains_or_node[op] and unreached[op] > 0:
                continue
            c = _expression_cost(conditions, cond_cost, hmax)
            if c < math.inf:
                op_cost[op] = c
                heap.append((c, op))
        heapq.heapify(heap)
        # Reachability analysis only reads whether `op_cost` is finite, which
        # an operator's first expansion already settles.
        reopen = self._drain_heap and not reachability_analysis

        def update_condition_cost(cid: int, cost: float, op: int) -> None:
            """Lower the cost of `cid` to `cost`, achieved by operator `op`,
            if that improves it, and update the cost of every operator
            reading it that is still open -- or, with `reopen`, also
            reopen a closed reader whose cost drops. On a tie, hff's
            `reached_by` prefers the operator with the larger id."""
            if cost < cond_cost[cid]:
                first_reach = cond_cost[cid] == math.inf
                cond_cost[cid] = cost
                if hff:
                    reached_by[cid] = op
                for reader in self._cond_to_ops[cid]:
                    if closed[reader] and not reopen:
                        # monotone fix-point: a closed operator cannot get
                        # cheaper; reachability: it is already reachable
                        continue
                    if first_reach:
                        unreached[reader] -= 1
                    if not self._op_contains_or_node[reader] and unreached[reader] > 0:
                        # still `math.inf`: some other leaf is unreached
                        continue
                    reader_cost = _expression_cost(
                        self._op_conditions[reader], cond_cost, hmax
                    )
                    if reader_cost < op_cost[reader]:
                        op_cost[reader] = reader_cost
                        closed[reader] = False
                        heapq.heappush(heap, (reader_cost, reader))
            elif hff and cost == cond_cost[cid] and op > reached_by[cid]:
                reached_by[cid] = op

        drain = reachability_analysis or self._drain_heap
        while len(heap) > 0:
            popped_cost, op = heapq.heappop(heap)
            if closed[op] or popped_cost != op_cost[op]:
                # stale entry, superseded by a cheaper push
                continue
            closed[op] = True
            if op == self._goal_op:
                if drain:
                    continue
                break

            # Update the cost of every condition achieved by `op`: its
            # effects, and the simple numeric conditions it achieves.
            o = self._operators[op]
            precondition_cost = op_cost[op]
            for cid in self._op_effects[op]:
                update_condition_cost(cid, o.cost + precondition_cost, op)
            for cid, fluents, weights in self._op_numeric_conds[op]:
                if cond_cost[cid] == 0.0:
                    # condition satisfied in state
                    continue

                rep = self._repetitions(o, fluents, weights, state)
                assert rep is not None

                if hmax:
                    if precondition_cost < min_achiever_pre_cost[cid]:
                        min_achiever_pre_cost[cid] = precondition_cost
                    cost = float(rep) * o.cost + min_achiever_pre_cost[cid]
                else:
                    cost = float(rep) * o.cost + precondition_cost
                update_condition_cost(cid, cost, op)

        if reachability_analysis:
            return None, [op for op in range(self._goal_op) if op_cost[op] < math.inf]

        h = _expression_cost(self._op_conditions[self._goal_op], cond_cost, hmax)
        if h == math.inf:
            return None, None

        if not hff:
            return h, None

        res = 0.0
        for a, (j, _) in state.todo.items():
            res += len(self._events[a]) - j

        if h == 0.0:
            return float(res), None

        # Per action of the relaxed plan, how many applications to add. The
        # events left to an action in progress are already counted above, so
        # plain hff adds 1, or 0 for an action in progress. With
        # `count_repetitions`, it is the most any condition the action
        # achieves there takes, and the events left only provide one
        # application of the operators still to fire, none of the others.
        relaxed_plan: dict[Action, float] = {}
        stack = _supporting_conditions(self._indexed_goals, cond_cost)
        visited = set(stack)
        while len(stack) > 0:
            g = stack.pop()
            op = reached_by[g]
            if op < 0:
                continue
            o = self._operators[op]
            in_progress = state.todo.get(o.action)
            if self._count_repetitions:
                # `cond_cost[g]` is `repetitions * o.cost + op_cost[op]`, with
                # one repetition for a non-numeric effect.
                repetitions = (cond_cost[g] - op_cost[op]) / o.cost
                if in_progress is not None and o.event_index >= in_progress[0]:
                    repetitions -= 1.0
            else:
                repetitions = 1.0 if in_progress is None else 0.0
            if repetitions > relaxed_plan.get(o.action, 0.0):
                relaxed_plan[o.action] = repetitions
            for cid in _supporting_conditions(self._op_conditions[op], cond_cost):
                if cid not in visited:
                    visited.add(cid)
                    stack.append(cid)

        for a, repetitions in relaxed_plan.items():
            res += repetitions * len(self._events[a])

        return float(res), None

    @staticmethod
    def _has_assign_or_complex_effect(
        operator: Operator, fluents: list[Fluent]
    ) -> bool:
        """Whether `operator` has a constant assignment or a complex numeric
        effect on any of `fluents`: an effect no constant per-application
        change describes, so it may set the fluent to any value."""
        return any(
            f in operator.constant_assign_effects
            or f in operator.complex_numeric_effects
            for f in fluents
        )

    def _net_effect(
        self, operator: Operator, fluents: list[Fluent], weights: list[float]
    ) -> float:
        """Per-application change `operator` makes to the left-hand side of a
        simple numeric condition `sum(w * f) + k <= 0`: the weighted sum of
        its constant increases, plus, under the inadmissible variant, -1 for
        each constant assignment or complex effect on one of `fluents`."""
        net_effect = 0.0
        for f, w in zip(fluents, weights, strict=False):
            if f in operator.constant_increase_effects:
                k = operator.constant_increase_effects[f]
                net_effect += w * k
            elif self._inadmissible_numeric_heuristic_variant and (
                f in operator.constant_assign_effects
                or f in operator.complex_numeric_effects
            ):
                net_effect -= 1.0
        return net_effect

    def _initial_condition_costs(self, state: State) -> list[float]:
        """The cost of every cid in `state`: 0 if it holds there (1 for a
        complex numeric or interpreted-function condition that does not), and
        `math.inf` (unreached) otherwise. A condition undefined in `state`
        (see `evaluate_defined`) does not hold there, but stays reachable:
        its operands can change."""
        cond_cost = [math.inf] * self._num_conds
        for cid, cond, false_cost in self._evaluated_conds:
            cond_cost[cid] = 0.0 if evaluate_condition(cond, state) else false_cost
        assignments = state.assignments
        for cid, idx in self._true_fluent_conds:
            if assignments[idx] is True:
                cond_cost[cid] = 0.0
        for cid, idx in self._false_fluent_conds:
            if assignments[idx] is False:
                cond_cost[cid] = 0.0
        for cid, idx, v in self._equality_conds:
            value = assignments[idx]
            if not isinstance(value, bool) and value == v:
                cond_cost[cid] = 0.0
        for a, cids in self._extra_fluent_cids:
            j, _ = state.todo.get(a, (None, None))
            cond_cost[cids[-1] if j is None else cids[j - 1]] = 0.0
        return cond_cost

    def _achieves(self, operator: Operator, simple_condition: Expression) -> bool:
        """Check whether an operator achieves a given simple numeric condition.

        The check considers:
        - If the operator has a constant assignment or complex effect on any of
        the condition's fluents, the condition is considered achieved. This
        holds under the inadmissible variant too: its -1 per such effect is
        only an estimate of the operator's progress, which its constant
        increases can cancel, so it must not decide that the operator can't
        achieve the condition -- that would prune states a plan exists from.
        - Otherwise, it computes the net effect of the operator on the
        condition. If the net effect is negative, the condition is potentially
        achieved.

        `_max_net_effect` is updated from operators whose net effect is
        negative.

        Args:
            operator: The operator whose effects are being evaluated.
            simple_condition: A simple numeric condition expression.

        Returns:
            True if the operator achieves the condition; otherwise, False.
        """

        fluents, weights = self._simple_numeric_conds[simple_condition]
        has_assign_or_complex = self._has_assign_or_complex_effect(operator, fluents)
        if has_assign_or_complex and not self._inadmissible_numeric_heuristic_variant:
            return True

        net_effect = self._net_effect(operator, fluents, weights)
        if net_effect < 0.0 and net_effect > self._max_net_effect:
            self._max_net_effect = net_effect

        return net_effect < 0.0 or has_assign_or_complex

    def _repetitions(
        self,
        operator: Operator,
        fluents: list[Fluent],
        weights: list[float],
        state: State,
    ) -> int | None:
        """Estimate operator applications needed to satisfy a simple numeric condition.

        This method computes the minimum number of times `operator` must be applied
        to a given `state` for the `simple_condition` to become satisfied.

        The computation follows these rules:
        - If the operator has a constant assignment or complex effect on any fluent
        in the condition, return 1, assuming one application is sufficient --
        except under the inadmissible variant, which first tries the rule below
        and falls back to 1 only if its net effect isn't negative.
        - Otherwise, compute the net effect of the operator on the condition and
        return the minimum number of repetitions needed.

        Args:
            operator: The operator whose effects are being evaluated.
            fluents: The fluents of a simple numeric condition.
            weights: The weight of each of `fluents`, with the constant term last.
            state: The state on which the condition is evaluated.

        Returns:
            The minimum number of operator applications required to satisfy the
            condition, 0 if already satisfied, 1 if a constant/complex effect applies,
            or `None` if the condition cannot be satisfied.
        """

        v = weights[-1]
        for f, w in zip(fluents, weights, strict=False):
            v += w * state.get_value(f)  # type: ignore[operator]

        if v <= 0.0:
            # condition satisfied in state
            return 0

        has_assign_or_complex = self._has_assign_or_complex_effect(operator, fluents)
        if has_assign_or_complex and not self._inadmissible_numeric_heuristic_variant:
            return 1

        net_effect = self._net_effect(operator, fluents, weights)
        if net_effect < 0.0:
            return math.ceil(-v / net_effect)

        return 1 if has_assign_or_complex else None


def HFF(
    actions: list[Action],
    fluent_domains: list[FluentDomain],
    events: dict[Action, list[tuple[Timing, Event]]],
    goals: Expression,
    internal_caching: bool,
    cache_value_in_state: bool,
    inadmissible_numeric_heuristic_variant: bool,
    disable_numeric_reasoning: bool = False,
    timed_action: Action | None = None,
    count_repetitions: bool = False,
) -> DeleteRelaxationHeuristic:
    return DeleteRelaxationHeuristic(
        actions,
        fluent_domains,
        events,
        goals,
        HeuristicKind.HFF,
        internal_caching,
        cache_value_in_state,
        inadmissible_numeric_heuristic_variant,
        disable_numeric_reasoning,
        timed_action,
        count_repetitions,
    )


def HAdd(
    actions: list[Action],
    fluent_domains: list[FluentDomain],
    events: dict[Action, list[tuple[Timing, Event]]],
    goals: Expression,
    internal_caching: bool,
    cache_value_in_state: bool,
    inadmissible_numeric_heuristic_variant: bool,
    disable_numeric_reasoning: bool = False,
    timed_action: Action | None = None,
) -> DeleteRelaxationHeuristic:
    return DeleteRelaxationHeuristic(
        actions,
        fluent_domains,
        events,
        goals,
        HeuristicKind.HADD,
        internal_caching,
        cache_value_in_state,
        inadmissible_numeric_heuristic_variant,
        disable_numeric_reasoning,
        timed_action,
    )


def HMax(
    actions: list[Action],
    fluent_domains: list[FluentDomain],
    events: dict[Action, list[tuple[Timing, Event]]],
    goals: Expression,
    internal_caching: bool,
    cache_value_in_state: bool,
    inadmissible_numeric_heuristic_variant: bool,
    disable_numeric_reasoning: bool = False,
    timed_action: Action | None = None,
) -> DeleteRelaxationHeuristic:
    return DeleteRelaxationHeuristic(
        actions,
        fluent_domains,
        events,
        goals,
        HeuristicKind.HMAX,
        internal_caching,
        cache_value_in_state,
        inadmissible_numeric_heuristic_variant,
        disable_numeric_reasoning,
        timed_action,
    )


# A numeric fluent's type bounds, `(lower, upper)`; `None` is an unbounded side.
_Bounds = tuple[int | Fraction | None, int | Fraction | None]


def _within_bounds(v: ConstantNode, bounds: _Bounds) -> bool:
    """Whether the numeric value `v` lies within `bounds`, `(lower, upper)`,
    where `None` is an unbounded side."""
    lower, upper = bounds
    n = cast(int | Fraction, v)
    return (lower is None or lower <= n) and (upper is None or n <= upper)


class _ValueSet:
    """Per-fluent reachable-value tracking for `HMaxExplicit`: `values` is
    insertion-ordered (so "every value added after size `n`" is the slice
    `values[n:]`, which is what `_for_each_new_value`'s semi-naive delta
    enumeration walks)."""

    __slots__ = ("_seen", "values")

    def __init__(self) -> None:
        self.values: list[ConstantNode] = []
        self._seen: set[ConstantNode] = set()

    def __len__(self) -> int:
        return len(self.values)

    def add(self, v: ConstantNode) -> None:
        if v not in self._seen:
            self._seen.add(v)
            self.values.append(v)


class _ScratchState:
    """Minimal `evaluate()`-compatible stand-in for `State`: `evaluate` only
    ever reaches a state through `get_fluent_value` -> `state.get_value`, so
    a full `State` is pure overhead when all that's needed is one
    reused, in-place-mutated assignments list per eval instead of a fresh
    `State` per cross-product element."""

    __slots__ = ("assignments",)

    def __init__(self, assignments: list[ConstantNode | None]) -> None:
        self.assignments = assignments

    def get_value(self, fluent: Fluent) -> ConstantNode:
        return self.assignments[fluent.idx]  # type: ignore[return-value]


def _dedup_fluents(exp: Expression | ConstantNode) -> tuple[Fluent, ...]:
    """Fluent ids referenced by `exp`, deduplicated in first-occurrence
    order; `()` for a bare constant (no fluents at all)."""

    if not isinstance(exp, tuple):
        return ()
    seen: set[Fluent] = set()
    out: list[Fluent] = []
    for expression_node in exp:
        if isinstance(expression_node, FluentNode):
            f = expression_node.fluent
            if f not in seen:
                seen.add(f)
                out.append(f)
    return tuple(out)


def _for_each_new_value(
    exp: Expression | ConstantNode,
    fluents: tuple[Fluent, ...],
    assignments: list[_ValueSet],
    old_sizes: tuple[int, ...],
    scratch: list[ConstantNode | None],
    visit: Callable[[ConstantNode], bool],
) -> tuple[int, ...]:
    """Semi-naive delta enumeration: evaluates `exp` on every combination of
    its (already deduplicated) `fluents`' reachable values that includes at
    least one value added since `old_sizes` was last returned by this same
    function for this `exp`'s call site, then returns the sizes to
    remember as `old_sizes` next time. Reachable-value sets only ever grow
    and a combination is consumed either as a set (effects) or as an existence check
    (`_exp_can_be_true`), so which round first sees a given combination
    doesn't matter, only that it's seen exactly once.

    `old_sizes` is intentionally left stale (the caller discards this
    function's return value) when `visit` stops the enumeration early by
    returning `False`: the only caller that does that (`_exp_can_be_true`,
    via a `True` value) never re-checks that expression again this eval.

    A bare constant, or an `Expression` with no fluents at all, has exactly
    one possible value, computed once ever: `old_sizes` conventionally holds
    `(1,)` after that happens, and anything else before.

    A combination on which `exp` is undefined (see `evaluate_defined`) is
    skipped without calling `visit`. A real state holding that combination
    would make the condition false or the effect's action inapplicable, so
    the skip loses no reachable value. It doesn't make the action
    inapplicable in the relaxation, though: each condition and effect is
    enumerated on its own combinations, so an effect undefined on every
    relaxed combination still lets the action's other effects apply. That
    over-approximates reachability, like the rest of the relaxation, so it
    never reports a false dead end.
    """
    if not isinstance(exp, tuple):
        # A bare constant effect value -- no expression to evaluate at all.
        if old_sizes == (1,):
            return old_sizes
        visit(exp)
        return (1,)

    k = len(fluents)
    if k == 0:
        if old_sizes == (1,):
            return old_sizes
        state = _ScratchState(scratch)
        value = evaluate_defined(exp, state)  # type: ignore[arg-type]
        if value is not None:
            visit(value)
        return (1,)

    if len(old_sizes) != k:
        old_sizes = (0,) * k
    new_sizes = tuple(len(assignments[f.idx]) for f in fluents)
    if old_sizes == new_sizes:
        return old_sizes

    state = _ScratchState(scratch)
    for j in range(k):
        ranges = [
            assignments[fluents[i].idx].values[: old_sizes[i]]
            if i < j
            else assignments[fluents[i].idx].values[old_sizes[i] : new_sizes[i]]
            if i == j
            else assignments[fluents[i].idx].values[: new_sizes[i]]
            for i in range(k)
        ]
        for combo in itertools.product(*ranges):
            for f, v in zip(fluents, combo, strict=True):
                scratch[f.idx] = v
            value = evaluate_defined(exp, state)  # type: ignore[arg-type]
            if value is not None and not visit(value):
                return old_sizes
    return new_sizes


class HMaxExplicit(Heuristic):
    """An explicit-value-set variant of HMax: it tracks, per fluent, the growing
    set of values reachable so far, and re-evaluates conditions/effects against
    the cross-product of those sets on every fixpoint round -- restricted to
    combinations involving a newly-reachable value (`_for_each_new_value`),
    since every older combination was already accounted for the round it
    first appeared.

    Effects are kept as-is: a single-node constant is unwrapped,
    anything else (a bare `FluentNode` such as `x := y`, an arithmetic
    expression, an interpreted-function call) keeps the whole `Expression` and
    is cross-producted against its fluents' reachable values at eval time.

    Conditions and effects are enumerated independently, so an effect can
    produce a value outside its fluent's bounds, which no reachable state
    holds. Such values are discarded when a round's values are merged, which
    keeps a bounded int fluent's set finite. Values read from the evaluated
    state are kept as they are.

    This makes it interpreted-function-safe for free: an interpreted-function
    call is just another node `evaluate()` knows how to invoke, and the
    generic fluent-collecting scans (`_dedup_fluents`,
    `_operator_conditions_fluents`/`_operator_effects_fluents`) already find
    an interpreted function's argument fluents in both conditions and effects.

    One real caveat: unlike `DeleteRelaxationHeuristic`, which only ever
    evaluates an interpreted-function condition against the real, concrete
    search state, this class's cross-product can hand a callable an argument
    combination that never jointly occurs in any reachable state. A division
    by zero on such a combination is skipped (see `_for_each_new_value`), but
    a partial callable (e.g. a lookup table missing a key) can raise anything
    else here in a way it wouldn't under hff/hadd/hmax.
    """

    def __init__(
        self,
        actions: list[Action],
        fluent_domains: list[FluentDomain],
        events: dict[Action, list[tuple[Timing, Event]]],
        goals: Expression,
        internal_caching: bool,
        cache_value_in_state: bool,
        inadmissible_numeric_heuristic_variant: bool,
        timed_action: Action | None = None,
    ):
        super().__init__(cache_value_in_state)
        self._events = events
        self._operators: list[OperatorHmax] = []
        self._extra_fluents: dict[Action, list[Fluent]] = {}
        self._num_fluents = len(fluent_domains)
        # Per fluent, its type's `(lower, upper)` bounds, or `None` when it
        # has neither. The bookkeeping fluents added below are bools, and get
        # `None` once they all exist.
        self._bounds: list[_Bounds | None] = [
            None if d.lower is None and d.upper is None else (d.lower, d.upper)
            for d in fluent_domains
        ]

        for a, le in events.items():
            self._extra_fluents[a] = []
            f_cond = Fluent(self._num_fluents + len(le) - 1)
            cond = (FluentNode(f_cond),)
            for i, (_, e) in enumerate(le):
                effects: list[tuple[Fluent, Expression | ConstantNode]] = []
                f = Fluent(self._num_fluents)
                self._num_fluents += 1
                self._extra_fluents[a].append(f)
                effects.append((f, True))
                for eff in e.effects:
                    if len(eff.value) == 1 and isinstance(eff.value[0], ConstantNode):
                        effects.append((eff.fluent, eff.value[0]))
                    else:
                        # Anything else -- a bare `FluentNode` (`x := y`), an
                        # arithmetic expression, an interpreted-function call --
                        # keeps the whole `Expression`, so `_for_each_new_value`
                        # cross-products its fluents' reachable values instead
                        # of over-approximating by `FluentKind`.
                        effects.append((eff.fluent, eff.value))
                conditions: list[tuple[ExpressionNode, ...]] = [cond]
                for c in get_event_conditions(e):
                    if len(c) > 0 and c != (True,):
                        conditions.extend(split_expression(c))
                cond = (FluentNode(f),)
                if (False,) not in conditions and not (i == 0 and a == timed_action):
                    effect_fluents = tuple(
                        _dedup_fluents(value) for _fluent, value in effects
                    )
                    self._operators.append(
                        OperatorHmax(
                            a, tuple(conditions), tuple(effects), 1.0, effect_fluents
                        )
                    )
        self._bounds.extend([None] * (self._num_fluents - len(self._bounds)))
        self._extra_goals: tuple[Expression, ...] = tuple(
            [(FluentNode(fe[-1]),) for fe in self._extra_fluents.values()]
        )
        self._goals = split_expression(goals)
        self._all_goals: tuple[Expression, ...] = self._goals + self._extra_goals

        self._expr_fluents: dict[Expression, tuple[Fluent, ...]] = {}
        for goal in self._all_goals:
            self._expr_fluents.setdefault(goal, _dedup_fluents(goal))
        for operator in self._operators:
            for c in operator.conditions:
                self._expr_fluents.setdefault(c, _dedup_fluents(c))

        self._operator_conditions_fluents: list[set[Fluent]] = []
        for operator in self._operators:
            self._operator_conditions_fluents.append(set())
            for c in operator.conditions:
                for expr_node in c:
                    if isinstance(expr_node, FluentNode):
                        self._operator_conditions_fluents[-1].add(expr_node.fluent)

        self._operator_effects_fluents: list[set[Fluent]] = []
        for operator in self._operators:
            self._operator_effects_fluents.append(set())
            for _fluent, effect in operator.effects:
                if isinstance(effect, tuple):
                    self._operator_effects_fluents[-1].update(
                        expression_node.fluent
                        for expression_node in effect
                        if isinstance(expression_node, FluentNode)
                    )

        self._internal_caching: dict[_CacheKey, float | None] | None = (
            {} if internal_caching else None
        )

        # Seeded into `_eval_core`'s `assignments_changes` on every call: every
        # fluent, including the extra ones (index >= `len(fluent_types)`) that
        # encode event progress. A `frozenset` because it is shared across
        # evaluations rather than copied -- `_eval_core` only reads it and rebinds
        # a fresh `set` before any in-place update, so an accidental mutation
        # here would silently corrupt every later evaluation.
        self._initial_assignments_changes: frozenset[Fluent] = frozenset(
            Fluent(i) for i in range(self._num_fluents)
        )

    @property
    def name(self) -> str:
        return "hmax_explicit"

    def _exp_can_be_true(
        self,
        exp: Expression,
        assignments: list[_ValueSet],
        cache_can_be_true: dict[Expression, bool],
        old_sizes_by_expr: dict[Expression, tuple[int, ...]],
        scratch: list[ConstantNode | None],
    ) -> bool:
        """Enumerates only the values `exp` can newly take
        (`_for_each_new_value`) and reports whether any of them is `True`,
        short-circuiting on the first one."""
        if cache_can_be_true.get(exp) is True:
            return True

        fluents = self._expr_fluents[exp]
        old_sizes = old_sizes_by_expr.get(exp, ())
        found = False

        def visit(value: ConstantNode) -> bool:
            nonlocal found
            if value is True:
                found = True
                return False
            return True

        new_old_sizes = _for_each_new_value(
            exp, fluents, assignments, old_sizes, scratch, visit
        )
        if found:
            cache_can_be_true[exp] = True
        else:
            old_sizes_by_expr[exp] = new_old_sizes
        return found

    def _can_be_true(
        self,
        expressions: tuple[Expression, ...],
        assignments: list[_ValueSet],
        cache_can_be_true: dict[Expression, bool],
        old_sizes_by_expr: dict[Expression, tuple[int, ...]],
        scratch: list[ConstantNode | None],
    ) -> bool:
        for exp in expressions:
            if not self._exp_can_be_true(
                exp,
                assignments,
                cache_can_be_true,
                old_sizes_by_expr,
                scratch,
            ):
                return False
        return True

    def _eval(self, state: State, ss: SearchSpaceABC) -> float | None:
        if self._internal_caching is not None:
            key = _cache_key(state)
            if key in self._internal_caching:
                return self._internal_caching[key]

            res = self._eval_core(state)
            self._internal_caching[key] = res
        else:
            res = self._eval_core(state)

        return res

    def _eval_core(self, state: State) -> float | None:
        assignments: list[_ValueSet] = [_ValueSet() for _ in range(self._num_fluents)]
        for fluent_idx, v in enumerate(state.assignments):
            assignments[fluent_idx].add(v)

        # add extra fluents to assignments
        for action in self._events:
            j, _ = state.todo.get(action, (None, None))
            idx = len(self._extra_fluents[action]) - 1 if j is None else j - 1

            for i, f in enumerate(self._extra_fluents[action]):
                assignments[f.idx].add(i == idx)

        cache_can_be_true: dict[Expression, bool] = {}
        old_sizes_by_expr: dict[Expression, tuple[int, ...]] = {}
        # Per-(operator, effect) delta progress -- effects aren't looked up
        # in `_expr_fluents`, so they can't share `old_sizes_by_expr`'s
        # dedup and get their own tracker. Lazily populated, not eagerly
        # shaped from every operator up front.
        eff_old_sizes: dict[tuple[int, int], tuple[int, ...]] = {}
        applied_operators = [False] * len(self._operators)

        # Reused across the whole eval by every `_for_each_new_value` call
        # instead of allocating a fresh `[None] * num_fluents` list per
        # cross-product element.
        scratch: list[ConstantNode | None] = [None] * self._num_fluents

        assignments_changes: AbstractSet[Fluent] = self._initial_assignments_changes
        depth = 0
        while len(assignments_changes) > 0:
            if self._can_be_true(
                self._all_goals,
                assignments,
                cache_can_be_true,
                old_sizes_by_expr,
                scratch,
            ):
                # goal satisfied
                return float(depth)

            new_assignments: dict[Fluent, set[ConstantNode]] = defaultdict(set)
            for i, operator in enumerate(self._operators):
                if applied_operators[i]:
                    # operator already applied
                    if assignments_changes.isdisjoint(
                        self._operator_effects_fluents[i]
                    ):
                        # no changes in the effect fluents
                        continue

                elif assignments_changes.isdisjoint(
                    self._operator_conditions_fluents[i]
                ):
                    # operator never applied, but no changes in the condition fluents
                    continue

                elif not self._can_be_true(
                    operator.conditions,
                    assignments,
                    cache_can_be_true,
                    old_sizes_by_expr,
                    scratch,
                ):
                    # operator cannot be applied
                    continue

                else:
                    # first time applied
                    applied_operators[i] = True

                for j, (fluent, value) in enumerate(operator.effects):
                    fluent_new_assignments = new_assignments[fluent]

                    def _collect(
                        v: ConstantNode,
                        _sink: set[ConstantNode] = fluent_new_assignments,
                    ) -> bool:
                        _sink.add(v)
                        return True

                    eff_old_sizes[i, j] = _for_each_new_value(
                        value,
                        operator.effect_fluents[j],
                        assignments,
                        eff_old_sizes.get((i, j), ()),
                        scratch,
                        _collect,
                    )

            # update assignments
            next_assignments_changes: set[Fluent] = set()
            for fluent, vv in new_assignments.items():
                value_set = assignments[fluent.idx]
                prev_len = len(value_set)
                bounds = self._bounds[fluent.idx]
                for v in vv:
                    if bounds is not None and not _within_bounds(v, bounds):
                        continue
                    value_set.add(v)
                if len(value_set) > prev_len:
                    next_assignments_changes.add(fluent)
            assignments_changes = next_assignments_changes

            depth += 1

        return None
