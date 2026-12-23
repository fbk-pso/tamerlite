// Copyright (C) 2025 PSO Unit, Fondazione Bruno Kessler
// This file is part of TamerLite.
//
// TamerLite is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// TamerLite is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.
//

use log::{debug, info};
use min_max_heap::MinMaxHeap;
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::rc::Rc;
use std::time::Instant;
use std::{collections::BinaryHeap, vec::Vec};

use fastbloom::BloomFilter;
use foldhash::fast::{FixedState, RandomState};
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};
use std::hash::BuildHasher;

use pyo3::exceptions::{PyException, PyTimeoutError};
use pyo3::prelude::*;

use super::heuristics::*;
use super::novelty::NumericNovelty;
use super::search_space::*;
use super::search_state::*;
use super::structures::Action;
use super::utils::PersistentList;

pub type SearchResult = (Option<Vec<Action>>, FxHashMap<&'static str, String>);

pyo3::create_exception!(
    rustamer,
    ExpansionLimitReached,
    PyException,
    "Raised by a search once it has expanded `max_expanded_states` states without finding a plan."
);

/// Errors with `ExpansionLimitReached` if expanding one more state would
/// exceed `max_expanded_states` (`None` means unlimited).
pub(crate) fn check_expansion_limit(
    expanded_states: usize,
    max_expanded_states: Option<usize>,
) -> PyResult<()> {
    match max_expanded_states {
        Some(m) if expanded_states >= m => Err(ExpansionLimitReached::new_err(format!(
            "Reached the limit of {m} expanded states"
        ))),
        _ => Ok(()),
    }
}

/// Mirrors `heuristics.rs`'s `EvalGenItem`/`EvalGenOwnedItem`, generalized
/// over the payload type `StatePayload::eval_gen` bridges between.
type EvalItem<P> = PyResult<(P, Option<f64>)>;

pub fn extract_path(state: &State) -> Vec<Action> {
    PersistentList::to_vec(&state.path)
        .into_iter()
        .map(|(a, _, _)| *a)
        .collect()
}

/// A payload an open-list item carries: `Rc<State>` (`wastar_search`,
/// `novbfs_search`) or an owned `State` (`wastar_search_memory_bounded`,
/// `novbfs_search_memory_bounded`, which need ownership to store items
/// inline in a bounded array rather
/// than behind a refcount). Bridges `HeuristicTrait`'s `eval_gen` /
/// `eval_gen_owned` split, which exists for the same reason.
///
/// `'static`: required for `eval_gen`'s boxed return type below to be well
/// formed for a generic `Self` -- both impls satisfy it trivially (`State`
/// is a `#[pyclass]`, hence already `'static`; `Rc<State>: 'static` follows).
trait StatePayload: Sized + 'static {
    fn wrap(s: State) -> Self;
    fn as_state(&self) -> &State;

    /// Evaluates `heuristic` over `states` via whichever of
    /// `HeuristicTrait::eval_gen`/`eval_gen_owned` matches this payload.
    fn eval_gen<'a, H, S, I>(
        heuristic: &'a H,
        states: I,
        ss: &'a S,
    ) -> PyResult<Box<dyn Iterator<Item = EvalItem<Self>> + 'a>>
    where
        H: HeuristicTrait,
        S: SearchSpaceTrait,
        I: Iterator<Item = PyResult<Self>> + 'a;
}

impl StatePayload for Rc<State> {
    fn wrap(s: State) -> Self {
        Rc::new(s)
    }

    fn as_state(&self) -> &State {
        self.as_ref()
    }

    fn eval_gen<'a, H, S, I>(
        heuristic: &'a H,
        states: I,
        ss: &'a S,
    ) -> PyResult<Box<dyn Iterator<Item = EvalItem<Self>> + 'a>>
    where
        H: HeuristicTrait,
        S: SearchSpaceTrait,
        I: Iterator<Item = PyResult<Self>> + 'a,
    {
        heuristic.eval_gen(states, ss)
    }
}

impl StatePayload for State {
    fn wrap(s: State) -> Self {
        s
    }

    fn as_state(&self) -> &State {
        self
    }

    fn eval_gen<'a, H, S, I>(
        heuristic: &'a H,
        states: I,
        ss: &'a S,
    ) -> PyResult<Box<dyn Iterator<Item = EvalItem<Self>> + 'a>>
    where
        H: HeuristicTrait,
        S: SearchSpaceTrait,
        I: Iterator<Item = PyResult<Self>> + 'a,
    {
        heuristic.eval_gen_owned(states, ss)
    }
}

struct PrioritizedItem<T: StatePayload> {
    heuristic: f64,
    state: T,
    idx: usize,
}

impl<T: StatePayload> PartialEq for PrioritizedItem<T> {
    fn eq(&self, _other: &Self) -> bool {
        false
    }
}

impl<T: StatePayload> Eq for PrioritizedItem<T> {}

impl<T: StatePayload> PartialOrd for PrioritizedItem<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T: StatePayload> Ord for PrioritizedItem<T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // `BinaryHeap` is a max-heap; comparing `other` against `self` (not
        // `self` against `other`) inverts every field so `pop()` returns
        // the item with the lexicographically smallest
        // `(heuristic, todo_len, idx)` tuple first. `f64` isn't `Ord`,
        // hence `total_cmp` in place of a plain tuple comparison.
        other
            .heuristic
            .total_cmp(&self.heuristic)
            .then_with(|| {
                other
                    .state
                    .as_state()
                    .todo
                    .len()
                    .cmp(&self.state.as_state().todo.len())
            })
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// Open-list entry for `novbfs_search` (`P = Rc<State>`) and
/// `novbfs_search_memory_bounded` (`P = State`): the numeric-novelty tie-break chain
/// `(novelty, h, ±g)`, then `todo_len` (fewer durative actions in
/// flight first, matching every other search's `PrioritizedItem`), then an
/// `idx` insertion-order tie-break for determinism. `todo_len` is inert on
/// classical problems -- `State::todo` is only ever populated on the
/// temporal path -- so it only breaks otherwise-real ties among temporal
/// states.
struct NovBFSItem<P: StatePayload> {
    novelty: u8,
    h: f64,
    g_key: f64,
    idx: usize,
    state: P,
    partition: u64,
}

impl<P: StatePayload> PartialEq for NovBFSItem<P> {
    fn eq(&self, _other: &Self) -> bool {
        false
    }
}

impl<P: StatePayload> Eq for NovBFSItem<P> {}

impl<P: StatePayload> PartialOrd for NovBFSItem<P> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<P: StatePayload> Ord for NovBFSItem<P> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // `BinaryHeap` is a max-heap; comparing `other` against `self` (not
        // `self` against `other`) inverts every field so `pop()` returns
        // the item with the lexicographically smallest
        // `(novelty, h, g_key, todo_len, idx)` tuple first -- same
        // convention as `PrioritizedItem` above. `f64` isn't `Ord`, hence
        // `total_cmp` in place of a plain tuple comparison.
        other
            .novelty
            .cmp(&self.novelty)
            .then_with(|| other.h.total_cmp(&self.h))
            .then_with(|| other.g_key.total_cmp(&self.g_key))
            .then_with(|| {
                other
                    .state
                    .as_state()
                    .todo
                    .len()
                    .cmp(&self.state.as_state().todo.len())
            })
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// The open list `priority_search` drains: `BinaryHeap` (unbounded) or
/// `BoundedPriorityQueue` (memory-bounded). Named distinctly from both
/// types' inherent `push`/`pop`/`len` so a trait call can never silently
/// resolve to the wrong one (inherent methods shadow trait methods of the
/// same name, so an accidental name match here would risk infinite
/// recursion the day an inherent method is refactored away).
trait OpenList<T> {
    fn push_item(&mut self, item: T);
    fn pop_item(&mut self) -> Option<T>;
    fn size(&self) -> usize;
}

impl<T: Ord> OpenList<T> for BinaryHeap<T> {
    fn push_item(&mut self, item: T) {
        self.push(item);
    }

    fn pop_item(&mut self) -> Option<T> {
        self.pop()
    }

    fn size(&self) -> usize {
        self.len()
    }
}

/// Open-list capacity shared by every `*_memory_bounded` search.
const QUEUE_BOUND: usize = 400_000;

pub struct BoundedPriorityQueue<T: Ord> {
    heap: MinMaxHeap<T>,
    bound: usize,
}

impl<T: Ord> BoundedPriorityQueue<T> {
    pub fn with_bound(bound: usize) -> Self {
        assert!(bound > 0, "bound must be positive");
        Self {
            heap: MinMaxHeap::with_capacity(bound),
            bound,
        }
    }

    /// Push an item only if the heap is under capacity, or the item is
    /// better than the current minimum. Returns false if the item was rejected.
    pub fn push(&mut self, item: T) -> bool {
        if self.heap.len() < self.bound {
            self.heap.push(item);
            return true;
        }

        // Heap is full: peek the current minimum
        let min = self.heap.peek_min().unwrap();
        if &item <= min {
            // New item is worse than or equal to the worst in the heap: reject it
            return false;
        }

        // Item is better than the worst: evict the worst and insert the new one
        self.heap.replace_min(item);
        true
    }

    pub fn pop(&mut self) -> Option<T> {
        self.heap.pop_max()
    }

    pub fn len(&self) -> usize {
        self.heap.len()
    }
}

impl<T: Ord> OpenList<T> for BoundedPriorityQueue<T> {
    fn push_item(&mut self, item: T) {
        // Accepted/rejected return value intentionally discarded.
        self.push(item);
    }

    fn pop_item(&mut self) -> Option<T> {
        self.pop()
    }

    fn size(&self) -> usize {
        self.len()
    }
}

/// How one state is deduped (`DedupPolicy::rule`): by equality of its
/// `WeakEqState`, or by `makespan` dominance among states with an equal one
/// (`makespan_dominates`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DedupRule {
    Equal,
    Dominance,
}

/// Which states take part in visited-state dedup, and how (`rule`) -- shared
/// by every dedup site (`VisitedStates`, `BloomDedup`).
///
/// - `All`: a classical problem, or `weak_equality` on a temporal one.
/// - `TodoEmpty`: a temporal problem without `weak_equality` and without a
///   deadline dedups only states with an empty `todo`. With no action in
///   progress -- not even the timed action, so every timed effect and timed
///   goal bound has already fired -- there are no pending events, and the only
///   active conditions are the timed goals holding until the end of the plan,
///   the same in every such state; so any continuation of one such state can
///   be scheduled from any other with the same `assignments`: sound for plan
///   existence, only makespan can differ.
/// - `Dominance`: the same states, but the problem has a deadline. It pins
///   `end_plan - start_plan`, so a state may be pruned only by one that is
///   at least `epsilon` earlier (`makespan_dominates`): pruning the later
///   of two can't lose a plan that meets the deadline, pruning the earlier one
///   can (the anytime makespan-improvement loop is what sets it).
///
/// Under `TodoEmpty` and `Dominance`, a state whose only action in progress is
/// the timed action (`SearchSpaceTrait::timed_action`) is deduped too, always
/// by dominance, even without a deadline. Its pending events are pinned to
/// `start_plan`, so unlike any other action's they constrain the future by the
/// same absolute times in every state, and the active conditions -- the timed
/// goals whose interval is open -- depend only on its next event index, which
/// `WeakEqState` compares. Equality would not do: a later state can miss a
/// timed window an earlier one makes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DedupPolicy {
    All,
    TodoEmpty,
    Dominance,
}

impl DedupPolicy {
    pub(crate) fn new<S: SearchSpaceTrait>(ss: &S, weak_equality: bool) -> Self {
        if !ss.is_temporal() || weak_equality {
            DedupPolicy::All
        } else if ss.has_deadline() {
            DedupPolicy::Dominance
        } else {
            DedupPolicy::TodoEmpty
        }
    }

    /// How `s` is deduped, or `None` if it isn't.
    pub(crate) fn rule(&self, s: &State, timed_action: Option<Action>) -> Option<DedupRule> {
        if *self == DedupPolicy::All {
            return Some(DedupRule::Equal);
        }
        if s.todo.is_empty() {
            if *self == DedupPolicy::Dominance {
                return Some(DedupRule::Dominance);
            }
            return Some(DedupRule::Equal);
        }
        match timed_action {
            Some(timed) if s.todo.len() == 1 && s.todo.contains_key(&timed) => {
                Some(DedupRule::Dominance)
            }
            _ => None,
        }
    }
}

/// Wraps a state so the visited-state dedup set also compares `todo` (durative actions
/// in progress), which is what the temporal `weak_equality` dedup path needs on top of
/// the full `assignments` compare/hash. On the classical (`!is_temporal()`) dedup
/// path `todo` is always empty, so that comparison is a no-op there; on the
/// `DedupPolicy::TodoEmpty` and `DedupPolicy::Dominance` paths it is empty or holds
/// only the timed action.
pub struct WeakEqState {
    pub state: Rc<State>,
}

impl PartialEq for WeakEqState {
    fn eq(&self, other: &Self) -> bool {
        weak_eq(&self.state, &other.state)
    }
}

impl Eq for WeakEqState {}

impl Hash for WeakEqState {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Hash::hash(&self.state.assignments, state);
    }
}

pub fn weak_eq(state1: &State, state2: &State) -> bool {
    if state1.todo.len() != state2.todo.len() {
        return false;
    }
    if state1.assignments != state2.assignments {
        return false;
    }
    for (a, (idx, _)) in &state1.todo {
        let idx_id = state2.todo.get(a);
        if idx_id.is_none() || *idx != idx_id.unwrap().0 {
            return false;
        }
    }
    true
}

/// The visited-state dedup store of the priority-search driver: a
/// `VisitedStates` (`wastar_search`, `novbfs_search`) or a lossy `BloomFilter`
/// (`wastar_search_memory_bounded`, `novbfs_search_memory_bounded`),
/// keyed on the same equivalence as
/// `WeakEqState` (`assignments` plus each `todo` action's event index).
/// `insert_new` mirrors `HashSet::insert`'s "newly inserted"
/// polarity regardless of backing store; a state its `DedupPolicy` doesn't
/// apply to must always report "new" without recording anything.
trait DedupStore<P> {
    fn insert_new(&mut self, p: &P) -> bool;
}

/// Whether every continuation that a state whose `makespan` is `new` can
/// schedule, a state whose `makespan` is `recorded` can schedule too.
///
/// A future event must come after each past event by `epsilon` if the two are
/// mutex and by 0 otherwise, and with an empty `todo` that is the only way a
/// state's past constrains its future. With only the timed action in `todo`,
/// its pending events add constraints too, but at fixed times from
/// `start_plan`, the same in both states. So the recorded state forces any future
/// event no later than `recorded + epsilon`, and the new one forces it no
/// earlier than `new`: the recorded state can take over the new one's schedule
/// of any continuation once it is ahead by at least `epsilon`. Being ahead by
/// less is not enough, because the mutex gap depends on which past events sit
/// near the last one, not on the state's fluent values. Times are `f64`s, so
/// the comparison allows the STN's own `tolerance`.
fn makespan_dominates(recorded: f64, new: f64, epsilon: f64, tolerance: f64) -> bool {
    recorded + epsilon <= new + tolerance
}

/// The visited-state store of every non-memory-bounded search (the
/// priority-search driver, `ehc_search`, `multiqueue_search`), keyed by
/// `WeakEqState` and gated per state by `DedupPolicy::rule`: a state it
/// excludes is never recorded and never pruned. A state deduped by dominance
/// keeps the smallest `makespan` recorded for its key, and is pruned only if
/// that one dominates it.
// `State::heuristic_cache` is a `Mutex`, which is what trips this lint on
// `Rc<State>` -- but `WeakEqState`'s `Hash`/`PartialEq` impls only ever read
// `assignments`/`todo`, never `heuristic_cache`, so mutating the cache after
// insertion can't change a key's hash/eq out from under the set/map.
#[allow(clippy::mutable_key_type)]
pub(crate) struct VisitedStates<'a, S: SearchSpaceTrait> {
    ss: &'a S,
    policy: DedupPolicy,
    timed_action: Option<Action>,
    /// The keys of the states deduped by equality.
    seen: FxHashSet<WeakEqState>,
    /// The smallest `makespan` recorded per key of the states deduped by
    /// dominance.
    makespans: FxHashMap<WeakEqState, f64>,
    epsilon: f64,
    tolerance: f64,
}

impl<'a, S: SearchSpaceTrait> VisitedStates<'a, S> {
    pub(crate) fn new(ss: &'a S, weak_equality: bool) -> Self {
        let epsilon = ss.epsilon();
        Self {
            ss,
            policy: DedupPolicy::new(ss, weak_equality),
            timed_action: ss.timed_action(),
            seen: FxHashSet::with_hasher(FxBuildHasher),
            makespans: FxHashMap::with_hasher(FxBuildHasher),
            epsilon,
            tolerance: stn_tolerance(epsilon),
        }
    }

    /// Whether a recorded state makes `s` redundant.
    pub(crate) fn is_redundant(&self, s: &Rc<State>) -> bool {
        let Some(rule) = self.policy.rule(s, self.timed_action) else {
            return false;
        };
        let key = WeakEqState {
            state: Rc::clone(s),
        };
        match rule {
            DedupRule::Equal => self.seen.contains(&key),
            DedupRule::Dominance => self.makespans.get(&key).is_some_and(|&recorded| {
                makespan_dominates(recorded, self.ss.makespan(s), self.epsilon, self.tolerance)
            }),
        }
    }

    /// Records `s` unless a recorded state makes it redundant, and returns
    /// whether it was recorded.
    pub(crate) fn insert(&mut self, s: &Rc<State>) -> bool {
        let Some(rule) = self.policy.rule(s, self.timed_action) else {
            return true;
        };
        let key = WeakEqState {
            state: Rc::clone(s),
        };
        match rule {
            DedupRule::Equal => self.seen.insert(key),
            DedupRule::Dominance => {
                let makespan = self.ss.makespan(s);
                if let Some(&recorded) = self.makespans.get(&key) {
                    if makespan_dominates(recorded, makespan, self.epsilon, self.tolerance) {
                        return false;
                    }
                    if recorded <= makespan + self.tolerance {
                        return true;
                    }
                }
                self.makespans.insert(key, makespan);
                true
            }
        }
    }

    pub(crate) fn clear(&mut self) {
        self.seen.clear();
        self.makespans.clear();
    }
}

impl<S: SearchSpaceTrait> DedupStore<Rc<State>> for VisitedStates<'_, S> {
    fn insert_new(&mut self, s: &Rc<State>) -> bool {
        self.insert(s)
    }
}

/// Exact dedup for the owned states of a bounded open list (plan enumeration
/// without the Bloom filter): each recorded state is a clone, so memory grows
/// with the visited states however small the open list is kept.
impl<S: SearchSpaceTrait> DedupStore<State> for VisitedStates<'_, S> {
    fn insert_new(&mut self, s: &State) -> bool {
        self.insert(&Rc::new(s.full_clone()))
    }
}

struct BloomDedup {
    policy: DedupPolicy,
    timed_action: Option<Action>,
    filter: Option<BloomFilter<RandomState>>,
}

impl BloomDedup {
    fn new<S: SearchSpaceTrait>(ss: &S, weak_equality: bool) -> Self {
        const BLOOM_ITEMS: usize = 20_000_000;
        const BLOOM_FP_RATE: f64 = 1e-4;
        let policy = DedupPolicy::new(ss, weak_equality);
        // A Bloom filter can't keep a `makespan` per key, so it dedups only
        // the states `DedupPolicy::rule` dedups by equality -- none under
        // `DedupPolicy::Dominance`, where the filter isn't allocated at all.
        let filter = (policy != DedupPolicy::Dominance).then(|| {
            BloomFilter::with_false_pos(BLOOM_FP_RATE)
                .hasher(RandomState::default())
                .expected_items(BLOOM_ITEMS)
        });
        Self {
            policy,
            timed_action: ss.timed_action(),
            filter,
        }
    }
}

impl DedupStore<State> for BloomDedup {
    fn insert_new(&mut self, s: &State) -> bool {
        if self.policy.rule(s, self.timed_action) != Some(DedupRule::Equal) {
            return true;
        }
        match &mut self.filter {
            None => true,
            // `BloomFilter::insert` returns "may have been previously
            // present" -- the opposite polarity of `HashSet::insert`.
            Some(filter) => {
                // Order-independent digest of `todo`: hash each entry on its
                // own and combine with a commutative `wrapping_add`, so
                // `FxHashMap`'s iteration order doesn't matter -- no
                // allocation, no sort. Map keys are unique, so no entry can
                // cancel another out the way it could under a set-style
                // XOR. The extra collisions this admits are well below the
                // filter's own false-positive rate.
                let todo_digest = s.todo.iter().fold(0u64, |acc, (a, (idx, _))| {
                    acc.wrapping_add(FixedState::default().hash_one((a, idx)))
                });
                !filter.insert(&(&s.assignments, todo_digest))
            }
        }
    }
}

fn basic_search<S: SearchSpaceTrait>(
    ss: &S,
    bfs: bool,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
) -> PyResult<SearchResult> {
    let name = if bfs { "bfs" } else { "dfs" };
    info!(
        "{}: timeout={:?} early_termination={}",
        name, timeout, early_termination
    );
    let mut metrics = FxHashMap::with_hasher(FxBuildHasher);
    let start = Instant::now();
    let Some(init) = ss.initial_state(None)? else {
        // No valid initial state (see `SearchSpaceTrait::initial_state`).
        metrics.insert("expanded_states", 0.to_string());
        return Ok((None, metrics));
    };
    let mut open = VecDeque::new();
    let mut expanded_states: usize = 0;
    let mut generated_states = 1;

    if early_termination && ss.goal_reached(&init, None)? {
        metrics.insert("expanded_states", expanded_states.to_string());
        metrics.insert("goal_depth", init.g.to_string());
        return Ok((Some(extract_path(&init)), metrics));
    }
    open.push_back(init);

    while !open.is_empty() {
        if let Some(t) = timeout {
            if start.elapsed().as_secs_f32() > t {
                return Err(PyTimeoutError::new_err("Timeout"));
            }
        }

        check_expansion_limit(expanded_states, max_expanded_states)?;
        let state = if bfs {
            open.pop_front().unwrap()
        } else {
            open.pop_back().unwrap()
        };

        expanded_states += 1;
        if expanded_states.is_multiple_of(10_000) {
            debug!(
                "{}: expanded={} generated={} open={}",
                name,
                expanded_states,
                generated_states,
                open.len()
            );
        }

        if !early_termination && ss.goal_reached(&state, None)? {
            info!(
                "{}: goal found — expanded={} depth={}",
                name, expanded_states, state.g
            );
            metrics.insert("expanded_states", expanded_states.to_string());
            metrics.insert("goal_depth", state.g.to_string());
            return Ok((Some(extract_path(&state)), metrics));
        } else {
            for rs in ss.get_successor_states_iter(&state) {
                let s = rs?;
                if early_termination && ss.goal_reached(&s, None)? {
                    info!(
                        "{}: goal found — expanded={} depth={}",
                        name, expanded_states, s.g
                    );
                    metrics.insert("expanded_states", expanded_states.to_string());
                    metrics.insert("goal_depth", s.g.to_string());
                    return Ok((Some(extract_path(&s)), metrics));
                }
                open.push_back(s);
                generated_states += 1;
            }
        }
    }
    info!("{}: no solution found — expanded={}", name, expanded_states);
    metrics.insert("expanded_states", expanded_states.to_string());
    Ok((None, metrics))
}

pub fn bfs_search<S: SearchSpaceTrait>(
    ss: &S,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
) -> PyResult<SearchResult> {
    basic_search(ss, true, timeout, max_expanded_states, early_termination)
}

pub fn dfs_search<S: SearchSpaceTrait>(
    ss: &S,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
) -> PyResult<SearchResult> {
    basic_search(ss, false, timeout, max_expanded_states, early_termination)
}

pub fn ehc_search<H: HeuristicTrait, S: SearchSpaceTrait>(
    ss: &S,
    heuristic: &H,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<SearchResult> {
    info!(
        "ehc_search: timeout={:?} early_termination={} weak_equality={}",
        timeout, early_termination, weak_equality
    );
    let mut metrics = FxHashMap::with_hasher(FxBuildHasher);
    let start = Instant::now();
    let Some(init) = ss.initial_state(None)? else {
        // No valid initial state (see `SearchSpaceTrait::initial_state`).
        metrics.insert("expanded_states", 0.to_string());
        return Ok((None, metrics));
    };
    let init = Rc::new(init);
    let mut expanded_states: usize = 0;
    let mut generated_states = 1;

    if early_termination && ss.goal_reached(&init, None)? {
        metrics.insert("expanded_states", expanded_states.to_string());
        metrics.insert("goal_depth", init.g.to_string());
        return Ok((Some(extract_path(&init)), metrics));
    }

    let mut best_h = match heuristic.eval(&init, ss)? {
        Some(v) => v,
        None => {
            metrics.insert("expanded_states", 0.to_string());
            return Ok((None, metrics));
        }
    };
    debug!("ehc_search: initial h={:.4}", best_h);
    let mut open = VecDeque::new();
    open.push_back(init);

    let mut closed = VisitedStates::new(ss, weak_equality);
    while let Some(state) = open.pop_front() {
        if let Some(t) = timeout {
            if start.elapsed().as_secs_f32() > t {
                return Err(PyTimeoutError::new_err("Timeout"));
            }
        }

        check_expansion_limit(expanded_states, max_expanded_states)?;
        expanded_states += 1;
        if !early_termination && ss.goal_reached(&state, None)? {
            info!(
                "ehc_search: goal found — expanded={} depth={}",
                expanded_states, state.g
            );
            metrics.insert("expanded_states", expanded_states.to_string());
            metrics.insert("goal_depth", state.g.to_string());
            return Ok((Some(extract_path(&state)), metrics));
        } else {
            closed.insert(&state);

            let successors_iter = ss
                .get_successor_states_iter(&state)
                .filter_map(|rs| match rs {
                    Ok(s) => {
                        let s = Rc::new(s);
                        (!closed.is_redundant(&s)).then_some(Ok(s))
                    }
                    Err(e) => Some(Err(e)),
                });

            let mut new_best_found = false;
            for rs in heuristic.eval_gen(successors_iter, ss)? {
                let (s, h) = rs?;
                generated_states += 1;
                if early_termination && ss.goal_reached(&s, None)? {
                    info!(
                        "ehc_search: goal found — expanded={} depth={}",
                        expanded_states, s.g
                    );
                    metrics.insert("expanded_states", expanded_states.to_string());
                    metrics.insert("goal_depth", s.g.to_string());
                    return Ok((Some(extract_path(&s)), metrics));
                }
                if let Some(v) = h {
                    if v < best_h {
                        new_best_found = true;
                        best_h = v;
                        open.clear();
                        open.push_back(s);
                        break;
                    } else {
                        open.push_back(s);
                    }
                }
            }
            if new_best_found {
                debug!(
                    "ehc_search: improved h={:.4} expanded={} generated={}",
                    best_h, expanded_states, generated_states
                );
                closed.clear();
            }
        }
    }
    info!(
        "ehc_search: no solution found — expanded={}",
        expanded_states
    );
    metrics.insert("expanded_states", expanded_states.to_string());
    Ok((None, metrics))
}

/// Per-search open-list-item construction plus the optional per-expansion
/// hook (`novbfs_search`/`novbfs_search_memory_bounded`'s
/// `NumericNovelty::begin_expansion`).
trait SearchStrategy {
    type Payload: StatePayload;
    type Item: Ord;

    /// Associated fn, not a method: taking `&self` here would hold the
    /// strategy borrowed for the whole expansion (the successor iterator
    /// borrows its `&State` argument for that same lifetime), conflicting
    /// with the `&mut self` hooks below.
    fn state_of(item: &Self::Item) -> &Self::Payload;

    fn root(&mut self, s: Self::Payload, h: f64) -> PyResult<Self::Item>;

    fn begin_expansion(&mut self) {}

    fn child(
        &mut self,
        parent: &Self::Item,
        s: Self::Payload,
        h: f64,
        idx: usize,
    ) -> PyResult<Self::Item>;
}

/// Shared skeleton for every priority-queue-based search in this module
/// (`wastar_search`, `wastar_search_memory_bounded`, `novbfs_search`,
/// `novbfs_search_memory_bounded`).
/// What it actually shares across all four: the
/// metrics map, the `while` loop with its timeout check,
/// `expanded_states`/`generated_states` bookkeeping, the goal checks on
/// both the popped state and each early-terminated successor, and the
/// "generate once, never reopen" dedup contract. What varies between
/// callers is threaded through as parameters: `name` (log prefix), `open`/
/// `dedup` (the queue and dedup-store implementations), and `strategy`
/// (open-list-item construction plus the optional per-expansion hook
/// `novbfs_search` uses for `NumericNovelty::begin_expansion`).
///
/// `strategy`, `open` and `dedup` are three separate `&mut` parameters on
/// purpose: the successor closure below captures `dedup` for the whole
/// expansion, while `strategy`/`open` are mutated inside the loop that
/// consumes it. Bundling them into one `&mut` context struct would rely on
/// disjoint-closure-capture to keep the borrows independent, which breaks
/// the moment a helper method touches more than one field at once.
#[allow(clippy::too_many_arguments)]
fn priority_search<H, S, St, O, D>(
    ss: &S,
    heuristic: &H,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    name: &str,
    strategy: &mut St,
    open: &mut O,
    dedup: &mut D,
) -> PyResult<SearchResult>
where
    H: HeuristicTrait,
    S: SearchSpaceTrait,
    St: SearchStrategy,
    O: OpenList<St::Item>,
    D: DedupStore<St::Payload>,
{
    let mut metrics = FxHashMap::with_hasher(FxBuildHasher);
    let start = Instant::now();
    let Some(init) = ss.initial_state(None)? else {
        // No valid initial state (see `SearchSpaceTrait::initial_state`).
        metrics.insert("expanded_states", 0.to_string());
        return Ok((None, metrics));
    };
    let init = <St::Payload as StatePayload>::wrap(init);
    let mut expanded_states: usize = 0;
    let mut generated_states: usize = 1;

    // Seed the dedup store; return discarded, the root is never re-checked.
    dedup.insert_new(&init);

    if early_termination && ss.goal_reached(init.as_state(), None)? {
        metrics.insert("expanded_states", expanded_states.to_string());
        metrics.insert("goal_depth", init.as_state().g.to_string());
        return Ok((Some(extract_path(init.as_state())), metrics));
    }

    let init_h = match heuristic.eval(init.as_state(), ss)? {
        Some(v) => v,
        None => {
            metrics.insert("expanded_states", 0.to_string());
            return Ok((None, metrics));
        }
    };
    open.push_item(strategy.root(init, init_h)?);

    while let Some(current) = open.pop_item() {
        if let Some(t) = timeout {
            if start.elapsed().as_secs_f32() > t {
                return Err(PyTimeoutError::new_err("Timeout"));
            }
        }
        check_expansion_limit(expanded_states, max_expanded_states)?;
        expanded_states += 1;
        if expanded_states.is_multiple_of(10_000) {
            debug!(
                "{}: expanded={} generated={} open={}",
                name,
                expanded_states,
                generated_states,
                open.size()
            );
        }

        // Borrow, never move: `current` must stay whole for
        // `strategy.child` below.
        let state = St::state_of(&current).as_state();
        if !early_termination && ss.goal_reached(state, None)? {
            info!(
                "{}: goal found — expanded={} depth={}",
                name, expanded_states, state.g
            );
            metrics.insert("expanded_states", expanded_states.to_string());
            metrics.insert("goal_depth", state.g.to_string());
            return Ok((Some(extract_path(state)), metrics));
        }

        let successors_iter = ss
            .get_successor_states_iter(state)
            .filter_map(|rs| match rs {
                Ok(s) => {
                    let s = <St::Payload as StatePayload>::wrap(s);
                    dedup.insert_new(&s).then_some(Ok(s))
                }
                Err(e) => Some(Err(e)),
            });

        strategy.begin_expansion();

        for rs in <St::Payload as StatePayload>::eval_gen(heuristic, successors_iter, ss)? {
            let (s, h) = rs?;
            if early_termination && ss.goal_reached(s.as_state(), None)? {
                info!(
                    "{}: goal found — expanded={} depth={}",
                    name,
                    expanded_states,
                    s.as_state().g
                );
                metrics.insert("expanded_states", expanded_states.to_string());
                metrics.insert("goal_depth", s.as_state().g.to_string());
                return Ok((Some(extract_path(s.as_state())), metrics));
            }
            if let Some(v) = h {
                let item = strategy.child(&current, s, v, generated_states)?;
                open.push_item(item);
            }
            generated_states += 1;
        }
    }
    info!("{}: no solution found — expanded={}", name, expanded_states);
    metrics.insert("expanded_states", expanded_states.to_string());
    Ok((None, metrics))
}

/// `weight`-parameterized strategy shared by `wastar_search` (`P = Rc<State>`)
/// and `wastar_search_memory_bounded` (`P = State`).
struct WAStarStrategy<P> {
    weight: f64,
    _payload: PhantomData<P>,
}

impl<P> WAStarStrategy<P> {
    fn new(weight: f64) -> Self {
        Self {
            weight,
            _payload: PhantomData,
        }
    }
}

impl<P: StatePayload> SearchStrategy for WAStarStrategy<P> {
    type Payload = P;
    type Item = PrioritizedItem<P>;

    fn state_of(item: &Self::Item) -> &P {
        &item.state
    }

    fn root(&mut self, s: P, h: f64) -> PyResult<Self::Item> {
        Ok(PrioritizedItem {
            heuristic: h,
            state: s,
            idx: 0,
        })
    }

    fn child(&mut self, _parent: &Self::Item, s: P, h: f64, idx: usize) -> PyResult<Self::Item> {
        let f = self.weight * h + (1.0 - self.weight) * s.as_state().g;
        Ok(PrioritizedItem {
            heuristic: f,
            state: s,
            idx,
        })
    }
}

pub fn wastar_search<H: HeuristicTrait, S: SearchSpaceTrait>(
    ss: &S,
    heuristic: &H,
    weight: f64,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<SearchResult> {
    info!(
        "wastar_search: weight={} timeout={:?} early_termination={} weak_equality={}",
        weight, timeout, early_termination, weak_equality
    );
    let mut strategy = WAStarStrategy::<Rc<State>>::new(weight);
    let mut open: BinaryHeap<PrioritizedItem<Rc<State>>> = BinaryHeap::new();
    let mut dedup = VisitedStates::new(ss, weak_equality);
    priority_search(
        ss,
        heuristic,
        timeout,
        max_expanded_states,
        early_termination,
        "wastar_search",
        &mut strategy,
        &mut open,
        &mut dedup,
    )
}

pub fn wastar_search_memory_bounded<H: HeuristicTrait, S: SearchSpaceTrait>(
    ss: &S,
    heuristic: &H,
    weight: f64,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<SearchResult> {
    info!(
        "wastar_search_memory_bounded: weight={} timeout={:?} early_termination={} weak_equality={}",
        weight, timeout, early_termination, weak_equality
    );
    let mut strategy = WAStarStrategy::<State>::new(weight);
    let mut open: BoundedPriorityQueue<PrioritizedItem<State>> =
        BoundedPriorityQueue::with_bound(QUEUE_BOUND);
    let mut dedup = BloomDedup::new(ss, weak_equality);
    priority_search(
        ss,
        heuristic,
        timeout,
        max_expanded_states,
        early_termination,
        "wastar_search_memory_bounded",
        &mut strategy,
        &mut open,
        &mut dedup,
    )
}

/// Plans found by `wastar_search_enumerate`, the metrics, and whether the
/// timeout stopped the search.
pub type EnumerateResult = (Vec<Vec<Action>>, FxHashMap<&'static str, String>, bool);

/// A plan kept by `enumerate_search`, ordered by (length, discovery order) only.
struct KeptPlan {
    len: usize,
    seq: usize,
    path: Vec<Action>,
}

impl PartialEq for KeptPlan {
    fn eq(&self, other: &Self) -> bool {
        (self.len, self.seq) == (other.len, other.seq)
    }
}

impl Eq for KeptPlan {}

impl PartialOrd for KeptPlan {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for KeptPlan {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.len, self.seq).cmp(&(other.len, other.seq))
    }
}

/// Plans stored during enumeration. With `max_plans`, keeps the shortest ones, and
/// among equal lengths the earliest found: a new plan evicts the longest (latest)
/// kept plan only if strictly shorter.
struct PlanStore {
    heap: BinaryHeap<KeptPlan>,
    max_plans: Option<usize>,
    keep_only_shortest: bool,
}

impl PlanStore {
    fn offer(&mut self, path: Vec<Action>, seq: usize) {
        let len = path.len();
        if self.keep_only_shortest {
            match self.heap.peek().map(|p| p.len) {
                Some(l) if len > l => return,
                Some(l) if len < l => self.heap.clear(),
                _ => {}
            }
        }
        let plan = KeptPlan { len, seq, path };
        match self.max_plans {
            Some(0) => {}
            Some(k) if self.heap.len() >= k => {
                if self.heap.peek().is_some_and(|top| len < top.len) {
                    self.heap.pop();
                    self.heap.push(plan);
                }
            }
            _ => self.heap.push(plan),
        }
    }

    fn into_plans(self) -> Vec<Vec<Action>> {
        self.heap
            .into_sorted_vec()
            .into_iter()
            .map(|p| p.path)
            .collect()
    }
}

/// The dedup store of an enumeration that keeps every state, so distinct paths
/// to equal states are all enumerated.
struct NoDedup;

impl<P> DedupStore<P> for NoDedup {
    fn insert_new(&mut self, _: &P) -> bool {
        true
    }
}

/// Plan enumeration (port of `rust_anytime`): records every goal path with at most
/// `bound` events (first plan's length if `max_len` is inf) and keeps expanding.
///
/// `dedup` prunes visited states as in `rust_anytime`: under `DedupPolicy::All`
/// (a classical problem, or `weak_equality`) it is the store of the oneshot
/// search, so up to the first plan this is that search; otherwise it is
/// `NoDedup`. A successor is recorded before the bound check, as `rust_anytime` did.
///
/// With `tighten_bound`, each shorter plan lowers `bound` to its length.
#[allow(clippy::too_many_arguments)]
fn enumerate_search<H, S, St, O, D>(
    ss: &S,
    heuristic: &H,
    timeout: Option<f32>,
    max_len: f64,
    keep_only_shortest: bool,
    max_plans: Option<usize>,
    tighten_bound: bool,
    name: &str,
    strategy: &mut St,
    open: &mut O,
    dedup: &mut D,
) -> PyResult<EnumerateResult>
where
    H: HeuristicTrait,
    S: SearchSpaceTrait,
    St: SearchStrategy,
    O: OpenList<St::Item>,
    D: DedupStore<St::Payload>,
{
    let mut metrics = FxHashMap::with_hasher(FxBuildHasher);
    let mut store = PlanStore {
        heap: BinaryHeap::new(),
        max_plans,
        keep_only_shortest,
    };
    let start = Instant::now();
    let Some(init) = ss.initial_state(None)? else {
        metrics.insert("expanded_states", 0.to_string());
        return Ok((Vec::new(), metrics, false));
    };
    let init = <St::Payload as StatePayload>::wrap(init);
    // Seed the dedup store; return discarded, the root is never re-checked.
    dedup.insert_new(&init);
    let init_h = match heuristic.eval(init.as_state(), ss)? {
        Some(v) => v,
        None => {
            metrics.insert("expanded_states", 0.to_string());
            return Ok((Vec::new(), metrics, false));
        }
    };
    open.push_item(strategy.root(init, init_h)?);

    let mut bound = max_len;
    let mut plans_found: usize = 0;
    let mut expanded_states: usize = 0;
    let mut generated_states: usize = 1;
    let mut timed_out = false;
    while let Some(current) = open.pop_item() {
        if let Some(t) = timeout {
            if start.elapsed().as_secs_f32() > t {
                timed_out = true;
                break;
            }
        }
        let state = St::state_of(&current).as_state();
        // Queued before the bound was lowered.
        if tighten_bound && state.g > bound {
            continue;
        }
        expanded_states += 1;
        if ss.goal_reached(state, None)? {
            let path = extract_path(state);
            if (path.len() as f64) <= bound {
                if bound.is_infinite() {
                    bound = path.len() as f64;
                    metrics.insert("first_plan_length", path.len().to_string());
                } else if tighten_bound {
                    bound = path.len() as f64;
                }
                // The store itself never changes the search.
                store.offer(path, plans_found);
                plans_found += 1;
            }
        }

        let successors_iter = ss
            .get_successor_states_iter(state)
            .filter_map(|rs| match rs {
                Ok(s) => {
                    let s = <St::Payload as StatePayload>::wrap(s);
                    let keep = dedup.insert_new(&s);
                    (keep && s.as_state().g <= bound).then_some(Ok(s))
                }
                Err(e) => Some(Err(e)),
            });

        strategy.begin_expansion();

        for rs in <St::Payload as StatePayload>::eval_gen(heuristic, successors_iter, ss)? {
            let (s, h) = rs?;
            if let Some(v) = h {
                let item = strategy.child(&current, s, v, generated_states)?;
                open.push_item(item);
            }
            generated_states += 1;
        }
    }
    let plans = store.into_plans();
    info!(
        "{}: {} plans found, {} kept, expanded={} timed_out={}",
        name,
        plans_found,
        plans.len(),
        expanded_states,
        timed_out
    );
    metrics.insert("expanded_states", expanded_states.to_string());
    metrics.insert("generated_states", generated_states.to_string());
    metrics.insert("plans_found", plans_found.to_string());
    Ok((plans, metrics, timed_out))
}

/// Weighted-A* plan enumeration (see `enumerate_search`); `memory_bounded`
/// selects the bounded open list and Bloom dedup of `wastar_search_memory_bounded`,
/// otherwise the open list and dedup of `wastar_search`. With `memory_bounded`,
/// `bloom_dedup = false` swaps the Bloom filter for the exact `VisitedStates`
/// (no false positives, memory unbounded).
#[allow(clippy::too_many_arguments)]
pub fn wastar_search_enumerate<H: HeuristicTrait, S: SearchSpaceTrait>(
    ss: &S,
    heuristic: &H,
    weight: f64,
    max_len: f64,
    timeout: Option<f32>,
    memory_bounded: bool,
    keep_only_shortest: bool,
    max_plans: Option<usize>,
    tighten_bound: bool,
    weak_equality: bool,
    bloom_dedup: bool,
) -> PyResult<EnumerateResult> {
    // `rust_anytime` dedups exactly where the oneshot policy dedups every state.
    let dedup_all = DedupPolicy::new(ss, weak_equality) == DedupPolicy::All;
    info!(
        "wastar_search_enumerate: weight={} max_len={} timeout={:?} memory_bounded={} dedup={} bloom_dedup={} tighten_bound={}",
        weight, max_len, timeout, memory_bounded, dedup_all, bloom_dedup, tighten_bound
    );
    const NAME: &str = "wastar_search_enumerate";
    if memory_bounded {
        let mut strategy = WAStarStrategy::<State>::new(weight);
        let mut open: BoundedPriorityQueue<PrioritizedItem<State>> =
            BoundedPriorityQueue::with_bound(QUEUE_BOUND);
        if dedup_all && bloom_dedup {
            let mut dedup = BloomDedup::new(ss, weak_equality);
            enumerate_search(
                ss,
                heuristic,
                timeout,
                max_len,
                keep_only_shortest,
                max_plans,
                tighten_bound,
                NAME,
                &mut strategy,
                &mut open,
                &mut dedup,
            )
        } else if dedup_all {
            let mut dedup = VisitedStates::new(ss, weak_equality);
            enumerate_search(
                ss,
                heuristic,
                timeout,
                max_len,
                keep_only_shortest,
                max_plans,
                tighten_bound,
                NAME,
                &mut strategy,
                &mut open,
                &mut dedup,
            )
        } else {
            enumerate_search(
                ss,
                heuristic,
                timeout,
                max_len,
                keep_only_shortest,
                max_plans,
                tighten_bound,
                NAME,
                &mut strategy,
                &mut open,
                &mut NoDedup,
            )
        }
    } else {
        let mut strategy = WAStarStrategy::<Rc<State>>::new(weight);
        let mut open: BinaryHeap<PrioritizedItem<Rc<State>>> = BinaryHeap::new();
        if dedup_all {
            let mut dedup = VisitedStates::new(ss, weak_equality);
            enumerate_search(
                ss,
                heuristic,
                timeout,
                max_len,
                keep_only_shortest,
                max_plans,
                tighten_bound,
                NAME,
                &mut strategy,
                &mut open,
                &mut dedup,
            )
        } else {
            enumerate_search(
                ss,
                heuristic,
                timeout,
                max_len,
                keep_only_shortest,
                max_plans,
                tighten_bound,
                NAME,
                &mut strategy,
                &mut open,
                &mut NoDedup,
            )
        }
    }
}

/// Strategy for `novbfs_search`: numeric-novelty scoring via `NumericNovelty`,
/// plus the `prefer_higher_g` cost-tie-break sign flip.
struct NovBFSStrategy<'a, P> {
    novelty: &'a mut NumericNovelty,
    prefer_higher_g: bool,
    _payload: PhantomData<P>,
}

impl<'a, P> NovBFSStrategy<'a, P> {
    fn new(novelty: &'a mut NumericNovelty, prefer_higher_g: bool) -> Self {
        Self {
            novelty,
            prefer_higher_g,
            _payload: PhantomData,
        }
    }

    fn g_key(&self, g: f64) -> f64 {
        if self.prefer_higher_g {
            -g
        } else {
            g
        }
    }
}

impl<P: StatePayload> SearchStrategy for NovBFSStrategy<'_, P> {
    type Payload = P;
    type Item = NovBFSItem<P>;

    fn state_of(item: &Self::Item) -> &P {
        &item.state
    }

    fn root(&mut self, s: P, h: f64) -> PyResult<Self::Item> {
        let partition = self.novelty.start(h)?;
        // Seeds the tables (return discarded); the root's *stored* novelty
        // is hard-coded to 1 below regardless.
        self.novelty.eval(s.as_state(), partition, None, None)?;
        let g_key = self.g_key(s.as_state().g);
        Ok(NovBFSItem {
            novelty: 1,
            h,
            g_key,
            idx: 0,
            state: s,
            partition,
        })
    }

    fn begin_expansion(&mut self) {
        self.novelty.begin_expansion();
    }

    fn child(&mut self, parent: &Self::Item, s: P, h: f64, idx: usize) -> PyResult<Self::Item> {
        let partition = self.novelty.partition_of(h)?;
        let novelty = self.novelty.eval(
            s.as_state(),
            partition,
            Some(parent.state.as_state()),
            Some(parent.partition),
        )?;
        let g_key = self.g_key(s.as_state().g);
        Ok(NovBFSItem {
            novelty,
            h,
            g_key,
            idx,
            state: s,
            partition,
        })
    }
}

/// A single open list ordered lexicographically on
/// `(novelty, h, ±g, todo_len)` -- numeric novelty first, the heuristic
/// value `h` only as a tie-breaker, plan cost `g` next, and the count of durative actions
/// in flight (fewer first) as a final tie-break before insertion order --
/// see `NovBFSItem`. That last key is a no-op on classical
/// problems, where `State::todo` is always empty.
/// `prefer_higher_g=true` is `novbfs_hg` (cost-*maximizing* final
/// tie-break, to dive into longer committed plans and find *a* solution
/// fast); `prefer_higher_g=false` is `novbfs_lg` (cost-*minimizing*).
/// `heuristic` is any heuristic: its raw value both picks the novelty
/// partition (`floor(h)`) and breaks ties after novelty. It must never
/// return a negative value (see `NumericNovelty::partition_of`).
///
/// `novelty` must not have had `start()` called yet -- this function calls
/// it once, on the initial state, and expects a fresh instance per search
/// call (including per anytime cold-restart iteration, which tamerlite
/// already implements generically at the Python `engine.py` level, so no
/// restart logic needs to live here).
///
/// Dedup is the standard tamerlite "generate-once" strategy shared with
/// every other search here (`WeakEqState`/`visited_states`, closed at
/// generation time), not g-based reopening: a state re-reached later via a
/// strictly cheaper path is simply dropped rather than re-queued and
/// re-scored against the novelty tables.
#[allow(clippy::too_many_arguments)]
pub fn novbfs_search<H: HeuristicTrait, S: SearchSpaceTrait>(
    ss: &S,
    heuristic: &H,
    novelty: &mut NumericNovelty,
    prefer_higher_g: bool,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<SearchResult> {
    info!(
        "novbfs_search: prefer_higher_g={} timeout={:?} early_termination={} weak_equality={}",
        prefer_higher_g, timeout, early_termination, weak_equality
    );
    let mut strategy = NovBFSStrategy::<Rc<State>>::new(novelty, prefer_higher_g);
    let mut open: BinaryHeap<NovBFSItem<Rc<State>>> = BinaryHeap::new();
    let mut dedup = VisitedStates::new(ss, weak_equality);
    priority_search(
        ss,
        heuristic,
        timeout,
        max_expanded_states,
        early_termination,
        "novbfs_search",
        &mut strategy,
        &mut open,
        &mut dedup,
    )
}

/// Memory-bounded variant of `novbfs_search`: same open-list order and
/// `novelty` preconditions, but the open list is a `BoundedPriorityQueue`
/// (capacity `QUEUE_BOUND`, evicting the worst item once full) and dedup is
/// a `BloomDedup`. Both make the search incomplete -- an evicted state is
/// never regenerated, and a Bloom false positive drops a genuinely new one.
/// While the bound is never hit and no false positive occurs, it expands
/// exactly the same states as `novbfs_search`.
#[allow(clippy::too_many_arguments)]
pub fn novbfs_search_memory_bounded<H: HeuristicTrait, S: SearchSpaceTrait>(
    ss: &S,
    heuristic: &H,
    novelty: &mut NumericNovelty,
    prefer_higher_g: bool,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<SearchResult> {
    info!(
        "novbfs_search_memory_bounded: prefer_higher_g={} timeout={:?} early_termination={} weak_equality={}",
        prefer_higher_g, timeout, early_termination, weak_equality
    );
    let mut strategy = NovBFSStrategy::<State>::new(novelty, prefer_higher_g);
    let mut open: BoundedPriorityQueue<NovBFSItem<State>> =
        BoundedPriorityQueue::with_bound(QUEUE_BOUND);
    let mut dedup = BloomDedup::new(ss, weak_equality);
    priority_search(
        ss,
        heuristic,
        timeout,
        max_expanded_states,
        early_termination,
        "novbfs_search_memory_bounded",
        &mut strategy,
        &mut open,
        &mut dedup,
    )
}
