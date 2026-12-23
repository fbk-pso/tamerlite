# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Quick orientation

TamerLite is a heuristic search-based temporal planner ([README.md](README.md)). It ships **two PyPI wheels** that are released in lockstep at the same `X.Y.Z`:

- `tamerlite` — pure-Python wrapper (hatchling), source under `src/tamerlite/`.
- `rustamer` — PyO3 wheel (maturin) providing a Rust acceleration backend; source under `crates/rustamer/`. Depends on the internal Rust crate `crates/rustamer-base/`.

At runtime [src/tamerlite/core/__init__.py](src/tamerlite/core/__init__.py) tries `import rustamer`; on `ImportError` or if `DISABLE_RUSTAMER=true` it falls back to the pure-Python implementations in `src/tamerlite/core/`. **The fallback is load-bearing and tested**: parametrized tests in [tests/test_engine.py](tests/test_engine.py) exercise both code paths.

## Implementation guidance

- Favor efficient implementations: prefer precomputed lookups/O(1) structures over per-call
  scans on hot paths (e.g. state expansion, expression evaluation). Concrete precedent:
  `Converter`'s `int -> up.model.Object` reverse list, built once in `Encoder`, instead of
  `Problem.object(name)`'s linear scan per call.
- The Rust core (`crates/rustamer-base`) can safely assume it runs single-core,
  single-thread: search never spawns threads or releases the GIL (no
  `Python::detach`/`allow_threads` anywhere in the crate). Prefer `RefCell` +
  `thread_local!` over `Mutex`/`RwLock` for module-level mutable state -- a plain
  `static` requires its type to be `Sync`, which `RefCell` isn't, so `thread_local!`
  is what makes that legal without `unsafe`. Concrete precedent: `interpreted_functions.rs`'s
  `INTERPRETED_FUNCTIONS`/`IF_IDS_BY_PTR` interpreted-function callable registry, and its
  `IF_RESULTS` result cache (and `utils.rs`'s `FRACTION_TYPE` type cache) alongside it. If
  this assumption ever changes (e.g. parallel search), anything built on `thread_local!`
  would need revisiting -- it fails silently (each thread gets its own empty state)
  rather than refusing to compile.
- When a `thread_local!`-cached value is a callback into arbitrary Python (e.g.
  `IF_RESULTS` memoizing an interpreted-function call), never hold the `RefCell` borrow
  across the Python call itself. The callable can re-enter Rust (e.g. by calling
  `evaluate`/`simplify` on an expression that itself contains an interpreted-function
  call), and even argument marshalling can trigger arbitrary Python (allocating a
  `PyExpressionNode` can run a GC pass, which can run `__del__`). A borrow held across
  either panics with "already borrowed" the moment that happens. The same hazard applies
  in principle to *dropping* a cached `Py<PyAny>`, not just calling it (dropping can run
  `__del__` too) -- `clear_interpreted_function_cache` (`interpreted_functions.rs`) does drop every
  registered callable while holding `INTERPRETED_FUNCTIONS`'s borrow, and is documented
  there as assuming no registered callable's closure (nor anything it captures) defines a
  finalizer that re-enters this module. Not enforced by this crate.
- `INTERPRETED_FUNCTIONS`' `func_id`s are recycled, not monotonic: `clear_interpreted_function_cache`
  empties the registry back to nothing, and the next registration starts again from index
  0. Pointer dedup (`register_interpreted_function` keying on `Py::as_ptr`) is what makes
  that safe *within* one epoch (a still-registered pointer can't be recycled to a
  different callable, since the registry's strong ref keeps it alive), but a `func_id`
  from a *previous* epoch, if evaluated after the clear, resolves against whatever the new
  epoch registered under that same number -- silently, for an in-range id (only an
  out-of-range one raises, via `get_interpreted_function`'s `PyRuntimeError`). The correctness
  invariant this crate depends on is therefore enforced entirely on the Python side:
  `tamerlite.converter.interpreted_function_scope` reference-counts every solve currently
  in flight (anytime generators for their whole suspended lifetime, not just while
  executing, plus oneshot solves) and only calls `clear_interpreted_function_cache` when
  that count returns to zero -- i.e. when nothing still running could hold a stale
  `func_id`. Do not add a new call site for `clear_interpreted_function_cache` (or a new
  path that registers interpreted functions) without routing it through that scope.

## Repository layout

```
/
├── pyproject.toml         # tamerlite (hatchling); uv project root + workspace config
├── Cargo.toml             # Cargo workspace root; inherited package/version by members
├── Cargo.lock             # committed for reproducible Rust builds
├── uv.lock                # committed; pins all Python deps incl. unified-planning git rev
├── src/tamerlite/         # Python package (PEP-660 src layout)
├── crates/
│   ├── rustamer/          # PyO3 wheel (maturin); pyproject.toml + Cargo.toml
│   └── rustamer-base/     # core Rust crate (no Python wheel)
├── tests/                 # pytest suite, regression baselines, PDDL fixtures
├── ci/                    # Python helper scripts used by CI
│   ├── check_versions.py  # version-equality guard
│   └── stamp_dev_version.py  # dev-version stamper for main builds
├── justfile               # task runner — single source of truth for dev + CI commands
├── .pre-commit-config.yaml
└── .github/workflows/
    ├── test.yml           # reusable: lint + test matrix
    ├── ci-pr.yml          # PR trigger
    └── build-and-release.yml  # main + tag trigger; builds, publishes, releases
```

## Setup

```bash
uv sync --all-extras       # creates .venv, builds rustamer workspace member, installs dev deps
uv run pre-commit install  # one-time
```

`uv` is required. `just` is the task runner — install via `uv tool install rust-just` or your package manager.

### Known gotcha: `uv`'s own cache can serve a stale `rustamer` wheel

`rustamer` is a `uv` workspace member with `source = { editable = ... }` in `uv.lock`. Plain `uv run`/`uv sync` (no `--no-sync`) silently re-syncs the environment first and, when it decides the editable `rustamer` package needs rebuilding, builds it through **its own** PEP 517 path — not `maturin develop`. That path has been observed to serve a wheel from `uv`'s persistent build cache (`~/.cache/uv/archive-v0/...`) that predates the current Rust source, instead of rebuilding fresh. The symptom is a confusing runtime `TypeError`/`AttributeError` from a `rustamer`-exported function that looks like a genuine Rust bug but disappears on a from-scratch build — e.g. a PyO3 argument-extraction error mentioning an old parameter name/type that no longer exists in the current source (concretely hit after the `10ce304` refactor: `make_object_node(oid: usize)` calls raised `TypeError: 'int' object is not an instance of 'str', while processing 'name'`, because the cached wheel still had the pre-refactor `make_object_node(name: String)`).

Every dev-loop recipe (`test`, `lint`, `format`, `typecheck`, `precommit`, `check-installed-versions`) therefore passes `--no-sync`, so anything invoked through `just` leaves a `just build-rust` build alone. **`just install` is the single syncing entry point** — run it after changing dependencies, then `just build-rust`. The trap is still live for bare `uv run ...` typed by hand.

**Before concluding there's a Rust logic bug**, rule this out:
1. Rebuild explicitly with `just build-rust` (`maturin develop --release`) and retest — this bypasses `uv`'s own build path entirely.
2. If the bug persists after that but reappears whenever a bare `uv run`/`uv sync` executes, purge the cache: `uv cache clean rustamer` (or `uv cache clean` for everything) and rebuild.
3. Prefer `uv run --no-sync ...` for ad hoc commands during Rust dev iteration, right after `just build-rust`, to avoid uv silently reinstalling over your local build.
4. Symptoms are not limited to import/signature errors: a stale wheel can also produce *plausible but wrong results* on only one backend. A test that passes under `DISABLE_RUSTAMER=true` and fails without it — or vice versa — after you have edited `crates/` is a stale-wheel signal, not necessarily a real backend divergence.

## Common tasks (all via `just`)

| Recipe | What it does |
|---|---|
| `just install` | `uv sync --all-extras` + `just build-rust` — **the only recipe that syncs** |
| `just build-rust` | `maturin develop` — rebuild rustamer in-place into the venv (dev iteration) |
| `just up-checkout` | Clone or re-pin `./up-checkout` to the `unified-planning` commit `uv.lock` resolves |
| `just build` | Produce both `tamerlite` and `rustamer` wheels + sdists into `./dist/` |
| `just build-python` | Only the `tamerlite` wheel (used by CI's `tamerlite` publish job) |
| `just build-rust-wheel` | Only the `rustamer` wheel + sdist for current interpreter |
| `just test` | `uv run --no-sync pytest tests/ -n auto` — runs in parallel via pytest-xdist; set `PYTHONPATH=up-checkout/up_test_cases` if you need the UP fixtures |
| `just lint` | Ruff (check + format --check) + cargo fmt --check + cargo clippy (informational, -W warnings) |
| `just format` | Ruff format + ruff --fix + cargo fmt --all |
| `just typecheck` | `uv run mypy` (config in `pyproject.toml`, scope `src/tamerlite` + `tests`) |
| `just precommit` | `pre-commit run --all-files --show-diff-on-failure` — same as CI's `lint` job |
| `just check-versions` | Verify pyproject + Cargo agree on base `X.Y.Z` |
| `just bump VERSION` | Update version in pyproject + Cargo + rustamer pin; refresh `uv.lock` |
| `just clean` | Remove build/dist/target/cache dirs |

## Running the test suite (with UP fixtures)

Most tests need `unified-planning`'s `up_test_cases/` directory. `uv sync` installs `unified-planning` from a pinned git commit; the test fixtures live in the same repo and must be cloned and **checked out to the locked commit** (CI does this automatically in [test.yml](.github/workflows/test.yml)):

```bash
just up-checkout          # clones, or re-pins an existing checkout, to the locked commit
PYTHONPATH=up-checkout/up_test_cases just test
```

Re-run `just up-checkout` whenever `uv.lock` changes — an existing checkout does **not** move on its own. Mismatched commits cause `NameError` collection failures from newer TAMP fixtures referencing symbols absent in the installed UP version, and can also make otherwise-healthy regression tests (e.g. `test_heuristic_values`) fail with diffs that have nothing to do with your change.

### Cap memory when running tests

The full suite (and some individual heavy cases -- unbounded `timeout=None` searches, `-n auto` parallelism multiplying peak RSS across workers) can exhaust host RAM and take down the whole environment. Always run pytest under `runlim` with a memory cap, e.g.:

```bash
runlim --space-limit=4096 uv run --no-sync pytest tests/ -n auto
```

`runlim` does **not** accept a `--` separator before the wrapped command (`runlim: invalid option '--'`) -- pass the command directly after the options.

Adjust `--space-limit` (MB) down for a single test file/case, and prefer targeting specific tests (`-k`) over the full suite when iterating. `runlim` also accepts `--time-limit=<seconds>` (`-t`) if a run risks hanging instead of just ballooning memory.

**Known flakiness**: in some sandboxed dev-container setups, `runlim`'s own `execvp` of `uv` intermittently fails (`[runlim] status: execvp failed`, exits immediately with no child spawned) for no apparent reason tied to the command's arguments -- the identical invocation can fail several times in a row and then succeed. This is unrelated to the wrapped command itself (a bare, unwrapped run of the same command is reliable). If you hit this, retry the same `runlim` invocation a few times (a short sleep between attempts helps) rather than assuming the test setup is broken.

## Architecture

### Python/Rust dual implementation ([src/tamerlite/core/](src/tamerlite/core/))

[src/tamerlite/core/__init__.py](src/tamerlite/core/__init__.py) is the dispatch point. The exposed interface is identical between backends:

- **Search algorithms**: `wastar_search`, `astar_search`, `gbfs_search`, `bfs_search`, `dfs_search`, `ehc_search`, `multiqueue_search`, `novbfs_search` (and `*_memory_bounded` variants of `wastar_search`, `astar_search`, `gbfs_search` and `novbfs_search`).
- **Heuristics**: `HFF`, `HAdd`, `HMax`, `HMaxExplicit`, `CustomHeuristic`.
- **Data structures**: `SearchSpace`, `State`, `Action`, `Event`, `Effect`, `Timing`, `Expression`, `NumericNovelty`.
- **Id types**: `Fluent`, `Object`, `Action` (see below).

**The three id types are swapped per backend, and their `__hash__` is written
out by hand on both sides on purpose.** A fluent id, an object id and an action
index used to be bare `int`s, mutually substitutable and indistinguishable to a
reader and to mypy alike -- a `dict[int, set[int]]` in `Encoder` could be
action-to-fluents or fluent-to-actions with nothing in the type to say which.
`Fluent`/`Object`/`Action` are frozen dataclasses in
[src/tamerlite/core/search_space.py](src/tamerlite/core/search_space.py) and
`#[pyclass]`es in
[crates/rustamer-base/src/structures.rs](crates/rustamer-base/src/structures.rs);
`core/__init__.py` binds each name to whichever backend is live, so unlike
`FluentDomain` (shared, backend-agnostic data) these follow `IfReturnType`'s
per-backend-swap pattern and the two classes never coexist.

Two invariants hold them together, and both fail silently if broken:

- **`__hash__` must be the bare index on both sides.** `#[pyclass(hash)]`
  derives `__hash__` from `DefaultHasher` (SipHash) over the Rust `Hash` impl,
  which would not match the Python dataclass -- and then a `set[Fluent]` built
  on the Python side of `Encoder` would iterate in a *different order*
  depending on which backend is live. (Only `set`/`frozenset` are exposed:
  `dict` iteration is insertion-ordered, not hash-ordered.) Nothing reads such a
  set in an order-sensitive way today -- the fixpoints in
  `_compute_relevant_fluents`/`_compute_relevant_actions` are closures -- which
  is exactly why this is dangerous: `check_metrics_equality` would stay green
  while the two cores drifted. So the Rust side declares `eq, ord` but *not*
  `hash`, and writes `fn __hash__(&self) -> u64 { self.idx as u64 }` explicitly.
  The hand-written method is mandatory, not an optimization: `eq` without `hash`
  and without it leaves `object`'s identity hash in the slot, i.e. equal values
  hashing differently.
- **`ord` on the pyclass and `order=True` on the dataclass must stay aligned.**
  mypy resolves these names to the *Python* classes (via `core/__init__.pyi`),
  so a missing `ord` lets `sorted(fluents)` type-check and raise only under the
  Rust backend.

`tests/test_engine.py::test_id_types_hash_and_order_agree_across_backends` pins
both, per type, on both backends.

**Known cost.** Wrapping the ids costs the pure-Python core roughly 5% against
bare `int`s, and it is a deliberate trade for the runtime enforcement the
`#[pyclass]` gives at the PyO3 boundary (a bare `int` handed to
`make_fluent_node` raises `TypeError` there). The cost is *not* allocation --
hoisting the per-evaluation `FluentNode` construction was measured and recovers
~1% of it. It was hashing: the keys of `DeleteRelaxationHeuristic`'s
per-evaluation cost table were `Expression` tuples containing
`FluentNode`/`ObjectNode`, so `hash()` on them recursed into a Python-level
`__hash__` instead of `int`'s C slot -- 3.85M calls on a mid-size logistics
instance, 0.268s of cumulative time against 0.444s. That table is now indexed
by dense condition ids interned once at construction (see the Dijkstra
fix-point below), which moves those hashes out of evaluation; the 5% figure
predates that change and has not been re-measured. Before optimizing anything
here, profile first.

**`novbfs_search`/`NumericNovelty`** (partitioned numeric-novelty search,
`search="novbfs_hg"`/`"novbfs_lg"`) is mirrored between
[novelty.py](src/tamerlite/core/novelty.py)/[search.py](src/tamerlite/core/search.py)
and [novelty.rs](crates/rustamer-base/src/novelty.rs)/[search.rs](crates/rustamer-base/src/search.rs),
same invariant as the object-equality rewrite below: the returned novelty
class and hence `expanded_states`/`goal_depth` must agree exactly
(`tests/test_novbfs.py::test_novbfs_cross_backend_parity`, plus
`test_novbfs_metrics_regression`'s pinned YAMLs, run on both backends).
novbfs takes its heuristic like `wastar` does (`TamerLite._get_search`:
the configured `heuristic`, default `hff`, or a custom callable), and uses
its raw value both as the novelty partition (`floor(h)`) and as the
tie-break after novelty; `weight` is ignored with a warning. The heuristic
must never return a negative value (`NumericNovelty.partition_of` raises `ValueError`, on both backends, since a custom heuristic may return one).
Unlike most of this file's cross-backend invariants, the two cores' internal
leaf **numbering** does *not* need to match -- `novelty.rs`'s module
docstring works through why the algorithm's outcome is invariant to leaf-id
permutation. Both cores additionally cache a parent state's own features
(satisfied? how close?) once per *expansion* rather than recomputing per
child -- `NumericNovelty.begin_expansion()`, called once per popped state
before scoring its successors; a state's own `eval()` call still runs once
per generated child, in generation order, matching every other search's
dedup/heuristic-evaluation contract. `NumericNovelty` classifies an `"=="`
subgoal as numeric-vs-object the same way the heuristics below do --
statically, from `FluentDomain`, via the same
`search_space.is_object_typed_operand`/`is_object_typed` (below) rather than
a second, runtime-probe-based classifier.

Rust implementation lives in [crates/rustamer-base/src/](crates/rustamer-base/src/) (core library) and [crates/rustamer/src/](crates/rustamer/src/) (PyO3 bindings).

**`wastar_search`, `wastar_search_memory_bounded`, `novbfs_search` and
`novbfs_search_memory_bounded` share one priority-search driver per core** -- `_priority_search` (`search.py`) /
`priority_search` (`search.rs`) -- rather than four hand-mirrored copies of
the same loop. Named generically rather than "best-first": `wastar_search`
(parameterized by `weight`) already generalizes classical best-first
search/GBFS (`weight=1`) and A* (`weight=0.5`), and `novbfs_search`'s
priority isn't a best-first evaluation function at all, so "best-first"
would misname the thing the driver is meant to generalize over. Each of the
four is a thin wrapper supplying the open list, the dedup store, and
open-list-item construction (plus, for the two novbfs variants, the
`NumericNovelty.begin_expansion` hook); the Rust side expresses this via
small traits (`StatePayload`/`OpenList`/`DedupStore`/`SearchStrategy`), the
idiom `multiqueue.rs`'s `MQSwitchPolicy` already uses. This makes the
cross-backend parity invariant above structural rather than something each
edit has to re-preserve by hand across eight copies -- but two pre-existing,
deliberately-*un*unified quirks are worth knowing before touching the driver:
an `early_termination` successor's goal check sits *before* dedup in Python
and *after* dedup+heuristic-eval in Rust (a pre-existing cross-language
divergence, consistent across all four searches in each language); and
`ehc_search`/`multiqueue_search` are excluded on purpose (`ehc` closes at
*expansion* time and restarts on improvement; multiqueue has its own queue
type and switch-policy abstraction) -- don't fold either into the shared
driver.

**`"=="` covers both numeric and object equality; classification comes from
`FluentDomain`, not from the operands' shape and not from a type name.** UP's
`EQUALS` covers both numeric equality and user-type (object) equality, and both
compile down to the same `"=="` / `ExpressionNode::Equals` node -- there is no
separate operator kind for the two. `DeleteRelaxationHeuristic._is_numeric_leaf_expression`
(`src/tamerlite/core/heuristics.py`) / `is_numeric_leaf_expression`
(`crates/rustamer-base/src/heuristics.rs`) therefore decide per-operand, via
`search_space.is_object_typed_operand`/`is_object_typed`: an operand is
object-typed if it's a literal object, or a fluent whose `FluentDomain` is
the object variant. `is_object_typed_operand` (`src/tamerlite/core/search_space.py`)
is a free function, not a method on `DeleteRelaxationHeuristic` -- it's shared
verbatim with `NumericNovelty` (`src/tamerlite/core/novelty.py`, see above),
which is also why it additionally classifies an interpreted-function operand
(from its declared `return_type`), a case `DeleteRelaxationHeuristic` never
reaches (`_simplify_leaf` bails out on `has_interpreted_function` first).
`is_object_typed` (`crates/rustamer-base/src/heuristics.rs`) is `pub(crate)`
for the identical reason: `novelty.rs` reuses it verbatim, including its own
`InterpretedFunction` arm that `is_numeric_leaf_expression` never exercises.
This replaced an earlier version that only checked for a literal `ObjectNode`
operand -- a fluent compared to *another* fluent of the same object type
(`loc_a == loc_b`) has no such literal, so it was misclassified as numeric,
rewritten into `<=`/`<` pairs, and crashed both backends.

**Why `FluentDomain` and not the type name.** The heuristics used to receive a
`fluent_types: list[str]` plus an `objects: dict[str, list[int]]` keyed by type
name, and re-derive from the name both the fluent's kind and its object domain.
That is not decidable: `Encoder` put builtin type names (`"bool"`/`"int"`/`"real"`)
and user-type names in one string namespace, and `UserType("int")` is legal in
UP. An intermediate fix that classified by name got a *numeric* `n1 == n2` leaf
wrong in exactly that case -- expanding it over the user type's objects and
reporting a solvable problem `UNSOLVABLE` -- while the other core's spelling of
the same predicate got it right, so the backends also disagreed. The same
ambiguity corrupted the effect encoding (an object-valued effect on such a
fluent took the numeric branch). `FluentDomain`
(`src/tamerlite/core/search_space.py`, mirrored as `enum FluentDomain` in
`crates/rustamer-base/src/heuristics.rs`) carries the kind and, for object
fluents, the domain itself; `Encoder.__init__` builds it where it still holds
the UP `Type`, and the name never leaves the encoder. Both cores then resolve a
fluent through one oracle -- `_object_domain`/`object_domain` -- which is also
what the rewrites below use, so "is it object-typed?" and "what does it range
over?" cannot disagree. The four heuristic constructors take `fluent_domains`
in place of the old pair, across the PyO3 boundary too (extracted via
`extract_fluent_domains` in `crates/rustamer-base/src/heuristics.rs`, where
the numeric variants carry their type's bounds as `NumericBounds`;
`FluentKind`'s member *values* are the wire tag and must match the Rust
discriminants). Unlike `IfReturnType`,
`FluentKind` is never swapped in for a Rust-native type: `FluentDomain` is
shared, backend-agnostic data (`Encoder` builds it once and hands it to
whichever backend is active), and its own `kind`-identity checks
(`__post_init__`, `_object_domain`) always compare against
`search_space.py`'s own `FluentKind` -- a per-backend swap would make those
checks fail for any `FluentDomain` the Rust backend's data reaches, since a
swapped-in Rust value would never be identical to that module's own enum
member. Each core extends the list with a
`Bool` domain per bookkeeping fluent it allocates, so the lookup is total and
no caller needs to know where the real fluents end.

The delete relaxation's cost table only ever holds `fluent == object` facts
(seeded from the state and from operator effects), so a fluent-vs-fluent
object equality has nothing to match once it's correctly classified as
non-numeric -- it must be expanded before it can reach the cost table, exactly,
in both polarities:

- `fluent1 == fluent2` into `OR` over `o` in the intersection of both
  fluents' domains of `(fluent1 == o AND fluent2 == o)`.
- `not(fluent1 == fluent2)` into `OR` over every ordered pair `(o1, o2)` with
  `o1 != o2`, one from each fluent's domain, of `(fluent1 == o1 AND fluent2 == o2)`.

(`_simplify_object_equality`/`simplify_object_equality` in the two
`heuristics.py`/`.rs` files, sibling to the pre-existing `fluent != object`
rewrite.) Domain iteration order (first fluent's domain outer, second's inner,
first fluent's atom before the second's in each conjunct) must match
**exactly** between the two cores -- `hff`'s relaxed-plan extraction breaks
ties in an `OR` by operand order, so a different order changes
`expanded_states`, which `check_metrics_equality` asserts identical between
backends.

**The delete-relaxation fix-point is a Dijkstra over operators, and the two
cores must agree on its values even where their pop orders differ.**
`DeleteRelaxationHeuristic` (both cores) interns every leaf condition read by an
operator or the goal into a dense cid at construction, initializes each cid's cost
from the state per evaluation, then pops operators (plus a goal
pseudo-operator) from a min-heap and expands them. The search stops when the
goal pseudo-operator pops, except for hmax when some simple numeric
condition has two or more numeric achievers (`drain_heap`): there the
numeric-condition cost (`rep * cost` + the cheapest precondition cost among
achievers expanded so far) can undercut the operator being expanded, so a
later pop can still lower the goal and the heap is drained -- and
`update_condition_cost` reopens an already-closed operator whose precondition
gets cheaper, so the drop reaches the goal through it
(`test_heuristic_values[HMaxNumericReopening]`). A single
achiever's cheapest precondition is its own, so its offer never undercuts it
(`test_hmax_single_numeric_achiever_does_not_drain`). Without such conditions
costs pop in non-decreasing order, each operator is expanded exactly once,
closed readers are skipped, and stopping early is exact. Reachability
analysis (`reachable_actions`) always drains but never reopens: it only reads
whether an operator's cost is finite, which its first expansion settles. A precondition without OR nodes is only recomputed once all its
distinct leaves are reached (`unreached` counter): before that its cost is
`inf`, so skipping the recomputation changes neither pushes nor values.
Unless `drain_heap`, the fix-point is monotone (no push below the last pop),
and the Rust core queues operators in a radix heap (`radix-heap` crate) keyed
on the cost's bits, which pops equal costs in arbitrary order while Python's
`heapq` pops them smallest id first. That is safe only because the values
don't depend on tie order: condition costs are the exact fix-point under any monotone order, and
hff's `reached_by` tie-break ("prefer the larger operator id") ends at the
same operator whatever order offers arrive in, since every condition the
relaxed plan uses costs at most `h` and all its achievers are expanded before
the goal pops. With `drain_heap` the numeric `min_achiever_pre_cost` does
depend on expansion order, so Rust keeps a binary heap there, ordered by the
total order `(cost, op)` (`QueuedOperator` packs it into one `u128` key) to pop
exactly like `heapq`. Either way, operator ids are construction order in both
cores (Rust `debug_assert!`s this), and hff's goal pseudo-operator is the goal
alone while hadd/hmax use `AND(goal, extra_goals)`. A cid's initial cost comes
only from an exact state-fact shape, numeric/interpreted-function evaluation,
or `state.todo`; anything else is reachable only through effects.

Because there's no separate node kind marking object equality, the shape
`fluent1 == fluent2` (or its negation) that `_simplify_object_equality` matches
would equally match a *numeric* fluent-vs-fluent equality. What prevents that:
`_simplify_leaf`/`simplify_leaf`'s dispatch tries the numeric rewrite first and
never falls through when it applies, so a numeric leaf never reaches the
object-equality rule -- this ordering is load-bearing, not an optimization.
The invariant is exercised by `problems_generator.get_problem_object_equality_fluents`
(both polarities, hierarchical types, an always-false sibling-type equality for
the empty-domain-intersection case) via `tests/test_engine.py`'s
cross-backend/cross-heuristic parametrization.

**`hff_repetitions` counts an action once per application it needs.** It is an
opt-in variant of hff (`HFF(..., count_repetitions=True)`); plain `hff`, the
default, counts each action of the relaxed plan once and skips those in progress.
The variant's relaxed plan holds each action once, with the most applications any single condition it achieves
takes (`(cond_cost[g] - op_cost[op]) / o.cost`, i.e. `_repetitions`/`repetitions`
for a simple numeric condition and 1 for anything else), and it adds up
`applications * events`. Plain hff is flat while a numeric condition is being
approached: it only drops when the condition becomes true.
It is still not hadd: an action several conditions need counts once, not once per
condition. The events left to an action in progress are counted separately, and
stand for one application of the operators still to fire (`event_index` at or past
the next event in `todo`), so one is subtracted for a condition such an operator
achieves. A condition achieved by an event that already fired (e.g. an `at start`
increase) needs all its applications anew: subtracting there too would make it
drop too far when a repeated durative action starts and rise again when it ends.
Pinned by `tests/test_engine.py::test_hff_repetitions_counts_applications`.

**The constant `True` never becomes a leaf of a `HeuristicExpression`.** The
delete relaxation's per-evaluation cost table only holds *facts* (current
literals, satisfied numeric/interpreted-function conditions, action-progress
flags, operator achievements), so a `True` leaf would cost `None`
("unreachable") -- which made a goal-less problem (goal `(True,)`) a dead end
for `hff`/`hadd`/`hmax`. `_convert_to_heuristic_expression`/
`convert_to_heuristic_expression` therefore map `True` to an empty `And` (cost
0). A `False` leaf stays a leaf: it is never in the table either, so it
already costs `None`, which is correct. This is construction-time only --
don't seed `(True,)` into `costs` per evaluation instead, that puts work on
the hot path. Pinned by
`tests/test_engine.py::test_heuristics_empty_goal`/`test_heuristics_constant_leaves`.

**An undefined expression makes its evaluated unit false, strictly.** An
expression is undefined in a state when evaluating it divides by zero
(including a `ZeroDivisionError` raised inside an interpreted function; any
other exception propagates). `evaluate`/`internal_evaluate` themselves still
raise. Every search and heuristic site instead goes through
`evaluate_defined`/`evaluate_condition` (`search_space.py`) /
`internal_evaluate_defined`/`evaluate_condition` (`expressions_utils.rs`),
which follow the PDDL 2.1 reading:
- an undefined action condition, whole-action condition or goal does not hold;
- an undefined effect or duration bound makes the action inapplicable, even when
  relevance analysis drops the effect's target: the effect survives as a definedness
  condition on its event (see "Relevance analysis" below);
- the timed action follows the same rule: an undefined timed goal does not
  hold and an undefined timed effect makes its timed event inapplicable. At
  time 0 that leaves no initial state, so no plan (both cores' `open_timed_action`).

"Strict" means the whole evaluated unit is undefined, not just the comparison
that divides: `not (10 / d <= 1)` with `d = 0` is false, not true. Postfix
evaluation computes every operand before `and`/`or` combine them, so a guard
such as `or(d == 0, 10 / d >= 2)` is false too when `d = 0`.

An undefined interpreted-function call is memoized as undefined, in
`IF_RESULTS` (`None`) and `Converter._if_cache` (`_UNDEFINED`), so it reaches
Python once per argument combination; any other error from it is never
cached.

The heuristics follow the same rule:
- hff/hadd/hmax give an undefined condition the "false" cost (1), never `inf`:
  its operands can change, so `inf` would report a false dead end.
- `HMaxExplicit` skips a relaxed value combination on which an expression is
  undefined: a real state holding it would make the condition false or the
  action inapplicable, so the skip loses no reachable value. It does not make
  the action inapplicable in the relaxation: conditions and effects are
  enumerated independently, so an effect undefined on every relaxed
  combination still lets the action's other effects apply. That only
  over-approximates reachability, so it never reports a false dead end.
- `NumericNovelty` treats an undefined leaf as unsatisfied with no distance:
  it is never progress, is never recorded, and is beaten by any defined
  distance.

The `build_plan` duration evaluations still raise, since an opened action's
duration was defined. Both cores must catch at exactly the same sites, or
`check_metrics_equality` fails. These rules are pinned by
`problems_generator.get_problem_division_by_zero`/`get_problem_temporal_division_by_zero`
(in `PROBLEMS` and `NOVBFS_PROBLEMS`), `get_problem_timed_division_by_zero`
(in `PROBLEMS`, and with `at_zero` in `test_timed_goals_unsatisfiable`) and
`tests/test_engine.py::test_undefined_goal_is_not_reached`. The
`TimedToSequential` path, which drops durations, is pinned by
`get_problem_compression_safe_division_by_zero` (in `PROBLEMS`, with and
without `interpreted`) and
`tests/test_engine.py::test_sequential_compile_keeps_duration_definedness`:
there an undefined duration is caught only by the precondition UP's
`TimedToSequential` adds, that the duration admits a positive value, which
is false where the duration is undefined. UP's own
`Simplifier` still raises/asserts when it folds a static fluent into a
constant `x / 0`, before TamerLite sees the expression.

### Problem encoding ([src/tamerlite/encoder.py](src/tamerlite/encoder.py))

`Encoder` bridges Unified Planning and TamerLite's internal search space:

1. Accepts a grounded UP `Problem` and a lifted one (for map-back).
2. Converts UP fluents/actions/conditions/effects into internal `Expression`/`Event`/`Action` via [src/tamerlite/converter.py](src/tamerlite/converter.py) (a `DagWalker` over UP expression trees).
3. Builds the internal `SearchSpace`.
4. Optional preprocessing: symmetry breaking, compression-safe action identification, relevance analysis via HMax reachability.

**Load-bearing invariant: every durative action owns an event at delay 0 from start.**
`SearchSpace._open_action` opens an action when its *first* event fires and evaluates the duration bounds against that state, so `events[0]` must sit exactly at the action's start. UP problems don't guarantee this — an action may only have `at end` conditions/effects, may start with an intermediate `start + delay` event, or (degenerately) may have no conditions and no effects at all and therefore no events. `Encoder._build_events` synthesizes a trivially-true, effect-less event at delay 0 whenever the action doesn't provide one; an action whose timings resolve *before* its own start is rejected outright. An empty condition interval -- both bounds from the start or both from the end, with `upper < lower` or equal bounds and an open side -- constrains no time point, so the condition holds vacuously and is dropped (unlike an empty timed-goal interval, which is rejected): `[t, t]` is a point condition, and an interval with one bound from each end is empty or not depending on the duration, so it isn't checked. Grounding already drops a condition on a static fluent, interval and all, so such a condition is never checked either.

Relatedly, `SearchSpace.__init__` records the duration expression's fluents in the **start event's read set**, so `MutexChecker` orders that event against whatever writes them. Without it, `build_plan` — which, unlike `_expand_event`, only adds ordering edges for mutex/precedence pairs — is free to reschedule the action away from the state its duration was read from, producing plans that UP's own `PlanValidator` rejects. Both halves are needed: the invariant alone gives the ordering nothing to attach to.

**Events of one action are always at least `epsilon` apart.** `MutexChecker` treats two events of the same action as mutex, so the search orders consecutive ones `epsilon` apart. An action whose events can't be, for any duration it allows, could never be applied: two consecutive from-start or from-end delays closer than `epsilon`, or a constant duration upper bound too small to fit the gap between the last from-start and first from-end event (`Encoder._event_separation_problem`; a non-constant duration is only known in a state and isn't checked). `_build_events` leaves such an action out of `applicable_actions` on the unrestricted pass, so search, heuristics and relevance analysis never see it, and emits one `UserWarning` listing them -- it does *not* reject the problem, since the plan may not need such an action. A zero duration never reaches this check as a constant: UP requires a durative action to last strictly more than 0, so `DurativeAction.set_duration_constraint` rejects a constant upper bound `<= 0` and grounding drops a grounding whose duration simplifies to one (e.g. Depots' drive from a depot to itself), and its validator rejects a plan giving a durative action a duration that is `None` or `<= 0`. Note the asymmetry this leaves: an instantaneous action is one event, so it is always kept, and so is a durative action with only `at start` conditions/effects (one event), whatever its duration; but a sub-`epsilon` durative action with anything `at end` -- including one with *only* `at end` effects, since `_build_events` synthesizes its start event -- is dropped. The STN could never place its events anyway; the warning, which suggests a smaller `Problem.epsilon` or an instantaneous action, only makes that visible. A plan that needs such an action is not found (UP's validator would accept one). Timed instants are different: they all belong to the timed action, which must fire every event, so the same gap there is an error (above). `epsilon` is `Problem.epsilon`, or `DEFAULT_EPSILON` (`search_space.py`, mirrored in the Rust `SearchSpace::new`) when unset.

**Load-bearing invariant: an `Event`'s `effects` never target the same fluent twice.** `_convert_effects` buckets a UP action's effects per fluent into increase/decrease/assign and folds each bucket into one `Effect` before any `Event` exists, so this always holds for anything the encoder produces. Folding several bool assignments keeps only one value (a `True` constant wins), but every value is still evaluated when the event fires, so each discarded value's `definedness_conditions` are ANDed into the event's conditions, with or without relevance analysis — see the `Effect`/`Event` docs in `search_space.py`/`structures.rs`.

**Bounded types are event conditions on the pre-state.** A fluent typed `IntType(l, u)`/`RealType(l, u)` (`BOUNDED_TYPES`) is bounded the way UP's sequential simulator reads it, as a state invariant, and only an effect can leave a bound. So `Encoder._bound_conditions` turns each folded effect value `v` on a bounded fluent into `l <= v`/`v <= u` (normalized) and `_convert_effects` adds them to the event's conditions, which are evaluated on the state before the event, where `v` is. These conditions are the only enforcement, and they are ordinary event conditions, so the two backends agree by construction. The cores see the bounds only as `FluentDomain.lower`/`upper`, which only `HMaxExplicit` reads: it enumerates an effect on every reachable value, also those its own bound condition excludes, and discards a new value outside the bounds when merging a round's values (both cores, at the same point). No reachable state holds such a value, so the relaxation still over-approximates, and a bounded int fluent's value set stays finite, so a dead end no longer makes the fix-point grow forever. Values read from the evaluated state are kept as they are (`test_hmax_explicit_respects_bounds` pins the filter). These conditions are kept whether or not compaction keeps the target (the effect doesn't enforce them), and as event conditions they reach both relevance analyses through `_action_read_fluents`: `f += 1` keeps a bounded `f` nothing else reads, while `f := g` lets compaction drop `f` and keeps the bound on `g`. A side every reachable state satisfies is left out: a constant non-negative increase needs only the upper bound and such a decrease only the lower one, because "every defined value is within bounds" is an invariant (each write is checked here, and the initial state by the engine). That one side is stated on the fluent itself (`f <= u - c`, `l + c <= f`), the shape of a guard precondition such as `battery >= 3`, and `_convert_conditions` keeps only the tighter of a bound and a guard that compares the same fluent with a constant: `battery >= 5`, or `battery > 2` on an int fluent, replaces the bound `3 <= battery`, which in turn replaces the guard `battery >= 2` (a guard of another shape stays next to the bound). Without that, the guard and the bound would be two leaves for one fact, and with `disable_numeric_reasoning` hff/hadd would count it twice (`test_heuristic_values[RoboLogistics]` pins this). The initial check (`_initial_values_violate_bounds`, `engine.py`) runs on the problem *before* `UndefinedInitialNumericRemover`, and a violation reports `UNSOLVABLE_PROVEN` without encoding. An undefined initial value is not a violation, as in UP's sequential simulator (`test_bounded_undefined_initial_value_is_not_a_violation`): the remover replaces it with a default within the bounds, and makes every read, increase and decrease of such a fluent require its value to be defined, so the invariant above still holds. Bounds are enforced on temporal problems too, the timed action's events included, as UP's `TimeTriggeredPlanValidator` does. Compression needs nothing extra: a compression-safe action's numeric effects are all at its start, whose conditions the compression chain checks, and a bool fluent can't be bounded. The anytime loop's bookkeeping fluents (`plan_length`, `actions_cost`) are unbounded, so a negative action cost isn't pruned.

**Relevance analysis: compaction, not a filter.** `Encoder._compute_relevant_fluents(actions)` computes the set of fluents that can actually affect search outcome as the least fixpoint of a backward slice: seeded from everything read by a precondition/effect-condition/goal/duration bound of an `actions` action, then closed under "an effect's RHS matters only if the fluent it writes matters" (for every effect `f := expr`, once `f` is relevant every fluent `expr` reads becomes relevant too). The closure is what makes exclusion of an effect's own target fluent from its own right-hand side fall out for free: increase/decrease effects desugar into a self-referencing assignment (`cost := cost + 1`), so a bookkeeping fluent like an accumulated cost counter only gets pulled in when it's already relevant — never from a bare self-reference, and never transitively through another bookkeeping fluent that is itself never seeded (e.g. `log := cost` where neither `log` nor `cost` is read by anything else). The fluents read by an effect value's definedness conditions (`definedness_conditions`, which `_convert_effects` computes on each folded value and records per action in `Encoder._effect_definedness` during pass 1, so the seeds and pass 2's dropped-target conditions come from the same FNodes) are seeds too, whatever its target: an undefined effect makes its event inapplicable, so its definedness matters even when nothing reads the target. Those conditions read only divisors and interpreted-function calls, so `cost += dist / speed` seeds `speed` but not `dist`. `__init__` seeds this with `Encoder.considered_actions` (`relevant_actions` if relevance analysis narrowed it, else `applicable_actions`), which is also the set `_encode`'s pass 2 (below) restricts its *own* conversion to, via `_build_events`/`_build_actions_duration`. **The seed set and the conversion set have to be the same set**, and that coupling is the whole subtlety here: seeding from anything narrower than what pass 2 converts drops a fluent a still-converted precondition reads, and conversion then fails to resolve it — a real bug hit and fixed during development of this section, not a hypothetical; seeding from anything broader (e.g. every action in the grounded problem) keeps fluents nothing converted ever reads, which is just a missed compaction. Restricting pass 2's conversion is what makes the narrow seed sound, and that restriction is itself safe only because a non-considered action is never expanded: the encoder sets `SearchSpace.relevant_actions` to exactly `considered_actions`' content, and both cores reach an action's events only through it (plus `_open_action`/`build_plan`, which see only actions already expanded). `SearchSpace.__init__` checks that invariant in both cores and refuses an encoding that violates it, because violating it is *silent* on the Rust side: `get_successor_state`/`build_plan` look events up with `events.get(...)`, so a missing entry reports the action as inapplicable and drops it from a reconstructed plan instead of raising the way Python's `events[action]` does. Two consequences worth knowing before touching this: after a compacting pass 2, `Encoder.events` no longer holds an entry for every action in the problem, and `Encoder._actions_duration` — the list handed straight to `SearchSpace`, which indexes it by action id — still holds pass-1-numbered, i.e. stale, duration expressions for a non-considered durative action (they can't be reconverted: their bounds may read a dropped fluent, and they can't be nulled either, since `None` there means "not durative" and would flip `is_temporal`). Both are correct only under that same never-expanded argument; evaluating a stale duration would be silently wrong rather than raise, so keep new consumers of either away from non-considered actions.

Gated by `SearchParams.relevant_equality`/`MultiqueueParams.relevant_equality` (default `True`), `Encoder.__init__` runs in two passes: pass 1 encodes every fluent (needed to run `_compute_relevant_actions`'s `HMax` reachability and then `_compute_relevant_fluents` itself over *some* numbering), and if the fixpoint found anything to drop, pass 2 (`Encoder._encode`) rebuilds `_fluents`/`_fluent_ids`/`_fluent_types`/`_converter`/`_actions_duration`/`_events` restricted to the keep-set — a fresh `Converter` each time, since `Converter` is a `DagWalker` that memoizes conversions per `FNode` and can't be reused across a renumbering. `_convert_effects` drops an effect whose *target* fluent wasn't kept (nothing reads it, so nothing observes its value). Its value's definedness is kept instead, as `definedness_conditions` ANDed into the event's conditions: `not (b == 0)` for each `a / b` whose divisor isn't a constant, and a self-comparison (`v <= v`, `v == v` for an object, `v or not v` for a bool) for each interpreted-function call. A division by zero, also inside an interpreted function, is the only source of undefinedness, and strictness makes each condition false where its own operand is undefined, so together they hold exactly where the value is defined. They are converted without `_normalize_expression`, whose simplifier could fold a self-comparison to `True`. Keeping them is not free for an interpreted-function call: in `cost := cost + travel_time(from, to)` with nothing reading `cost`, `travel_time` is still evaluated on every check of the event (through the IF cache for seen arguments), `from`/`to` stay in `state.assignments` (a larger dedup and heuristic-cache key), `MutexChecker` orders the event against their writers, and hff/hadd/hmax get one more leaf. That cost is accepted for parity: without the conditions, `relevant_equality=True` would make an action applicable that `relevant_equality=False` rejects (there the effect is evaluated and its undefined value makes the action inapplicable), so the result would depend on an optimization flag. Don't optimize them away. An action without such an effect keeps exactly its uncompacted conditions; every fluent a *read* site resolves is guaranteed present by construction of the fixpoint, so a missing id there is a bug, not an expected case — `_convert_effects`/`_convert_fluent` raise (`KeyError`/`self.fluent_ids[...]`) rather than silently falling back to a full encoding. `relevant_equality=False` skips pass 2 entirely and behaves exactly like `main`: every fluent gets a slot.

This means `state.assignments` — for dedup, for heuristic evaluation, for effect application, for goal checking — is *already* restricted to relevant fluents whenever `relevant_equality` is on. There is no separate filter left to apply anywhere:

- **Dedup** just operates on the (possibly compacted) state directly. `WeakEqState` (`core.search` in both cores) no longer carries a `fluents` field — it exists solely to add the `todo` (durative actions in progress) comparison the temporal `weak_equality` dedup path needs on top of the full `assignments` compare/hash; that comparison is a no-op on the classical (`not is_temporal`) path, since `todo` is provably always empty there. Which states get deduped at all is one three-way `DedupPolicy` (`search.py`/`search.rs`, shared by every dedup site incl. `ehc` and `multiqueue`): `ALL` on a classical problem or with `weak_equality`; `TODO_EMPTY` on a temporal problem without `weak_equality` -- only states with an empty `todo` are deduped (keyed by `WeakEqState`, since `State.__eq__` is always `False` with a temporal network), which is sound for plan existence because with nothing in progress every constraint a future event gets against a past one is a lower bound; and `DOMINANCE` when the `SearchSpace` additionally has a deadline (`has_deadline`, set by the anytime makespan-improvement loop): pinning `end_plan - start_plan` makes the pruned state's elapsed time matter, so the same empty-`todo` states are deduped by *dominance* instead of equality -- each key keeps the smallest `makespan` (`search_space.py`/`.rs`: the earliest time `T` of the last `path` event), and a state is pruned only when that stored bound dominates its own (`makespan_dominates`, `search.py`/`.rs`), i.e. `T_recorded + epsilon <= T_new`. The `epsilon` margin is load-bearing: `_expand_event` orders a new event after *every* `path` event, including those of already-closed actions, by `epsilon` when the two are mutex -- so an equal-`T` state can still force a later start on the next event, depending on which events sit near `T`. `VisitedStates` (`search.py`/`search.rs`) is the one store every non-memory-bounded site goes through (priority-search driver, `ehc`, `multiqueue`); the Bloom-filter store of the `*_memory_bounded` searches can't hold a `makespan` per key, so under `DOMINANCE` it dedups nothing. Under `TODO_EMPTY`/`DOMINANCE`, a state whose `todo` holds *only the timed action* is deduped too (see "Timed effects and timed goals"), always by dominance even without a deadline: the timed action's pending events are pinned to `start_plan`, so they constrain the future by the same absolute times in every state, and the active conditions (the timed goals whose interval is open) depend only on its next event index, which `WeakEqState` compares. Equality would be unsound there -- a later state can miss a timed window an earlier one makes (`tests/test_engine.py::test_timed_action_dedup_keeps_earlier_states`). No other in-progress action qualifies: its pending events are tied to its own start, which differs between states. Both stores ask one per-state question, `DedupPolicy.rule(state, timed_action)` (`search.py`/`search.rs`), which returns `EQUAL`, `DOMINANCE` or `None`; the Bloom store dedups exactly the `EQUAL` states, which is why it dedups nothing under `DOMINANCE`. Makespans are `Fraction`s in Python and `f64`s in Rust, where every comparison between them allows the STN's own `tolerance` (`epsilon / 1000`) -- keep both sides' comparisons aligned, `check_metrics_equality` depends on it. The two cores' Bloom filters are one design, bit for bit (`bloom.py`/`bloom.rs`, module docstrings): a canonical byte key of `assignments` plus `todo` (not a `Hash`/`hash()` stream), BLAKE2b (`hashlib` / the `blake2` crate, a specified function, not a general-purpose hasher), and fixed integer sizes (not formulas over `f64`). So a false positive prunes the same state on both backends, on every run, and across dependency upgrades, and `check_metrics_equality` holds for the memory-bounded searches even when false positives occur -- change either side only together with the other. `TAMERLITE_BLOOM_BLOCKS` shrinks the filter so a test can force them (`tests/test_engine.py::test_memory_bounded_false_positives_agree_across_backends`). One behavior change from the old two-consumer design: compaction is no longer gated on `is_temporal`/`weak_equality` the way the old `dedup_relevant_fluents` view was, so a temporal problem solved without `weak_equality` (which, at the time, got no dedup at all) now still gets a smaller `state.assignments` and a smaller heuristic cache key — compaction was never actually dedup-specific, that gate was an artifact of dedup being its only consumer at the time.
- **Heuristics** (`HFF`/`HAdd`/`HMax`/`HMaxExplicit`, both cores) no longer take a `relevant_fluents` constructor argument at all. `TamerLite._get_heuristic` (`engine.py`) still builds them over `encoder.considered_actions` rather than the full `applicable_actions`, independent of fluent compaction and unaffected by this section. The per-evaluation restriction the heuristics used to apply on top of an uncompacted state (pruned effects, a projected `internal_caching` key, a restricted fixpoint seed) is gone because there's nothing left to restrict: `fluent_types`/`objects`/`goal`/`events` already describe the compacted encoding, so every heuristic construction path is exactly what it was before relevance analysis existed (`internal_caching` keys on the whole `state.assignments`; `HMaxExplicit`'s fixpoint seed covers every fluent, including the extra bookkeeping ones — this also fixes a pre-existing Python/Rust divergence, where only the Rust core restricted that seed).
- **Custom heuristics** (`StateWrapper.get_value`, `engine.py`) read fluents by name via `Encoder.fluent_ids[str(fluent)]`, which raises `KeyError` for a fluent the problem never defined *or* one compaction dropped as irrelevant — both cases are caught and re-raised as `UPStateMissingFluentError`. A custom heuristic that needs to read a fluent nothing else in the problem reads must be run with `relevant_equality=False`.

Because `tests/test_engine.py::check_metrics_equality` asserts identical `expanded_states`/`goal_depth` between the Python and Rust backends, any divergence between the two cores' compaction — or their `considered_actions` narrowing — fails that check; keep both cores in sync when touching either. One visible consequence of compacting the encoding itself (rather than filtering after the fact, as before): a durative action's events lose the effects that used to write a since-dropped fluent, which can loosen `MutexChecker`/`PrecedenceChecker` ordering on temporal problems and change `expanded_states`/the exact plan produced relative to `main` — still correct (an unread fluent can't gate anything a validator checks), just no longer purely a search-side optimization invisible to metrics.

### Timed effects and timed goals

UP's problem-level `timed_effects` (`Dict[Timing, List[Effect]]`, the generalization of PDDL TILs) and `timed_goals` (`Dict[TimeInterval, List[FNode]]`) are encoded as **one synthetic durative action, the timed action**, whose events are the instants they refer to, rather than as a separate mechanism. That reuses `todo`, STN event pinning, mutex ε-separation, active conditions and weak-equality dedup unchanged (and, without `weak_equality`, makespan-dominance dedup of states where it is the only action in progress -- see the `DedupPolicy` paragraph above; without it, nothing would be deduped before the last timed instant), and gives exactly UP's validator semantics: the goal check already requires an empty `todo`, so every timed event must fire before the goal is accepted (UP checks the goal after the last timed effect, even past the last action); ε-separation keeps an action event that reads or writes a timed effect's fluent strictly away from its instant (UP evaluates a condition at `t` in the state before `t`'s effects, and rejects two simultaneous writes); and a timed goal is checked on exactly the states a durative action's interval condition is (see below).

- **Encoder.** `Encoder._group_timed_events` buckets timed effects and timed goals by absolute time, merging `StartTiming(t)` keys (what the PDDL reader produces) with `GlobalStartTiming(t)` keys (what Python-built problems use) -- both are offsets from plan start but different dict keys -- and the buckets become events through `_events_from_buckets`, shared with durative actions. A timed goal is bucketed as `_build_events` buckets a durative action's interval condition: a point goal `[t, t]` is a condition; over `[l, u]`, a condition at `l` (unless left-open) and at `u` (unless right-open), plus a `start_conditions` entry at `l` and an `end_conditions` entry at `u`. That checks the state before `l`, every state up to `u`, but not the one after `u`'s effects -- exactly UP's `_states_in_interval`. A goal holding until `GlobalEnd`, `[l, end]`, has no end event: its active condition is never removed, and it is also added to the **final goal**, so the goal check, the heuristics and relevance analysis see it (this is the one case where `_action_read_fluents`' start/end pairing doesn't hold); `[l, end)` is encoded exactly the same way, since UP's validator checks it like `[l, end]`, final state included. Rejected at encoding time, since `ProblemKind` can't express these shapes and `supports()` can't decline them: an empty interval -- `u < l`, or `(t, t)`/`(t, t]`/`[t, t)` -- (`UPProblemDefinitionError`); a goal *starting* at the end of the plan (`UPUnsupportedProblemTypeError`; UP's validator can't check one); and two timed instants closer than `epsilon` to each other or to time 0 (`UPUnsupportedProblemTypeError`): they are events of one action, which the search always keeps `epsilon` apart. `Encoder.timed_action` is `Action(len(action_names))`: in `actions`/`events`/`_actions_duration`/`applicable_actions`/`considered_actions`, but **not** in `action_names`/`action_by_name` -- it has no UP counterpart, so never pass it to `get_action_name`. Its duration is fixed to its last instant, which makes `is_temporal` true (even with only instantaneous real actions) and makes the deadline edge bound the last timed effect or goal bound, consistent with UP's makespan. Relevance analysis always keeps it and seeds its backward walk with what its timed goals read (a timed goal can be the only consumer of what an action achieves) and what the definedness of its timed effects reads (an undefined one makes its event inapplicable even when nothing reads its target); compaction treats its effects like any other. Objects in timed effects and goals are excluded from symmetry breaking (`_extract_timed_objects`). Compression is disabled whenever it exists -- a compressed action can't straddle a timed event -- which also disables the `TimedToSequential` path. Conditional/forall timed effects are rejected by `supports` because `CONDITIONAL_EFFECTS`/`FORALL_EFFECTS` aren't declared.
- **Search space (both cores, `timed_action` constructor arg).** `initial_state` opens it with its start pinned `[0, 0]` to `start_plan` and **fires event 0 right away** (`_open_timed_action`/`open_timed_action`); an effect-less event 0 is synthesized when nothing fires at time 0. The pre-fire keeps every `todo` index ≥ 1, the invariant `_open_action` already maintains and the heuristics' `f_{j-1}` seeding depends on. The opening itself goes through `_open_action`/`open_action` with `pin_to_plan_start` set, which `_add_opening_constraints`/`add_opening_constraints` turn into the `[0, 0]` edge instead of the usual `start_plan ≤ start`; like every other caller of `_expand_event`/`expand_event`, it checks event 0's own conditions and effect-independent start conditions itself first. Once its last event has fired it can never be opened again (`get_successor_state_with_compression` returns `None`). Event 0 fails when a timed goal checked at time 0 doesn't hold, or when a deadline is earlier than the last timed event; nothing can happen before time 0, so no plan exists and `initial_state` returns **`None`** (`SearchSpaceABC.initial_state` is `State | None`, Rust `PyResult<Option<State>>`). Every search returns no plan with `expanded_states = 0`, but `TamerLite._solve_ground_problem` checks `Encoder.has_initial_state` before searching (recorded once while encoding, from the same initial state relevance analysis runs on, so it costs no extra `initial_state()` call per anytime iteration) and reports **`UNSOLVABLE_PROVEN`** (the only proof of unsolvability the engine gives) -- in an anytime run, a proven-unsolvable improvement step (the makespan deadline below the last timed instant) makes the previous plan `SOLVED_OPTIMALLY` whatever the search or compression. `Encoder._compute_relevant_actions` keeps only the timed action, and `build_plan` asserts a state exists (a plan implies one). `build_plan` replays that opening before its main loop -- `path[0]` is always the pre-fired event, so the loop starts at `path[1]` -- with the same `[0, 0]` pin on its own replay network (`_add_action_to_plan_network`/`add_action_to_plan_network` build an opened action's timepoints there, the counterpart of `_add_opening_constraints` on the search side); it then adds `start_plan ≤ start` for every action so the looser replay STN can't schedule anything before time 0, reports times relative to `start_plan`, and leaves it out of the result.
- **Heuristics (both cores, `timed_action` arg on `HFF`/`HAdd`/`HMax`/`HMaxExplicit`).** Its event 0 gets **no relaxed operator** (checked inline where `DeleteRelaxationHeuristic`/`HMaxExplicit` build their operators): that operator's precondition is the "idle" flag, which holds again once every timed event has fired, so it would let the relaxation replay past timed effects and miss dead ends such as a closed time window. Timed goals need nothing else: they are conditions of the timed action's events, so its relaxed operators require them. `tests/test_engine.py::test_timed_effects_are_not_replayed_by_heuristics` pins this.

### Engine ([src/tamerlite/engine.py](src/tamerlite/engine.py))

`TamerLite` implements both `OneshotPlannerMixin` and `AnytimePlannerMixin`.

**Solve pipeline** (`_solve` / `_solve_ground_problem`):
1. Compile the UP problem: remove undefined numeric initials → ground.
2. If all actions are *compression-safe*, further compile temporal → sequential via UP's `TimedToSequential`.
3. Build an `Encoder` from the grounded problem.
4. Run the selected search with the selected heuristic.
5. Reconstruct and map back the plan.

**Anytime** (`_get_solutions_with_params`): iteratively tightens the quality constraint and re-solves until UNSAT or timeout. An improvement search that finds no plan upgrades the incumbent to `SOLVED_OPTIMALLY` only if `TamerLite._search_is_complete` holds for the configuration (not for `ehc`, `incomplete_memory_bounded_search`, or a custom heuristic -- in multiqueue, in any one queue, since `multiqueue_search` stops once any queue is empty -- which can all miss an existing plan); otherwise the run ends `SOLVED_SATISFICING`. `inadmissible_numeric_heuristic_variant` stays off that list only because it changes how many applications an achiever of a simple numeric condition needs, never which operators are achievers (`_achieves`/`_repetitions` in `heuristics.py`, `achieves`/`repetitions` in `heuristics.rs`): an assignment or complex effect whose -1 estimate leaves a non-negative net effect still counts, at one application, so the variant reports a dead end exactly where the default does.

**Unsupported features return `UNSUPPORTED_PROBLEM`; everything else raises.** Some problems pass `supports()` but use something `ProblemKind` can't express and TamerLite can't encode: two non-constant boolean assignments to one fluent, conflicting numeric or object effects on one fluent that land on the same instant (an ICE fold, or `StartTiming(t)`/`GlobalStartTiming(t)` timed effects; UP itself rejects them within one timing), ICE from both start and end with a non-constant duration, a condition or effect before a durative action's start, a fluent addressed through an interpreted function or another fluent, a timed goal starting at the end, timed instants closer than `epsilon`, and, in anytime mode only, several quality metrics, a plan-length metric with durative actions, or a makespan metric on a problem whose plans are sequential. Each raises UP's own `UPUnsupportedProblemTypeError`, and that is the only exception the entry points turn into a result: `_solve_with_params` around compilation and the solve, and `_anytime_solutions` around compilation and the *first* solve, yielding that one result. The anytime metric checks (`_check_anytime_metrics`) run before any search, because a metric is only used after the first plan. An improvement step re-encodes a problem that already encoded once, so an unsupported error there would be a bug and is left uncaught. `UPProblemDefinitionError` (an ill-defined problem), `UPUsageError`/`TypeError`/`ValueError` (bad parameters: an unknown heuristic or search name is rejected when `TamerLite` is built; a custom heuristic returning a negative value to novbfs is a `ValueError`), errors from the user's interpreted functions (an object-typed one returning a non-object is a `TypeError`; a `ZeroDivisionError` is the exception: it makes the call undefined, see "An undefined expression makes its evaluated unit false, strictly" above), `AssertionError` and a Rust `PanicException` (real bugs) all keep raising, and so does a fluent expression whose fluent is not present in the encoding (`_unresolvable_fluent_error`, `converter.py`). An unsupported feature reachable only with `skip_checks` (another fluent or interpreted-function return type, another metric kind) raises the same `UPUnsupportedProblemTypeError`; a site no problem can reach (e.g. `walk_implies`, after NNF) raises `AssertionError`, never `NotImplementedError`. Heuristic mode has no result to return, so it raises `UPUnsupportedProblemTypeError` at construction instead. Pinned by `tests/test_engine.py::test_unsupported_problem_status` on both backends, oneshot and anytime.

**`internal_heuristic_cache` is an upper bound, not a switch.** The heuristic's internal cache key (`assignments` plus the `(action, next event index)` pairs of `todo`, both cores) is exactly the equivalence relation the search dedups successors on before ever calling `eval_gen` (`State.__eq__`), and that dedup is unconditionally active on a non-temporal problem (`not ss.is_temporal or weak_equality` is true whenever `not ss.is_temporal` is) — so on a classical problem every cache lookup is a guaranteed miss, pure cost with no effect on `expanded_states`/the plan. Both branches of `_solve_ground_problem` (single-queue and multiqueue) therefore gate the flag with `self._params.internal_heuristic_cache and encoder.search_space.is_temporal` before constructing the heuristic(s): `SearchParams.internal_heuristic_cache=True` only actually enables the cache on a temporal problem, regardless of `weak_equality` or which search algorithm is selected. No warning is emitted — the default is `True`, so most classical solves would gate silently and a warning there would be noise. On a temporal problem the cache stays useful even under `DedupPolicy.TODO_EMPTY`, since states with a real action in `todo` are still not deduped without `weak_equality`.

**Heuristic operation mode.** `TamerLite` also implements UP's `HeuristicMixin`: `Heuristic(problem, name="tamerlite", params={...})` builds it as `TamerLite(problem=..., error_on_failed_checks=..., **params)`, so the options go in `params={"heuristic": HeuristicModeParams(...)}` (`heuristic`: `hff`/`hff_repetitions`/`hadd`/`hmax`, `disable_numeric_reasoning`, `inadmissible_numeric_heuristic_variant`, `internal_heuristic_cache`), mirroring `params={"search": SearchParams(...)}`. The `heuristic` argument needs `problem`; `problem` without it uses `HeuristicModeParams()`. `search` and `heuristic` can be given together, and one instance can then interleave `value` and `solve` (even `solve(problem, heuristic=self.value)`): each solve builds its own `Encoder`, `if_cache` and `if_wrappers`, and the evaluator's `interpreted_function_scope` keeps the live-scope count above zero across solves, so a solve's scope exit never clears the evaluator's `func_id`s. `destroy()` releases only the heuristic; the planner keeps working. All the heuristic state lives in `_HeuristicEvaluator` (`engine.py`):
- **Encoding**: no symmetry breaking, compression-safe detection, relevance analysis or `relevant_equality` compaction. Relevance analysis prunes actions unreachable from the *initial* state, which would make a dead end of a state whose goal is reachable only through them, i.e. break SAFE. Because nothing is compacted, `value()` reads every non-static fluent, so plugging it into the TamerLite planner as a custom heuristic needs `SearchParams(relevant_equality=False)`, like any custom heuristic.
- **State translation** (`Encoder.search_state_of`): the result has nothing in progress. A UP state is only read through `get_value`, and only for non-static fluents. Static slots keep their initial value, since no action changes them; the initial assignments and the non-static list are built on the first call, once pass 2 can no longer renumber slots. Values are converted with `Converter.convert_constant`, which shares the `walk_*_constant` conversion but memoizes nothing, so the encoder's per-`FNode` caches don't grow with the values a caller's search visits.
- **Temporal problems**: a UP state can't express `todo`, so it is evaluated with nothing in progress, and values count events. `SearchSpace.initial_state` builds the state; on a temporal problem that includes an empty STN, which is cheap, and no heuristic reads it.
- **`guarantees`** is static, so it holds for every configuration: `GOAL_AWARE | SAFE`. SAFE holds because a false complex-numeric or interpreted-function leaf costs 1, never `inf`, and the inadmissible variant never changes which operators are achievers. hmax is also admissible in that count, but that can only be documented, not declared.
- **Interpreted functions**: if `has_interpreted_functions(problem.kind)` (`encoder.py`), the evaluator holds an `interpreted_function_scope` open from construction until `destroy()`, with a `weakref.finalize` fallback, because its `func_id`s must stay valid across every `value()` call.
- `UNDEFINED_INITIAL_NUMERIC` raises `UPUsageError`. Supporting it needs `UndefinedInitialNumericRemover`'s fluent-to-`is_value_defined` map, which the remover doesn't return.
- Timed effects and timed goals raise `UPUsageError`: they run as `Encoder.timed_action`, which `initial_state` opens and pre-fires on the given assignments, and a UP state can't express how far it has progressed. `search_state_of` asserts `initial_state` returns a state, which holds only without a timed action.
- UP lists `tamerlite` before `up_goal_counting` in its preference list, so an unnamed `Heuristic(problem)` picks TamerLite with hff.

### Configuration

`SearchParams` (single queue) and `MultiqueueParams` (parallel queues) are frozen dataclasses passed via `params={"search": ...}` to the UP planner factory. Default: `wastar` + `hff` at weight `0.8`.

### Test infrastructure ([tests/](tests/))

- [tests/problems_generator.py](tests/problems_generator.py) — synthetic UP problems (logistics, numeric, satellite, temporal flight, hierarchical types).
- [tests/testing_utils.py](tests/testing_utils.py) — helpers for compiling problems, checking kind.
- [tests/test_engine.py](tests/test_engine.py) — parametric tests over all (search × heuristic × Rust/Python) combinations.
- `tests/pddl/` — PDDL files for additional cases.
- `tests/test_engine/` — pytest-regressions baselines.

## Versioning and release flow

Versions live **manually** in two places and CI enforces equality:

- `pyproject.toml` → `[project].version`
- `Cargo.toml` → `[workspace.package].version` (inherited by both crates)
- The `rustamer==X.Y.Z` pin in `pyproject.toml` → `[project.optional-dependencies].rust`

Pre-release / dev versions follow this scheme:

- Python (PEP 440): `<base>.dev<N>+g<sha>` (e.g. `0.2.0.dev42+gabc1234`)
- Cargo (SemVer): `<base>-dev.<N>` (e.g. `0.2.0-dev.42`)

`N` = `git rev-list --count HEAD`.

**Cut a release:**
```bash
just bump 0.2.0
git commit -am "release: v0.2.0"
git tag v0.2.0 && git push --follow-tags
```

The `v*` tag triggers [build-and-release.yml](.github/workflows/build-and-release.yml):
- `publish-rustamer` / `publish-tamerlite` → `pypa/gh-action-pypi-publish@release/v1` using **PyPI Trusted Publishing** (OIDC). Each job declares a GitHub environment (`pypi-rustamer` / `pypi-tamerlite`) that matches the corresponding pending publisher registered on PyPI; no API tokens are stored in the repo.
- `github-release` → `softprops/action-gh-release@v2` with auto-generated notes (from PR titles since the previous tag) and all wheels attached.

Both `github-release` and `dev-release` jobs authenticate with an **installation token from the `tamerlite-releaser` GitHub App** (`actions/create-github-app-token@v1`), not `GITHUB_TOKEN` — because the org policy locks workflow tokens to read-only. The App is installed only on this repo with `Contents: read/write`; its credentials live in two repo secrets: `RELEASER_APP_ID` and `RELEASER_APP_PRIVATE_KEY`.

**Every push to `main`:**
- `stamp-dev` stamps the dev version into pyproject + Cargo (artifact only, not committed)
- Build jobs produce dev-versioned wheels
- `dev-release` replaces a rolling GitHub pre-release tagged `dev` with the new wheels (`pip install --pre <url>` for testing)

## Tooling-related conventions

- All formatting via `ruff format` (config in `pyproject.toml` → `[tool.ruff.format]`).
- Mypy config in `pyproject.toml` → `[tool.mypy]`.
- **`tests/` is outside `src/`** (modern best practice).
- `Cargo.lock` is **committed** — uncommon for libraries but right for a workspace shipping a cdylib wheel.
- The justfile's `check-versions` recipe calls `python3` directly (not `uv run`) so it doesn't trigger a uv resolve mid-bump.
- Ruff is scoped to `src tests ci crates`.
- `clippy` runs with `-D warnings` in [justfile](justfile) (enforced via `.pre-commit-config.yaml`'s `just lint` hook) — the backlog that once kept it informational-only has been cleared.
