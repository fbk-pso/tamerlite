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

use super::heuristic::Heuristic;
use pyo3::prelude::*;
use rustamer_base::{EnumerateResult, SearchResult};

#[pyfunction]
#[pyo3(signature = (ss, timeout=None, max_expanded_states=None, early_termination=false))]
pub fn bfs_search(
    ss: &rustamer_base::SearchSpace,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
) -> PyResult<SearchResult> {
    rustamer_base::bfs_search(ss, timeout, max_expanded_states, early_termination)
}

#[pyfunction]
#[pyo3(signature = (ss, timeout=None, max_expanded_states=None, early_termination=false))]
pub fn dfs_search(
    ss: &rustamer_base::SearchSpace,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
) -> PyResult<SearchResult> {
    rustamer_base::dfs_search(ss, timeout, max_expanded_states, early_termination)
}

#[pyfunction]
#[pyo3(signature = (ss, heuristic, timeout=None, max_expanded_states=None, early_termination=false, weak_equality=false))]
pub fn ehc_search(
    ss: &rustamer_base::SearchSpace,
    heuristic: &Heuristic,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<SearchResult> {
    rustamer_base::ehc_search(
        ss,
        heuristic,
        timeout,
        max_expanded_states,
        early_termination,
        weak_equality,
    )
}

#[pyfunction]
#[pyo3(signature = (ss, heuristic, weight, timeout=None, max_expanded_states=None, early_termination=false, weak_equality=false))]
pub fn wastar_search(
    ss: &rustamer_base::SearchSpace,
    heuristic: &Heuristic,
    weight: f64,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<SearchResult> {
    rustamer_base::wastar_search(
        ss,
        heuristic,
        weight,
        timeout,
        max_expanded_states,
        early_termination,
        weak_equality,
    )
}

#[pyfunction]
#[pyo3(signature = (ss, heuristic, weight, timeout=None, max_expanded_states=None, early_termination=false, weak_equality=false))]
pub fn wastar_search_memory_bounded(
    ss: &rustamer_base::SearchSpace,
    heuristic: &Heuristic,
    weight: f64,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<SearchResult> {
    rustamer_base::wastar_search_memory_bounded(
        ss,
        heuristic,
        weight,
        timeout,
        max_expanded_states,
        early_termination,
        weak_equality,
    )
}

#[pyfunction]
#[pyo3(signature = (ss, heuristic, weight, max_len, timeout=None, memory_bounded=true, keep_only_shortest=false, max_plans=None, weak_equality=false, bloom_dedup=true, tighten_bound=false))]
#[allow(clippy::too_many_arguments)]
pub fn wastar_search_enumerate(
    ss: &rustamer_base::SearchSpace,
    heuristic: &Heuristic,
    weight: f64,
    max_len: f64,
    timeout: Option<f32>,
    memory_bounded: bool,
    keep_only_shortest: bool,
    max_plans: Option<usize>,
    weak_equality: bool,
    bloom_dedup: bool,
    tighten_bound: bool,
) -> PyResult<EnumerateResult> {
    rustamer_base::wastar_search_enumerate(
        ss,
        heuristic,
        weight,
        max_len,
        timeout,
        memory_bounded,
        keep_only_shortest,
        max_plans,
        tighten_bound,
        weak_equality,
        bloom_dedup,
    )
}

#[pyfunction]
#[pyo3(signature = (ss, heuristic, timeout=None, max_expanded_states=None, early_termination=false, weak_equality=false))]
pub fn astar_search(
    ss: &rustamer_base::SearchSpace,
    heuristic: &Heuristic,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<SearchResult> {
    wastar_search(
        ss,
        heuristic,
        0.5,
        timeout,
        max_expanded_states,
        early_termination,
        weak_equality,
    )
}

#[pyfunction]
#[pyo3(signature = (ss, heuristic, timeout=None, max_expanded_states=None, early_termination=false, weak_equality=false))]
pub fn astar_search_memory_bounded(
    ss: &rustamer_base::SearchSpace,
    heuristic: &Heuristic,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<SearchResult> {
    wastar_search_memory_bounded(
        ss,
        heuristic,
        0.5,
        timeout,
        max_expanded_states,
        early_termination,
        weak_equality,
    )
}
#[pyfunction]
#[pyo3(signature = (ss, heuristic, timeout=None, max_expanded_states=None, early_termination=false, weak_equality=false))]
pub fn gbfs_search(
    ss: &rustamer_base::SearchSpace,
    heuristic: &Heuristic,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<SearchResult> {
    wastar_search(
        ss,
        heuristic,
        1.0,
        timeout,
        max_expanded_states,
        early_termination,
        weak_equality,
    )
}

#[pyfunction]
#[pyo3(signature = (ss, heuristic, timeout=None, max_expanded_states=None, early_termination=false, weak_equality=false))]
pub fn gbfs_search_memory_bounded(
    ss: &rustamer_base::SearchSpace,
    heuristic: &Heuristic,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<SearchResult> {
    wastar_search_memory_bounded(
        ss,
        heuristic,
        1.0,
        timeout,
        max_expanded_states,
        early_termination,
        weak_equality,
    )
}

#[pyfunction]
#[pyo3(signature = (ss, heuristic, novelty, prefer_higher_g, timeout=None, max_expanded_states=None, early_termination=false, weak_equality=false))]
#[allow(clippy::too_many_arguments)]
pub fn novbfs_search(
    ss: &rustamer_base::SearchSpace,
    heuristic: &Heuristic,
    novelty: &Bound<'_, rustamer_base::NumericNovelty>,
    prefer_higher_g: bool,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<SearchResult> {
    let mut novelty = novelty.try_borrow_mut()?;
    rustamer_base::novbfs_search(
        ss,
        heuristic,
        &mut novelty,
        prefer_higher_g,
        timeout,
        max_expanded_states,
        early_termination,
        weak_equality,
    )
}

#[pyfunction]
#[pyo3(signature = (ss, heuristic, novelty, prefer_higher_g, timeout=None, max_expanded_states=None, early_termination=false, weak_equality=false))]
#[allow(clippy::too_many_arguments)]
pub fn novbfs_search_memory_bounded(
    ss: &rustamer_base::SearchSpace,
    heuristic: &Heuristic,
    novelty: &Bound<'_, rustamer_base::NumericNovelty>,
    prefer_higher_g: bool,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<SearchResult> {
    let mut novelty = novelty.try_borrow_mut()?;
    rustamer_base::novbfs_search_memory_bounded(
        ss,
        heuristic,
        &mut novelty,
        prefer_higher_g,
        timeout,
        max_expanded_states,
        early_termination,
        weak_equality,
    )
}

#[pyfunction]
#[pyo3(signature = (ss, heuristics, timeout=None, max_expanded_states=None, early_termination=false, weak_equality=false))]
pub fn multiqueue_search(
    ss: &rustamer_base::SearchSpace,
    heuristics: Vec<(Heuristic, f64)>,
    timeout: Option<f32>,
    max_expanded_states: Option<usize>,
    early_termination: bool,
    weak_equality: bool,
) -> PyResult<SearchResult> {
    rustamer_base::multiqueue_search(
        ss,
        heuristics,
        timeout,
        max_expanded_states,
        early_termination,
        weak_equality,
    )
}
