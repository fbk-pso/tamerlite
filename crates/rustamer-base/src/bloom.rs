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

//! The Bloom filter of the memory-bounded searches' dedup (`BloomDedup`,
//! `search.rs`), mirrored bit for bit by `src/tamerlite/core/bloom.py`.
//!
//! Both cores derive the same bits from the same key, so a false positive
//! prunes the same state in both: the memory-bounded searches give the same
//! `expanded_states` and plan on both backends, on every run, and across
//! dependency upgrades. That holds only because nothing here depends on
//! code whose output isn't specified: the key is a canonical byte string
//! rather than a `Hash` stream, the hash is BLAKE2b (RFC 7693) rather than
//! a general-purpose hasher, and the filter's layout and sizes are fixed
//! constants rather than derived from floating-point formulas. Change any
//! of them on both sides at once.
//!
//! Layout: `NUM_BLOCKS` blocks of 512 bits. A key's 24-byte BLAKE2b digest
//! picks one block with its first 8 bytes (little-endian `u64`, modulo the
//! number of blocks) and, in it, `NUM_PROBES` bits with consecutive 9-bit
//! fields of its last 16 (a little-endian `u128`, lowest field first). One
//! block is one cache line, so an insertion touches one cache line however
//! many probes it sets. `NUM_BLOCKS` (52 MiB) and `NUM_PROBES` give a
//! false-positive rate of about 1e-4 at 20 million keys.

use std::io::Write;

use blake2::digest::consts::U24;
use blake2::{Blake2b, Digest};
use num::{BigInt, One, ToPrimitive};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::expressions::ExpressionNode;
use super::search_state::State;

const NUM_BLOCKS: usize = 851_968;
const NUM_PROBES: u32 = 12;
const BLOCK_WORDS: usize = 512 / 64;
const PROBE_BITS: u32 = 9;
const PROBE_MASK: u128 = (1 << PROBE_BITS) - 1;

/// Overrides `NUM_BLOCKS` when set, so that a test can force false
/// positives on a small problem. Read when a search builds its filter.
const NUM_BLOCKS_ENV: &str = "TAMERLITE_BLOOM_BLOCKS";

/// The number of blocks a new filter gets: `NUM_BLOCKS`, or the positive
/// integer in `TAMERLITE_BLOOM_BLOCKS`.
pub(crate) fn num_blocks() -> PyResult<usize> {
    match std::env::var(NUM_BLOCKS_ENV) {
        Err(std::env::VarError::NotPresent) => Ok(NUM_BLOCKS),
        Ok(value) => match value.trim().parse::<usize>() {
            Ok(n) if n > 0 => Ok(n),
            _ => Err(PyValueError::new_err(format!(
                "{NUM_BLOCKS_ENV} must be a positive integer, got {value:?}"
            ))),
        },
        Err(e) => Err(PyValueError::new_err(format!("{NUM_BLOCKS_ENV}: {e}"))),
    }
}

pub(crate) struct BlockedBloomFilter {
    blocks: Vec<[u64; BLOCK_WORDS]>,
}

impl BlockedBloomFilter {
    pub(crate) fn new(num_blocks: usize) -> Self {
        // Zeroed allocation: pages are only touched once a block is set.
        Self {
            blocks: vec![[0u64; BLOCK_WORDS]; num_blocks],
        }
    }

    /// Adds `key`; returns whether it was new, i.e. not all of its bits
    /// were already set (the polarity of `HashSet::insert`).
    pub(crate) fn insert(&mut self, key: &[u8]) -> bool {
        let digest = Blake2b::<U24>::digest(key);
        let head = u64::from_le_bytes(digest[..8].try_into().unwrap());
        let mut probes = u128::from_le_bytes(digest[8..].try_into().unwrap());
        let index = (head % self.blocks.len() as u64) as usize;
        let block = &mut self.blocks[index];
        let mut new = false;
        for _ in 0..NUM_PROBES {
            let bit = (probes & PROBE_MASK) as usize;
            probes >>= PROBE_BITS;
            let mask = 1u64 << (bit % 64);
            let word = &mut block[bit / 64];
            new |= *word & mask == 0;
            *word |= mask;
        }
        new
    }
}

/// Writes `state`'s canonical key into `buf` (cleared first), the same
/// bytes as `state_key` in `bloom.py`: each assignment in order, separated
/// by `|` -- a bool as `0`/`1`, an integer in decimal, a rational as
/// `numerator/denominator` in lowest terms (only the numerator when it is
/// integral, so it keys like the equal integer), an object as its index --
/// then `#` and the `todo` entries as `action:next_event_index`, sorted by
/// action and separated by `,`. `todo` is scratch space for the sort.
pub(crate) fn write_state_key(state: &State, buf: &mut Vec<u8>, todo: &mut Vec<(usize, usize)>) {
    buf.clear();
    for (i, v) in state.assignments.iter().enumerate() {
        if i > 0 {
            buf.push(b'|');
        }
        match v {
            ExpressionNode::Bool(b) => buf.push(if *b { b'1' } else { b'0' }),
            ExpressionNode::Int(n) => write_integer(buf, n),
            ExpressionNode::Rational(r) => {
                write_integer(buf, r.numer());
                if !r.denom().is_one() {
                    buf.push(b'/');
                    write_integer(buf, r.denom());
                }
            }
            ExpressionNode::Object(o) => push_decimal(buf, o.idx as u64),
            other => unreachable!("not a state value: {other:?}"),
        }
    }
    buf.push(b'#');
    todo.clear();
    todo.extend(state.todo.iter().map(|(a, (idx, _))| (a.idx, *idx)));
    todo.sort_unstable();
    for (i, (a, idx)) in todo.iter().enumerate() {
        if i > 0 {
            buf.push(b',');
        }
        push_decimal(buf, *a as u64);
        buf.push(b':');
        push_decimal(buf, *idx as u64);
    }
}

/// Decimal, as Python's `str(int)`. A value that fits `i64` -- every one in
/// practice -- skips `fmt`, which would otherwise dominate the key's cost.
fn write_integer(buf: &mut Vec<u8>, n: &BigInt) {
    match n.to_i64() {
        Some(small) => {
            if small < 0 {
                buf.push(b'-');
            }
            push_decimal(buf, small.unsigned_abs());
        }
        None => write!(buf, "{n}").unwrap(),
    }
}

fn push_decimal(buf: &mut Vec<u8>, mut n: u64) {
    let mut digits = [0u8; 20];
    let mut i = digits.len();
    loop {
        i -= 1;
        digits[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    buf.extend_from_slice(&digits[i..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The digest `bloom.py` gets from `hashlib.blake2b(b"abc",
    /// digest_size=24)`: a 24-byte BLAKE2b is not a truncated 64-byte one.
    #[test]
    fn push_decimal_matches_str() {
        for n in [0u64, 7, 10, 1234567890, u64::MAX] {
            let mut buf = Vec::new();
            push_decimal(&mut buf, n);
            assert_eq!(buf, n.to_string().into_bytes());
        }
        let mut buf = Vec::new();
        write_integer(&mut buf, &BigInt::from(i64::MIN));
        assert_eq!(buf, i64::MIN.to_string().into_bytes());
    }

    #[test]
    fn blake2b_192_matches_hashlib() {
        let digest = Blake2b::<U24>::digest(b"abc");
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "56a17e38cc371a46b12c32f18e0c61de2a84e9c2555b114e");
    }
}
