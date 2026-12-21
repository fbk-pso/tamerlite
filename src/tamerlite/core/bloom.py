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

"""The Bloom filter of the memory-bounded searches' dedup (`_BloomDedup`,
`search.py`), mirrored bit for bit by `crates/rustamer-base/src/bloom.rs`.

Both cores derive the same bits from the same key, so a false positive prunes
the same state in both: the memory-bounded searches give the same
`expanded_states` and plan on both backends, on every run, and across
dependency upgrades. That holds only because nothing here depends on code
whose output isn't specified: the key is a canonical byte string rather than
a `hash()`, the hash is BLAKE2b (RFC 7693, `hashlib`), and the filter's
layout and sizes are fixed constants rather than derived from floating-point
formulas. Change any of them on both sides at once.

Layout: `NUM_BLOCKS` blocks of 512 bits. A key's 24-byte BLAKE2b digest picks
one block with its first 8 bytes (little-endian, modulo the number of blocks)
and, in it, `NUM_PROBES` bits with consecutive 9-bit fields of its last 16
(little-endian, lowest field first). `NUM_BLOCKS` (52 MiB) and `NUM_PROBES`
give a false-positive rate of about 1e-4 at 20 million keys.
"""

import hashlib
import os
from fractions import Fraction

from tamerlite.core.search_space import ObjectNode, State

NUM_BLOCKS = 851_968
NUM_PROBES = 12
_BLOCK_BYTES = 512 // 8
_PROBE_BITS = 9
_PROBE_MASK = (1 << _PROBE_BITS) - 1

# Overrides `NUM_BLOCKS` when set, so that a test can force false positives on
# a small problem. Read when a search builds its filter.
NUM_BLOCKS_ENV = "TAMERLITE_BLOOM_BLOCKS"


def num_blocks() -> int:
    """The number of blocks a new filter gets: `NUM_BLOCKS`, or the positive
    integer in `TAMERLITE_BLOOM_BLOCKS`."""
    value = os.environ.get(NUM_BLOCKS_ENV)
    if value is None:
        return NUM_BLOCKS
    try:
        n = int(value.strip())
    except ValueError:
        n = 0
    if n <= 0:
        raise ValueError(f"{NUM_BLOCKS_ENV} must be a positive integer, got {value!r}")
    return n


class BlockedBloomFilter:
    def __init__(self, num_blocks: int) -> None:
        self._bits = bytearray(num_blocks * _BLOCK_BYTES)
        self._num_blocks = num_blocks

    def insert(self, key: bytes) -> bool:
        """Adds `key`; returns whether it was new, i.e. not all of its bits
        were already set (`True` when it was absent)."""
        digest = hashlib.blake2b(key, digest_size=24).digest()
        block = int.from_bytes(digest[:8], "little") % self._num_blocks
        probes = int.from_bytes(digest[8:], "little")
        mask = 0
        for _ in range(NUM_PROBES):
            mask |= 1 << (probes & _PROBE_MASK)
            probes >>= _PROBE_BITS
        start = block * _BLOCK_BYTES
        end = start + _BLOCK_BYTES
        bits = int.from_bytes(self._bits[start:end], "little")
        if bits & mask == mask:
            return False
        self._bits[start:end] = (bits | mask).to_bytes(_BLOCK_BYTES, "little")
        return True


def state_key(state: State) -> bytes:
    """`state`'s canonical key, the same bytes as `write_state_key` in
    `bloom.rs`: each assignment in order, separated by `|` -- a bool as
    `0`/`1`, an integer in decimal, a rational as `numerator/denominator` in
    lowest terms (only the numerator when it is integral, so it keys like the
    equal integer), an object as its index -- then `#` and the `todo` entries
    as `action:next_event_index`, sorted by action and separated by `,`."""
    key = []
    for v in state.assignments:
        if isinstance(v, bool):
            key.append("1" if v else "0")
        elif isinstance(v, int):
            key.append(str(v))
        elif isinstance(v, Fraction):
            if v.denominator == 1:
                key.append(str(v.numerator))
            else:
                key.append(f"{v.numerator}/{v.denominator}")
        elif isinstance(v, ObjectNode):
            key.append(str(v.object.idx))
        else:
            raise AssertionError(f"not a state value: {v!r}")
    todo = ",".join(f"{a.idx}:{i}" for a, (i, _) in sorted(state.todo.items()))
    return f"{'|'.join(key)}#{todo}".encode()
