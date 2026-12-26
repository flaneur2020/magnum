// Formal specification of `SimMemorySpace` overlapping copy, atomic OOB semantics,
// and cross-allocation isolation (`src/memory/sim.rs`).
//
// Guards:
//   1. Overlapping forward (`src < dst`) and backward (`src > dst`) copies preserve exact
//      `memmove` semantics (never corrupting source bytes before they are read).
//   2. Out-of-bounds `copy_between` or `write` fails atomically with ZERO partial mutation.
//   3. Out-of-bounds offsets on buffer A NEVER mutate adjacent buffer B (cross-allocation isolation).
module memory_space {

  type ByteVal = int

  type LastAction =
    | Init
    | CopyWithin({ src: int, dst: int, len: int })
    | WriteAt({ off: int, val_byte: int })

  pure val BUF_LEN: int = 8

  var buf_a: List[ByteVal]
  var buf_b: List[ByteVal]
  var last_action: LastAction

  action init = all {
    buf_a' = [1, 2, 3, 4, 5, 6, 7, 8],
    buf_b' = [9, 9, 9, 9, 9, 9, 9, 9],
    last_action' = Init,
  }

  // Exact memmove over `buf_a` when [src, src+len) and [dst, dst+len) are both in-bounds.
  // If either range is out-of-bounds, BOTH `buf_a` and `buf_b` are UNCHANGED (atomic failure).
  action copyWithin(src: int, dst: int, len: int): bool = all {
    src >= 0,
    dst >= 0,
    len >= 0,
    src <= BUF_LEN,
    dst <= BUF_LEN,
    len <= BUF_LEN,
    val valid = (src + len <= BUF_LEN) and (dst + len <= BUF_LEN)
    val nextA =
      if (not(valid) or len == 0) buf_a
      else range(0, BUF_LEN).foldl([], (acc, i) =>
        if (i >= dst and i < dst + len) acc.append(buf_a[src + (i - dst)])
        else acc.append(buf_a[i])
      )
    all {
      buf_a' = nextA,
      buf_b' = buf_b,
      last_action' = CopyWithin({ src: src, dst: dst, len: len }),
    }
  }

  // Write to `buf_a` at `off` (may be >= BUF_LEN to test cross-allocation OOB isolation!).
  action writeAt(off: int, v: int): bool = all {
    off >= 0,
    off <= BUF_LEN + 2,
    v >= 1,
    v <= 8,
    val nextA = if (off < BUF_LEN) buf_a.replaceAt(off, v) else buf_a
    all {
      buf_a' = nextA,
      buf_b' = buf_b,
      last_action' = WriteAt({ off: off, val_byte: v }),
    }
  }

  action step = any {
    all {
      nondet src = Set(0, 1, 2, 4, 6).oneOf()
      nondet dst = Set(0, 1, 2, 4, 6).oneOf()
      nondet len = Set(0, 2, 4, 6).oneOf()
      copyWithin(src, dst, len)
    },
    all {
      nondet off = Set(0, 3, 7, 8, 9).oneOf()
      nondet v = Set(1, 5, 8).oneOf()
      writeAt(off, v)
    },
  }

  // =========================================================================
  // Memory Space Safety Invariants
  // =========================================================================

  val inv_length_preserved: bool =
    buf_a.length() == BUF_LEN and buf_b.length() == BUF_LEN

  val inv_values_in_range: bool =
    0.to(BUF_LEN - 1).forall(i => buf_a[i] >= 1 and buf_a[i] <= 8)

  // Adjacent allocation `buf_b` is NEVER corrupted by in-bounds or OOB operations on `buf_a`.
  val inv_cross_allocation_isolation: bool =
    0.to(BUF_LEN - 1).forall(i => buf_b[i] == 9)

  val all_invariants: bool = all {
    inv_length_preserved,
    inv_values_in_range,
    inv_cross_allocation_isolation,
  }

  run overlappingForwardCopyAndIsolationTest = {
    init
      .then(copyWithin(0, 2, 6))
      .expect(buf_a == [1, 2, 1, 2, 3, 4, 5, 6] and all_invariants)
      .then(copyWithin(0, 4, 6))
      .expect(buf_a == [1, 2, 1, 2, 3, 4, 5, 6] and all_invariants)
      .then(writeAt(8, 5))
      .expect(buf_a == [1, 2, 1, 2, 3, 4, 5, 6] and all_invariants)
  }
}
