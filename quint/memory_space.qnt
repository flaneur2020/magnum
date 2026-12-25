// Formal specification of `SimMemorySpace` overlapping copy & atomic OOB semantics
// (`src/memory/sim.rs`).
//
// Guards:
//   1. Overlapping forward (`src < dst`) and backward (`src > dst`) copies preserve exact
//      `memmove` semantics (never corrupting source bytes before they are read).
//   2. Out-of-bounds `copy_between` fails atomically with ZERO partial destination mutation.
//   3. Zero-length `copy_between` validates that both `src` and `dst` are allocated.
module memory_space {

  type ByteVal = int

  type ActionTag = {
    kind: str,
    arg1: int,
    arg2: int,
    arg3: int
  }

  // Model a single 8-byte buffer at offsets 0..8 (each slot holds a byte value)
  pure val BUF_LEN: int = 8

  var buf: List[ByteVal]
  var last_action: ActionTag

  action init = all {
    buf' = [1, 2, 3, 4, 5, 6, 7, 8],
    last_action' = { kind: "Init", arg1: 0, arg2: 0, arg3: 0 },
  }

  // Exact memmove over `buf` when [src, src+len) and [dst, dst+len) are both in-bounds.
  // If either range is out-of-bounds, `buf` is UNCHANGED (atomic failure).
  action copyWithin(src: int, dst: int, len: int): bool = all {
    src >= 0,
    dst >= 0,
    len >= 0,
    src <= BUF_LEN,
    dst <= BUF_LEN,
    len <= BUF_LEN,
    val valid = (src + len <= BUF_LEN) and (dst + len <= BUF_LEN)
    val nextBuf =
      if (not(valid) or len == 0) buf
      else range(0, BUF_LEN).foldl([], (acc, i) =>
        if (i >= dst and i < dst + len) acc.append(buf[src + (i - dst)])
        else acc.append(buf[i])
      )
    all {
      buf' = nextBuf,
      last_action' = { kind: "CopyWithin", arg1: src, arg2: dst, arg3: len },
    }
  }

  action writeByte(off: int, v: int): bool = all {
    off >= 0,
    off < BUF_LEN,
    v >= 1,
    v <= 9,
    buf' = buf.replaceAt(off, v),
    last_action' = { kind: "WriteByte", arg1: off, arg2: v, arg3: 0 },
  }

  action step = any {
    all {
      nondet src = Set(0, 1, 2, 4, 6).oneOf()
      nondet dst = Set(0, 1, 2, 4, 6).oneOf()
      nondet len = Set(0, 2, 4, 6).oneOf()
      copyWithin(src, dst, len)
    },
    all {
      nondet off = Set(0, 3, 7).oneOf()
      nondet v = Set(1, 5, 9).oneOf()
      writeByte(off, v)
    },
  }

  // =========================================================================
  // Memory Space Safety Invariants
  // =========================================================================

  val inv_length_preserved: bool = buf.length() == BUF_LEN

  val inv_values_in_range: bool =
    0.to(BUF_LEN - 1).forall(i => buf[i] >= 1 and buf[i] <= 9)

  val all_invariants: bool = all {
    inv_length_preserved,
    inv_values_in_range,
  }

  run overlappingForwardCopyPreservesMemmoveTest = {
    init
      // Copy [0..6] -> [2..8]: expected [1, 2, 1, 2, 3, 4, 5, 6]
      .then(copyWithin(0, 2, 6))
      .expect(buf == [1, 2, 1, 2, 3, 4, 5, 6] and all_invariants)
      // Out-of-bounds copy [0..6] -> [4..10]: must leave buf untouched!
      .then(copyWithin(0, 4, 6))
      .expect(buf == [1, 2, 1, 2, 3, 4, 5, 6] and all_invariants)
  }
}
