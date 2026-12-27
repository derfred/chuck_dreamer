/-!
# HTTP byte ranges

Model of `ParseByteRange` in `src/fessel/webui/internal/storage/storage.go`, from
the point where the numbers have been parsed.
-/

namespace ByteRange

/-- The three forms of `bytes=...`. -/
inductive Spec
  | span (first last : Int) | from (first : Int) | suffix (n : Int)

structure Range where
  (first last : Int)
  deriving DecidableEq, Repr

def resolve (spec : Spec) (total : Int) : Option Range :=
  let check (first last : Int) : Option Range :=
    if first < 0 ∨ last < first ∨ total ≤ first then none
    else some ⟨first, min last (total - 1)⟩
  match spec with
  | .suffix n => if n ≤ 0 then none else check (max 0 (total - n)) (total - 1)
  | .from a => check a (total - 1)
  | .span a b => check a b

/-- **Whatever is served lies inside the file and is not empty.** -/
theorem in_file (spec : Spec) (total : Int) (r : Range) (h : resolve spec total = some r) :
    0 ≤ r.first ∧ r.first ≤ r.last ∧ r.last < total := by
  cases spec <;> simp only [resolve] at h <;> grind

/-- `bytes=-n` is the last `n` bytes, or the whole file if it is shorter. -/
theorem suffix_length (n total : Int) (r : Range) (h : resolve (.suffix n) total = some r) :
    r.last - r.first + 1 = min n total := by
  simp only [resolve] at h; grind

/-- A range is refused only if it asks for nothing in the file. -/
theorem refused_iff_empty (a b total : Int) (ha : 0 ≤ a) :
    resolve (.span a b) total = none ↔ ¬ ∃ i, a ≤ i ∧ i ≤ b ∧ i < total := by
  simp only [resolve]
  constructor
  · grind
  · intro h
    by_cases hab : b < a ∨ total ≤ a
    · grind
    · exact absurd ⟨a, by omega, by omega, by omega⟩ h

/-- Go's `int64` arithmetic cannot overflow here, for any parsed number. -/
theorem no_overflow (n total : Int) (ht : 0 ≤ total) (ht' : total < 2^63) (hn : 0 < n) (hn' : n < 2^63) :
    -2^63 ≤ total - n ∧ total - n < 2^63 ∧ -2^63 ≤ total - 1 := by omega

end ByteRange
