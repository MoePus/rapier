-- Rust-Source: crates/rapier3d/tests/formal_pin_check.rs sha256:3d2d11991862bab28066ecfb20716eba931faa5f7257800892abc362ee34c76f
namespace RapierVerify

/-- Checking each recorded digest and the existence of a return pin validates both digests. -/
theorem reciprocal_digests_iff {File Digest : Type}
    (records : File → File → Digest → Prop) (digest : File → Digest) :
    (∀ f g h, records f g h → h = digest g ∧ ∃ k, records g f k) ↔
    (∀ f g h, records f g h → h = digest g ∧ records g f (digest f)) := by
  constructor
  · intro valid f g h pin
    obtain ⟨forward, k, reverse⟩ := valid f g h pin
    exact ⟨forward, (valid g f k reverse).1 ▸ reverse⟩
  · intro valid f g h pin
    obtain ⟨forward, reverse⟩ := valid f g h pin
    exact ⟨forward, digest f, reverse⟩

end RapierVerify
