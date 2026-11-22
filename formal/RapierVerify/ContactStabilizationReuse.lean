-- Rust-Source: src/geometry/narrow_phase/pair_update.rs sha256:8c3de58dd80ca9114285ec9a38db7e758ca9f4baffd81bab5eefa029d3abe064
-- Rust-Source: src/geometry/narrow_phase/contacts.rs sha256:37fd97305b95cbc6c1f44c489e284e446e3ce7d189806b51bd46980cf5e22ab8
-- Rust-Source: src/dynamics/solver/staged_island_solver/solve.rs sha256:2f2ece98fc09958d2fca96d4a22de8ba7032a401b05b65449c876e6c74ec895c
-- Rust-Source: src/dynamics/solver/staged_island_solver/worker.rs sha256:3249067b6ccf107e9bbe27ce7d57699489a4e65fc83596b860b0732eb74d8c9c
-- Rust-Source: src/dynamics/solver/contact_constraint/contact_with_twist_friction.rs sha256:16304da18482ac83fcd1f4ea921865ef062495069c4f7f635a334ca69bdd740b
-- Rust-Source: src/dynamics/solver/contact_constraint/contact_with_coulomb_friction.rs sha256:d02210d1cd2fb02839d135f12dbb7dab07c3197f23da8b4777fd452def1014b4
-- Rust-Source: src/dynamics/solver/contact_constraint/contact_constraint_element.rs sha256:0cdc2a2c09bc5c00925b824d7281984cef111e2a3fe5855ff4d5fb9b0478296e
-- Rust-Source: bindings/sable/sable_rapier/src/hooks.rs sha256:d7ca6182707adbcfc0454c113cfd27e2d57d62464020610408ed1d7983c5a9e3
namespace RapierVerify.ContactStabilization

/-- A point, a pair of coupled normal rows, or a tangent or twist row. The two
    numerical operations stand for the unchanged SIMD impulse and velocity kernels.
    Words include every lane and preserve signed zero and NaN payloads. -/
abbrev Words := List UInt32

structure Row where
  impulseSlot : Nat
  project : Words → Words → (Nat → Words) → Words
  applyDelta : Words → Words → Words → Words

structure Motion where
  velocity : Words
  impulses : Nat → Words

structure Geometry where
  poses : Words
  anchorsAndTime : Words
  unbiasedTangent : Words

structure Coefficients where
  normalRhs : Words
  tangentRhs : Words
  cfm : UInt32

structure Chunk where
  geometry : Geometry
  rhs : Coefficients
  motion : Motion

def prepared (separation : Words → Words → Words) (g : Geometry) : Coefficients :=
  ⟨separation g.poses g.anchorsAndTime, g.unbiasedTangent, 0x3f800000⟩

def prepare (separation : Words → Words → Words) (c : Chunk) : Chunk :=
  { c with rhs := prepared separation c.geometry }

def solveRow (rhs : Words) (r : Row) (m : Motion) : Motion :=
  let old := m.impulses r.impulseSlot
  let impulse := r.project rhs m.velocity m.impulses
  ⟨r.applyDelta m.velocity old impulse,
   fun i => if i = r.impulseSlot then impulse else m.impulses i⟩

inductive Friction where
  | coulomb (tangents : List Row)
  | simplified (twist : Option Row) (tangent : Row)

def solve (normals : List Row) (friction : Friction) (c : Chunk) : Chunk :=
  let m := normals.foldl (fun v r => solveRow (c.rhs.cfm :: c.rhs.normalRhs) r v) c.motion
  let rows := match friction with
    | .coulomb ts => ts
    | .simplified twist t => twist.toList ++ [t]
  { c with motion := rows.foldl (fun v r => solveRow c.rhs.tangentRhs r v) m }

theorem unbiased_preparation_stable (ns f c) :
    (solve ns f c).geometry = c.geometry ∧ (solve ns f c).rhs = c.rhs := ⟨rfl, rfl⟩

/-- The other chunks, joint rows and serial tails can change the incoming motion
    between visits. Their ordered transition is identical on equal input. -/
def visit (ns : List Row) (f : Friction) (other : Motion → Motion) (c : Chunk) : Chunk :=
  solve ns f { c with motion := other c.motion }

def sweeps (step : Chunk → Chunk) : Nat → Chunk → Chunk
  | 0, c => c
  | n+1, c => sweeps step n (step c)

theorem prepared_sweeps_eq (sep ns f other) (n : Nat) (c : Chunk)
    (ready : c.rhs = prepared sep c.geometry) :
    sweeps (fun x => visit ns f other (prepare sep x)) n c =
      sweeps (visit ns f other) n c := by
  induction n generalizing c with
  | zero => rfl
  | succ n ih =>
    have h : prepare sep c = c := by cases c; simp_all [prepare]
    simp only [sweeps, h]
    exact ih _ ready

theorem repeat_relax_eq (sep ns f other n c) :
    sweeps (fun x => visit ns f other (prepare sep x)) n c =
      sweeps (visit ns f other) n (if n > 0 then prepare sep c else c) := by
  cases n with
  | zero => rfl
  | succ n =>
    simp only [Nat.zero_lt_succ, ite_true, sweeps]
    exact prepared_sweeps_eq sep ns f other n _ rfl

def preparations (refresh : Bool) : Nat → Nat
  | 0 => 0
  | n+1 => if refresh then 1 + preparations true n else 1

theorem preparation_counts (s z chunks : Nat) :
    s * preparations true z * chunks = s * z * chunks ∧
    s * preparations false z * chunks = s * (if z > 0 then 1 else 0) * chunks := by
  have h : preparations true z = z := by
    induction z with
    | zero => rfl
    | succ n ih => simp [preparations, ih, Nat.add_comm]
  constructor
  · rw [h]
  · cases z <;> rfl

end RapierVerify.ContactStabilization

namespace RapierVerify.ContactPairs

/-- All pairs in the batch were prepared against the same scene. A callback
    may edit local geometry as well as its own state. Any pair not invalidated by
    edits between `snapshot` and `s` retains the same narrow-phase geometry. -/
theorem geometry_then_callbacks (revision : State → UInt64)
    (pairInvalidated : State → State → Pair → Bool)
    (geometry : State → Pair → Manifold)
    (finish : State → Pair → Manifold → State) (snapshot state : State) (pairs : List Pair)
    (valid : ∀ s p,
      (revision s != revision snapshot && pairInvalidated snapshot s p) = false →
        geometry snapshot p = geometry s p) :
    (pairs.map (fun p => (p, geometry snapshot p))).foldl
      (fun s (p, prepared) => finish s p
        (if (revision s != revision snapshot && pairInvalidated snapshot s p) = false
         then prepared else geometry s p)) state =
      pairs.foldl (fun s p => finish s p (geometry s p)) state := by
  induction pairs generalizing state with
  | nil => rfl
  | cons p ps ih =>
    simp only [List.map_cons, List.foldl_cons]
    cases ok : (revision state != revision snapshot && pairInvalidated snapshot state p) with
    | false =>
      have hg : (if false = false then geometry snapshot p else geometry state p) = geometry state p := by
        simp [valid state p ok]
      rw [hg]
      exact ih (finish state p (geometry state p))
    | true =>
      have hg : (if true = false then geometry snapshot p else geometry state p) = geometry state p := by
        simp
      rw [hg]
      exact ih (finish state p (geometry state p))

/-- Each finished edge contributes at most one transition. Collecting these in
    blocks yields the same input to the edge-ordering pass as collecting them individually. -/
theorem block_transitions (blocks : List (List (Option Transition))) :
    (blocks.flatMap (List.filterMap id)) = blocks.flatten.filterMap id := by
  induction blocks with
  | nil => rfl
  | cons b bs ih => simp [List.filterMap_append, ih]

theorem contact_task_bound (pairs workers : Nat) :
    min workers ((pairs + 63) / 64) ≤ workers ∧
    min workers ((pairs + 63) / 64) ≤ (pairs + 63) / 64 :=
  ⟨Nat.min_le_left .., Nat.min_le_right ..⟩

end RapierVerify.ContactPairs
