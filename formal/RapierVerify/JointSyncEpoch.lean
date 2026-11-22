-- Rust-Source: bindings/sable/sable_rapier/src/joints.rs sha256:a77bcaf56f28f12b7db59dd2a1b0be6c44a1a03a8c5e205ba2183a471bedbefc
-- Rust-Source: bindings/sable/sable_rapier/src/rope.rs sha256:5b0f2435ba99dc0360392ba007050668641051f734b9b141985c8a4ad5d4afb7
namespace RapierVerify.JointSync

abbrev Vec := UInt32 × UInt32 × UInt32
abbrev Rot := UInt32 × UInt32 × UInt32 × UInt32
abbrev Position := UInt64 × UInt64 × UInt64

structure Endpoint where
  id : Option Nat
  position : Position
  rotation : Option Rot

structure Spec where
  first : Endpoint
  second : Endpoint
  contacts : Bool

structure Fields where
  contacts : Bool
  frame1 : Vec × Rot
  frame2 : Vec × Rot
  deriving DecidableEq

structure Joint where
  fields : Fields
  /-- Motor, limit and impulse state owned by the engine. -/
  other : List UInt32

/-- A rotary endpoint stores the completed angular frame. Fixed and free endpoints
    without a rotation override keep the engine's current rotation. -/
theorem stored_rotation_eq (override : Option Rot) (fixed : Bool) (axis current : Rot) :
    (override.or (if fixed then none else some axis)).getD current =
      override.getD (if fixed then current else axis) := by
  cases override <;> cases fixed <;> rfl

def frame (anchor : Position → Position → Vec) (com : Nat → Option Position)
    (e : Endpoint) (current : Rot) : Vec × Rot :=
  (anchor e.position ((e.id.bind com).getD (0, 0, 0)), e.rotation.getD current)

def target (anchor : Position → Position → Vec) (com : Nat → Option Position)
    (spec : Spec) (j : Joint) : Fields :=
  ⟨spec.contacts, frame anchor com spec.first j.fields.frame1.2,
   frame anchor com spec.second j.fields.frame2.2⟩

def eager (t : Fields) (j : Joint) := { j with fields := t }

def syncIfChanged (t : Fields) (j : Joint) (epoch : UInt32) : Joint × UInt32 :=
  if t = j.fields then (j, epoch) else (eager t j, epoch + 1)

theorem sync_if_changed (t j e) :
    (syncIfChanged t j e).1 = eager t j ∧
    (syncIfChanged t j e).2 = (if t = j.fields then e else e + 1) := by
  by_cases h : t = j.fields <;> simp [syncIfChanged, eager, h]

theorem epoch_changed_iff (t j e) : (syncIfChanged t j e).2 ≠ e ↔ t ≠ j.fields := by
  have inc : e + 1 ≠ e := by
    intro h
    have bits := congrArg UInt32.toBitVec h
    simp at bits
  by_cases h : t = j.fields <;> simp [syncIfChanged, h, inc]

theorem target_stable (anchor com s j) :
    let t := target anchor com s j
    target anchor com s (eager t j) = t := by
  cases s with
  | mk a b contacts =>
    cases ha : a.rotation <;> cases hb : b.rotation <;>
      simp [target, eager, frame, ha, hb]

/-- A rope attachment owns only the translation of its first frame. -/
theorem attachment_anchor_epoch (v : Vec) (j : Joint) (e : UInt32) :
    let t := { j.fields with frame1 := (v, j.fields.frame1.2) }
    (syncIfChanged t j e).1 = eager t j ∧
    (syncIfChanged t j e).2 = (if v = j.fields.frame1.1 then e else e + 1) := by
  cases j with
  | mk fields other =>
    cases fields with
    | mk contacts frame1 frame2 =>
      cases frame1
      simp [syncIfChanged, eager]
      split <;> simp_all

/-- With the remaining assembly keys held fixed, each solve caches its epoch. -/
def assemblies (epoch : UInt32) : Nat → Option UInt32 → Nat
  | 0, _ => 0
  | n+1, cached => (if cached = some epoch then 0 else 1) + assemblies epoch n (some epoch)

theorem steady_assemblies (e : UInt32) (n : Nat) :
    assemblies e n (some e) = 0 ∧ assemblies e (n+1) none = 1 := by
  have hit : assemblies e n (some e) = 0 := by
    induction n with
    | zero => rfl
    | succ n ih => simp [assemblies, ih]
  exact ⟨hit, by simp [assemblies, hit]⟩

theorem unchanged_joint_epoch (anchor com spec j e) :
    let t := target anchor com spec j
    let synced := eager t j
    syncIfChanged (target anchor com spec synced) synced e = (synced, e) := by
  dsimp only
  rw [target_stable]
  simp [syncIfChanged, eager]

/-- A constraint parameter edit queues its endpoints exactly when the stored settings change. -/
def editParameters {α : Type} [DecidableEq α] (old new : α) (pending endpoints : List Nat) :=
  if old = new then pending else endpoints ++ pending

theorem consecutive_parameter_edits {α : Type} [DecidableEq α] (old new : α) (p e : List Nat) :
    editParameters new new (editParameters old new p e) e =
      (if old = new then p else e ++ p) := by simp [editParameters]

theorem sync_endpoint_wake (t : Fields) (j : Joint) (epoch : UInt32) (p endpoints : List Nat) :
    editParameters j.fields t p endpoints =
      (if (syncIfChanged t j epoch).2 ≠ epoch then endpoints ++ p else p) := by
  simp only [epoch_changed_iff]
  by_cases h : t = j.fields <;> simp_all [editParameters, eq_comm]

#print axioms sync_endpoint_wake

/-- A dry body with unchanged force and torque preserves its modification epoch. -/
theorem unchanged_wrench_epoch (old new : Vec × Vec) (e : UInt32) (h : old = new) :
    (if old = new then e else e + 1) = e := by simp [h]

end RapierVerify.JointSync
