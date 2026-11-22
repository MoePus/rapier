-- Rust-Source: src/dynamics/solver/joint_constraint/joint_velocity_constraint.rs sha256:5f1dd7b1a1f6de0eb0c1e89dca61dc65db3c762dff775b82536c6dec7026aa17
-- Rust-Source: src/dynamics/solver/joint_constraint/joint_constraints_set.rs sha256:8d93c8e1682fd9202a05d1ceaa4a2e8db8b9167eb876944c3816c85e3576c3da
-- Rust-Source: src/dynamics/solver/solver_body.rs sha256:3b175ba7abd41ba6b21681a3a239e8947b175b616ccadcc11cccc3f616b0cb9e
-- Rust-Source: src/dynamics/solver/staged_island_solver/joints.rs sha256:43e60d5561cf76fe77c4ec10a21ca98178acb71fada6c9d8d669c519ed86acf6
-- Rust-Source: src/dynamics/solver/joint_constraint/joint_constraint_builder.rs sha256:e8f423d29e14e8d0a6e3290c50ada660bf1f817e2d5a09b86655377a756ec95c
namespace RapierVerify.JointRows

/-- One lane. Out-of-range indices map to none. A velocity holds the exact
    linear and angular component words, so copying it has no rounding step. -/
abbrev Vel := Fin 6 → UInt32
abbrev Memory := Nat → Vel
abbrev Slot := Option Nat
abbrev Pair := Vel × Vel
abbrev zero : Vel := fun _ => 0

def read (m : Memory) : Slot → Vel
  | none => zero
  | some i => m i

def write (m : Memory) (v : Vel) : Slot → Memory
  | none => m
  | some i => fun j => if j = i then v else m j

def load (a b : Slot) (m : Memory) : Pair := (read m a, read m b)
def store (a b : Slot) (m : Memory) (v : Pair) := write (write m v.1 a) v.2 b

/-- Scatter side one, then side two. A self-joint sees side two on both reads. -/
def reload (a b : Slot) (v : Pair) : Pair :=
  (if a.isNone then zero else if a = b then v.2 else v.1,
   if b.isNone then zero else v.2)

theorem load_store (a b m v) : load a b (store a b m v) = reload a b v := by
  cases a <;> cases b <;> simp [load, store, reload, read, write] <;> split <;> simp_all

theorem store_load (a b m) : store a b m (load a b m) = m := by
  funext j
  cases a <;> cases b <;> simp only [store, load, write, read] <;> (repeat' split) <;> simp_all

theorem store_last (a b m u v) : store a b (store a b m u) v = store a b m v := by
  funext j
  cases a <;> cases b <;> simp [store, write] <;> split <;> simp_all

/-- A solve emits its accumulated impulse. A warm start is an immediately
    preceding operation with no writeback. Bias removal changes only row inputs. -/
abbrev Op := Pair → Pair × Option UInt32

def perRow (a b : Slot) : List Op → Memory → Memory × List UInt32
  | [], m => (m, [])
  | op :: ops, m =>
    let (v, impulse) := op (load a b m)
    let (final, rest) := perRow a b ops (store a b m v)
    (final, impulse.toList ++ rest)

def foldRows (a b : Slot) : List Op → Pair → Pair × List UInt32
  | [], v => (v, [])
  | op :: ops, v =>
    let (next, impulse) := op (reload a b v)
    let (final, rest) := foldRows a b ops next
    (final, impulse.toList ++ rest)

theorem fold_from_store (a b m ops v) :
    perRow a b ops (store a b m v) =
      let result := foldRows a b ops v
      (store a b m result.1, result.2) := by
  induction ops generalizing v with
  | nil => rfl
  | cons op ops ih =>
    simp only [perRow, foldRows, load_store, store_last, ih]

theorem joint_rows_fold_eq (a b m ops) :
    perRow a b ops m =
      let result := foldRows a b ops (load a b m)
      (store a b m result.1, result.2) := by
  simpa only [store_load] using fold_from_store a b m ops (load a b m)

/-- A builder fills a consecutive prefix with the same two solver slots.
    Storage beyond the emitted rows belongs to another bundle. -/
def solveEmitted : List (Slot × Slot × Op) → Memory → Memory × List UInt32
  | [], m => (m, [])
  | (a, b, op) :: rows, m =>
    let (v, impulse) := op (load a b m)
    let (final, rest) := solveEmitted rows (store a b m v)
    (final, impulse.toList ++ rest)

theorem initialized_span_fold (a b : Slot) (ops : List Op)
    (reserved : List (Slot × Slot × Op)) (m : Memory)
    (initialized : reserved.take ops.length = ops.map (fun op => (a, b, op))) :
    solveEmitted (reserved.take ops.length) m =
      let result := foldRows a b ops (load a b m)
      (store a b m result.1, result.2) := by
  rw [initialized, ← joint_rows_fold_eq]
  clear initialized
  induction ops generalizing m with
  | nil => rfl
  | cons op ops ih => simp [solveEmitted, perRow, ih]

/-- Scatter one side, in lane order, into the common velocity array. -/
def scatter {ι : Type} (slot : ι → Slot) (value : ι → Vel)
    (lanes : List ι) (m : Memory) : Memory :=
  lanes.foldl (fun acc i => write acc (value i) (slot i)) m

private theorem scatter_at {ι : Type} (slot : ι → Slot) (value : ι → Vel)
    (lanes : List ι) (m : Memory) (j : Nat) (v : Vel)
    (agree : ∀ i ∈ lanes, slot i = some j → value i = v) :
    scatter slot value lanes m j =
      if lanes.any (fun i => slot i == some j) then v else m j := by
  induction lanes generalizing m with
  | nil => rfl
  | cons i rest ih =>
    simp only [scatter, List.foldl_cons]
    rw [← scatter, ih _ (fun k hk => agree k (List.mem_cons_of_mem _ hk))]
    cases hs : slot i with
    | none => simp [hs, write]
    | some s =>
      by_cases h : j = s
      · subst s
        simp [hs, write, agree i (by simp) hs]
      · simp [hs, write, h, Ne.symm h]

/-- Lane identifiers name unique active joints. Padding repeats an identifier,
    hence repeats its slots and operations. Distinct active joints may share
    a fixed side but never a live slot. Both scatters use the original gather. -/
theorem shared_scatter_fold {ι : Type} (a b : ι → Slot) (ops : ι → List Op)
    (lanes : List ι) (m : Memory)
    (colored : ∀ i ∈ lanes, ∀ k ∈ lanes, ∀ j : Nat,
      (a i = some j ∨ b i = some j) → (a k = some j ∨ b k = some j) → i = k) :
    let folded := fun i => foldRows (a i) (b i) (ops i) (load (a i) (b i) m)
    let wide := scatter b (fun i => (folded i).1.2) lanes
      (scatter a (fun i => (folded i).1.1) lanes m)
    (∀ i ∈ lanes, (folded i).2 = (perRow (a i) (b i) (ops i) m).2) ∧
    (∀ i ∈ lanes, ∀ j : Nat, (a i = some j ∨ b i = some j) →
      wide j = (perRow (a i) (b i) (ops i) m).1 j) ∧
    (∀ j : Nat, (∀ i ∈ lanes, a i ≠ some j ∧ b i ≠ some j) → wide j = m j) := by
  dsimp only
  refine ⟨fun i _ => by rw [joint_rows_fold_eq], ?_, ?_⟩
  · intro i hi j hit
    have unique := fun k hk => colored i hi k hk j hit
    rw [joint_rows_fold_eq]
    rw [scatter_at _ _ _ _ j ((foldRows (a i) (b i) (ops i) (load (a i) (b i) m)).1.2)
      (fun k hk h => by rw [← unique k hk (Or.inr h)])]
    rw [scatter_at _ _ _ _ j ((foldRows (a i) (b i) (ops i) (load (a i) (b i) m)).1.1)
      (fun k hk h => by rw [← unique k hk (Or.inl h)])]
    have member (s : ι → Slot) (side : ∀ k, s k = some j → a k = some j ∨ b k = some j) :
        lanes.any (fun k => s k == some j) = true ↔ s i = some j := by
      simp only [List.any_eq_true, beq_iff_eq]
      exact ⟨fun ⟨k, hk, h⟩ => unique k hk (side k h) ▸ h, fun h => ⟨i, hi, h⟩⟩
    simp only [member a (fun _ => Or.inl), member b (fun _ => Or.inr)]
    cases ha : a i <;> cases hb : b i <;> simp [store, write, eq_comm]
  · intro j free
    rw [scatter_at _ _ _ _ j zero (fun i hi h => ((free i hi).2 h).elim)]
    rw [scatter_at _ _ _ _ j zero (fun i hi h => ((free i hi).1 h).elim)]
    have absentA : ¬ ∃ i, i ∈ lanes ∧ a i = some j := fun ⟨i, hi, h⟩ => (free i hi).1 h
    have absentB : ¬ ∃ i, i ∈ lanes ∧ b i = some j := fun ⟨i, hi, h⟩ => (free i hi).2 h
    simp [List.any_eq_true, absentA, absentB]

def transactions (bundled : Bool) : List Nat → Nat
  | [] => 0
  | r :: rs => (if bundled then min 1 r else r) + transactions bundled rs

theorem joint_velocity_transactions (s p z w : Nat) (rows : List Nat) :
    s * (p + z + w) * transactions false rows = s * (p + z + w) * rows.sum ∧
    s * (p + z) * transactions true rows = s * (p + z) * (rows.filter (· != 0)).length := by
  have count : transactions false rows = rows.sum ∧
      transactions true rows = (rows.filter (· != 0)).length := by
    induction rows with
    | nil => exact ⟨rfl, rfl⟩
    | cons r rs ih => cases r <;> simp [transactions, ih.1, ih.2, Nat.add_comm]
  rw [count.1, count.2]
  exact ⟨rfl, rfl⟩

end RapierVerify.JointRows
