-- Rust-Source: src/pipeline/physics_pipeline/solve.rs sha256:7567d4b523702f869d5e449eb37c6538c8446102b33e1d815206dc4609759ebe
-- Rust-Source: src/geometry/broad_phase_bvh/mod.rs sha256:b5daead831c578f050178de42700de157b62c89653cb281dbe9e05349146c6ce
namespace RapierVerify.DeferredBvhSchedule

/-- Solver-owned writes for one awake island. State can include bodies, impulses and events. -/
structure IslandWork (State : Type) where
  constraints : List (State → State)
  bodies : List (State → State)

def solve (awake : Option (IslandWork State)) (s : State) : State × Nat × Nat :=
  let constraints := awake.toList.flatMap IslandWork.constraints
  let bodies := awake.toList.flatMap IslandWork.bodies
  ((constraints ++ bodies).foldl (fun state write => write state) s, constraints.length, bodies.length)

/-- Only the island solve is skipped. The continuation includes post-solve event emission. -/
theorem empty_awake_solve_noop (s : State) (afterSolve : State → Obs) :
    solve none s = (s, 0, 0) ∧ afterSolve (solve none s).1 = afterSolve s :=
  ⟨rfl, rfl⟩

/-- Checkout moves the tree into the pending task, leaving an empty slot. -/
inductive Storage (Tree : Type) where
  | installed (slot : Tree)
  | checkedOut (pending : Tree)

def slot : Storage Tree → Option Tree
  | .installed t => some t
  | .checkedOut _ => none

/-- The first consumer finishes a pending task inline and restores the slot. -/
def consume (refit : Tree → Tree) : Storage Tree → Tree
  | .installed t => t
  | .checkedOut t => refit t

theorem consumer_restores_slot (refit : Tree → Tree) (task : Tree) :
    let pending := Storage.checkedOut task
    let restored := Storage.installed (consume refit pending)
    slot pending = none ∧ slot restored = some (refit task) ∧
      consume refit restored = refit task := by simp [slot, consume]

def deferred (refit : Tree → Tree) : List (Tree → Pairs) → Storage Tree → List Pairs × Storage Tree
  | [], s => ([], .installed (consume refit s))
  | query :: qs, s =>
    let tree := consume refit s
    let (rest, final) := deferred refit qs (.checkedOut tree)
    (query tree :: rest, final)

def eager (refit : Tree → Tree) : List (Tree → Pairs) → Tree → List Pairs × Storage Tree
  | [], tree => ([], .installed tree)
  | query :: qs, tree =>
    let (rest, final) := eager refit qs (refit tree)
    (query tree :: rest, final)

/-- Every traversal sees the same tree as eager refitting, and the final
    consumer receives the same installed tree, for any number of passes. -/
theorem deferred_refit_equivalent (refit : Tree → Tree) (queries : List (Tree → Pairs))
    (s : Storage Tree) : deferred refit queries s = eager refit queries (consume refit s) := by
  induction queries generalizing s with
  | nil => rfl
  | cons q qs ih => simp only [deferred, eager, ih, consume]

/-- Pending callers need admission and one local refit. An admitted caller
    retains its worker until it has installed the tree. -/
inductive Advance (workers : Nat) : Nat × Nat → Nat × Nat → Prop where
  | enter (q active : Nat) (space : active < workers) :
      Advance workers (q + 1, active) (q, active + 1)
  | finish (q active : Nat) : Advance workers (q, active + 1) (q, active)

def remaining (pool : Nat × Nat) := 2 * pool.1 + pool.2

theorem advance_decreases (step : Advance w a b) : remaining b + 1 = remaining a := by
  cases step <;> simp [remaining] <;> omega

theorem caller_can_advance (workers : 0 < w) (state : Nat × Nat) (work : state ≠ (0, 0)) :
    ∃ next, Advance w state next := by
  obtain ⟨q, a⟩ := state
  cases a with
  | succ a => exact ⟨_, .finish q a⟩
  | zero =>
    cases q with
    | zero => contradiction
    | succ q => exact ⟨_, .enter q 0 workers⟩

/-- Every choice of enabled caller terminates. The constructor for a live
    state requires an enabled transition and completion after every transition. -/
inductive Completes (w : Nat) : Nat × Nat → Prop where
  | done : Completes w (0, 0)
  | live (enabled : ∃ next, Advance w state next)
      (rest : ∀ next, Advance w state next → Completes w next) : Completes w state

theorem all_callers_complete (workers : 0 < w) (state : Nat × Nat) : Completes w state := by
  by_cases h : state = (0, 0)
  · subst state
    exact .done
  · apply Completes.live (caller_can_advance workers state h)
    intro next step
    exact all_callers_complete workers next
termination_by remaining state
decreasing_by have := advance_decreases step; omega

theorem saturated_pool_completes (workers : 0 < w) (callers : w ≤ n) :
    Completes w (n - w, w) ∧ remaining (n - w, w) = 2 * n - w := by
  exact ⟨all_callers_complete workers _, by simp [remaining]; omega⟩

end RapierVerify.DeferredBvhSchedule
