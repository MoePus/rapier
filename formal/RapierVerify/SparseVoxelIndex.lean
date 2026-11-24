-- Rust-Source: bindings/sable/sable_rapier/src/dispatcher.rs sha256:bd8636f00ae0d3d7bfe965444ad42610c8cad17240f52bba495521f526261fbb
-- Rust-Source: bindings/sable/sable_rapier/src/voxel_collider.rs sha256:057647a855f3c24849f7587f77b17601f926ca4f8ea2f5e3bc69ffccdbb5c4cb
-- Rust-Source: bindings/sable/sable_rapier/src/lib.rs sha256:dfa4808c9ea32d998412f131927d2e3d9ed816fdf59f3802d70927e698eef31a
-- Rust-Source: bindings/sable/marten/src/level.rs sha256:a2c67bbab084a2bd0395fe752d2f596e5e5088d1cfd410877c35d139d994a346
-- Rust-Source: bindings/sable/sable_rapier/src/sparse.rs sha256:46376ad6bcb6b94cf971af31809e9b55b7009d9ea611d835442bb20eb844990f
-- Rust-Source: bindings/sable/sable_rapier/src/algo.rs sha256:b5fc5e4f1a696537fa1cdcc2583360fa30ceb6908974f410c98ceb21fad50c4b
-- Rust-Source: bindings/sable/sable_rapier/src/buoyancy.rs sha256:3a7977e43f403a0707cf82fd202525a22623dede6dd663a53e9cef45709ec690
import Std

namespace SparseVoxelIndex

abbrev Point := Fin 3 → Int

structure Box where
  lo : Point
  hi : Point

def Box.Contains (b : Box) (p : Point) : Prop := ∀ i, b.lo i ≤ p i ∧ p i ≤ b.hi i
def Box.Meets (b q : Box) : Prop := ∀ i, b.lo i ≤ q.hi i ∧ q.lo i ≤ b.hi i

instance (b q : Box) : Decidable (b.Meets q) := inferInstanceAs (Decidable (∀ _, _))
instance (b : Box) (p : Point) : Decidable (b.Contains p) := inferInstanceAs (Decidable (∀ _, _))

theorem meets_of_contains {b q : Box} {p : Point} (hb : b.Contains p) (hq : q.Contains p) :
    b.Meets q := fun i => ⟨Int.le_trans (hb i).1 (hq i).2, Int.le_trans (hq i).1 (hb i).2⟩

/-- Finite binary floating-point envelope endpoints can be expressed over a common positive
denominator. Flooring both inclusive endpoints includes the voxel owning each enclosed point,
also on the negative side of the section grid. Inputs are the evaluated transform and inflation. -/
theorem floored_envelope {b : Box} {p : Point} {d : Int} (hd : 0 < d) (h : b.Contains p) :
    (Box.mk (fun i => b.lo i / d) (fun i => b.hi i / d)).Contains (fun i => p i / d) :=
  fun i => ⟨Int.ediv_le_ediv hd (h i).1, Int.ediv_le_ediv hd (h i).2⟩

/-- A component of a fixed quaternion term has a fixed monotonic direction on each
input axis. The diagonal, dot-product and cross-product terms may have different directions.
Coordinates here are the values after conversion to the common binary scale. -/
def directed (positive : Fin 3 → Bool) (a b : Point) :=
  ∀ i, if positive i then a i ≤ b i else b i ≤ a i

theorem corner_extrema (b : Box) (p : Point) (hp : b.Contains p)
    (f : Point → Int) (positive : Fin 3 → Bool)
    (mono : ∀ a c, directed positive a c → f a ≤ f c) :
    f (fun i => if positive i then b.lo i else b.hi i) ≤ f p ∧
    f p ≤ f (fun i => if positive i then b.hi i else b.lo i) := by
  constructor <;> apply mono <;> intro i <;> cases hs : positive i <;> simp [hs, (hp i).1, (hp i).2]

/-- Add the separately enclosed rotation terms in evaluation order. Rounded addition on
finite operands is monotone in both operands, including cancellation near an integer edge. -/
theorem rotated_envelope (add : Int → Int → Int)
    (mono : ∀ a b c d, a ≤ b → c ≤ d → add a c ≤ add b d)
    {a b c loA loB loC hiA hiB hiC : Int}
    (ha : loA ≤ a ∧ a ≤ hiA) (hb : loB ≤ b ∧ b ≤ hiB) (hc : loC ≤ c ∧ c ≤ hiC) :
    add (add loA loB) loC ≤ add (add a b) c ∧ add (add a b) c ≤ add (add hiA hiB) hiC :=
  ⟨mono _ _ _ _ (mono _ _ _ _ ha.1 hb.1) hc.1, mono _ _ _ _ (mono _ _ _ _ ha.2 hb.2) hc.2⟩

/-- Euclidean alignment encloses every cell of the tile, including a full 32-bit span. -/
theorem aligned_tile {x origin size : Int} (hs : 0 < size) :
    let lo := origin + (x - origin) / size * size
    lo ≤ x ∧ x < lo + size := by
  have h := Int.emod_add_ediv_mul (x - origin) size
  have := Int.emod_nonneg (x - origin) (by omega : size ≠ 0)
  have := Int.emod_lt_of_pos (x - origin) hs
  dsimp
  omega

abbrev Slot := Fin 64
abbrev Word := BitVec 64

/-- Deposit the four z bits at lane starts, then expand each one into sixteen x bits. -/
def rowMask (rows : Fin 16) : Word :=
  (((BitVec.ofNat 64 rows.val * 0x0000200040008001) &&& 0x0001000100010001) * 0xffff)

theorem row_mask_exact (rows : Fin 16) (k : Slot) :
    (rowMask rows).getLsbD k.val = rows.val.testBit (k.val / 16) := by
  decide +revert

structure Section where
  origin : Point
  words : Slot → Word
  summary : Word

/-- Once the packed page has been validated, normalizing its air cells and
    accumulating the material masks can share the same left-to-right visit. -/
theorem upload_fold {Cell Page Masks : Type} (occupied : Cell → Bool)
    (store : Page → Cell → Page) (air : Cell) (visit : Masks → Cell → Masks)
    (cells : List Cell) (page : Page) (masks : Masks) :
    cells.foldl (fun (a : Page × Masks) c =>
        if occupied c then (store a.1 c, visit a.2 c) else (store a.1 air, a.2)) (page, masks) =
      (cells.foldl (fun a c => store a (if occupied c then c else air)) page,
       (cells.filter occupied).foldl visit masks) := by
  induction cells generalizing page masks with
  | nil => rfl
  | cons c cs ih => cases h : occupied c <;> simp [h, ih]

/-- Committing the edited leaf once preserves the full index, including all
    masks at other keys. The list contains this section's clipped edits in visit order. -/
theorem section_edit_fold {Key Mask Edit : Type} [DecidableEq Key] (key : Key)
    (index : Key → Mask) (apply : Mask → Edit → Mask) (edits : List Edit) :
    edits.foldl (fun table e k => if k = key then apply (table key) e else table k) index =
      fun k => if k = key then edits.foldl apply (index key) else index k := by
  induction edits generalizing index with
  | nil => funext k; by_cases h : k = key <;> simp [h]
  | cons e es ih =>
    rw [List.foldl_cons, ih]
    funext k
    by_cases h : k = key <;> simp [h]

/-- Chunk payload order is x + 16z + 256y. -/
def Section.cell (s : Section) (w k : Slot) : Point :=
  fun i => s.origin i + (match i.val with
    | 0 => k.val % 16
    | 1 => w.val / 4
    | _ => 4 * (w.val % 4) + k.val / 16 : Nat)

def bits (v : Word) := (List.finRange 64).filter (fun i => v.getLsbD i.val)

@[simp] theorem mem_bits {v : Word} {k : Slot} : k ∈ bits v ↔ v.getLsbD k.val := by
  simp [bits, List.mem_finRange]

def maskOf (f : Slot → Bool) : Word :=
  (BitVec.ofBoolListLE (List.ofFn f)).setWidth 64

@[simp] theorem read_maskOf (f : Slot → Bool) (i : Slot) : (maskOf f).getLsbD i.val = f i := by
  simp only [maskOf, BitVec.getLsbD_setWidth, i.isLt, decide_true, Bool.true_and,
    BitVec.getLsbD_ofBoolListLE, List.getD_eq_getElem?_getD]
  rw [List.getElem?_ofFn]
  simp [i.isLt]

def validSummary (s : Section) := ∀ w : Slot, s.summary.getLsbD w.val = decide (s.words w ≠ 0)

def Section.occupied (s : Section) (p : Point) : Prop :=
  ∃ w k : Slot, (s.words w).getLsbD k.val ∧ p = s.cell w k

/-- Sparse mask enumeration in SectionMask::query. Only words selected by the nonzero summary
are read. Each emitted cell corresponds to one set bit of the intersection with the query. -/
def Section.query (s : Section) (q : Box) : List Point :=
  (bits s.summary).flatMap fun w =>
    let clipped := maskOf (fun k => decide (q.Contains (s.cell w k)))
    (bits (s.words w &&& clipped)).map (s.cell w)

theorem occupied_candidates_eq {s : Section} (hs : validSummary s) (q : Box) (p : Point) :
    p ∈ s.query q ↔ s.occupied p ∧ q.Contains p := by
  simp only [Section.query, List.mem_flatMap, mem_bits, List.mem_map, BitVec.getLsbD_and,
    read_maskOf, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨w, _, k, ⟨hk, hq⟩, rfl⟩
    exact ⟨⟨w, k, hk, rfl⟩, hq⟩
  · rintro ⟨⟨w, k, hk, rfl⟩, hq⟩
    have hn : s.words w ≠ 0 := by intro h; simp [h] at hk
    exact ⟨w, by rw [hs w]; exact decide_eq_true hn, k, ⟨hk, hq⟩, rfl⟩

/-- Unfolding the integer child indices of a nonempty flat binary section index. Each section
occurs at one leaf. Each stored bound encloses the indexed cells in its subtree. -/
inductive Tree where
  | leaf (box : Box) (cells : Section)
  | fork (box : Box) (left right : Tree)

def Tree.box : Tree → Box
  | .leaf b _ | .fork b _ _ => b

def Tree.occupied : Tree → Point → Prop
  | .leaf _ s, p => s.occupied p
  | .fork _ l r, p => l.occupied p ∨ r.occupied p

def Tree.Valid (t : Tree) : Prop :=
  (∀ p, t.occupied p → t.box.Contains p) ∧
    match t with
    | .leaf _ s => validSummary s
    | .fork _ l r => l.Valid ∧ r.Valid

def Tree.query (q : Box) : Tree → List Point
  | .leaf b s => if b.Meets q then s.query q else []
  | .fork b l r => if b.Meets q then l.query q ++ r.query q else []

theorem sparse_query_complete (t : Tree) (h : t.Valid) (q : Box) (p : Point) :
    p ∈ t.query q ↔ t.occupied p ∧ q.Contains p := by
  have prune (t : Tree) (h : t.Valid) (hm : ¬ t.box.Meets q) : ¬ (t.occupied p ∧ q.Contains p) :=
    by
      cases t <;> exact fun ⟨hp, hq⟩ => hm (meets_of_contains (h.1 p hp) hq)
  induction t with
  | leaf b s =>
    by_cases hm : b.Meets q
    · simpa [Tree.query, hm, Tree.occupied] using occupied_candidates_eq h.2 q p
    · simp [Tree.query, hm, prune _ h hm]
  | fork b l r il ir =>
    by_cases hm : b.Meets q
    · simp only [Tree.query, hm, ite_true, List.mem_append, Tree.occupied]
      exact (or_congr (il h.2.1) (ir h.2.2)).trans or_and_right.symm
    · simp [Tree.query, hm, prune _ h hm]

private theorem cell_injective (s : Section) {w k v j : Slot}
    (h : s.cell w k = s.cell v j) : w = v ∧ k = j := by
  have hx := congrFun h 0
  have hy := congrFun h 1
  have hz := congrFun h 2
  simp [Section.cell] at hx hy hz
  constructor <;> apply Fin.ext <;> omega

private theorem bits_nodup (v : Word) : (bits v).Nodup :=
  (List.nodup_finRange 64).filter _

theorem section_query_nodup (s : Section) (q : Box) : (s.query q).Nodup := by
  apply List.pairwise_flatMap.mpr
  constructor
  · intro w _
    apply List.pairwise_map.mpr
    exact (bits_nodup _).imp fun h eq => h (cell_injective s eq).2
  · apply (bits_nodup _).imp
    intro a b hab x hx y hy he
    obtain ⟨k, _, rfl⟩ := List.mem_map.mp hx
    obtain ⟨j, _, rfl⟩ := List.mem_map.mp hy
    exact hab (cell_injective s he).1

/-- Distinct section keys in the two children own disjoint sets of cells. -/
def Tree.Separated : Tree → Prop
  | .leaf .. => True
  | .fork _ l r => (∀ p, l.occupied p → ¬r.occupied p) ∧ l.Separated ∧ r.Separated

theorem sparse_query_nodup (t : Tree) (v : t.Valid) (d : t.Separated) (q : Box) :
    (t.query q).Nodup := by
  induction t with
  | leaf b s => by_cases h : b.Meets q <;> simp [Tree.query, h, section_query_nodup]
  | fork b l r il ir =>
    by_cases h : b.Meets q
    · simp only [Tree.query, h, ite_true, List.nodup_append]
      exact ⟨il v.2.1 d.2.1, ir v.2.2 d.2.2, fun p hp p' hp' eq => d.1 p
        ((sparse_query_complete _ v.2.1 _ _).mp hp).1
        (eq ▸ ((sparse_query_complete _ v.2.2 _ _).mp hp').1)⟩
    · simp [Tree.query, h]

theorem candidate_pairs_nodup (sources : List Point) (targets : Point → List Point)
    (hs : sources.Nodup) (ht : ∀ p ∈ sources, (targets p).Nodup) :
    (sources.flatMap fun p => (targets p).map (fun t => (t, p))).Nodup := by
  apply List.pairwise_flatMap.mpr
  constructor
  · intro p hp
    apply List.pairwise_map.mpr
    exact (ht p hp).imp fun h eq => h (congrArg Prod.fst eq)
  · apply hs.imp
    intro a b hab x hx y hy he
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hy
    exact hab (congrArg Prod.snd he)

def Box.Encloses (outer inner : Box) : Prop :=
  ∀ i, outer.lo i ≤ inner.lo i ∧ inner.hi i ≤ outer.hi i

theorem Box.Meets.enclosing {b q outer : Box} (h : b.Meets q) (e : outer.Encloses b) :
    outer.Meets q := fun i =>
  ⟨Int.le_trans (e i).1 (h i).1, Int.le_trans (h i).2 (e i).2⟩

def Tree.nested : Tree → Prop
  | .leaf .. => True
  | .fork b l r => b.Encloses l.box ∧ b.Encloses r.box ∧ l.nested ∧ r.nested

def Tree.leafBoxes : Tree → List Box
  | .leaf b _ => [b]
  | .fork _ l r => l.leafBoxes ++ r.leafBoxes

def Tree.queryBoxes (q : Box) : Tree → List Box
  | .leaf b _ => if b.Meets q then [b] else []
  | .fork b l r => if b.Meets q then l.queryBoxes q ++ r.queryBoxes q else []

theorem intersecting_sections (q b : Box) (t : Tree) (h : t.nested) :
    b ∈ t.queryBoxes q ↔ b ∈ t.leafBoxes ∧ b.Meets q := by
  have enclosed (t : Tree) (h : t.nested) (hb : b ∈ t.leafBoxes) (hm : b.Meets q) :
      t.box.Meets q := by
    induction t with
    | leaf box s => exact (show box.Meets q from (List.mem_singleton.mp hb) ▸ hm)
    | fork box l r il ir =>
      rcases List.mem_append.mp hb with hl | hr
      · exact (il h.2.2.1 hl).enclosing h.1
      · exact (ir h.2.2.2 hr).enclosing h.2.1
  induction t with
  | leaf box s =>
    by_cases hm : box.Meets q <;> simp [Tree.queryBoxes, Tree.leafBoxes, hm] <;> grind
  | fork box l r il ir =>
    by_cases hm : box.Meets q
    · simp only [Tree.queryBoxes, hm, ite_true, Tree.leafBoxes, List.mem_append]
      exact (or_congr (il h.2.2.1) (ir h.2.2.2)).trans or_and_right.symm
    · have hn : ¬ (b ∈ (Tree.fork box l r).leafBoxes ∧ b.Meets q) :=
        fun ⟨hb, hq⟩ => hm (enclosed _ h hb hq)
      simp [Tree.queryBoxes, hm, hn]

def Tree.leaves : Tree → Nat
  | .leaf .. => 1
  | .fork _ l r => l.leaves + r.leaves

/-- Counts one integer AABB test per visited node, one section per visited intersecting leaf,
and one occupancy word per selected summary bit. An absent root performs no reads. -/
structure Visits where
  nodes : Nat
  sections : Nat
  words : Nat

def Tree.visits (q : Box) : Tree → Visits
  | .leaf b s => if b.Meets q then ⟨1, 1, (bits s.summary).length⟩ else ⟨1, 0, 0⟩
  | .fork b l r => if b.Meets q then
      let a := l.visits q
      let c := r.visits q
      ⟨1 + a.nodes + c.nodes, a.sections + c.sections, a.words + c.words⟩
    else ⟨1, 0, 0⟩

private theorem positive_leaves (t : Tree) : 0 < t.leaves := by
  induction t <;> simp_all [Tree.leaves] <;> omega

private theorem visits_bound (q : Box) (t : Tree) :
    (t.visits q).nodes + 1 ≤ 2 * t.leaves ∧
    (t.visits q).sections ≤ t.leaves ∧
    (t.visits q).words ≤ 64 * (t.visits q).sections := by
  induction t with
  | leaf b s =>
    have hw := List.length_filter_le (fun k : Slot => s.summary.getLsbD k.val) (List.finRange 64)
    simp only [List.length_finRange] at hw
    by_cases hm : b.Meets q <;> simp [Tree.visits, Tree.leaves, hm]
    exact hw
  | fork b l r il ir =>
    have := positive_leaves l
    by_cases hm : b.Meets q <;> simp [Tree.visits, Tree.leaves, hm] <;> omega

def visits (q : Box) (t : Option Tree) := t.elim (Visits.mk 0 0 0) (Tree.visits q)
def sections (t : Option Tree) := t.elim 0 Tree.leaves

theorem visited_sections_bound (q : Box) (t : Option Tree) :
    (visits q t).nodes ≤ 2 * sections t - 1 ∧ (visits q t).sections ≤ sections t := by
  cases t with
  | none => exact ⟨Nat.le_refl 0, Nat.le_refl 0⟩
  | some t =>
    have := visits_bound q t
    simp [visits, sections]
    omega

theorem visited_words_bound (q : Box) (t : Option Tree) :
    (visits q t).words ≤ 64 * (visits q t).sections := by
  cases t with
  | none => exact Nat.le_refl 0
  | some t => exact (visits_bound q t).2.2

/-- Ancestor envelopes decide whether a leaf query runs. A surviving result retains
the occupied cell's coordinates at every pruning depth. -/
theorem pruned_leaf_exact (s : Section) (hs : validSummary s) (q : Box) (p : Point)
    (ancestors : List Bool) :
    p ∈ (if ancestors.all id then s.query q else []) ↔
      ancestors.all id = true ∧ s.occupied p ∧ q.Contains p := by
  cases ancestors.all id <;> simp [ occupied_candidates_eq hs]

/-- Summing two effects over the same overlaps permits both accumulators to be
updated on each visit. Values here are exact integer-scaled contributions. -/
theorem shared_overlap_fold (samples : List (Int × Int)) (drag lift : Int) :
    samples.foldl (fun a s => (a.1 + s.1, a.2 + s.2)) (drag, lift) =
      (samples.foldl (fun a s => a + s.1) drag, samples.foldl (fun a s => a + s.2) lift) := by
  induction samples generalizing drag lift with
  | nil => rfl
  | cons s tail ih => exact ih _ _

/-- A cached contact transfers its impulse only when both voxel/subbox identities match. -/
theorem manifold_cache_match {Key Impulse : Type} [DecidableEq Key] (key : Key)
    (cache : List (Key × Impulse)) (entry : Key × Impulse)
    (h : cache.find? (fun old => old.1 == key) = some entry) : entry.1 = key := by
  have eq := List.find?_some (p := fun old : Key × Impulse => old.1 == key) h
  exact beq_iff_eq.mp eq

/-- Maximum lever-arm bound `|center - pivot| + half` is monotone under box inclusion, so
the chord-plus-sagitta swept envelope of an outer section encloses every inner voxel's envelope. -/
theorem arm_bound_monotone {loOuter hiOuter loInner hiInner pivot : Int}
    (hLo : loOuter ≤ loInner) (hHi : hiInner ≤ hiOuter) :
    Int.natAbs (loInner + hiInner - 2 * pivot) + (hiInner - loInner) ≤
      Int.natAbs (loOuter + hiOuter - 2 * pivot) + (hiOuter - loOuter) := by
  omega

/-- Pruning source subtrees against a target sparse index preserves every `(source, target)`
overlap whenever the mapped envelope of each enclosing node encloses its children's envelopes. -/
def sweepSource (target : Tree) (env : Box → Box) (cellEnv : Point → Box) : Tree → List (Point × Point)
  | .leaf b s =>
    if (target.query (env b)).isEmpty then []
    else (s.query b).flatMap fun p => (target.query (cellEnv p)).map fun q => (p, q)
  | .fork b l r =>
    if (target.query (env b)).isEmpty then []
    else sweepSource target env cellEnv l ++ sweepSource target env cellEnv r

theorem swept_sections_exact (source target : Tree) (hs : source.Valid)
    (ht : target.Valid) (env : Box → Box) (cellEnv : Point → Box)
    (hMono : ∀ {outer inner}, outer.Encloses inner → (env outer).Encloses (env inner))
    (hCell : ∀ {p}, (env ⟨p, p⟩).Encloses (cellEnv p))
    (p q : Point) :
    (p, q) ∈ sweepSource target env cellEnv source ↔
      source.occupied p ∧ target.occupied q ∧ (cellEnv p).Contains q := by
  have box_encloses_cell {b : Box} (hb : b.Contains p) (hq : (cellEnv p).Contains q) :
      (env b).Contains q := by
    have hm : (env b).Encloses (env ⟨p, p⟩) := hMono hb
    have hc : (env ⟨p, p⟩).Encloses (cellEnv p) := hCell
    exact fun i =>
      ⟨Int.le_trans (hm i).1 (Int.le_trans (hc i).1 (hq i).1),
       Int.le_trans (Int.le_trans (hq i).2 (hc i).2) (hm i).2⟩
  have witness_nonempty {outer : Box} (ho : (env outer).Contains q) (hq : target.occupied q) :
      ¬ (target.query (env outer)).isEmpty = true := by
    intro hemp
    have hm : q ∈ target.query (env outer) := (sparse_query_complete target ht (env outer) q).mpr ⟨hq, ho⟩
    cases hqlist : target.query (env outer) with
    | nil => rw [hqlist] at hm; cases hm
    | cons _ _ => rw [hqlist] at hemp; cases hemp
  induction source with
  | leaf b s =>
    cases hemp : (target.query (env b)).isEmpty with
    | true =>
      simp only [sweepSource, hemp, ite_true, List.not_mem_nil, false_iff, Tree.occupied]
      rintro ⟨hp, hq, hcq⟩
      exact witness_nonempty (box_encloses_cell (hs.1 p hp) hcq) hq hemp
    | false =>
      simp only [sweepSource, hemp, Bool.false_eq_true, ite_false, List.mem_flatMap, List.mem_map,
        Prod.mk.injEq, Tree.occupied]
      constructor
      · rintro ⟨p', hp', q', hq', hp_eq, hq_eq⟩
        cases hp_eq
        cases hq_eq
        have hsp := (occupied_candidates_eq hs.2 b _).mp hp'
        have htq := (sparse_query_complete target ht (cellEnv _) _).mp hq'
        exact ⟨hsp.1, htq.1, htq.2⟩
      · rintro ⟨hp, hq, hcq⟩
        exact ⟨p, (occupied_candidates_eq hs.2 b p).mpr ⟨hp, hs.1 p hp⟩,
          q, (sparse_query_complete target ht (cellEnv p) q).mpr ⟨hq, hcq⟩, rfl, rfl⟩
  | fork b l r il ir =>
    cases hemp : (target.query (env b)).isEmpty with
    | true =>
      simp only [sweepSource, hemp, ite_true, List.not_mem_nil, false_iff]
      rintro ⟨hp, hq, hcq⟩
      exact witness_nonempty (box_encloses_cell (hs.1 p hp) hcq) hq hemp
    | false =>
      simp only [sweepSource, hemp, Bool.false_eq_true, ite_false, List.mem_append, Tree.occupied]
      exact (or_congr (il hs.2.1) (ir hs.2.2)).trans or_and_right.symm

#print axioms arm_bound_monotone
#print axioms swept_sections_exact
#print axioms pruned_leaf_exact
#print axioms row_mask_exact
#print axioms aligned_tile
#print axioms candidate_pairs_nodup
#print axioms sparse_query_nodup
#print axioms corner_extrema
#print axioms rotated_envelope
#print axioms floored_envelope
#print axioms occupied_candidates_eq
#print axioms sparse_query_complete
#print axioms intersecting_sections
#print axioms visited_sections_bound
#print axioms visited_words_bound

end SparseVoxelIndex
