\* Formal source pin: src/geometry/broad_phase_bvh/mod.rs sha256:b5daead831c578f050178de42700de157b62c89653cb281dbe9e05349146c6ce
\* Formal source pin: src/pipeline/physics_pipeline/solve.rs sha256:7567d4b523702f869d5e449eb37c6538c8446102b33e1d815206dc4609759ebe
\* Formal source pin: src/pipeline/physics_pipeline/mod.rs sha256:edc9493761676dd0fc1011adfa8e9904eda4c94508259e66b22a62f19c3179d5
------------------------- MODULE DeferredBvhSchedule -------------------------
EXTENDS Integers, FiniteSets, Sequences

CONSTANT Passes
VARIABLES w, n, pc, slot, pending, observed
vars == <<w, n, pc, slot, pending, observed>>
Scenes == 1..n
Active == {i \in Scenes : pc[i] \notin {"Queued", "Done"}}
AllStepsComplete == \A i \in Scenes : pc[i] = "Done"
Empty == -1

Init ==
    /\ w \in 1..3 /\ n \in w..(w + 1)
    /\ pc = [i \in Scenes |-> IF i <= w THEN "Traverse" ELSE "Queued"]
    /\ slot = [i \in Scenes |-> i]
    /\ pending = [i \in Scenes |-> Empty]
    /\ observed = [i \in Scenes |-> <<>>]

Advance(i) ==
    /\ UNCHANGED <<w, n>>
    /\ CASE pc[i] = "Queued" /\ Cardinality(Active) < w ->
               /\ pc' = [pc EXCEPT ![i] = "Traverse"]
               /\ UNCHANGED <<slot, pending, observed>>
         [] pc[i] = "Traverse" ->
               /\ observed' = [observed EXCEPT ![i] = Append(@, slot[i])]
               /\ pc' = [pc EXCEPT ![i] = "Checkout"]
               /\ UNCHANGED <<slot, pending>>
         [] pc[i] = "Checkout" ->
               /\ pending' = [pending EXCEPT ![i] = slot[i]]
               /\ slot' = [slot EXCEPT ![i] = Empty]
               /\ pc' = [pc EXCEPT ![i] = "AwaitConsumer"]
               /\ UNCHANGED observed
         [] pc[i] = "AwaitConsumer" ->
               /\ pending' = [pending EXCEPT ![i] = @ + 1]
               /\ pc' = [pc EXCEPT ![i] = "Return"]
               /\ UNCHANGED <<slot, observed>>
         [] pc[i] = "Return" ->
               /\ slot' = [slot EXCEPT ![i] = pending[i]]
               /\ pending' = [pending EXCEPT ![i] = Empty]
               /\ pc' = [pc EXCEPT ![i] = IF Len(observed[i]) = Passes THEN "Done" ELSE "Traverse"]
               /\ UNCHANGED observed
         [] OTHER -> FALSE

Work == \E i \in Scenes : Advance(i)
Next == Work \/ (AllStepsComplete /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars /\ WF_vars(Work)

WorkerBound == Cardinality(Active) <= w
ExclusiveTreeOwnership ==
    \A i \in Scenes :
        IF pc[i] \in {"AwaitConsumer", "Return"}
        THEN slot[i] = Empty /\ pending[i] # Empty
        ELSE pending[i] = Empty /\ slot[i] # Empty
TraversalOrder ==
    \A i \in Scenes : \A k \in 1..Len(observed[i]) : observed[i][k] = i + k - 1
ConsumerReceivesRefit ==
    \A i \in Scenes :
        LET version == i + Len(observed[i]) IN
        CASE pc[i] = "AwaitConsumer" -> pending[i] = version - 1
          [] pc[i] = "Return" -> pending[i] = version
          [] pc[i] = "Checkout" -> slot[i] = version - 1
          [] OTHER -> slot[i] = version
AllPassesRun == \A i \in Scenes : pc[i] = "Done" => Len(observed[i]) = Passes
InlineIsLocal == ~AllStepsComplete => ENABLED Work
InlineProgressWithoutWorkers == <>AllStepsComplete
=============================================================================
