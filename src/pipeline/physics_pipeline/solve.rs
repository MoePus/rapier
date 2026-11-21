// Formal source pin: formal/tla/DeferredBvhSchedule.cfg sha256:92f0f54cf35a9512421827c063f0cb9ab86a08bdc2639d9741621aa76357010d
// Formal source pin: formal/RapierVerify/DeferredBvhSchedule.lean sha256:d7fd93458bdf31de8d67da3ed3a0d6c0417e819921d6545880d396820423cdc7
// Formal source pin: formal/tla/DeferredBvhSchedule.tla sha256:3f27b96ad4747abfaf860276e0474a9ab0c959d246251e9a2ce4f773bfd71285
//! Per-substep pipeline stages: broad/narrow-phase collision detection and the
//! island build + staged velocity constraint solve.

use crate::alloc_prelude::*;

use crate::dynamics::{
    ImpulseJointSet, IntegrationParameters, IslandManager, MultibodyJointSet, RigidBodySet,
    SoftBodySet,
};
use crate::geometry::{BroadPhaseBvh, ColliderHandle, ColliderSet, NarrowPhase};
use crate::math::{Real, Vector};
use crate::pipeline::{EventHandler, PhysicsHooks};

use super::PhysicsPipeline;

/// What one parallel chunk of the body-update pass reduces to: whether any of its bodies
/// asked for extra solver iterations, its best island-split bid (score, island id), and its
/// sleep observations.
#[cfg(feature = "parallel")]
type BodyUpdateChunkResult = (bool, Option<(Real, u32)>, Vec<(u32, bool)>);

impl PhysicsPipeline {
    pub(super) fn detect_collisions(
        &mut self,
        integration_parameters: &IntegrationParameters,
        islands: &mut IslandManager,
        broad_phase: &mut BroadPhaseBvh,
        narrow_phase: &mut NarrowPhase,
        bodies: &mut RigidBodySet,
        colliders: &mut ColliderSet,
        impulse_joints: &ImpulseJointSet,
        multibody_joints: &MultibodyJointSet,
        modified_colliders: &[ColliderHandle],
        removed_colliders: &[ColliderHandle],
        hooks: &dyn PhysicsHooks,
        events: &dyn EventHandler,
        handle_user_changes: bool,
        soft_bodies: &SoftBodySet,
    ) {
        self.counters.stages.collision_detection_time.resume();
        self.counters.cd.broad_phase_time.resume();

        // A tree-optimization pass from a previous call may still be pending.
        self.join_deferred_bvh_optimize(broad_phase);

        // Update broad-phase.
        self.broad_phase_events.clear();
        broad_phase.update(
            integration_parameters,
            colliders,
            bodies,
            modified_colliders,
            removed_colliders,
            &mut self.broad_phase_events,
        );

        self.deferred_bvh = broad_phase.take_deferred_optimize();

        self.counters.cd.broad_phase_time.pause();
        self.counters.cd.narrow_phase_time.resume();

        // Update narrow-phase.
        if handle_user_changes {
            narrow_phase.handle_user_changes(
                Some(islands),
                modified_colliders,
                removed_colliders,
                colliders,
                bodies,
                events,
            );
        }
        narrow_phase.register_pairs(
            Some(islands),
            colliders,
            bodies,
            &self.broad_phase_events,
            events,
        );
        narrow_phase.compute_contacts(
            integration_parameters.prediction_distance(),
            integration_parameters.dt,
            integration_parameters.contact_clustering,
            if integration_parameters.contact_recycling {
                integration_parameters.contact_recycle_distance()
            } else {
                0.0
            },
            islands,
            bodies,
            colliders,
            impulse_joints,
            multibody_joints,
            modified_colliders,
            hooks,
            events,
            Some((soft_bodies, integration_parameters)),
        );
        narrow_phase.compute_intersections(
            islands,
            bodies,
            colliders,
            modified_colliders,
            hooks,
            events,
        );

        self.counters.cd.ncontact_pairs = narrow_phase.contact_graph().graph.edges.len();
        self.counters.cd.narrow_phase_time.pause();
        self.counters.stages.collision_detection_time.pause();
    }

    pub(super) fn build_islands_and_solve_velocity_constraints(
        &mut self,
        gravity: Vector,
        integration_parameters: &IntegrationParameters,
        islands: &mut IslandManager,
        narrow_phase: &mut NarrowPhase,
        bodies: &mut RigidBodySet,
        colliders: &mut ColliderSet,
        impulse_joints: &mut ImpulseJointSet,
        multibody_joints: &mut MultibodyJointSet,
        soft_bodies: &mut SoftBodySet,
        events: &dyn EventHandler,
    ) {
        // Persistent islands, two tiers: a bounded local dual search settles each removal (proves
        // connectivity — common case, island never marked dirty — or peels the detached side at its cost);
        // the rest falls to the deferred union-find split (one island/step), run before the fused traversal so split bids see the post-split state.
        self.counters.stages.island_construction_time.resume();
        islands.persistent.resolve_removals(
            bodies,
            colliders,
            narrow_phase,
            impulse_joints,
            multibody_joints,
            soft_bodies,
            integration_parameters.length_unit,
        );
        islands.persistent.run_pending_split(bodies);
        self.counters.stages.island_construction_time.pause();

        // Single fused traversal of the active bodies: sleep-energy/candidacy update (must
        // run after the narrow-phase wake-ups, before the sleep traversals below) +
        // effective external forces. Pass cost is dominated by body cache lines, not math.
        self.counters.stages.update_time.resume();
        // OR-reduction over the active bodies: does any awake body request
        // extra substeps? Gates the substep-group partition below.
        let mut any_extra_iterations = false;
        // Persistent-island split-candidate bid: the sleepiest body whose island has
        // pending removals nominates it for next step's (single) split.
        // `(sleepiness, island id)`, ties toward the larger id.
        let mut split_bid: Option<(Real, u32)> = None;
        // Deterministic bid reduction: max score wins; ties break toward the larger
        // island id.
        fn better_bid(best: &mut Option<(Real, u32)>, score: Real, island_id: u32) {
            match *best {
                Some((s, id)) if score < s || (score == s && island_id <= id) => {}
                _ => *best = Some((score, island_id)),
            }
        }
        // Sleep observation for the whole-island decision, run-length
        // compressed: consecutive bodies of the same island fold into one
        // `(island id, all eligible so far)` entry.
        let observe = |rb: &crate::dynamics::RigidBody, out: &mut Vec<(u32, bool)>| {
            let island_id = rb.ids.island_id;
            if island_id == crate::dynamics::INVALID_ISLAND {
                return;
            }
            let eligible = rb.activation.is_eligible_for_sleep();
            match out.last_mut() {
                Some((last_id, last_eligible)) if *last_id == island_id => {
                    *last_eligible &= eligible;
                }
                _ => out.push((island_id, eligible)),
            }
        };
        let bid = |rb: &crate::dynamics::RigidBody,
                   persistent: &crate::dynamics::PersistentIslands,
                   best: &mut Option<(Real, u32)>| {
            if rb.activation.is_eligible_for_sleep() {
                let island_id = rb.ids.island_id;
                if island_id != crate::dynamics::INVALID_ISLAND
                    && persistent.split_allowed(island_id)
                {
                    let score = rb.activation.time_since_can_sleep;
                    better_bid(best, score, island_id);
                }
            }
        };
        self.sleep_observations.clear();
        #[cfg(not(feature = "parallel"))]
        {
            let dt = integration_parameters.dt;
            let length_unit = integration_parameters.length_unit;
            let soft_bodies: &SoftBodySet = soft_bodies;
            let observations = &mut self.sleep_observations;
            for handle in islands.active_bodies() {
                let rb = bodies.index_mut_internal(handle);
                IslandManager::update_body_energy(rb, soft_bodies, dt, length_unit);
                let effective_mass = rb.mprops.effective_mass();
                rb.forces
                    .compute_effective_force_and_torque(gravity, effective_mass);
                any_extra_iterations |=
                    rb.additional_solver_iterations() > 0 || rb.additional_pgs_iterations() > 0;
                bid(rb, &islands.persistent, &mut split_bid);
                observe(rb, observations);
            }
        }
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            let dt = integration_parameters.dt;
            let length_unit = integration_parameters.length_unit;
            let soft_bodies: &SoftBodySet = soft_bodies;
            self.active_body_handles.clear();
            self.active_body_handles.extend(islands.active_bodies());
            let raw_bodies = bodies.bodies.raw_mut();
            let persistent = &islands.persistent;
            let chunk_results: Vec<BodyUpdateChunkResult> = self
                .active_body_handles
                .par_chunks(256)
                .map(|chunk| {
                    let mut any_extra = false;
                    let mut chunk_bid = None;
                    let mut observations = Vec::new();
                    for handle in chunk {
                        // SAFETY: every body handle is distinct, so the mutated bodies are disjoint.
                        let rb = unsafe { raw_bodies.get_mut(handle.0) };
                        IslandManager::update_body_energy(rb, soft_bodies, dt, length_unit);
                        let effective_mass = rb.mprops.effective_mass();
                        rb.forces
                            .compute_effective_force_and_torque(gravity, effective_mass);
                        any_extra |= rb.additional_solver_iterations() > 0
                            || rb.additional_pgs_iterations() > 0;
                        bid(rb, persistent, &mut chunk_bid);
                        observe(rb, &mut observations);
                    }
                    (any_extra, chunk_bid, observations)
                })
                .collect();
            // Chunks are collected in order, so the reduction stays deterministic.
            for (any_extra, chunk_bid, observations) in &chunk_results {
                any_extra_iterations |= any_extra;
                if let Some((score, island_id)) = *chunk_bid {
                    better_bid(&mut split_bid, score, island_id);
                }
                self.sleep_observations.extend_from_slice(observations);
            }
        }
        // Promote the winning bid to next step's pending split.
        if let Some((_, island_id)) = split_bid {
            islands.persistent.schedule_split(island_id);
        }
        self.counters.stages.update_time.pause();

        self.counters.stages.island_construction_time.resume();
        // NOTE: islands update must be done after the narrow-phase.
        islands.update_islands(
            bodies,
            colliders,
            narrow_phase,
            impulse_joints,
            multibody_joints,
            soft_bodies,
            &self.sleep_observations,
        );

        // Substep solve-groups: partition the awake body list by effective
        // `additional_solver_iterations`. Must run after `update_islands` (last mutator of the
        // awake list) and before the maintenance below (consumes the body order). No elevated body => one branch.
        islands.update_substep_groups(
            any_extra_iterations,
            bodies,
            narrow_phase,
            colliders,
            impulse_joints,
            multibody_joints,
            soft_bodies,
        );

        self.counters.stages.island_construction_time.pause();

        self.counters
            .stages
            .island_constraints_collection_time
            .resume();
        // Incrementally reconcile the persistent per-color solver contact graph with this
        // step's changed contacts. The assemblies consume the buckets directly — nothing
        // is collected, selected or sorted per step.
        narrow_phase.maintain_solver_contact_graph(islands, bodies, colliders, multibody_joints);
        if !self.joint_selection_primed {
            impulse_joints.invalidate_selection_memo();
            self.joint_selection_primed = true;
        }
        impulse_joints.select_active_interactions(
            islands,
            bodies,
            &mut self.joint_constraint_indices,
        );
        self.counters
            .stages
            .island_constraints_collection_time
            .pause();

        // NOTE: world-space mass-properties are NOT recomputed before the solver: they were
        // updated by `advance_to_final_positions`, the user-changes handler, or multibody forward
        // kinematics; effective forces by the fused traversal above.
        self.counters.stages.solver_time.resume();

        // Solve the single awake island. The staged solver is the only solver: a parallel
        // build fans the colored constraints across `num_threads` workers; otherwise
        // `num_threads` = 1 and it runs inline, skipping all cross-worker coordination.
        if let Some(island_id) = islands.awake_island {
            #[cfg(feature = "parallel")]
            let num_threads = rayon::current_num_threads();
            #[cfg(not(feature = "parallel"))]
            let num_threads = 1;

            let joint_assembly_epoch = impulse_joints.assembly_epoch;
            self.staged_solver.init_and_solve(
                num_threads,
                island_id,
                &mut self.counters,
                gravity,
                integration_parameters,
                islands,
                bodies,
                impulse_joints.joints_mut(),
                &self.joint_constraint_indices,
                joint_assembly_epoch,
                multibody_joints,
                soft_bodies,
                narrow_phase,
                colliders,
            );
            // The soft-body surface contacts live outside the solver contact graph: write their
            // impulses back to the manifolds (contact-force events, warm start) here.
            self.staged_solver
                .soft_constraints
                .writeback_contacts(narrow_phase);
        }

        // Generate contact force events if needed, and update each pair's
        // above-threshold status (the source of `ContactForceEvent::started`).
        narrow_phase.emit_contact_force_events(
            integration_parameters.dt,
            bodies,
            colliders,
            events,
        );

        self.counters.stages.solver_time.pause();
    }
}

#[cfg(all(test, feature = "parallel"))]
#[test]
fn deferred_refit_preserves_tree_and_pair_order() {
    use crate::geometry::{Aabb, ActiveCollisionTypes, BroadPhasePairEvent, ColliderBuilder};
    use parry::partitioning::TraversalAction;

    let replay = |leaves: usize| {
        let params = IntegrationParameters::default();
        let mut broad = BroadPhaseBvh::new();
        let mut colliders = ColliderSet::new();
        let mut bodies = RigidBodySet::new();
        let bounds = |x| Aabb::from_half_extents(Vector::X * x, Vector::splat(0.5));
        for i in 0..leaves {
            let h = colliders.insert(
                ColliderBuilder::ball(0.5)
                    .translation(Vector::X * (4.0 * (i & !1) as Real + (i % 2) as Real * 0.5))
                    .active_collision_types(ActiveCollisionTypes::all()),
            );
            broad.set_aabb(&params, h, bounds(4.0 * i as Real));
        }
        broad.update(&params, &colliders, &bodies, &[], &[], &mut Vec::new());
        // Move odd leaves onto their left neighbor to generate ordered pair additions.
        for (i, (h, _)) in colliders.iter().enumerate() {
            if i % 2 == 1 {
                broad.set_aabb(&params, h, bounds(4.0 * (i - 1) as Real + 0.5));
            }
        }
        let mut pipeline = PhysicsPipeline::new();
        let mut narrow = NarrowPhase::new();
        pipeline.detect_collisions(
            &params,
            &mut IslandManager::new(),
            &mut broad,
            &mut narrow,
            &mut bodies,
            &mut colliders,
            &ImpulseJointSet::new(),
            &MultibodyJointSet::new(),
            &[],
            &[],
            &(),
            &(),
            false,
            &SoftBodySet::new(),
        );
        assert!(pipeline.deferred_bvh.is_some());
        assert_eq!(broad.tree.leaf_count(), 0);
        let pairs: Vec<_> = pipeline
            .broad_phase_events
            .iter()
            .map(|e| match e {
                BroadPhasePairEvent::AddPair(pair) => *pair,
                BroadPhasePairEvent::DeletePair(_) => panic!("unexpected pair deletion"),
            })
            .collect();
        assert_eq!(pairs.len(), leaves / 2);
        pipeline.join_deferred_bvh_optimize(&mut broad);
        let mut nodes = Vec::new();
        broad.tree.traverse_indexed(None, |node, index| {
            nodes.push((index, *node));
            TraversalAction::Continue
        });
        assert_eq!(broad.tree.leaf_count() as usize, leaves);
        let contacts: Vec<_> = narrow
            .contact_pairs()
            .map(|pair| {
                let manifolds = pair.solver_manifolds();
                assert_eq!(manifolds.len(), 1);
                let distance = manifolds[0].points[0].dist;
                assert_eq!(distance, -0.5);
                (pair.collider1, pair.collider2, distance)
            })
            .collect();
        assert_eq!(contacts.len(), leaves / 2);
        (pairs, nodes, contacts)
    };
    for leaves in [2047, 2048, 2100] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let expected = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| replay(leaves));
        for result in pool.broadcast(|_| replay(leaves)) {
            assert_eq!(result, expected);
        }
    }
}
