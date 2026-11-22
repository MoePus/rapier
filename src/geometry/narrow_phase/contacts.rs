// Formal source pin: formal/RapierVerify/ContactStabilizationReuse.lean sha256:38c4ea5abdd4aae2a96c0554d575d7eeaf3a730f996204c36b4b7ce75338bb09
//! `NarrowPhase::compute_contacts`: the per-step contact-update drivers
//! (single-threaded and chunked traversal over the update
//! candidates), plus the deferred solver-graph coloring pass.

use super::pair_update::{
    self, HintsPtr, OUTCOME_CLEARED_IN_GRAPH, OUTCOME_FULL, OUTCOME_FULL_COMPOSITE,
    OUTCOME_RECYCLED_REQUALIFIED, PairTransition,
};
use super::soft_contacts::SoftDetectionCtx;
use super::{
    NarrowPhase, assign_pair_solver_color, clear_pair_solver_color, collect_pairs_to_update,
    pack_color_body_info, strong_wake_sleeping_side, unpack_color_body_info,
};
use crate::alloc_prelude::*;
use crate::dynamics::{
    ImpulseJointSet, IntegrationParameters, IslandManager, MultibodyJointSet, RigidBodySet,
    SoftBodySet,
};
use crate::geometry::{ColliderHandle, ColliderSet, ContactPair};
use crate::math::Real;
#[cfg(all(feature = "parallel", feature = "unsync-callbacks"))]
use crate::pipeline::ActiveHooks;
use crate::pipeline::{ActiveEvents, EventHandler, PhysicsHooks};

impl NarrowPhase {
    pub(crate) fn compute_contacts(
        &mut self,
        prediction_distance: Real,
        dt: Real,
        contact_clustering: bool,
        // Contact-recycling drift threshold; `0.0` disables recycling.
        contact_recycle_distance: Real,
        islands: &mut IslandManager,
        bodies: &mut RigidBodySet,
        colliders: &ColliderSet,
        impulse_joints: &ImpulseJointSet,
        multibody_joints: &MultibodyJointSet,
        modified_colliders: &[ColliderHandle],
        hooks: &dyn PhysicsHooks,
        events: &dyn EventHandler,
        // The soft bodies and the step's parameters: the soft contact detection runs on
        // the soft-surface pairs and, after the transitions, on the awake self-colliding
        // meshes (`None`: no soft contact detection, as in the collision pipeline).
        soft_bodies: Option<(&SoftBodySet, &IntegrationParameters)>,
    ) {
        self.update_awake_body_mask(islands);
        let awake_body_mask = core::mem::take(&mut self.awake_body_mask);
        let soft_ctx = soft_bodies.map(|(soft_bodies, params)| SoftDetectionCtx {
            soft_bodies,
            bodies: &*bodies,
            colliders,
            params,
            dt,
        });
        let soft_ctx = soft_ctx.as_ref();

        // The solver hints follow the contact-graph edge indexing; removals are
        // mirrored eagerly, so this resize only matters for appended pairs (their
        // hint is written by the pair-update below) and after a deserialization.
        self.pair_solver_hints
            .resize(self.contact_graph.graph.edges.len(), 0);
        let hints_ptr = HintsPtr(self.pair_solver_hints.as_mut_ptr());
        let hints_ptr = &hints_ptr;

        let query_dispatcher = &*self.query_dispatcher;

        // Edges fully updated this step (bucket membership may have changed) for the
        // incremental maintenance of `solver_contact_graph`; the parallel path
        // collects them through its fold/reduce below.
        let mut solver_graph_dirty = {
            let mut d = core::mem::take(&mut self.solver_graph_dirty);
            d.clear();
            d
        };
        // Set when any composite pair (unstable manifold ordinals) was fully
        // updated this step, forcing a from-scratch solver-graph rebuild.
        let mut force_full_rebuild = false;

        // Only iterate on pairs involving at least one changed collider instead of
        // the whole graph, which can be very large when most pairs are asleep.
        let mut update_candidates = core::mem::take(&mut self.update_candidates);
        collect_pairs_to_update(
            &mut update_candidates,
            &self.graph_indices,
            &self.contact_graph.graph,
            islands,
            bodies,
            colliders,
            modified_colliders,
            |gid| gid.contact_graph_index,
        );

        // Begin/end-touch transitions detected during the update; applied by the
        // sorted post-loop pass (see `PairTransition`).
        let mut transitions: Vec<PairTransition> = Vec::new();
        const PREFETCH_AHEAD: usize = 4;
        let prepare = |pair: &mut ContactPair, id, previous_touching, hooks: &dyn PhysicsHooks| {
            pair_update::prepare_pair(pair, id, previous_touching, prediction_distance, dt, contact_recycle_distance,
                bodies, colliders, impulse_joints, multibody_joints, hooks, query_dispatcher,
                &awake_body_mask, hints_ptr, soft_ctx)
        };
        let finish = |pair: &mut ContactPair, id, geometry, hooks: &dyn PhysicsHooks| {
            pair_update::finish_pair(
                pair,
                id,
                geometry,
                prediction_distance,
                dt,
                contact_clustering,
                contact_recycle_distance,
                bodies,
                colliders,
                hooks,
                hints_ptr,
                soft_ctx,
            )
        };

        let record = |dirty: &mut Vec<u32>,
                      rebuild: &mut bool,
                      transitions: &mut Vec<PairTransition>,
                      id,
                      (outcome, transition)| {
            transitions.extend(transition);
            match outcome {
                OUTCOME_RECYCLED_REQUALIFIED | OUTCOME_FULL => dirty.push(id),
                OUTCOME_FULL_COMPOSITE | OUTCOME_CLEARED_IN_GRAPH => {
                    dirty.push(id);
                    *rebuild = true;
                }
                _ => {}
            }
        };
        #[cfg(not(feature = "parallel"))]
        {
            let edges = &mut self.contact_graph.graph.edges;
            for (i, id) in update_candidates.iter().enumerate() {
                if let Some(next_id) = update_candidates.get(i + PREFETCH_AHEAD) {
                    crate::utils::prefetch_read::<2, _>(&edges[*next_id as usize]);
                }
                let pair = &mut edges[*id as usize].weight;
                let geometry = prepare(pair, *id, None, hooks);
                record(
                    &mut solver_graph_dirty,
                    &mut force_full_rebuild,
                    &mut transitions,
                    *id,
                    finish(pair, *id, geometry, hooks),
                );
            }

        }

        #[cfg(feature = "parallel")]
        {
            let edges_ptr = &crate::utils::SyncPtr(self.contact_graph.graph.edges.as_mut_ptr());
            use rayon::prelude::*;
            #[cfg(feature = "unsync-callbacks")]
            let worker_hooks = &();
            #[cfg(not(feature = "unsync-callbacks"))]
            let worker_hooks = hooks;
            const BLOCK: usize = 64;
            let work: usize = update_candidates
                .iter()
                .map(|&id| {
                    let pair = &self.contact_graph.graph.edges[id as usize].weight;
                    if colliders[pair.collider1].shape().shape_type()
                        == crate::geometry::ShapeType::Custom
                        || colliders[pair.collider2].shape().shape_type()
                            == crate::geometry::ShapeType::Custom
                    {
                        BLOCK
                    } else {
                        1
                    }
                })
                .sum();
            let tasks = work.div_ceil(BLOCK).min(rayon::current_num_threads()).max(1);
            let process_block = |chunk: &[u32]| {
                let mut dirty = Vec::new();
                let mut rebuild = false;
                let mut finished = Vec::new();
                #[cfg(feature = "unsync-callbacks")]
                let mut pending = Vec::new();
                for (i, &id) in chunk.iter().enumerate() {
                    if let Some(&next) = chunk.get(i + PREFETCH_AHEAD) {
                        crate::utils::prefetch_read::<2, _>(edges_ptr.add(next as usize) as *const _);
                    }
                    // Candidates are deduplicated before partitioning into chunks.
                    let pair = unsafe { &mut (*edges_ptr.add(id as usize)).weight };
                    #[cfg(feature = "unsync-callbacks")]
                    {
                        let co1 = &colliders[pair.collider1];
                        let co2 = &colliders[pair.collider2];
                        let active = co1.active_hooks() | co2.active_hooks();
                        if active.contains(ActiveHooks::FILTER_CONTACT_PAIRS)
                            || (active.contains(ActiveHooks::MODIFY_SOLVER_CONTACTS)
                                && co1.deformable_mesh_ref.is_some() && co2.deformable_mesh_ref.is_some()) {
                            pending.push((id, None));
                            continue;
                        }
                        if active.contains(ActiveHooks::MODIFY_SOLVER_CONTACTS) {
                            pending.push((id, Some(prepare(pair, id, None, worker_hooks))));
                            continue;
                        }
                    }
                    let geometry = prepare(pair, id, None, worker_hooks);
                    record(
                        &mut dirty,
                        &mut rebuild,
                        &mut finished,
                        id,
                        finish(pair, id, geometry, worker_hooks),
                    );
                }
                (
                    dirty,
                    rebuild,
                    finished,
                    #[cfg(feature = "unsync-callbacks")]
                    pending,
                )
            };
            let (single, blocks) = if tasks == 1 {
                (Some(process_block(&update_candidates)), Vec::new())
            } else {
                let chunks = update_candidates.par_chunks(update_candidates.len().div_ceil(tasks));
                (None, chunks.map(process_block).collect())
            };
            #[cfg(feature = "unsync-callbacks")]
            let initial_rev = hooks.scene_geometry_revision();
            for block in single.into_iter().chain(blocks) {
                solver_graph_dirty.extend(block.0);
                force_full_rebuild |= block.1;
                transitions.extend(block.2);
                // Indexed collection preserves chunk order, including the relative order of
                // filter and modification callbacks when both occur in the same step.
                #[cfg(feature = "unsync-callbacks")]
                for (id, geometry) in block.3 {
                    let pair = unsafe { &mut (*edges_ptr.add(id as usize)).weight };
                    use pair_update::PairGeometry::*;
                    let invalidated = hooks.scene_geometry_revision() != initial_rev && {
                        let co1 = &colliders[pair.collider1];
                        let co2 = &colliders[pair.collider2];
                        let context = crate::pipeline::PairFilterContext {
                            bodies,
                            colliders,
                            rigid_body1: co1.parent.map(|p| p.handle),
                            rigid_body2: co2.parent.map(|p| p.handle),
                            collider1: pair.collider1,
                            collider2: pair.collider2,
                        };
                        hooks.pair_geometry_invalidated(initial_rev, &context, prediction_distance)
                    };
                    let geometry = match geometry {
                        None => prepare(pair, id, None, hooks),
                        Some(prepared) if !invalidated => prepared,
                        Some(unchanged @ Unchanged(_)) => unchanged,
                        Some(Updated { had_contact, .. } | Manifolds { had_contact, .. }) => {
                            // The speculative query may have removed a manifold's graph slot.
                            // Compare the final result with the touching state before either query.
                            force_full_rebuild = true;
                            prepare(pair, id, Some(had_contact), hooks)
                        }
                    };
                    record(
                        &mut solver_graph_dirty,
                        &mut force_full_rebuild,
                        &mut transitions,
                        id,
                        finish(pair, id, geometry, hooks),
                    );
                }
            }
        }

        solver_graph_dirty.sort_unstable();
        self.apply_pair_transitions(&mut transitions, islands, bodies, colliders, events);

        // The self contacts, once the transitions woke the bodies a new pair touches (the context
        // is rebuilt: the transitions borrowed the bodies mutably).
        if let Some((soft_bodies, params)) = soft_bodies {
            let ctx = SoftDetectionCtx {
                soft_bodies,
                bodies: &*bodies,
                colliders,
                params,
                dt,
            };
            self.update_soft_self_contacts(&ctx, bodies);
        }

        self.update_candidates = update_candidates;
        self.awake_body_mask = awake_body_mask;
        self.solver_graph_dirty = solver_graph_dirty;
        if force_full_rebuild {
            self.solver_graph_valid = false;
        }
    }

    /// Applies the begin/end-touch transitions recorded by the pair update, in
    /// sorted edge-id order: event emission, sleeping-side wake-up, solver
    /// coloring, and persistent-island link/unlink. The sort makes the resulting
    /// island and coloring state independent of the update schedule (parallel
    /// completion order or serial iteration order).
    fn apply_pair_transitions(
        &mut self,
        transitions: &mut [PairTransition],
        islands: &mut IslandManager,
        bodies: &mut RigidBodySet,
        colliders: &ColliderSet,
        events: &dyn EventHandler,
    ) {
        transitions.sort_unstable_by_key(|&(edge_id, ..)| edge_id);

        let mut color_todo = core::mem::take(&mut self.solver_color_todo);
        color_todo.clear();
        for &(edge_id, parent1, parent2, any_active_contact) in transitions.iter() {
            {
                let pair = &mut self.contact_graph.graph.edges[edge_id as usize].weight;
                let co1 = &colliders[pair.collider1];
                let co2 = &colliders[pair.collider2];
                let active_events = co1.flags.active_events | co2.flags.active_events;
                if active_events.contains(ActiveEvents::COLLISION_EVENTS) {
                    if any_active_contact {
                        pair.emit_start_event(bodies, colliders, events);
                    } else {
                        pair.emit_stop_event(bodies, colliders, events);
                    }
                }
                // Persistent solver-graph color: begin-touch coloring is deferred to
                // the sorted coloring pass (order-insensitive greedy); end-touch frees
                // its color first so that pass sees it.
                if !any_active_contact {
                    clear_pair_solver_color(&mut self.body_solver_color_masks, pair);
                }
            }

            // Wake rule (whole-island sleep): starts wake unconditionally; stops
            // never wake (touching implies same island, so a moving support means the
            // island is already awake — support loss can't strand a sleeping body).
            if any_active_contact {
                strong_wake_sleeping_side(islands, bodies, parent1, parent2);
                let body_info = |h: Option<crate::dynamics::RigidBodyHandle>| {
                    h.map(|h| {
                        let rb = &bodies[h];
                        (h.into_raw_parts().0, rb.is_fixed())
                    })
                };
                color_todo.push((
                    edge_id,
                    pack_color_body_info(body_info(parent1)),
                    pack_color_body_info(body_info(parent2)),
                ));
            }

            islands.interaction_changed(bodies, parent1, parent2, any_active_contact);
            // Persistent islands: a touching transition links/unlinks the
            // pair's contact edge (link merges the two islands).
            if any_active_contact {
                islands
                    .persistent
                    .link_contact(bodies, edge_id, parent1, parent2);
            } else {
                islands.persistent.unlink_contact(edge_id);
            }
        }
        self.apply_deferred_solver_coloring(&mut color_todo);
        self.solver_color_todo = color_todo;
    }

    /// Greedily colors `color_todo` entries (`(edge id, packed body infos)`, see
    /// [`pack_color_body_info`]) after sorting into canonical `(min, max body id)` order,
    /// making the coloring discovery-order independent (first-fit packs ≈ Δ colors, not ≈ 2Δ).
    fn apply_deferred_solver_coloring(&mut self, color_todo: &mut [(u32, u32, u32)]) {
        let color_id = |i: u32| if i == u32::MAX { u32::MAX } else { i >> 1 };
        color_todo.sort_unstable_by_key(|&(edge, i1, i2)| {
            let (a, b) = (color_id(i1), color_id(i2));
            (((a.min(b) as u64) << 32) | a.max(b) as u64, edge)
        });
        let edges = &mut self.contact_graph.graph.edges;
        let masks = &mut self.body_solver_color_masks;
        for &(edge, i1, i2) in color_todo.iter() {
            assign_pair_solver_color(
                masks,
                &mut edges[edge as usize].weight,
                unpack_color_body_info(i1),
                unpack_color_body_info(i2),
            );
        }
    }
}
