// Formal source pin: formal/RapierVerify/ContactStabilizationReuse.lean sha256:38c4ea5abdd4aae2a96c0554d575d7eeaf3a730f996204c36b4b7ce75338bb09
//! The stage machine executed by every worker: solver-body init, constraint
//! generation, the per-group substep loop, and the impulse/rigid-body
//! writeback stages.

use core::sync::atomic::Ordering;

#[cfg(feature = "dim3")]
use crate::dynamics::rigid_body::gyroscopic_corrected_angvel;
use crate::dynamics::solver::VelocitySolver;
use crate::dynamics::solver::contact_constraint::ContactWithCoulombFrictionBuilder;
#[cfg(feature = "dim3")]
use crate::dynamics::solver::contact_constraint::ContactWithTwistFrictionBuilder;
use crate::dynamics::solver::joint_constraint::GenericJointConstraintBuilder;
use crate::dynamics::solver::solver_body::SOLVER_BODY_ALLOW_FAST_ROTATION;
use crate::dynamics::solver::solver_contact_graph::ContactRef;
use crate::dynamics::{JointGraphEdge, RigidBodyType, RigidBodyVelocity};
use crate::geometry::ContactManifold;
use crate::math::Real;
use parry::math::SIMD_WIDTH;

use super::solve::solve_pass;
use super::{BODY_BATCH, SharedCtx, chunk_at, stage_batch};

/// Per-full-step angular rotation cap (0.25π ≈ 45°): bodies without
/// `allow_fast_rotation` get their angular velocity clamped each substep so the full-step
/// rotation stays under this (≥ 0.5π per step breaks CCD).
// The cast is a no-op in f64 mode but narrows in f32 mode, so it has to stay.
#[allow(clippy::unnecessary_cast)]
const MAX_ROTATION: Real = core::f64::consts::FRAC_PI_4 as Real;

/// The stage machine executed by every worker. See [`SharedCtx`] for the safety contract.
pub(super) unsafe fn run_worker(ctx: &SharedCtx, worker_id: usize) {
    let has_multibodies = !ctx.multibody_roots.is_empty();
    let sync = ctx.sync;
    let num_chunks = ctx.num_chunks;
    let all_chunks = 0..num_chunks;
    let all_island_bodies = 0..ctx.island_bodies.len();
    // The caller's stage ordinal; every worker passes the same sequence of
    // stage sites, so ordinals agree by construction. See `StageSync`.
    let mut stage = 0;

    /*
     * Stage: initialize solver bodies and their velocity increments (parallel over
     * claimed body slots; each writes solver-body slot i for island body i).
     * Multibodies were initialized in the serial pre-phase.
     */
    {
        let all_fill_slots = 0..ctx.island_bodies.len();
        let stage_work = all_fill_slots.end;
        let mut done = 0;
        while let Some(claimed) = sync.claim(stage, &all_fill_slots, BODY_BATCH, worker_id) {
            let claimed_len = claimed.len();
            for i in claimed {
                let handle = ctx.island_bodies[i];
                if has_multibodies {
                    let multibodies = unsafe { &*ctx.multibodies };
                    if multibodies.rigid_body_link(handle).is_some() {
                        continue;
                    }
                }

                let bodies = unsafe { &*ctx.bodies };
                let rb = &bodies[handle];
                debug_assert_eq!(rb.ids.active_set_id, i as u32);
                unsafe { ctx.solver_bodies.claimed() }.copy_from(i, rb);

                // The per-substep external-force increment, baked with the
                // slot's group substep dt (groups are few; the scan is cheap).
                let slot_dt = ctx
                    .groups
                    .iter()
                    .find(|g| g.bodies.contains(&i))
                    .map(|g| g.dt)
                    .unwrap_or(ctx.groups[0].dt);
                let incr = &mut unsafe { ctx.increments.range_mut(i..i+1) }[0];
                incr.angular = rb.mprops.effective_world_inv_inertia * rb.forces.torque * slot_dt;
                incr.linear = rb.forces.force * rb.mprops.effective_inv_mass * slot_dt;

                // Gyroscopic forces (3D) are applied per-substep by the increment
                // stage; record the body's diagonal local inertia here.
                #[cfg(feature = "dim3")]
                {
                    let gyro = &mut unsafe { ctx.gyro.range_mut(i..i+1) }[0];
                    // Only dynamic bodies: a kinematic body's velocity is
                    // user-prescribed and must not be altered by the solver.
                    if rb.forces.gyroscopic_forces_enabled && rb.is_dynamic() && !rb.is_sleeping() {
                        gyro.principal_inertia = rb.mprops.local_mprops.principal_inertia();
                        gyro.inv_principal_inertia = rb.mprops.local_mprops.inv_principal_inertia;
                        gyro.principal_frame = rb.mprops.local_mprops.principal_inertia_local_frame;
                        gyro.enabled = true;
                        // SAFETY: shared atomic; claimed slots make the writes disjoint.
                        unsafe { &*ctx.any_gyroscopic }.store(true, Ordering::Relaxed);
                    } else {
                        gyro.enabled = false;
                    }
                }
            }
            done += claimed_len;
        }
        // One completion flush per worker per stage: per-batch RMWs on the
        // shared counter measurably throttle scalar builds (4x the chunks).
        sync.complete(stage, done, stage_work);
        stage = sync.sync(stage, stage_work);
    }

    /*
     * Stage: generate SIMD contact constraints (parallel over claimed chunk slots).
     */
    {
        let mut done = 0;
        let mut local_bouncy = false;
        while let Some(claimed) = sync.claim(
            stage,
            &all_chunks,
            stage_batch(all_chunks.end, sync.num_workers),
            worker_id,
        ) {
            let claimed_len = claimed.len();
            let claim_end = claimed.end;
            for chunk_id in claimed {
                // Software prefetch: `store.get` walks a dependent edge → pair → manifold chain
                // per lane and the random-order misses otherwise serialize. Pair headers at
                // distance 2, manifolds at distance 1 (their address needs the header in cache).
                if chunk_id + 2 < claim_end {
                    for r in chunk_at(ctx.chunk_segments, chunk_id + 2) {
                        ctx.store.prefetch_pair(r);
                    }
                }
                if chunk_id + 1 < claim_end {
                    for r in chunk_at(ctx.chunk_segments, chunk_id + 1) {
                        ctx.store.prefetch_manifold(r);
                    }
                }
                // The chunk lanes are the (edge, ordinal) addresses the
                // constraint stores per lane (PADDING for unused lanes, whose
                // manifold gather replicates lane 0).
                let cref_ids = chunk_at(ctx.chunk_segments, chunk_id);
                let manifold_refs: [&ContactManifold; SIMD_WIDTH] = core::array::from_fn(|ii| {
                    let r = if cref_ids[ii].is_padding() {
                        cref_ids[0]
                    } else {
                        cref_ids[ii]
                    };
                    ctx.store.get(r)
                });
                // SAFETY: reads solver bodies (no other writer during this stage),
                //         writes the claimed constraint slot only.
                let solver_bodies = &ctx.solver_bodies;
                let bodies = unsafe {&*ctx.bodies};

                #[cfg(feature = "dim3")]
                if ctx.use_twist {
                    let builder = unsafe { &mut *ctx.twist_builders.add(chunk_id) };
                    let constraint = unsafe { &mut *ctx.twist_constraints.add(chunk_id) };
                    ContactWithTwistFrictionBuilder::generate(
                        cref_ids,
                        manifold_refs,
                        bodies,
                        solver_bodies,
                        builder,
                        constraint,
                    );
                    local_bouncy |= builder.has_bouncy_seed(constraint.num_contacts);
                }
                if !ctx.use_twist {
                    let builder = unsafe { &mut *ctx.coulomb_builders.add(chunk_id) };
                    let constraint = unsafe { &mut *ctx.coulomb_constraints.add(chunk_id) };
                    ContactWithCoulombFrictionBuilder::generate(
                        cref_ids,
                        manifold_refs,
                        bodies,
                        solver_bodies,
                        builder,
                        constraint,
                    );
                    local_bouncy |= builder.has_bouncy_seed(constraint.num_contacts);
                }
            }
            done += claimed_len;
        }
        // Publish this worker's restitution-seed sightings BEFORE the completion flush so
        // every worker reads a settled value after the stage barrier.
        if local_bouncy {
            unsafe { &*ctx.any_bouncy }.store(true, Ordering::Relaxed);
        }
        // One completion flush per worker per stage: per-batch RMWs on the
        // shared counter measurably throttle scalar builds (4x the chunks).
        sync.complete(stage, done, num_chunks);
        stage = sync.sync(stage, num_chunks);
    }

    /*
     * Group ring: each substep solve-group runs its whole substep loop in turn on its own
     * slots/chunks/colors/builders. Groups are ordered by decreasing substep count, so
     * lower-cadence groups see higher-cadence bodies at end-of-step poses; every worker walks
     * the identical group/substep/stage sequence, keeping the `StageSync` ordinals in lockstep.
     */
    // Whether any island body has gyroscopic forces enabled. Set by the body-copy
    // stage above and published by its barrier, so every worker reads the same
    // value; gyro-free islands (the common case) skip the per-substep pass.
    #[cfg(feature = "dim3")]
    let has_gyroscopic = unsafe { &*ctx.any_gyroscopic }.load(Ordering::Relaxed);
    // Whether any contact constraint captured a restitution seed, published by the
    // constraint-generation barrier so every worker agrees. Bounce-free steps (the common
    // case) skip the end-of-step restitution stages entirely.
    let has_bouncy = unsafe { &*ctx.any_bouncy }.load(Ordering::Relaxed);
    let has_soft = !ctx.soft_constraints.is_empty();
    // Soft bodies solved by the FEM path: their implicit elastic step is one stage per substep,
    // and their pass stages live in `solve_pass`. Read-only during the solve, so every worker
    // takes the same branches.
    #[cfg(feature = "fem")]
    let has_fem = !unsafe { &*ctx.soft_fem }.is_empty();

    /*
     * Stage: the FEM bodies' step factorization and the responses of the constraints acting on
     * them (parallel over the FEM bodies, each writing its own system, response ranges and
     * constraint-side gains). Runs before the substeps, whose constraint updates read the gains.
     */
    #[cfg(feature = "fem")]
    if has_fem {
        let soft_fem = unsafe { &*ctx.soft_fem };
        let all_bodies = 0..soft_fem.num_active();
        let stage_work = all_bodies.len();
        let mut done = 0;
        while let Some(claimed) = sync.claim(stage, &all_bodies, 1, worker_id) {
            let claimed_len = claimed.len();
            for index in claimed {
                // SAFETY: one worker per claimed index; the body writes only its own system,
                // pool ranges and constraint sides.
                unsafe { soft_fem.compute_responses(index, &mut ctx.soft_constraints.claimed()) };
            }
            done += claimed_len;
        }
        sync.complete(stage, done, stage_work);
        stage = sync.sync(stage, stage_work);
    }

    for (group_index, group) in ctx.groups.iter().enumerate() {
        // This group's substep parameters: identical to `base_params` except
        // for the substep dt. Everything dt-derived downstream (soft erp/cfm,
        // rhs, speculative terms, integration) recomputes from this copy.
        let mut gparams = *ctx.base_params;
        gparams.dt = group.dt;
        let params = &gparams;
        let num_substeps = group.num_substeps;
        // This group's claim domains; single-group they span everything, except `group_bodies`
        // (island slots only — the omitted padding tail slots hold zero velocities and
        // increments, so skipping them is behavior-preserving).
        let group_bodies = group.bodies.clone();
        // The per-slot stages (velocity increments, integration) cover the group's rigid slots
        // then its soft-body particle slots, through one virtual index range.
        let group_soft_slots = group.soft_slots.clone();
        let num_group_bodies = group_bodies.len() + group_soft_slots.len();
        let group_slots = 0..num_group_bodies;
        let slot_of = |i: usize| -> usize {
            if i < group_bodies.len() {
                group_bodies.start + i
            } else {
                group_soft_slots.start + (i - group_bodies.len())
            }
        };
        let num_joint_chunks = group.joint_chunks.len();
        let joint_builders = group.joint_builders.clone();
        // Update-stage virtual claim domain: this group's contact chunks,
        // then its SIMD joint chunks, then its scalar joint builders.
        let group_chunks_len = group.chunks.len();
        let all_updates = 0..group_chunks_len + num_joint_chunks + joint_builders.len();

        for substep_id in 0..num_substeps {
            let is_last_substep = substep_id == num_substeps - 1;
            let solved_dt = substep_id as Real * params.dt;

            /*
             * Stage: apply velocity increments (parallel over claimed body slots).
             * Worker 0 also applies the generic (multibody) increments.
             */
            {
                // +1: worker 0's generic increments.
                let stage_work = num_group_bodies + 1;
                let mut done = 0;
                while let Some(claimed) = sync.claim(stage, &group_slots, BODY_BATCH, worker_id) {
                    let mut solver_bodies = unsafe { ctx.solver_bodies.claimed() };
                    let claimed_len = claimed.len();
                    for i in claimed {
                        let i = slot_of(i);
                        let incr = ctx.increments[i];
                        {
                            let vels = &mut solver_bodies.vels[i];
                            vels.linear += incr.linear;
                            vels.angular += incr.angular;
                        }

                        // Per-substep gyroscopic correction (applied every substep
                        // to keep long, skinny bodies stable), using the
                        // orientation integrated by the previous substep.
                        #[cfg(feature = "dim3")]
                        if has_gyroscopic {
                            let gyro = ctx.gyro[i];
                            if gyro.enabled {
                                // World-space principal axes = body rotation ∘ principal frame.
                                let principal_axes =
                                    solver_bodies.poses[i].rotation * gyro.principal_frame;
                                let angular = solver_bodies.vels[i].angular;
                                solver_bodies.vels[i].angular = gyroscopic_corrected_angvel(
                                    angular,
                                    principal_axes,
                                    gyro.principal_inertia,
                                    gyro.inv_principal_inertia,
                                    params.dt,
                                );
                            }
                        }
                    }
                    done += claimed_len;
                }
                // One completion flush per worker per stage: per-batch RMWs on the
                // shared counter measurably throttle scalar builds (4x the chunks).
                sync.complete(stage, done, stage_work);
                if worker_id == 0 {
                    unsafe { *ctx.generic_vels += &*ctx.generic_increments; }
                    sync.complete(stage, 1, stage_work);
                }
                stage = sync.sync(stage, stage_work);
            }

            /*
             * Stage: the FEM soft bodies' implicit elastic step (parallel over the group's FEM
             * bodies): assemble `A = M + h D + h² K` and solve `A Δv = h f - (A - M) v`. One body
             * per claim; nothing else touches its system or particle slots during this stage.
             */
            #[cfg(feature = "fem")]
            if has_fem {
                let soft_fem = unsafe { &*ctx.soft_fem };
                let fem_bodies = soft_fem.group(group_index);
                let stage_work = fem_bodies.len();
                let mut done = 0;
                while let Some(claimed) = sync.claim(stage, &fem_bodies, 1, worker_id) {
                    let solver_bodies = &mut unsafe { ctx.solver_bodies.claimed() };
                    let claimed_len = claimed.len();
                    for index in claimed {
                        // SAFETY: one worker per claimed index; a body writes only its own
                        // particles (soft bodies share no particle).
                        unsafe {
                            soft_fem.predict(index, solver_bodies, &params.soft_bodies.fem);
                        }
                    }
                    done += claimed_len;
                }
                sync.complete(stage, done, stage_work);
                stage = sync.sync(stage, stage_work);
            }

            /*
             * Stage: update constraints from builders (parallel; contact chunks first, then
             * scalar joint builders — each writes only its own constraint slot/rows).
             * Worker 0 also updates the generic joint and generic contact constraints.
             */
            {
                // NOTE: when warm-starting is enabled (the common case), the contact
                //       constraint updates are fused into the warmstart stage below so
                //       each constraint is only swept once per substep.
                let fused_contact_update = params.warmstart_coefficient != 0.0;
                let update_domain = if fused_contact_update {
                    group_chunks_len..all_updates.end
                } else {
                    all_updates.clone()
                };
                let stage_work = update_domain.len() + 1;
                let mut done = 0;
                while let Some(claimed) = sync.claim(
                    stage,
                    &update_domain,
                    stage_batch(update_domain.end - update_domain.start, sync.num_workers),
                    worker_id,
                ) {
                    let solver_bodies = &ctx.solver_bodies;
                    let claimed_len = claimed.len();
                    for idx in claimed {
                        if idx >= group_chunks_len + num_joint_chunks {
                            // SAFETY: each builder is claimed by exactly one worker per
                            // stage and only writes itself (substep-0 GS recording) and
                            // its own constraint rows.
                            let i = joint_builders.start + idx - group_chunks_len - num_joint_chunks;
                            let builder = &mut unsafe { ctx.scalar_builders.range_mut(i..i+1) }[0];
                            let rows = unsafe {ctx.scalar_rows.range_mut(builder.rows.clone())};
                            let warmstart_joints = params
                                .warmstart_joints
                                .then_some(params.warmstart_coefficient);
                            builder.update(
                                params,
                                substep_id,
                                warmstart_joints,
                                solver_bodies,
                                rows,
                            );
                            continue;
                        }
                        if idx >= group_chunks_len {
                            // SIMD joint chunk of this group.
                            // SAFETY: same as the scalar builders.
                            let i = group.joint_chunks.start + idx - group_chunks_len;
                            let builder = &mut unsafe {ctx.wide_builders.range_mut(i..i+1)}[0];
                            let rows = unsafe {ctx.wide_rows.range_mut(builder.rows.clone())};
                            let warmstart_joints = params
                                .warmstart_joints
                                .then_some(params.warmstart_coefficient);
                            builder.update(
                                params,
                                substep_id,
                                warmstart_joints,
                                solver_bodies,
                                rows,
                            );
                            continue;
                        }

                        let chunk_id = group.chunks.start + idx;
                        #[cfg(feature = "dim3")]
                        if ctx.use_twist {
                            let builder = unsafe { &*ctx.twist_builders.add(chunk_id) };
                            builder.update(params, solved_dt, solver_bodies, unsafe { &*ctx.multibodies }, unsafe {
                                &mut *ctx.twist_constraints.add(chunk_id)
                            });
                        }
                        if !ctx.use_twist {
                            let builder = unsafe { &*ctx.coulomb_builders.add(chunk_id) };
                            builder.update(params, solved_dt, solver_bodies, unsafe { &*ctx.multibodies }, unsafe {
                                &mut *ctx.coulomb_constraints.add(chunk_id)
                            });
                        }
                    }
                    done += claimed_len;
                }
                // One completion flush per worker per stage: per-batch RMWs on the
                // shared counter measurably throttle scalar builds (4x the chunks).
                sync.complete(stage, done, stage_work);

                if worker_id == 0 {
                    // Generic (multibody) constraints exist only on the
                    // single-group path (multibody scenes never split).
                    if ctx.groups.len() == 1 {
                        let solver_bodies = &ctx.solver_bodies;
                        let generic_jacobians = unsafe { &mut *ctx.joint_jacobians };
                        let generic_velocity_constraints = unsafe {ctx.generic_joints.range_mut(0..ctx.generic_joints.len())};
                        for builder in ctx.generic_joint_builders {
                            match builder {
                                GenericJointConstraintBuilder::External(b) => b.update(
                                    params,
                                    unsafe { &*ctx.multibodies },
                                    solver_bodies,
                                    generic_jacobians,
                                    generic_velocity_constraints,
                                ),
                                GenericJointConstraintBuilder::Internal(b) => b.update(
                                    params,
                                    unsafe { &*ctx.multibodies },
                                    generic_jacobians,
                                    generic_velocity_constraints,
                                ),
                                GenericJointConstraintBuilder::Empty => {}
                            }
                        }

                        if !fused_contact_update {
                            let solver_bodies = &ctx.solver_bodies;
                            for (builder, constraint) in ctx.generic_contact_builders
                                .iter()
                                .zip(unsafe {ctx.generic_contacts.range_mut(0..ctx.generic_contacts.len())})
                            {
                                builder.update(
                                    params,
                                    solved_dt,
                                    solver_bodies,
                                    unsafe { &*ctx.multibodies },
                                    constraint,
                                );
                            }
                        }
                    }
                    sync.complete(stage, 1, stage_work);
                }
                stage = sync.sync(stage, stage_work);
            }

            /*
             * Stages: warmstart, color by color (parallel within a color: constraints of a
             * same color write disjoint solver bodies).
             */
            if params.warmstart_coefficient != 0.0 {
                for (_, color) in &ctx.color_ranges[group.colors.clone()] {
                    let mut done = 0;
                    while let Some(claimed) = sync.claim(
                        stage,
                        color,
                        stage_batch(color.end - color.start, sync.num_workers),
                        worker_id,
                    ) {
                        let claimed_len = claimed.len();
                        for chunk_id in claimed {
                            let solver_bodies =
                                &mut unsafe { ctx.solver_bodies.claimed() };
                            // Fused per-substep constraint update + warmstart: one sweep
                            // over the constraint memory instead of two.
                            #[cfg(feature = "dim3")]
                            if ctx.use_twist {
                                let builder = unsafe { &*ctx.twist_builders.add(chunk_id) };
                                let constraint =
                                    unsafe { &mut *ctx.twist_constraints.add(chunk_id) };
                                builder.update(
                                    params,
                                    solved_dt,
                                    solver_bodies,
                                    unsafe { &*ctx.multibodies },
                                    constraint,
                                );
                                constraint.warmstart(solver_bodies);
                            }
                            if !ctx.use_twist {
                                let builder = unsafe { &*ctx.coulomb_builders.add(chunk_id) };
                                let constraint =
                                    unsafe { &mut *ctx.coulomb_constraints.add(chunk_id) };
                                builder.update(
                                    params,
                                    solved_dt,
                                    solver_bodies,
                                    unsafe { &*ctx.multibodies },
                                    constraint,
                                );
                                constraint.warmstart(solver_bodies);
                            }
                        }
                        done += claimed_len;
                    }
                    // One completion flush per worker per stage: per-batch RMWs on the
                    // shared counter measurably throttle scalar builds (4x the chunks).
                    sync.complete(stage, done, color.len());
                    stage = sync.sync(stage, color.len());
                }

                // Overflow + generic (multibody) contacts, exclusively on worker 0
                // (fused update + warmstart, like the colored chunks above).
                if worker_id == 0 {
                    for chunk_id in group.overflow.clone() {
                        let solver_bodies = &mut unsafe { ctx.solver_bodies.claimed() };
                        #[cfg(feature = "dim3")]
                        if ctx.use_twist {
                            let builder = unsafe { &*ctx.twist_builders.add(chunk_id) };
                            let constraint = unsafe { &mut *ctx.twist_constraints.add(chunk_id) };
                            builder.update(
                                params,
                                solved_dt,
                                solver_bodies,
                                unsafe { &*ctx.multibodies },
                                constraint,
                            );
                            constraint.warmstart(solver_bodies);
                        }
                        if !ctx.use_twist {
                            let builder = unsafe { &*ctx.coulomb_builders.add(chunk_id) };
                            let constraint = unsafe { &mut *ctx.coulomb_constraints.add(chunk_id) };
                            builder.update(
                                params,
                                solved_dt,
                                solver_bodies,
                                unsafe { &*ctx.multibodies },
                                constraint,
                            );
                            constraint.warmstart(solver_bodies);
                        }
                    }

                    for (builder, c) in ctx.generic_contact_builders
                        .iter()
                        .zip(unsafe {ctx.generic_contacts.range_mut(0..ctx.generic_contacts.len())})
                    {
                        builder.update(params, solved_dt, &ctx.solver_bodies, unsafe {&*ctx.multibodies}, c);
                        c.warmstart(
                            ctx.contact_jacobians,
                            &mut unsafe {ctx.solver_bodies.claimed()},
                            unsafe {&mut *ctx.generic_vels},
                        );
                    }
                    sync.complete(stage, 1, 1);
                }
                stage = sync.sync(stage, 1);
            }

            /*
             * Stages: solve with bias. The group's count includes the extra iterations its bodies
             * request (`RigidBody::additional_pgs_iterations`, 3 by default for soft bodies), so
             * the substep's constraints converge against each other at the same positions.
             */
            for pgs_iter in 0..group.num_pgs_iterations {
                // Joint warm-starting is fused into the first biased pass: each claimed joint
                // applies its warm impulse right before being solved. Soft-body constraints do
                // the same and update their geometry on the first iteration of the pass.
                let warmstart_joints = params.warmstart_joints && pgs_iter == 0;
                let soft_warmstart = (pgs_iter == 0 && params.warmstart_coefficient != 0.0)
                    .then_some(params.warmstart_coefficient);
                stage = unsafe {
                    solve_pass(
                        ctx,
                        group_index,
                        worker_id,
                        stage,
                        false,
                        warmstart_joints,
                        pgs_iter == 0,
                        soft_warmstart,
                        params,
                        None,
                    )
                };
            }

            /*
             * Stage: integrate positions (parallel over claimed body slots).
             * Worker 0 also integrates the multibodies (sole accessor of `bodies` and
             * `multibodies` during this stage).
             */
            {
                // Per-substep speed cap. `max_ang` ties to the *full-step* inv_dt
                // so per-step rotation stays under `MAX_ROTATION` regardless of substep count;
                // clamped in place on the solver body so the cap persists into later substeps
                // and the final velocity writeback.
                let base_params = ctx.base_params;
                let max_lin = base_params.max_linear_velocity();
                let max_ang = MAX_ROTATION * base_params.inv_dt();

                let mut done = 0;
                while let Some(claimed) = sync.claim(stage, &group_slots, BODY_BATCH, worker_id) {
                    let mut solver_bodies = unsafe { ctx.solver_bodies.claimed() };
                    let claimed_len = claimed.len();
                    for i in claimed {
                        let i = slot_of(i);
                        {
                            let vel = &mut solver_bodies.vels[i];
                            if max_lin != Real::MAX {
                                let n = vel.linear.length();
                                if n > max_lin {
                                    vel.linear *= max_lin / n;
                                }
                            }
                            if solver_bodies.flags[i] & SOLVER_BODY_ALLOW_FAST_ROTATION == 0 {
                                #[cfg(feature = "dim2")]
                                if vel.angular.abs() > max_ang {
                                    vel.angular = vel.angular.signum() * max_ang;
                                }
                                #[cfg(feature = "dim3")]
                                {
                                    let n = vel.angular.length();
                                    if n > max_ang {
                                        vel.angular *= max_ang / n;
                                    }
                                }
                            }
                        }

                        let vels = solver_bodies.vels[i];
                        let pose = &mut solver_bodies.poses[i];
                        let new_vels = RigidBodyVelocity {
                            linvel: vels.linear,
                            angvel: vels.angular,
                        };
                        new_vels.integrate_linearized(
                            params.dt,
                            &mut pose.translation,
                            &mut pose.rotation,
                        );
                    }
                    done += claimed_len;
                }
                // One completion flush per worker per stage: per-batch RMWs on the
                // shared counter measurably throttle scalar builds (4x the chunks).
                sync.complete(stage, done, num_group_bodies + 1);

                if worker_id == 0 {
                    if has_multibodies {
                        let bodies = unsafe { &mut *ctx.bodies };
                        let multibodies = unsafe { &mut *ctx.multibodies };
                        VelocitySolver::integrate_multibody_positions(
                            ctx.multibody_roots,
                            unsafe { &*ctx.generic_vels },
                            unsafe { &mut *ctx.generic_increments },
                            params,
                            is_last_substep,
                            bodies,
                            multibodies,
                        );
                    }
                    sync.complete(stage, 1, num_group_bodies + 1);
                }
                stage = sync.sync(stage, num_group_bodies + 1);
            }

            /*
             * Stages: solve without bias.
             */
            for stab_iter in 0..params.num_internal_stabilization_iterations {
                stage = unsafe {
                    solve_pass(
                        ctx,
                        group_index,
                        worker_id,
                        stage,
                        true,
                        false,
                        stab_iter == 0,
                        None,
                        params,
                        (stab_iter == 0).then_some(solved_dt + params.dt),
                    )
                };
            }
        }

        /*
         * Stages: end-of-step restitution, color by color (box2d-style). Applied ONCE after
         * all substeps, gated on the point having applied an impulse: inside the substep rhs
         * the speculative `dist * inv_dt` slack would truncate the bounce.
         */
        if has_bouncy {
            for (_, color) in &ctx.color_ranges[group.colors.clone()] {
                let mut done = 0;
                while let Some(claimed) = sync.claim(
                    stage,
                    color,
                    stage_batch(color.end - color.start, sync.num_workers),
                    worker_id,
                ) {
                    let claimed_len = claimed.len();
                    for chunk_id in claimed {
                        // SAFETY: constraints of a same color touch pairwise-disjoint bodies.
                        let solver_bodies = &mut unsafe { ctx.solver_bodies.claimed() };
                        #[cfg(feature = "dim3")]
                        if ctx.use_twist {
                            let builder = unsafe { &*ctx.twist_builders.add(chunk_id) };
                            builder.apply_restitution(
                                unsafe { &mut *ctx.twist_constraints.add(chunk_id) },
                                solver_bodies,
                            );
                        }
                        if !ctx.use_twist {
                            let builder = unsafe { &*ctx.coulomb_builders.add(chunk_id) };
                            builder.apply_restitution(
                                unsafe { &mut *ctx.coulomb_constraints.add(chunk_id) },
                                solver_bodies,
                            );
                        }
                    }
                    done += claimed_len;
                }
                // One completion flush per worker per stage (see the warmstart stages).
                sync.complete(stage, done, color.len());
                stage = sync.sync(stage, color.len());
            }

            // Overflow + generic (multibody) contacts, exclusively on worker 0.
            if worker_id == 0 {
                for chunk_id in group.overflow.clone() {
                    let solver_bodies = &mut unsafe { ctx.solver_bodies.claimed() };
                    #[cfg(feature = "dim3")]
                    if ctx.use_twist {
                        let builder = unsafe { &*ctx.twist_builders.add(chunk_id) };
                        builder.apply_restitution(
                            unsafe { &mut *ctx.twist_constraints.add(chunk_id) },
                            solver_bodies,
                        );
                    }
                    if !ctx.use_twist {
                        let builder = unsafe { &*ctx.coulomb_builders.add(chunk_id) };
                        builder.apply_restitution(
                            unsafe { &mut *ctx.coulomb_constraints.add(chunk_id) },
                            solver_bodies,
                        );
                    }
                }

                // Generic constraints exist only on the single-group path.
                if ctx.groups.len() == 1 {
                    for (builder, c) in ctx.generic_contact_builders
                        .iter()
                        .zip(unsafe {ctx.generic_contacts.range_mut(0..ctx.generic_contacts.len())})
                    {
                        builder.apply_restitution(
                            c,
                            ctx.contact_jacobians,
                            &mut unsafe {ctx.solver_bodies.claimed()},
                            unsafe {&mut *ctx.generic_vels},
                        );
                    }
                }
                sync.complete(stage, 1, 1);
            }
            stage = sync.sync(stage, 1);
        }
    }

    /*
     * Stage: write impulses back to the manifolds (parallel; each chunk writes only its own
     * manifolds, padding lanes skipped). Worker 0 also writes back the joint and generic
     * contact impulses (disjoint from the chunk manifolds).
     */
    {
        let mut done = 0;
        while let Some(claimed) = sync.claim(
            stage,
            &all_chunks,
            stage_batch(all_chunks.end, sync.num_workers),
            worker_id,
        ) {
            let claimed_len = claimed.len();
            let claim_end = claimed.end;
            // Same two-distance software prefetch as the constraint-generation
            // stage: the impulse writeback walks the same dependent
            // edge → pair → manifold chain per lane.
            let manifold_ids_of = |chunk_id: usize| -> [ContactRef; SIMD_WIDTH] {
                #[cfg(feature = "dim3")]
                if ctx.use_twist {
                    return unsafe { (*ctx.twist_constraints.add(chunk_id)).manifold_id };
                }
                unsafe { (*ctx.coulomb_constraints.add(chunk_id)).manifold_id }
            };
            for chunk_id in claimed {
                if chunk_id + 2 < claim_end {
                    for r in manifold_ids_of(chunk_id + 2) {
                        ctx.store.prefetch_pair(r);
                    }
                }
                if chunk_id + 1 < claim_end {
                    for r in manifold_ids_of(chunk_id + 1) {
                        ctx.store.prefetch_manifold(r);
                    }
                }
                #[cfg(feature = "dim3")]
                if ctx.use_twist {
                    unsafe { (*ctx.twist_constraints.add(chunk_id)).writeback_impulses(ctx.store) };
                }
                if !ctx.use_twist {
                    unsafe {
                        (*ctx.coulomb_constraints.add(chunk_id)).writeback_impulses(ctx.store)
                    };
                }
            }
            done += claimed_len;
        }
        // One completion flush per worker per stage: per-batch RMWs on the
        // shared counter measurably throttle scalar builds (4x the chunks).
        sync.complete(stage, done, num_chunks + 1);

        if worker_id == 0 {
            let joints_all: &mut [JointGraphEdge] =
                unsafe { core::slice::from_raw_parts_mut(ctx.joints, ctx.num_joints) };
            for row in unsafe {ctx.generic_joints.range_mut(0..ctx.generic_joints.len())} {
                row.writeback_impulses(joints_all);
            }
            for i in 0..ctx.scalar_builders.len() {
                for row in unsafe {ctx.scalar_rows.range_mut(ctx.scalar_builders[i].rows.clone())} {
                    row.writeback_impulses(joints_all);
                }
            }
            for i in 0..ctx.wide_builders.len() {
                for row in unsafe {ctx.wide_rows.range_mut(ctx.wide_builders[i].rows.clone())} {
                    row.writeback_impulses(joints_all);
                }
            }
            for c in unsafe {ctx.generic_contacts.range_mut(0..ctx.generic_contacts.len())} {
                c.writeback_impulses(ctx.store);
            }
            unsafe {
                *ctx.body_entries.get() = (*ctx.bodies).bodies.raw_mut();
            }
            sync.complete(stage, 1, num_chunks + 1);
        }
        stage = sync.sync(stage, num_chunks + 1);
    }

    /*
     * A claim owns one complete soft body, including the element impulses and particles.
     */
    if has_soft {
        let soft = &ctx.soft_constraints;
        let awake = 0..soft.awake.len();
        let mut done = 0;
        while let Some(claimed) = sync.claim(stage, &awake, 1, worker_id) {
            done += claimed.len();
            for ai in claimed {
                unsafe {
                    soft.writeback_constraints(ai, ctx.base_params.dt);
                    soft.writeback_particles(ai, &ctx.solver_bodies, ctx.base_params.dt);
                }
            }
        }
        sync.complete(stage, done, awake.len());
        stage = sync.sync(stage, awake.len());
        if worker_id == 0 {
            soft.writeback_bodies();
            sync.complete(stage, 1, 1);
        }
        stage = sync.sync(stage, 1);
    }

    /*
     * Stage: write the FEM soft bodies' per-cell state back (the warm-started polar rotation,
     * the plastic flow and the tearing marks), parallel over the FEM bodies.
     */
    #[cfg(feature = "fem")]
    if has_fem {
        let set = unsafe { &*ctx.soft_fem };
        let all_bodies = 0..set.num_active();
        let stage_work = all_bodies.len();
        let mut done = 0;
        while let Some(claimed) = sync.claim(stage, &all_bodies, 1, worker_id) {
            let claimed_len = claimed.len();
            for index in claimed {
                // SAFETY: one worker per claimed index; a body writes only its own cells.
                unsafe { set.writeback(index, ctx.base_params.dt) };
            }
            done += claimed_len;
        }
        sync.complete(stage, done, stage_work);
        stage = sync.sync(stage, stage_work);
    }

    /*
     * Stage: write velocities and poses back to the rigid-bodies (parallel over
     * claimed island bodies; each writes its own rigid-body). The multibody
     * writeback runs on worker 0 afterwards, exclusively.
     */
    {
        let base_params = ctx.base_params;
        let mut done = 0;
        while let Some(claimed) = sync.claim(stage, &all_island_bodies, BODY_BATCH, worker_id) {
            let claimed_len = claimed.len();
            for i in claimed {
                let handle = ctx.island_bodies[i];
                if has_multibodies {
                    let multibodies = unsafe { &*ctx.multibodies };
                    if multibodies.rigid_body_link(handle).is_some() {
                        continue;
                    }
                }

                let body_entries = unsafe { &*ctx.body_entries.get() };
                let rb = unsafe { body_entries.get_mut(handle.0) };
                let solver_vels = &ctx.solver_bodies.vels[rb.ids.active_set_id as usize];
                let solver_poses = &ctx.solver_bodies.poses[rb.ids.active_set_id as usize];

                let mut new_vels = RigidBodyVelocity {
                    linvel: solver_vels.linear,
                    angvel: solver_vels.angular,
                };
                new_vels = new_vels.apply_damping(base_params.dt, &rb.damping);
                rb.vels = new_vels;

                // NOTE: if it's a position-based kinematic body, don't writeback as we want
                //       to preserve exactly the value given by the user (it might not be
                //       exactly equal to the integrated position because of rounding errors).
                // A soft-frame proxy's pose is not integrated either: the soft-body sync
                // re-derives it exactly from the particles at the end of the step.
                if rb.body_type != RigidBodyType::KinematicPositionBased && !rb.is_soft_frame() {
                    let local_com = -rb.mprops.local_mprops.local_com;
                    rb.pos.next_position = solver_poses.pose().prepend_translation(local_com);
                }

                // Capture the post-solve velocity used by the CCD sweep — for *every* dynamic
                // body (fast bodies get CCD vs fixed colliders by default), skipped entirely
                // when CCD is globally off (`max_ccd_substeps == 0`) so those users pay nothing.
                if base_params.max_ccd_substeps != 0 && rb.is_dynamic() && !rb.is_soft_frame() {
                    rb.ccd_vels = rb
                        .pos
                        .interpolate_velocity(base_params.inv_dt(), rb.local_center_of_mass());

                    // Fused post-solve CCD activation (fast-body criterion on the
                    // solved motion): replaces the pipeline's serial post-solve
                    // walk over every active body when no multibody is present.
                    let moving_fast = rb.ccd.is_moving_fast_with_next_position(
                        base_params.dt,
                        &rb.ccd_vels,
                        &rb.pos,
                        rb.mprops.local_mprops.local_com,
                        rb.mprops.max_extent(),
                    );
                    rb.ccd.ccd_active = moving_fast;
                    if moving_fast {
                        // SAFETY: shared atomic; claimed slots make the flag
                        // writes disjoint.
                        unsafe { &*ctx.any_ccd_active }.store(true, Ordering::Relaxed);
                    }
                } else {
                    rb.ccd_vels = RigidBodyVelocity::zero();
                }
            }
            done += claimed_len;
        }
        // One completion flush per worker per stage: per-batch RMWs on the
        // shared counter measurably throttle scalar builds (4x the chunks).
        sync.complete(stage, done, all_island_bodies.end);
        // This sync is still needed: the loop above reads `ctx.multibodies`
        // (link lookups) while the block below takes it mutably.
        stage = sync.sync(stage, all_island_bodies.end);

        if worker_id == 0 && has_multibodies {
            let multibodies = unsafe { &mut *ctx.multibodies };
            for link in ctx.multibody_roots {
                let multibody = multibodies
                    .get_multibody_mut_internal(link.multibody)
                    .unwrap();
                let solver_vels = unsafe {&*ctx.generic_vels}
                    .rows(multibody.solver_id as usize, multibody.ndofs());
                multibody.velocities.copy_from(&solver_vels);
            }
        }
        // No sync after the multibody-velocity writeback: nothing follows, and
        // the caller's scope join is the final synchronization point.
        let _ = stage;
    }
}

// The f32 SSE replay records the solver's canonical contact order and FP operations.
#[cfg(all(
    test,
    feature = "dim3",
    feature = "f32",
    target_arch = "x86_64",
    not(any(
        feature = "block-solver",
        feature = "simd8",
        feature = "enhanced-determinism",
        target_feature = "fma"
    ))
))]
#[test]
fn sliding_stack_stabilization() {
    use crate::prelude::*;
    use alloc::vec::Vec;

    for model in [FrictionModel::Simplified, FrictionModel::Coulomb] {
        let mut fingerprints = Vec::new();
        for z in [0, 1, 2, 4] {
            let mut world = PhysicsWorld::new();
            world.integration_parameters.friction_model = model;
            world.integration_parameters.num_solver_iterations = 3;
            world
                .integration_parameters
                .num_internal_stabilization_iterations = z;
            // The ground contacts fill a parallel color. A single top box
            // adds a conflicting pair in the worker-0 tail.
            world.insert_collider(ColliderBuilder::cuboid(512.0, 0.5, 2.0), None);
            for i in 0..129 {
                let pos = if i == 128 {
                    Vector::new(0.1, 1.95, 0.0)
                } else {
                    Vector::new(i as f32 * 3.0, 0.98, 0.0)
                };
                let rb = world.insert_body(
                    RigidBodyBuilder::dynamic()
                        .translation(pos)
                        .linvel(Vector::new(0.75, -0.4, 0.1))
                        .angvel(Vector::new(0.2, 0.4, -0.3)),
                );
                world.insert_collider(ColliderBuilder::cuboid(0.5, 0.5, 0.5), Some(rb));
            }
            let mut hash = 0xcbf29ce484222325u64;
            let mut record =
                |v: f32| hash = (hash ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3);
            for _ in 0..2 {
                world.step();
                for (_, rb) in world.bodies.iter() {
                    for x in rb
                        .translation()
                        .to_array()
                        .into_iter()
                        .chain(rb.rotation().to_array())
                        .chain(rb.linvel().to_array())
                        .chain(rb.angvel().to_array())
                    {
                        record(x);
                    }
                }
                let mut pairs: Vec<_> = world.narrow_phase.contact_pairs().collect();
                pairs.sort_by_key(|p| (p.collider1.into_raw_parts(), p.collider2.into_raw_parts()));
                assert_eq!(pairs.len(), 129);
                for pair in pairs {
                    for manifold in pair.solver_manifolds() {
                        for pt in &manifold.points {
                            let d = &pt.data;
                            for x in [d.impulse, d.warmstart_impulse, d.warmstart_twist_impulse]
                                .into_iter()
                                .chain(d.tangent_impulse.iter().copied())
                                .chain(d.warmstart_tangent_impulse.iter().copied())
                                .chain(d.warmstart_tangent_world.to_array())
                            {
                                record(x);
                            }
                        }
                    }
                }
            }
            fingerprints.push(hash);
        }
        let expected = match model {
            FrictionModel::Simplified => [
                5749290036996658376,
                14170594004392073662,
                10434942951641606807,
                18421851514153909798,
            ],
            FrictionModel::Coulomb => [
                14417626028479161268,
                17346031781961039744,
                17420870448926357176,
                14197062484237617717,
            ],
        };
        assert_eq!(fingerprints, expected, "{model:?}");
    }
}
