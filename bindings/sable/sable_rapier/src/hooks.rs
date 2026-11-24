// Formal source pin: formal/RapierVerify/ContactStabilizationReuse.lean sha256:38c4ea5abdd4aae2a96c0554d575d7eeaf3a730f996204c36b4b7ce75338bb09
use jni::JavaVM;
use jni::objects::{JDoubleArray, JValue};
use jni::signature::ReturnType;
use jni::sys::{jboolean, jdouble, jint};
use marten::Real;
use marten::level::needs_hooks;
use rapier3d::geometry::Collider;
use rapier3d::glamx::DVec3;
use rapier3d::math::{Pose, Vec3};
use rapier3d::parry::bounding_volume::BoundingVolume;
use rapier3d::pipeline::{
    ContactModificationContext, ModifiableContacts, PairFilterContext, PhysicsHooks,
};
use std::sync::{Arc, RwLock};

use crate::collider::{LevelCollider, compute_local_aabb_from_bounds};
use crate::scene::{LevelColliderID, ManifoldBlocks, SableManifoldInfo, SableSceneData};

thread_local! {
    pub(crate) static JAVA_CONTACT: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub struct SablePhysicsHooks {
    pub scene: std::sync::Weak<crate::PhysicsScene>,
    pub sable_data: Arc<RwLock<SableSceneData>>,
    pub manifold_blocks: Arc<ManifoldBlocks>,
    pub vm: JavaVM,
}

impl PhysicsHooks for SablePhysicsHooks {
    fn scene_geometry_revision(&self) -> u64 {
        self.scene
            .upgrade()
            .unwrap()
            .voxel_revision
            .load(std::sync::atomic::Ordering::Acquire)
    }

    fn pair_geometry_invalidated(
        &self,
        initial_revision: u64,
        context: &PairFilterContext,
        prediction_distance: Real,
    ) -> bool {
        let Some(scene) = self.scene.upgrade() else {
            return false;
        };
        if scene.voxel_revision.load(std::sync::atomic::Ordering::Acquire) == initial_revision {
            return false;
        }
        let (Ok(edits), Ok(sable)) = (scene.callback_edits.lock(), self.sable_data.read()) else {
            return true;
        };
        let co1 = &context.colliders[context.collider1];
        let co2 = &context.colliders[context.collider2];
        let lvl1 = co1.shape().as_shape::<LevelCollider>();
        let lvl2 = co2.shape().as_shape::<LevelCollider>();
        let margin = prediction_distance + 0.15;
        let Some(overlap) = co1
            .compute_collision_aabb(margin)
            .intersection(&co2.compute_collision_aabb(margin))
        else {
            return false;
        };
        let pad = 1.0 + margin;
        edits.iter().any(|&(rev, (owner, lo, hi))| {
            if rev <= initial_revision {
                return false;
            }
            if lo == crate::IVec3::MIN && hi == crate::IVec3::MAX {
                return true;
            }
            match owner {
                None => {
                    if !lvl1.is_some_and(|l| l.id.is_none())
                        && !lvl2.is_some_and(|l| l.id.is_none())
                    {
                        return false;
                    }
                    let world = rapier3d::prelude::Aabb::new(
                        lo.as_vec3() - pad,
                        (hi.as_dvec3() + 1.0).as_vec3() + pad,
                    );
                    overlap.intersects(&world)
                }
                Some(id) => {
                    let Some(com) = sable.level_colliders.get(&id).and_then(|b| b.center_of_mass)
                    else {
                        return true;
                    };
                    let local = compute_local_aabb_from_bounds(lo, hi, com).loosened(pad);
                    (lvl1.is_some_and(|l| l.id == Some(id))
                        && overlap.intersects(&local.transform_by(co1.position())))
                        || (lvl2.is_some_and(|l| l.id == Some(id))
                            && overlap.intersects(&local.transform_by(co2.position())))
                }
            }
        })
    }

    fn modify_solver_contacts(&self, context: &mut ContactModificationContext) {
        let ModifiableContacts::Rigid(manifold) = &mut context.contacts else {
            return;
        };
        if manifold.solver_contacts.is_empty() || !needs_hooks(*manifold.user_data) {
            return;
        }

        let blocks = self.manifold_blocks.pairs.get(&(*manifold.user_data >> 1)).unwrap()
            [manifold.manifold.subshape1 as usize];
        let base_friction = *manifold.friction;
        let collider_a = &context.colliders[context.collider1];
        let collider_b = &context.colliders[context.collider2];
        let level_collider_a = collider_a.shape().as_shape::<LevelCollider>();
        let level_collider_b = collider_b.shape().as_shape::<LevelCollider>();

        let (meta_a, meta_b) = match self.resolve_manifold_sides(
            level_collider_a,
            level_collider_b,
            &blocks,
        ) {
            Some(pair) => pair,
            None => return,
        };

        let needs_per_point = meta_a
            .as_ref()
            .is_some_and(|m| m.fake_velo.is_some() || m.callback.is_some())
            || meta_b
                .as_ref()
                .is_some_and(|m| m.fake_velo.is_some() || m.callback.is_some());
        if !needs_per_point {
            let mut friction_multiplier = 1.0;
            let mut restitution: Real = 0.0;
            for side in [&meta_a, &meta_b].into_iter().flatten() {
                friction_multiplier *= side.friction;
                restitution = restitution.max(side.restitution);
            }
            for contact in manifold.solver_contacts.iter_mut() {
                contact.tangent_velocity = Vec3::ZERO;
            }
            *manifold.friction = base_friction * friction_multiplier;
            *manifold.restitution = manifold.restitution.max(restitution);
            return;
        }

        let body_a = context.rigid_body1.and_then(|h| context.bodies.get(h));
        let body_b = context.rigid_body2.and_then(|h| context.bodies.get(h));
        let mut remove = false;
        for contact in manifold.solver_contacts.iter_mut() {
            let point = contact.anchor1.midpoint(contact.anchor2);
            let mut tangent_velo = Vec3::ZERO;
            let mut velocity = 0.0;
            let mut friction_multiplier = 1.0;

            if let Some(rb) = body_a {
                let mut velo_1 = rb.velocity_at_point(point);
                if let Some(fake) = meta_a.as_ref().and_then(|m| m.fake_velo) {
                    velo_1 += Self::transform_fake_velocity(point, collider_a, fake);
                }
                velocity += velo_1.dot(*manifold.normal);
            }
            if let Some(rb) = body_b {
                let mut velo_2 = rb.velocity_at_point(point);
                if let Some(fake) = meta_b.as_ref().and_then(|m| m.fake_velo) {
                    velo_2 += Self::transform_fake_velocity(point, collider_b, fake);
                }
                velocity -= velo_2.dot(*manifold.normal);
            }

            velocity = velocity.abs();
            let mut restitution: Real = 0.0;

            for (side_col, meta, is_a) in [
                (collider_a, meta_a.as_ref(), true),
                (collider_b, meta_b.as_ref(), false),
            ] {
                let Some(meta) = meta else { continue };
                let (v, discard, friction, bounce) =
                    self.eval_side(side_col.position(), meta, &point, velocity, &blocks, is_a);
                if is_a {
                    tangent_velo += v;
                } else {
                    tangent_velo -= v;
                }
                remove |= discard;
                friction_multiplier *= friction;
                restitution = restitution.max(bounce);
            }

            tangent_velo -= *manifold.normal * tangent_velo.dot(*manifold.normal);
            contact.tangent_velocity = tangent_velo;
            *manifold.friction = base_friction * friction_multiplier;
            *manifold.restitution = manifold.restitution.max(restitution);
        }

        if remove {
            manifold.solver_contacts.clear()
        }
    }
}

struct SideMeta {
    fake_velo: Option<rapier3d::prelude::RigidBodyVelocity<Real>>,
    center_of_mass: DVec3,
    friction: Real,
    restitution: Real,
    callback: Option<(jni::objects::GlobalRef, jni::objects::JMethodID)>,
}

impl SablePhysicsHooks {
    #[inline]
    fn transform_fake_velocity(
        point: Vec3,
        collider: &Collider,
        fake_velo: rapier3d::prelude::RigidBodyVelocity<Real>,
    ) -> Vec3 {
        let transform = collider.position();
        transform.transform_vector(
            fake_velo.velocity_at_point(transform.inverse_transform_point(point), Vec3::ZERO),
        )
    }

    fn resolve_manifold_sides(
        &self,
        level_a: Option<&LevelCollider>,
        level_b: Option<&LevelCollider>,
        blocks: &SableManifoldInfo,
    ) -> Option<(Option<SideMeta>, Option<SideMeta>)> {
        let body_meta = {
            let need_sable = level_a.is_some_and(|l| l.id.is_some())
                || level_b.is_some_and(|l| l.id.is_some());
            if need_sable {
                let sable = self.sable_data.read().ok()?;
                let read_one = |lvl: Option<&LevelCollider>| {
                    lvl.map(|l| match l.id {
                        None => (None, DVec3::ZERO, false),
                        Some(id) => {
                            let info = &sable.level_colliders[&(id as LevelColliderID)];
                            (
                                info.fake_velocities,
                                info.center_of_mass.unwrap(),
                                info.private_chunks,
                            )
                        }
                    })
                };
                (read_one(level_a), read_one(level_b))
            } else {
                (
                    level_a.map(|_| (None, DVec3::ZERO, false)),
                    level_b.map(|_| (None, DVec3::ZERO, false)),
                )
            }
        };

        let mat_meta = if blocks.col_a != 0 || blocks.col_b != 0 {
            let state = crate::get_physics_state()?;
            let map = &state.voxel_collider_map.voxel_colliders;
            let read_mat = |col: u32, skip: bool| {
                if col == 0 {
                    return (1.0, 0.0, None);
                }
                match map.get((col - 1) as usize) {
                    Some(m) => (
                        m.friction,
                        m.restitution,
                        if skip { None } else { m.contact_events.clone() },
                    ),
                    None => (1.0, 0.0, None),
                }
            };
            (
                body_meta.0.map(|(fv, com, skip)| {
                    let (f, r, cb) = read_mat(blocks.col_a, skip);
                    SideMeta {
                        fake_velo: fv,
                        center_of_mass: com,
                        friction: f,
                        restitution: r,
                        callback: cb,
                    }
                }),
                body_meta.1.map(|(fv, com, skip)| {
                    let (f, r, cb) = read_mat(blocks.col_b, skip);
                    SideMeta {
                        fake_velo: fv,
                        center_of_mass: com,
                        friction: f,
                        restitution: r,
                        callback: cb,
                    }
                }),
            )
        } else {
            (
                body_meta.0.map(|(fv, com, _)| SideMeta {
                    fake_velo: fv,
                    center_of_mass: com,
                    friction: 1.0,
                    restitution: 0.0,
                    callback: None,
                }),
                body_meta.1.map(|(fv, com, _)| SideMeta {
                    fake_velo: fv,
                    center_of_mass: com,
                    friction: 1.0,
                    restitution: 0.0,
                    callback: None,
                }),
            )
        };
        Some(mat_meta)
    }

    fn eval_side(
        &self,
        isometry: &Pose,
        meta: &SideMeta,
        global_point: &Vec3,
        velocity: Real,
        manifold_info: &SableManifoldInfo,
        body_a: bool,
    ) -> (Vec3, bool, Real, Real) {
        let mut tangent_velo = Vec3::ZERO;
        if let Some(fake_velo) = meta.fake_velo {
            tangent_velo += isometry.transform_vector(
                fake_velo.velocity_at_point(
                    isometry.inverse_transform_point(*global_point),
                    Vec3::ZERO,
                ),
            );
        }
        let unchanged = (tangent_velo, false, meta.friction, meta.restitution);
        let Some((ref contact_events, method)) = meta.callback else {
            return unchanged;
        };

        let (block_coord, other_block_coord, has_other_block) = if body_a {
            (
                manifold_info.pos_a,
                manifold_info.pos_b,
                manifold_info.col_b != 0,
            )
        } else {
            (
                manifold_info.pos_b,
                manifold_info.pos_a,
                manifold_info.col_a != 0,
            )
        };

        let local = isometry.inverse_transform_point(*global_point);
        let block_coord_d: DVec3 = local.as_dvec3() + meta.center_of_mass;
        let args: [JValue; 11] = [
            JValue::Int(block_coord.x as jint),
            JValue::Int(block_coord.y as jint),
            JValue::Int(block_coord.z as jint),
            JValue::Int(other_block_coord.x as jint),
            JValue::Int(other_block_coord.y as jint),
            JValue::Int(other_block_coord.z as jint),
            JValue::Double(block_coord_d.x),
            JValue::Double(block_coord_d.y),
            JValue::Double(block_coord_d.z),
            JValue::Double(velocity as jdouble),
            JValue::Bool(has_other_block as jboolean),
        ];

        let Ok(mut env) = self.vm.get_env() else {
            return unchanged;
        };
        if !matches!(env.exception_check(), Ok(false)) {
            return unchanged;
        };
        // The method ID was resolved on the class retained by the global receiver.
        JAVA_CONTACT.with_borrow_mut(|scenes| scenes.push(Arc::as_ptr(&self.sable_data) as usize));
        let result = unsafe {
            env.call_method_unchecked(
                contact_events,
                method,
                ReturnType::Array,
                &args.map(|v| v.as_jni()),
            )
        };
        JAVA_CONTACT.with_borrow_mut(|scenes| scenes.pop());
        let Ok(result) = result else {
            return unchanged;
        };
        let Ok(object) = result.l() else {
            return unchanged;
        };
        let arr = env.auto_local(JDoubleArray::from(object));
        let mut velo_arr = [0.0; 4];
        if arr.is_null()
            || !matches!(env.get_array_length(&*arr), Ok(n) if n >= 4)
            || env
                .get_double_array_region(&*arr, 0, &mut velo_arr)
                .is_err()
        {
            return unchanged;
        }

        let velo = Vec3::new(
            velo_arr[0] as Real,
            velo_arr[1] as Real,
            velo_arr[2] as Real,
        );

        if !velo.is_finite() {
            return (
                tangent_velo,
                velo_arr[3] > 0.,
                meta.friction,
                meta.restitution,
            );
        }
        (
            tangent_velo + isometry.transform_vector(velo),
            velo_arr[3] > 0.0,
            meta.friction,
            meta.restitution,
        )
    }
}
