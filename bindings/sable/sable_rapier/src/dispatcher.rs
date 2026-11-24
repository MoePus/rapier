// Formal source pin: formal/RapierVerify/SparseVoxelIndex.lean sha256:8e565e690aac57fce11410f4bf3d559e9ede4c1d598d36fe8ba7e3d57f48cf78
use crate::collider::LevelCollider;
use rapier3d::geometry::{ContactManifoldData, Shape};
use rapier3d::glamx::{DVec3, IVec3, Pose3};
use rapier3d::math::Vec3;
use rapier3d::parry::query::details::{NormalConstraints, contact_manifold_cuboid_cuboid_shapes};
use rapier3d::parry::query::{
    ClosestPoints, Contact, ContactManifold, ContactManifoldsWorkspace, DefaultQueryDispatcher,
    NonlinearRigidMotion, PersistentQueryDispatcher, QueryDispatcher, ShapeCastHit,
    ShapeCastOptions, ShapeDistance, ShapeIntersection, TypedWorkspaceData, Unsupported,
    WorkspaceData,
};
use rapier3d::prelude::Cuboid;
use rapier3d::prelude::ShapeType::Custom;
use rapier3d::prelude::{Aabb, Real};
use std::collections::HashMap;

use crate::algo::find_collision_pairs;
use crate::scene::{ChunkMap, LevelColliderID, ManifoldBlocks, SableManifoldInfo, SableSceneData};
use crate::{ActiveLevelColliderInfo, PhysicsState};
use marten::level::VoxelPhysicsState::{Edge, Face};
use marten::level::{NEEDS_HOOKS_USER_DATA, VoxelPhysicsState};
use std::sync::{Arc, RwLock};

/// The distance we scale collision points local to the box collider for before we check interior collisions
/// This helps avoid a missed interior collision when points are slightly outside of their voxel on an axis
/// not aligned with their normal. Example: A horizontal interior collision with a point 0.5001 above the
/// block center.
const INTERIOR_COLLISION_SCALE_FACTOR: Real = 0.99;

/// The distance at which we offset the normal of a collision point to check if it is inside a voxel collider
/// to rule it as an interior collision
const INTERIOR_COLLISION_CHECK_DISTANCE: f64 = 0.015;

#[derive(Clone)]
pub struct SableDispatcher {
    pub sable_data: Arc<RwLock<SableSceneData>>,
    pub manifold_blocks: Arc<ManifoldBlocks>,
}

// Voxel manifold indices can change as blocks enter or leave contact. A persistent
// workspace identifies the pair as composite to Rapier's solver graph.
type VoxelKey = (IVec3, u32, usize, u64, IVec3, u32, usize, u64, bool);

#[derive(Default, Clone)]
struct VoxelManifolds {
    slots: HashMap<VoxelKey, usize>,
}

impl WorkspaceData for VoxelManifolds {
    fn as_typed_workspace_data(&self) -> TypedWorkspaceData<'_> {
        TypedWorkspaceData::Custom
    }

    fn clone_dyn(&self) -> Box<dyn WorkspaceData> {
        Box::new(self.clone())
    }
}

impl QueryDispatcher for SableDispatcher {
    fn intersection_test(&self,pos:&Pose3,a:&dyn Shape,b:&dyn Shape)->Result<ShapeIntersection,Unsupported>{
        let Some(level) = a.as_shape::<LevelCollider>() else {
            if b.as_shape::<LevelCollider>().is_some() { return self.intersection_test(&pos.inverse(),b,a).map(ShapeIntersection::swapped) }
            return Err(Unsupported)
        };
        if b.as_support_map().is_none() {
            return Err(Unsupported);
        }
        let hit = self.visit_boxes(
            level,
            b.compute_aabb(pos),
            |_, _, _, center, cube, _, _, _, _| {
                let rel = Pose3::from_parts(pos.translation - center, pos.rotation);
                DefaultQueryDispatcher
                    .intersection_test(&rel, &cube, b)
                    .unwrap()
                    .intersecting
            },
        );
        Ok(hit.into())
    }

    fn distance(
        &self,
        _pos12: &Pose3,
        _g1: &dyn Shape,
        _g2: &dyn Shape,
    ) -> Result<ShapeDistance, Unsupported> {
        Err(Unsupported)
    }

    fn contact(
        &self,
        _pos12: &Pose3,
        _g1: &dyn Shape,
        _g2: &dyn Shape,
        _prediction: Real,
    ) -> Result<Option<Contact>, Unsupported> {
        Err(Unsupported)
    }

    fn closest_points(
        &self,
        _pos12: &Pose3,
        _g1: &dyn Shape,
        _g2: &dyn Shape,
        _max_dist: Real,
    ) -> Result<ClosestPoints, Unsupported> {
        Err(Unsupported)
    }

    fn cast_shapes(
        &self,
        pos: &Pose3,
        velocity: Vec3,
        a: &dyn Shape,
        b: &dyn Shape,
        options: ShapeCastOptions,
    ) -> Result<Option<ShapeCastHit>, Unsupported> {
        let Some(level) = a.as_shape::<LevelCollider>() else {
            if b.as_shape::<LevelCollider>().is_some() {
                return self
                    .cast_shapes(
                        &pos.inverse(),
                        pos.inverse_transform_vector(-velocity),
                        b,
                        a,
                        options,
                    )
                    .map(|h| h.map(ShapeCastHit::swapped));
            }
            return Err(Unsupported);
        };
        if let Some(other) = b.as_shape::<LevelCollider>() {
            let physics = crate::get_physics_state().ok_or(Unsupported)?;
            let scene = self.sable_data.read().map_err(|_| Unsupported)?;
            let swap = swap_cast(&scene, level, other);
            let (target, source, pose, vel) = if swap {
                (
                    other,
                    level,
                    pos.inverse(),
                    pos.inverse_transform_vector(-velocity),
                )
            } else {
                (level, other, *pos, velocity)
            };
            let hit = swept_boxes(
                &scene,
                &physics,
                target,
                source,
                swap,
                |bounds, limit| {
                    let start = bounds.transform_by(&pose);
                    let step = vel * limit.min(options.max_time_of_impact).max(0.0);
                    Aabb::new(
                        start.mins + step.min(Vec3::ZERO) - options.target_distance,
                        start.maxs + step.max(Vec3::ZERO) + options.target_distance,
                    )
                },
                options.max_time_of_impact,
                |a, ca, b, cb, end| {
                    let rel = Pose3::from_parts(pose.transform_point(cb) - ca, pose.rotation);
                    DefaultQueryDispatcher
                        .cast_shapes(
                            &rel,
                            vel,
                            a,
                            b,
                            ShapeCastOptions {
                                max_time_of_impact: end,
                                ..options
                            },
                        )
                        .unwrap()
                },
            );
            return Ok(hit);
        }
        if b.as_support_map().is_none() {
            return Err(Unsupported);
        }
        let start = b.compute_aabb(pos);
        let delta = velocity * options.max_time_of_impact;
        let bounds = Aabb::new(
            start.mins + delta.min(Vec3::ZERO) - options.target_distance,
            start.maxs + delta.max(Vec3::ZERO) + options.target_distance,
        );
        Ok(self.cast_boxes(
            level,
            bounds,
            options.max_time_of_impact,
            |center, cube, end| {
                let rel = Pose3::from_parts(pos.translation - center, pos.rotation);
                DefaultQueryDispatcher
                    .cast_shapes(
                        &rel,
                        velocity,
                        cube,
                        b,
                        ShapeCastOptions {
                            max_time_of_impact: end,
                            ..options
                        },
                    )
                    .unwrap()
            },
        ))
    }

    fn cast_shapes_nonlinear(
        &self,
        m1: &NonlinearRigidMotion,
        a: &dyn Shape,
        m2: &NonlinearRigidMotion,
        b: &dyn Shape,
        start: Real,
        end: Real,
        stop: bool,
    ) -> Result<Option<ShapeCastHit>, Unsupported> {
        let Some(level) = a.as_shape::<LevelCollider>() else {
            if b.as_shape::<LevelCollider>().is_some() {
                return self
                    .cast_shapes_nonlinear(m2, b, m1, a, start, end, stop)
                    .map(|h| h.map(ShapeCastHit::swapped));
            }
            return Err(Unsupported);
        };
        if let Some(other) = b.as_shape::<LevelCollider>() {
            let physics = crate::get_physics_state().ok_or(Unsupported)?;
            let scene = self.sable_data.read().map_err(|_| Unsupported)?;
            let swap = swap_cast(&scene, level, other);
            let (target, source, m1, m2) = if swap {
                (other, level, m2, m1)
            } else {
                (level, other, m1, m2)
            };
            let hit = swept_boxes(
                &scene,
                &physics,
                target,
                source,
                swap,
                |bounds, limit| nonlinear_envelope(m1, m2, bounds, start, limit),
                end,
                |a, ca, b, cb, limit| {
                    DefaultQueryDispatcher
                        .cast_shapes_nonlinear(
                            &translated_motion(m1, ca),
                            a,
                            &translated_motion(m2, cb),
                            b,
                            start,
                            limit,
                            stop,
                        )
                        .unwrap()
                },
            );
            return Ok(hit);
        }
        if b.as_support_map().is_none() {
            return Err(Unsupported);
        }
        let bounds = nonlinear_envelope(m1, m2, b.compute_local_aabb(), start, end);
        Ok(self.cast_boxes(level, bounds, end, |center, cube, limit| {
            DefaultQueryDispatcher
                .cast_shapes_nonlinear(
                    &translated_motion(m1, center),
                    cube,
                    m2,
                    b,
                    start,
                    limit,
                    stop,
                )
                .unwrap()
        }))
    }

}

impl<ContactData> PersistentQueryDispatcher<ContactManifoldData, ContactData> for SableDispatcher
where
    ContactData: Default + Copy + Send + Sync,
{
    fn contact_manifolds(
        &self,
        pos12: &Pose3,
        g1: &dyn Shape,
        g2: &dyn Shape,
        prediction: Real,
        manifolds: &mut Vec<ContactManifold<ContactManifoldData, ContactData>>,
        workspace: &mut Option<ContactManifoldsWorkspace>,
    ) -> Result<(), Unsupported> {
        if g1.shape_type() != Custom && g2.shape_type() != Custom {
            return Err(Unsupported);
        }

        let workspace = workspace.get_or_insert_with(|| VoxelManifolds::default().into()).0.downcast_mut::<VoxelManifolds>().unwrap();
        let previous = std::mem::take(manifolds);
        let old = std::mem::take(&mut workspace.slots);
        let mut blocks = Vec::new();
        let mut pair = None;
        let mut emit = |key: VoxelKey, mut m: ContactManifold<ContactManifoldData, ContactData>, info: Option<SableManifoldInfo>| {
            if let Some(&slot) = old.get(&key) {
                m.match_contacts(&previous[slot].points);
            }
            if let Some(info) = info {
                m.subshape1 = u32::try_from(blocks.len()).unwrap();
                let pair = *pair.get_or_insert_with(|| {
                    let id = self
                        .manifold_blocks
                        .next
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    assert!(id <= u32::MAX >> 1);
                    id
                });
                m.data.user_data = NEEDS_HOOKS_USER_DATA | pair << 1;
                blocks.push(info);
            }
            workspace.slots.insert(key, manifolds.len());
            manifolds.push(m);
        };

        if g1.shape_type() == Custom && g2.shape_type() != Custom {
            self.static_world_vs_collider::<ContactData>(
                pos12,
                g1.as_shape::<LevelCollider>().unwrap(),
                g2,
                prediction,
                &mut emit,
                false,
            );
        } else if g1.shape_type() != Custom && g2.shape_type() == Custom {
            self.static_world_vs_collider::<ContactData>(
                &pos12.inverse(),
                g2.as_shape::<LevelCollider>().unwrap(),
                g1,
                prediction,
                &mut emit,
                true,
            );
        } else {
            let g1 = g1.as_shape::<LevelCollider>().unwrap();
            let g2 = g2.as_shape::<LevelCollider>().unwrap();
            let swap = match (g1.id, g2.id) {
                (None, None) => return Ok(()),
                (None, Some(_)) => false,
                (Some(_), None) => true,
                (Some(a), Some(b)) => {
                    let scene = self.sable_data.read().map_err(|_| Unsupported)?;
                    let volume = |id| {
                        let (min, max) = scene.level_colliders[&id].local_bounds.unwrap();
                        crate::block_extent(min, max)
                            .into_iter()
                            .map(|v| i128::from(v + 1))
                            .product::<i128>()
                    };
                    volume(a) < volume(b)
                }
            };
            let (pose, target, source) = if swap {
                (pos12.inverse(), g2, g1)
            } else {
                (*pos12, g1, g2)
            };
            self.world_vs_world::<ContactData>(&pose, target, source, prediction, &mut emit, swap);
        }

        if let Some(pair) = pair {
            self.manifold_blocks.pairs.insert(pair, blocks);
        }
        Ok(())
    }

    fn contact_manifold_convex_convex(
        &self,
        _pos12: &Pose3,
        _g1: &dyn Shape,
        _g2: &dyn Shape,
        _normal_constraints1: Option<&dyn NormalConstraints>,
        _normal_constraints2: Option<&dyn NormalConstraints>,
        _prediction: Real,
        _manifold: &mut ContactManifold<ContactManifoldData, ContactData>,
    ) -> Result<(), Unsupported> {
        Err(Unsupported)
    }
}

impl SableDispatcher {
    fn cast_boxes(
        &self,
        level: &LevelCollider,
        bounds: Aabb,
        mut limit: Real,
        mut cast: impl FnMut(Vec3, &Cuboid, Real) -> Option<ShapeCastHit>,
    ) -> Option<ShapeCastHit> {
        let mut best = None;
        self.visit_boxes(level, bounds, |_, _, _, center, cube, _, _, _, _| {
            if let Some(mut h) = cast(center, &cube, limit) {
                limit = h.time_of_impact;
                h.witness1 += center;
                best = Some(h);
            }
            false
        });
        best
    }

    fn visit_boxes(
        &self,
        level: &LevelCollider,
        aabb: Aabb,
        mut visit: impl FnMut(
            IVec3,
            u32,
            usize,
            Vec3,
            Cuboid,
            &marten::level::VoxelColliderData,
            &crate::scene::ChunkMap,
            &PhysicsState,
            Option<&ActiveLevelColliderInfo>,
        ) -> bool,
    ) -> bool {
        let Some(physics) = crate::get_physics_state() else {
            return false;
        };
        let Ok(scene) = self.sable_data.read() else {
            return false;
        };
        let body = level.id.map(|id| &scene.level_colliders[&id]);
        let com = body.map_or(DVec3::ZERO, |b| b.center_of_mass.unwrap());
        let mut lo = (aabb.mins.as_dvec3() + com).floor().as_ivec3();
        let mut hi = (aabb.maxs.as_dvec3() + com).floor().as_ivec3();
        if let Some(b) = body {
            let (min, max) = b.local_bounds.unwrap();
            if aabb
                .intersection(&crate::collider::compute_local_aabb_from_bounds(
                    min, max, com,
                ))
                .is_none()
            {
                return false;
            }
            lo = lo.max(min);
            hi = hi.min(max);
        } else {
            lo = lo.max(IVec3::splat(-30_000_000));
            hi = hi.min(IVec3::splat(30_000_000));
        }
        if !lo.cmple(hi).all() {
            return false;
        }
        let chunks = body.map_or(&scene.main_level_chunks, |b| &b.chunk_map);
        let mut cells = Vec::new();
        chunks
            .occupied
            .query(&crate::sparse::BlockRange::new(lo, hi), |p| {
                cells.push(p.to_array());
                false
            });
        cells.sort_unstable();
        for xyz in cells {
            let p = IVec3::from(xyz);
            if chunks.boxes(p, com, &physics, |id, i, center, cube, mat| {
                visit(p, id, i, center, cube, mat, chunks, &physics, body)
            }) {
                return true;
            }
        }
        false
    }

    fn static_world_vs_collider<D: Default + Copy + Send + Sync>(
        &self,
        pos: &Pose3,
        level: &LevelCollider,
        shape: &dyn Shape,
        prediction: Real,
        emit: &mut impl FnMut(
            VoxelKey,
            ContactManifold<ContactManifoldData, D>,
            Option<SableManifoldInfo>,
        ),
        swap: bool,
    ) {
        let mut bounds = shape.compute_aabb(pos);
        bounds.mins -= prediction + 0.1;
        bounds.maxs += prediction + 0.1;
        self.visit_boxes(
            level,
            bounds,
            |p, id, i, center, cube, mat, chunks, physics, body| {
                let rel = Pose3::from_parts(pos.translation - center, pos.rotation);
                let mut m = ContactManifold::new();
                if DefaultQueryDispatcher
                    .contact_manifold_convex_convex(
                        &rel, &cube, shape, None, None, prediction, &mut m,
                    )
                    .is_err()
                {
                    return false;
                }
                let com = body.map_or(DVec3::ZERO, |b| b.center_of_mass.unwrap());
                m.points.retain(|pt| {
                    let sample = (pt.local_p1 * 0.997).as_dvec3()
                        + center.as_dvec3()
                        + com
                        + m.local_n1.as_dvec3() * 0.01;
                    !is_inside_voxel_collider(chunks, physics, body, p, sample)
                });
                if m.points.is_empty() {
                    return false;
                }
                for pt in &mut m.points {
                    pt.local_p1 += center;
                }
                if swap {
                    swap_manifold(&mut m)
                }
                let info = body
                    .is_some_and(|b| mat.needs_hooks() || b.fake_velocities.is_some())
                    .then(|| block_info(swap, p, id, IVec3::ZERO, 0));
                emit(
                    (p, id, i, mat.geometry_revision, IVec3::ZERO, 0, 0, 0, swap),
                    m,
                    info,
                );
                false
            },
        );
    }

    fn world_vs_world<ContactData: Default + Copy + Send + Sync>(
        &self,
        pos12: &Pose3,
        g1: &LevelCollider,
        g2: &LevelCollider,
        prediction: Real,
        emit: &mut impl FnMut(
            VoxelKey,
            ContactManifold<ContactManifoldData, ContactData>,
            Option<SableManifoldInfo>,
        ),
        swap: bool,
    ) {
        let Some(physics_state) = crate::get_physics_state() else {
            return;
        };
        let Ok(sable_data) = self.sable_data.read() else {
            return;
        };

        let collider_info_1 = g1
            .id
            .map(|id| &sable_data.level_colliders[&(id as LevelColliderID)]);
        let collider_info_2 = &sable_data.level_colliders[&(g2.id.unwrap() as LevelColliderID)];
        let center_of_mass_1 = collider_info_1.map_or(DVec3::ZERO, |b| b.center_of_mass.unwrap());
        let center_of_mass_2 = collider_info_2.center_of_mass.unwrap();

        let chunk_access_1: &ChunkMap =
            collider_info_1.map_or(&sable_data.main_level_chunks, |b| &b.chunk_map);
        let chunk_access_2: &ChunkMap = &collider_info_2.chunk_map;

        let pairs = find_collision_pairs(
            collider_info_2,
            collider_info_1,
            pos12,
            prediction,
            &sable_data,
        );

        for (static_pos, dynamic_pos) in pairs.iter() {
            let (block_id, state) = chunk_access_1.block(*static_pos).unwrap();
            let (other_block_id, other_state) = chunk_access_2.block(*dynamic_pos).unwrap();
            if Self::can_ignore_collision(state, other_state) {
                continue;
            }
            let materials = &physics_state.voxel_collider_map.voxel_colliders;
            let voxel_collider_data = &materials[block_id as usize - 1];
            let other_voxel_collider_data = &materials[other_block_id as usize - 1];
            for (ia, &bounds) in voxel_collider_data.collision_boxes.iter().enumerate() {
                let (center, cube) = manifold_box(bounds, *static_pos, center_of_mass_1);
                let mut block_isometry = *pos12;
                block_isometry.translation -= center;
                for (ib, &bounds) in other_voxel_collider_data.collision_boxes.iter().enumerate() {
                    let (other_center, other_cube) =
                        manifold_box(bounds, *dynamic_pos, center_of_mass_2);

                    // combine block isometries
                    let mut combined_block_isometry = block_isometry;

                    let transformed = combined_block_isometry.rotation.mul_vec3(other_center);

                    combined_block_isometry.translation += transformed;

                    let mut new_manifold: ContactManifold<ContactManifoldData, ContactData> =
                        ContactManifold::new();
                    contact_manifold_cuboid_cuboid_shapes(
                        &combined_block_isometry,
                        &cube,
                        &other_cube,
                        prediction,
                        &mut new_manifold,
                    );

                    retain_exterior_contacts(
                        &physics_state,
                        chunk_access_1,
                        chunk_access_2,
                        collider_info_1,
                        collider_info_2,
                        *static_pos,
                        *dynamic_pos,
                        center,
                        other_center,
                        center_of_mass_1,
                        center_of_mass_2,
                        &mut new_manifold,
                    );
                    if new_manifold.points.is_empty() {
                        continue;
                    }
                    let projected_b = other_cube.compute_aabb(&combined_block_isometry);
                    let projected_a = cube.compute_aabb(&combined_block_isometry.inverse());
                    new_manifold.points.retain(|pt| {
                        !coplanar_edge(
                            &projected_b,
                            cube.half_extents,
                            new_manifold.local_n1,
                            pt.local_p1,
                            prediction,
                            *static_pos,
                            center,
                            center_of_mass_1,
                            chunk_access_1,
                            &physics_state,
                            collider_info_1,
                        ) && !coplanar_edge(
                            &projected_a,
                            other_cube.half_extents,
                            new_manifold.local_n2,
                            pt.local_p2,
                            prediction,
                            *dynamic_pos,
                            other_center,
                            center_of_mass_2,
                            chunk_access_2,
                            &physics_state,
                            Some(collider_info_2),
                        )
                    });
                    if new_manifold.points.is_empty() {
                        continue;
                    }
                    let info = (voxel_collider_data.needs_hooks()
                        || other_voxel_collider_data.needs_hooks()
                        || collider_info_2.fake_velocities.is_some()
                        || collider_info_1.is_some_and(|b| b.fake_velocities.is_some()))
                    .then(|| block_info(swap, *static_pos, block_id, *dynamic_pos, other_block_id));
                    for point in &mut new_manifold.points {
                        point.local_p1 += center;
                        point.local_p2 += other_center;
                    }
                    if swap {
                        swap_manifold(&mut new_manifold)
                    }
                    emit(
                        (
                            *static_pos,
                            block_id,
                            ia,
                            voxel_collider_data.geometry_revision,
                            *dynamic_pos,
                            other_block_id,
                            ib,
                            other_voxel_collider_data.geometry_revision,
                            swap,
                        ),
                        new_manifold,
                        info,
                    );
                }
            }
        }
    }

    #[inline(always)]
    #[must_use]
    fn can_ignore_collision(
        voxel_collider_state: VoxelPhysicsState,
        other_voxel_collider_state: VoxelPhysicsState,
    ) -> bool {
        (other_voxel_collider_state == voxel_collider_state && voxel_collider_state == Face)
            || (voxel_collider_state == Edge && other_voxel_collider_state == Face)
            || (voxel_collider_state == Face && other_voxel_collider_state == Edge)
    }
}

fn swap_cast(scene: &SableSceneData, level: &LevelCollider, other: &LevelCollider) -> bool {
    let surfaces = |level: &LevelCollider| {
        level
            .id
            .map_or(&scene.terrain, |id| &scene.level_colliders[&id].surface)
    };
    surfaces(level).section_count() < surfaces(other).section_count()
}

fn manifold_box(
    (x, y, z, u, v, w): (Real, Real, Real, Real, Real, Real),
    p: IVec3,
    com: DVec3,
) -> (Vec3, Cuboid) {
    let lo = Vec3::new(x, y, z);
    let hi = Vec3::new(u, v, w);
    (
        (((lo + hi) / 2.).as_dvec3() + p.as_dvec3() - com).as_vec3(),
        Cuboid::new((hi - lo) / 2.),
    )
}

fn translated_motion(motion: &NonlinearRigidMotion, offset: Vec3) -> NonlinearRigidMotion {
    NonlinearRigidMotion {
        start: motion.start * Pose3::from_translation(offset),
        local_center: motion.local_center - offset,
        ..*motion
    }
}

fn nonlinear_envelope(
    target: &NonlinearRigidMotion,
    source: &NonlinearRigidMotion,
    bounds: Aabb,
    start: Real,
    end: Real,
) -> Aabb {
    use rapier3d::parry::bounding_volume::BoundingVolume;
    let dt = (end - start).max(0.0);
    let rel_start = target
        .position_at_time(start)
        .inv_mul(&source.position_at_time(start));
    let rel_end = target
        .position_at_time(end)
        .inv_mul(&source.position_at_time(end));
    let merged = bounds
        .transform_by(&rel_start)
        .merged(&bounds.transform_by(&rel_end));
    if dt == 0.0 || (source.angvel == Vec3::ZERO && target.angvel == Vec3::ZERO) {
        return merged;
    }
    let arm_s = ((bounds.center() - source.local_center).abs() + bounds.half_extents()).length();
    let ws = source.angvel.length();
    let sagitta_s = (0.125 * (ws * dt).powi(2)).min(2.0) * arm_s;
    let pad = if target.angvel == Vec3::ZERO {
        sagitta_s + 1.0e-4 * (arm_s + bounds.half_extents().length() + 1.0)
    } else {
        let wt = target.angvel.length();
        let z_end =
            ((merged.center() - target.local_center).abs() + merged.half_extents()).length();
        let z_max = z_end + sagitta_s;
        let v_rel = (source.linvel - target.linvel).length() + ws * arm_s;
        let accel = wt * wt * z_max + 2.0 * wt * v_rel + ws * ws * arm_s;
        (0.125 * dt * dt * accel).min(2.0 * z_max) + 1.0e-4 * (arm_s + z_max + 1.0)
    };
    merged.loosened(pad)
}

fn swept_boxes(
    scene: &SableSceneData,
    physics: &PhysicsState,
    target: &LevelCollider,
    source: &LevelCollider,
    swap: bool,
    envelope: impl Fn(Aabb, Real) -> Aabb,
    limit: Real,
    mut cast: impl FnMut(&Cuboid, Vec3, &Cuboid, Vec3, Real) -> Option<ShapeCastHit>,
) -> Option<ShapeCastHit> {
    let geometry = |level: &LevelCollider| {
        level.id.map_or(
            (&scene.terrain, &scene.main_level_chunks, DVec3::ZERO, None),
            |id| {
                let b = &scene.level_colliders[&id];
                (&b.surface, &b.chunk_map, b.center_of_mass.unwrap(), b.local_bounds)
            },
        )
    };
    let (target, targets, target_com, _) = geometry(target);
    let (source, sources, source_com, source_bounds) = geometry(source);
    let (target_lo, target_hi) = target.bounds()?;
    let clamp_cell = |v: DVec3| {
        v.clamp(DVec3::splat(i32::MIN as f64), DVec3::splat(i32::MAX as f64))
            .as_ivec3()
    };
    let target_range = |bounds: Aabb| {
        crate::sparse::BlockRange::new(
            clamp_cell((bounds.mins.as_dvec3() + target_com).ceil() - 1.),
            clamp_cell((bounds.maxs.as_dvec3() + target_com).floor()),
        )
    };
    let end = std::cell::Cell::new(limit);
    let mut best = None;
    source.sections(
        |lo, hi| {
            let (lo, hi) = match source_bounds {
                Some((min, max)) => {
                    if !crate::sparse::BlockRange::new(min, max).meets(lo, hi) {
                        return false;
                    }
                    (lo.max(min), hi.min(max))
                }
                None => (lo, hi),
            };
            let q = target_range(envelope(
                crate::collider::compute_local_aabb_from_bounds(lo, hi, source_com),
                end.get(),
            ));
            q.meets(target_lo, target_hi) && target.query(&q, |_| true)
        },
        |origin, mask| {
            let axes = source_bounds.map_or([u16::MAX; 3], |(min, max)| {
                let clip = crate::sparse::BlockRange::new(min, max);
                std::array::from_fn(|i| clip.axis_mask(i, origin[i]))
            });
            mask.query(origin, axes, &mut |p| {
                sources.boxes(p, source_com, physics, |_, _, cb, b, _| {
                    let q = target_range(envelope(
                        Aabb::new(cb - b.half_extents, cb + b.half_extents),
                        end.get(),
                    ));
                    if !q.meets(target_lo, target_hi) {
                        return false;
                    }
                    target.query(&q, |cell| {
                        targets.boxes(cell, target_com, physics, |_, _, ca, a, _| {
                            if let Some(mut h) = cast(&a, ca, &b, cb, end.get()) {
                                end.set(h.time_of_impact);
                                h.witness1 += ca;
                                h.witness2 += cb;
                                best = Some(h);
                            }
                            false
                        });
                        false
                    });
                    false
                });
                false
            })
        },
    );
    if swap {
        best.map(ShapeCastHit::swapped)
    } else {
        best
    }
}

fn swap_manifold<D: Copy + Default>(m: &mut ContactManifold<ContactManifoldData, D>) {
    for pt in &mut m.points {
        std::mem::swap(&mut pt.local_p1, &mut pt.local_p2);
        std::mem::swap(&mut pt.fid1, &mut pt.fid2);
    }
    std::mem::swap(&mut m.local_n1, &mut m.local_n2);
}

fn block_info(swap: bool, a: IVec3, i: u32, b: IVec3, j: u32) -> SableManifoldInfo {
    let (pos_a, col_a, pos_b, col_b) = if swap { (b, j, a, i) } else { (a, i, b, j) };
    SableManifoldInfo {
        pos_a,
        col_a,
        pos_b,
        col_b,
    }
}

// A face touching only the rim of a coplanar neighbor has no support area on that neighbor.
fn coplanar_edge(
    projected: &Aabb,
    a: Vec3,
    normal: Vec3,
    point: Vec3,
    prediction: Real,
    p: IVec3,
    center: Vec3,
    com: DVec3,
    chunks: &ChunkMap,
    physics: &PhysicsState,
    bounds: Option<&ActiveLevelColliderInfo>,
) -> bool {
    for axis in 0..3 {
        if normal[axis].abs() == normal.abs().max_element() {
            continue;
        }
        let side = if projected.mins[axis] >= a[axis] - prediction {
            1.
        } else if projected.maxs[axis] <= -a[axis] + prediction {
            -1.
        } else {
            continue;
        };
        let Some(adjacent) = p[axis].checked_add(side as i32) else { continue };
        let mut neighbor = p;
        neighbor[axis] = adjacent;
        let mut edge = point.clamp(-a, a);
        edge[axis] = side * a[axis];
        if block_covers(
            chunks,
            physics,
            bounds,
            neighbor,
            center.as_dvec3() + com + edge.as_dvec3(),
        ) {
            return true;
        }
    }
    false
}

fn get_block_pos(vec: DVec3) -> IVec3 {
    IVec3::new(
        vec.x.floor() as i32,
        vec.y.floor() as i32,
        vec.z.floor() as i32,
    )
}

fn retain_exterior_contacts<
    ManifoldData: Default + Clone,
    ContactData: Default + Copy + Send + Sync,
>(
    physics_state: &PhysicsState,
    chunk_access_1: &ChunkMap,
    chunk_access_2: &ChunkMap,
    collider_info_1: Option<&ActiveLevelColliderInfo>,
    collider_info_2: &ActiveLevelColliderInfo,
    block_a: IVec3,
    block_b: IVec3,
    center: Vec3,
    other_center: Vec3,
    center_of_mass_1: DVec3,
    center_of_mass_2: DVec3,
    manifold: &mut ContactManifold<ManifoldData, ContactData>,
) {
    manifold.points.retain(|point| {
        if collider_info_1.is_none()
            || (collider_info_1.unwrap().local_bounds.unwrap().0
                != collider_info_1.unwrap().local_bounds.unwrap().1)
        {
            let world_p1 = (point.local_p1 * 0.997 + center).as_dvec3() + center_of_mass_1;
            let normal1 = manifold.local_n1.as_dvec3();

            let displaced_p1 = world_p1 + normal1 * 0.01;

            if is_inside_voxel_collider(chunk_access_1, physics_state, collider_info_1, block_a, displaced_p1) {
                return false;
            }
        }

        if collider_info_2.local_bounds.unwrap().0 != collider_info_2.local_bounds.unwrap().1 {
            let normal2 = manifold.local_n2.as_dvec3();

            // we have to "pull in the points" a tiny bit incase they're outside of the block slightly off-normal
            let world_p2 = (point.local_p2 * INTERIOR_COLLISION_SCALE_FACTOR + other_center)
                .as_dvec3()
                + center_of_mass_2;

            let displaced_p2 = world_p2 + normal2 * INTERIOR_COLLISION_CHECK_DISTANCE;

            if is_inside_voxel_collider(chunk_access_2, physics_state, Some(collider_info_2), block_b, displaced_p2) {
                return false;
            }
        }

        true
    });
}

fn is_inside_voxel_collider(
    chunk_access: &ChunkMap,
    physics_state: &PhysicsState,
    bounds: Option<&ActiveLevelColliderInfo>,
    ignore_block: IVec3,
    world_pos: DVec3,
) -> bool {
    let block_pos = get_block_pos(world_pos);

    block_pos != ignore_block && block_covers(chunk_access, physics_state, bounds, block_pos, world_pos)
}

fn block_covers(
    chunk_access: &ChunkMap,
    physics_state: &PhysicsState,
    bounds: Option<&ActiveLevelColliderInfo>,
    block_pos: IVec3,
    world_pos: DVec3,
) -> bool {
    if bounds.is_some_and(|b| !b.contains(block_pos)) {
        return false;
    }
    let Some((block_id, _)) = chunk_access.block(block_pos) else {
        return false;
    };
    if block_id == 0 {
        return false;
    }
    let voxel_data = &physics_state.voxel_collider_map.voxel_colliders[block_id as usize - 1];
    if voxel_data.is_fluid {
        return false;
    }

    let local_pos = world_pos - block_pos.as_dvec3();

    for &(min_x, min_y, min_z, max_x, max_y, max_z) in &voxel_data.collision_boxes {
        if local_pos.x as Real >= min_x
            && local_pos.x as Real <= max_x
            && local_pos.y as Real >= min_y
            && local_pos.y as Real <= max_y
            && local_pos.z as Real >= min_z
            && local_pos.z as Real <= max_z
        {
            return true;
        }
    }

    false
}
