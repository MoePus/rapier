// Formal source pin: formal/RapierVerify/SparseVoxelIndex.lean sha256:8e565e690aac57fce11410f4bf3d559e9ede4c1d598d36fe8ba7e3d57f48cf78
use crate::scene::{PhysicsScene, SimulationSceneData};
use crate::sparse::BlockRange;
use rapier3d::glamx::{DVec3, IVec3};
use rapier3d::math::Vec3;
use rapier3d::prelude::Aabb;

fn clamp_cell(v: DVec3) -> IVec3 {
    v.clamp(DVec3::splat(i32::MIN as f64), DVec3::splat(i32::MAX as f64))
        .as_ivec3()
}

pub fn compute_buoyancy(scene: &PhysicsScene, sim: &mut SimulationSceneData) {
    let Some(physics) = crate::get_physics_state() else {
        return;
    };
    let prediction = physics.integration_parameters.prediction_distance();
    if scene.sable_data.read().is_ok_and(|d| !d.dirty.is_empty())
        && let Ok(mut data) = scene.sable_data.write()
    {
        crate::wake_edited_colliders(sim, &mut data, prediction);
    }
    let Ok(data) = scene.sable_data.read() else {
        return;
    };
    let reset = |bodies: &mut rapier3d::dynamics::RigidBodySet,
                 handle: rapier3d::dynamics::RigidBodyHandle| {
        let body = &bodies[handle];
        if body.user_force() != Vec3::ZERO || body.user_torque() != Vec3::ZERO {
            let body = &mut bodies[handle];
            body.reset_forces(false);
            body.reset_torques(false);
        }
    };
    let Some((liq_lo, liq_hi)) = data.liquid.bounds() else {
        for &handle in sim.rigid_bodies.values() {
            if !sim.rigid_body_set[handle].is_sleeping() {
                reset(&mut sim.rigid_body_set, handle);
            }
        }
        return;
    };
    for (&id, &handle) in &sim.rigid_bodies {
        if sim.rigid_body_set[handle].is_sleeping() {
            continue;
        }
        if !sim.rigid_body_set[handle].is_dynamic() {
            reset(&mut sim.rigid_body_set, handle);
            continue;
        }
        let Some(ship) = data.level_colliders.get(&id) else {
            reset(&mut sim.rigid_body_set, handle);
            continue;
        };
        let (Some(com), Some((min, max))) = (ship.center_of_mass, ship.local_bounds) else {
            reset(&mut sim.rigid_body_set, handle);
            continue;
        };
        let body = &sim.rigid_body_set[handle];
        let origin = body.translation().as_dvec3();
        let rotation = body.rotation().as_dquat();
        let ax_x = (rotation * DVec3::X).abs();
        let ax_y = (rotation * DVec3::Y).abs();
        let ax_z = (rotation * DVec3::Z).abs();
        // The rotated sample centers lie in the rotated hull bounds. Each sample
        // extends at most half a block along the world axes.
        let world_range = |lo_b: IVec3, hi_b: IVec3| {
            let lo = lo_b.as_dvec3() - com;
            let hi = hi_b.as_dvec3() + 1. - com;
            let center = origin + rotation * lo.midpoint(hi);
            let half = (hi - lo) * 0.5;
            let extent = ax_x * half.x + ax_y * half.y + ax_z * half.z + 0.5;
            BlockRange::new(
                clamp_cell((center - extent).floor()),
                clamp_cell((center + extent).floor()),
            )
        };
        let ship_wet = world_range(min, max);
        if !ship_wet.meets(liq_lo, liq_hi) || !data.liquid.query(&ship_wet, |_| true) {
            reset(&mut sim.rigid_body_set, handle);
            continue;
        }
        let small = crate::block_extent(min, max).iter().sum::<i64>() < 10;
        let samples = if small { 8 } else { 1 };
        let radius = if small { 0.25 } else { 0.5 };
        let mut force = Vec3::ZERO;
        let mut torque = Vec3::ZERO;
        let com_offset = body
            .rotation()
            .mul_vec3(body.mass_properties().local_mprops.local_com);
        let linvel = body.linvel();
        let angvel = body.angvel();
        let chunks = &ship.chunk_map;
        let hull_range = BlockRange::new(min, max);
        chunks.occupied.sections(
            |a, b| {
                if !hull_range.meets(a, b) {
                    return false;
                }
                let sec_wet = world_range(a.max(min), b.min(max));
                sec_wet.meets(liq_lo, liq_hi) && data.liquid.query(&sec_wet, |_| true)
            },
            |sec_origin, mask| {
                let axes = std::array::from_fn(|i| hull_range.axis_mask(i, sec_origin[i]));
                mask.query(sec_origin, axes, &mut |p| {
                    let (mat_id, _) = chunks.block(p).unwrap();
                    let material =
                        &physics.voxel_collider_map.voxel_colliders[(mat_id - 1) as usize];
                    if material.is_fluid || material.collision_boxes.is_empty() {
                        return false;
                    }
                    let cell_wet = world_range(p, p);
                    if !cell_wet.meets(liq_lo, liq_hi) {
                        return false;
                    }
                    let cell = p.as_dvec3() + 0.5 - com;
                    data.liquid.query(&cell_wet, |water| {
                        let water_lo = water.as_dvec3() - origin;
                        for i in 0..samples {
                            let sample = if small {
                                cell + DVec3::new(
                                    (i & 1) as f64,
                                    ((i >> 1) & 1) as f64,
                                    ((i >> 2) & 1) as f64,
                                ) * 0.5
                                    - 0.25
                            } else {
                                cell
                            };
                            let offset = (rotation * sample - water_lo).as_vec3();
                            let Some(overlap) =
                                Aabb::new(offset - radius as f32, offset + radius as f32)
                                    .intersection(&Aabb::new(Vec3::ZERO, Vec3::ONE))
                            else {
                                continue;
                            };
                            let volume = overlap.volume();
                            let arm =
                                (water_lo + overlap.center().as_dvec3()).as_vec3() - com_offset;
                            let velocity = linvel + angvel.cross(arm);
                            let f = (Vec3::Y * (10.5 * material.volume) - velocity * 1.7) * volume;
                            force += f;
                            torque += arm.cross(f);
                        }
                        false
                    });
                    false
                })
            },
        );
        if force != body.user_force() || torque != body.user_torque() {
            let body = &mut sim.rigid_body_set[handle];
            body.reset_forces(false);
            body.reset_torques(false);
            body.add_force(force, false);
            body.add_torque(torque, false);
        }
    }
}
