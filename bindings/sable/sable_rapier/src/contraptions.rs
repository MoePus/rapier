use jni::JNIEnv;
use jni::objects::{JClass, JDoubleArray, JIntArray};
use jni::sys::{jint, jlong};
use marten::Real;
use rapier3d::dynamics::RigidBodyBuilder;
use rapier3d::geometry::{ColliderBuilder, SharedShape};
use rapier3d::glamx::DVec3;
use rapier3d::math::Vec3;
use rapier3d::pipeline::{ActiveEvents, ActiveHooks};
use rapier3d::prelude::RigidBodyVelocity;

use crate::collider::LevelCollider;
use crate::groups::LEVEL_GROUP;
use crate::scene::LevelColliderID;
use crate::{ActiveLevelColliderInfo, lookup_scene};

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_createKinematicContraption<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    mount_id: jint,
    id: jint,
    pose: JDoubleArray<'local>,
) {
    let Some(p) = crate::read_doubles::<7>(&env, &pose) else {
        return;
    };
    let Some(pose) = crate::unpack_pose(p) else {
        return;
    };
    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sim_data) = scene.sim_data.write() else {
        return;
    };
    let Ok(mut sable_data) = scene.sable_data.write() else {
        return;
    };

    let sim_data = &mut *sim_data;

    if crate::id_in_use(sim_data, &sable_data, id) {
        return;
    }
    let should_be_static = mount_id == -1;
    let mount_rigid_body = if should_be_static {
        let mut body = RigidBodyBuilder::kinematic_position_based().build();
        body.activation_mut().time_until_sleep = 2.0;
        sim_data.rigid_body_set.insert(body)
    } else {
        let Some(&body) = sim_data.rigid_bodies.get(&(mount_id as LevelColliderID)) else {
            return;
        };
        if !sim_data.rigid_body_set.contains(body) {
            return;
        }
        body
    };

    let level_collider = LevelCollider::new(Some(id as LevelColliderID), &scene.sable_data);

    let collider = ColliderBuilder::new(SharedShape::new(level_collider))
        .position(
            sim_data.rigid_body_set[mount_rigid_body]
                .position()
                .inv_mul(&pose),
        )
        .friction(0.45)
        .enabled(false)
        .active_events(ActiveEvents::CONTACT_FORCE_EVENTS)
        .active_hooks(ActiveHooks::MODIFY_SOLVER_CONTACTS)
        .density(0.0)
        .collision_groups(LEVEL_GROUP)
        .build();

    let collider_handle = sim_data.collider_set.insert_with_parent(
        collider,
        mount_rigid_body,
        &mut sim_data.rigid_body_set,
    );

    let mut info = ActiveLevelColliderInfo::new(collider_handle);
    if should_be_static {
        info.static_mount = Some(mount_rigid_body);
    }

    info.private_chunks = true; // Use a dedicated chunk map as it doesn't have a plot java-side
    sable_data
        .level_colliders
        .insert(id as LevelColliderID, info);
}

/// Set the transform (position/orientation) of a kinematic sub-level's center of mass relative to its parent
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setKinematicContraptionTransform<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
    center_of_mass: JDoubleArray<'local>,
    pose: JDoubleArray<'local>,
    velocities: JDoubleArray<'local>,
) {
    let Some(center_of_mass_arr) = crate::read_doubles::<3>(&env, &center_of_mass) else {
        return;
    };
    let Some(pose_arr) = crate::read_doubles::<7>(&env, &pose) else {
        return;
    };
    let Some(velocities_arr) = crate::read_doubles::<6>(&env, &velocities) else {
        return;
    };
    let Some(isometry) = crate::unpack_pose(pose_arr) else {
        return;
    };

    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sim_data) = scene.sim_data.write() else {
        return;
    };
    let Ok(mut sable_data) = scene.sable_data.write() else {
        return;
    };

    let Some(info) = sable_data
        .level_colliders
        .get_mut(&(id as LevelColliderID))
        .filter(|c| c.private_chunks)
    else {
        return;
    };
    let collider_handle = info.collider;

    let Some(collider) = sim_data.collider_set.get_mut(collider_handle) else {
        return;
    };

    collider.set_position_wrt_parent(isometry);

    info.center_of_mass = Some(DVec3::new(
        center_of_mass_arr[0],
        center_of_mass_arr[1],
        center_of_mass_arr[2],
    ));

    info.fake_velocities = Some(RigidBodyVelocity::new(
        Vec3::new(
            velocities_arr[0] as Real,
            velocities_arr[1] as Real,
            velocities_arr[2] as Real,
        ),
        Vec3::new(
            velocities_arr[3] as Real,
            velocities_arr[4] as Real,
            velocities_arr[5] as Real,
        ),
    ));
    crate::update_collider_aabb(&mut sim_data, info);
}

/// Add a chunk to a kinematic sub-level (4096 blocks, each as packed int)
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addKinematicContraptionChunkSection<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
    x: jint,
    y: jint,
    z: jint,
    data: JIntArray<'local>,
) {
    let Some(ints) = crate::read_section(&env, &data) else {
        return;
    };
    let Some(state) = crate::get_physics_state() else {
        return;
    };
    if !ints
        .iter()
        .all(|&b| crate::valid_block(b, &state.voxel_collider_map))
    {
        return;
    }
    let key = crate::IVec3::new(x, y, z);
    if !crate::valid_section_key(key) {
        return;
    }
    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sable_data) = scene.sable_data.write() else {
        return;
    };
    let crate::SableSceneData {
        level_colliders,
        uploaded_materials,
        ..
    } = &mut *sable_data;
    let Some(info) = level_colliders
        .get_mut(&(id as LevelColliderID))
        .filter(|c| c.private_chunks)
    else {
        return;
    };
    info.upload(key, ints, &state.voxel_collider_map, uploaded_materials);
    let bounds = (
        Some(id as usize),
        key << 4,
        (key << 4) | crate::IVec3::splat(15),
    );
    crate::mark_dirty(&mut sable_data.dirty, bounds);
    scene.record_voxel_edit(bounds);
}

/// Remove a kinematic sub-level from a scene
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_removeKinematicContraption<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
) {
    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sim_data) = scene.sim_data.write() else {
        return;
    };
    let Ok(mut sable_data) = scene.sable_data.write() else {
        return;
    };

    let sim_data = &mut *sim_data;

    let id = id as LevelColliderID;
    if !sable_data
        .level_colliders
        .get(&id)
        .is_some_and(|info| info.private_chunks && sim_data.collider_set.contains(info.collider))
    {
        return;
    }
    let info = sable_data.level_colliders.remove(&id).unwrap();

    sim_data.collider_set.remove(
        info.collider,
        &mut sim_data.island_manager,
        &mut sim_data.rigid_body_set,
        &mut sim_data.soft_body_set,
        true,
    );

    if let Some(mount_handle) = info.static_mount {
        sim_data.rigid_body_set.remove(
            mount_handle,
            &mut sim_data.island_manager,
            &mut sim_data.collider_set,
            &mut sim_data.impulse_joint_set,
            &mut sim_data.multibody_joint_set,
            &mut sim_data.soft_body_set,
            true,
        );
    }
}
