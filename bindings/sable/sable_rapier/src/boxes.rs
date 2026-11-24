use jni::JNIEnv;
use jni::objects::{JClass, JDoubleArray};
use jni::sys::{jdouble, jint, jlong};
use marten::Real;
use rapier3d::dynamics::RigidBodyBuilder;
use rapier3d::geometry::{ColliderBuilder, SharedShape};

use crate::lookup_scene;
use crate::scene::LevelColliderID;

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_createBox<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
    mass: jdouble,
    half_extent_x: jdouble,
    half_extent_y: jdouble,
    half_extent_z: jdouble,
    pose: JDoubleArray<'local>,
) {
    if !crate::finite(&[mass, half_extent_x, half_extent_y, half_extent_z]) || half_extent_x < 0. || half_extent_y < 0. || half_extent_z < 0. {return;}

    let Some(pose_arr) = crate::read_doubles::<7>(&env, &pose) else {
        return;
    };

    let Some(pose) = crate::unpack_pose(pose_arr) else {
        return;
    };

    let mut rigid_body = RigidBodyBuilder::dynamic()
        .ccd_enabled(true)
        .translation(pose.translation)
        .build();
    rigid_body.activation_mut().time_until_sleep = 2.0;
    rigid_body.activation_mut().normalized_linear_threshold = 0.4;
    rigid_body.set_rotation(pose.rotation, false);

    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sim_data) = scene.sim_data.write() else {
        return;
    };
    let Ok(sable_data) = scene.sable_data.read() else {
        return;
    };

    let sim_data = &mut *sim_data;

    if crate::id_in_use(sim_data, &sable_data, id) {
        return;
    }
    let handle = sim_data.rigid_body_set.insert(rigid_body);

    // make a level collider
    let collider = ColliderBuilder::new(SharedShape::cuboid(
        half_extent_x as Real,
        half_extent_y as Real,
        half_extent_z as Real,
    ))
    .mass(mass as Real)
    .friction(0.45)
    .build();

    sim_data
        .collider_set
        .insert_with_parent(collider, handle, &mut sim_data.rigid_body_set);

    sim_data.rigid_bodies.insert(id as LevelColliderID, handle);
    if let Ok(mut published) = scene.published.write() {
        published.insert(id, crate::body_state(&sim_data.rigid_body_set[handle]));
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_removeBox<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
) {
    crate::remove_body(handle, id, false);
}
