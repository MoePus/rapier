// Formal source pin: formal/RapierVerify/JointSyncEpoch.lean sha256:e28aa82c90a94226eff058f95321d058da6329478d5532eb43f1ce7b0c1c3486
use std::collections::HashMap;

use jni::JNIEnv;
use jni::objects::{JClass, JDoubleArray};
use jni::sys::{jboolean, jdouble, jint, jlong};
use marten::Real;
use rapier3d::dynamics::{GenericJointBuilder, JointAxis, RigidBodyBuilder, SpringCoefficients};
use rapier3d::geometry::{ColliderBuilder, SharedShape};
use rapier3d::glamx::DVec3;
use rapier3d::math::Vec3;
use rapier3d::prelude::{
    ImpulseJointHandle, ImpulseJointSet, JointAxesMask, RigidBodyHandle, RopeJointBuilder,
};

use crate::config::{JOINT_SPRING_DAMPING_RATIO, JOINT_SPRING_FREQUENCY};
use crate::groups::ROPE_GROUP;
use crate::lookup_scene;
use crate::scene::{LevelColliderID, SableSceneData, SimulationSceneData};

const MIN_BOUND_STIFFNESS: Real = 150.0;
const MIN_BOUND_DAMPING: Real = 10.0;

struct RopeAttachment {
    joint: ImpulseJointHandle,
    sub_level_id: Option<LevelColliderID>,
    location: DVec3,
}

struct RopeStrand {
    points: Vec<RigidBodyHandle>,
    joints: Vec<ImpulseJointHandle>,

    point_radius: Real,
    first_joint_length: Real,

    start_attachment: Option<RopeAttachment>,
    end_attachment: Option<RopeAttachment>,
}
#[derive(Default)]
pub struct RopeMap {
    counting_id: usize,
    ropes: HashMap<usize, RopeStrand>,
}

pub fn sync_attachments(sable: &mut SableSceneData, joints: &mut ImpulseJointSet) {
    for rope in sable.rope_map.ropes.values_mut() {
        for slot in [&mut rope.start_attachment, &mut rope.end_attachment] {
            let Some(attachment) = slot else { continue };
            let Some(current) = joints.get(attachment.joint) else {
                *slot = None;
                continue;
            };
            let com = attachment
                .sub_level_id
                .and_then(|id| sable.level_colliders.get(&id))
                .and_then(|body| body.center_of_mass)
                .unwrap_or(DVec3::ZERO);
            let anchor = (attachment.location - com).as_vec3();
            if current.data.local_anchor1().to_array().map(f32::to_bits)
                != anchor.to_array().map(f32::to_bits)
            {
                joints
                    .get_mut(attachment.joint, true)
                    .unwrap()
                    .data
                    .set_local_anchor1(anchor);
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_createRope<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    point_radius: jdouble,
    first_joint_length: jdouble,
    points: JDoubleArray<'local>,
    num_points: jint,
) -> jlong {
    if !crate::finite(&[point_radius, first_joint_length]) || point_radius as Real <= 0. {
        return -1;
    }

    let Some(count) = num_points.checked_mul(3) else {
        return -1;
    };
    if num_points < 2
        || points.is_null()
        || !matches!(env.get_array_length(&points), Ok(n) if n >= count)
    {
        return -1;
    }
    let mut coordinates = vec![0.0; count as usize];
    if env
        .get_double_array_region(points, 0, &mut coordinates)
        .is_err()
        || !crate::finite(&coordinates)
    {
        return -1;
    }

    let Some(scene) = lookup_scene(handle) else {
        return -1;
    };
    let Ok(mut sim_data) = scene.sim_data.write() else {
        return -1;
    };
    let Ok(mut sable_data) = scene.sable_data.write() else {
        return -1;
    };

    let universal_drag = scene.universal_drag;

    let mut vec = Vec::with_capacity(num_points as usize);
    for i in 0..(num_points as usize) {
        let coordinate = Vec3::new(
            coordinates[i * 3] as Real,
            coordinates[i * 3 + 1] as Real,
            coordinates[i * 3 + 2] as Real,
        );

        let handle = create_rope_body(
            &mut sim_data,
            universal_drag,
            coordinate,
            point_radius as Real,
        );

        vec.push(handle);
    }

    let mut joints: Vec<ImpulseJointHandle> = Vec::with_capacity(vec.len() - 1);
    for i in 0..vec.len() - 1 {
        let point_handle_0 = &vec[i];
        let point_handle_1 = &vec[i + 1];

        let length = if i == 0 {
            first_joint_length as Real
        } else {
            1.0
        };
        joints.push(add_rope_joint(
            &mut sim_data.impulse_joint_set,
            point_handle_0,
            point_handle_1,
            length,
        ));
    }

    let strand = RopeStrand {
        points: vec,
        point_radius: point_radius as Real,
        first_joint_length: first_joint_length as Real,
        start_attachment: None,
        end_attachment: None,
        joints,
    };

    sable_data.rope_map.counting_id += 1;
    let id = sable_data.rope_map.counting_id;

    sable_data.rope_map.ropes.insert(id, strand);

    id as jlong
}

fn set_length(joint: &mut rapier3d::dynamics::GenericJoint, length: Real) {
    joint.set_limits(JointAxis::LinX, [0., length]);
    joint.set_motor_position(
        JointAxis::LinX,
        length,
        MIN_BOUND_STIFFNESS,
        MIN_BOUND_DAMPING,
    );
}

fn add_rope_joint(
    impulse_joint_set: &mut ImpulseJointSet,
    point_handle_0: &RigidBodyHandle,
    point_handle_1: &RigidBodyHandle,
    length: Real,
) -> ImpulseJointHandle {
    let mut joint = RopeJointBuilder::new(length)
        .local_anchor1(Vec3::ZERO)
        .local_anchor2(Vec3::ZERO)
        .softness(SpringCoefficients::new(
            JOINT_SPRING_FREQUENCY,
            JOINT_SPRING_DAMPING_RATIO,
        ));
    set_length(&mut joint.0.data, length);
    let handle = impulse_joint_set.insert(*point_handle_0, *point_handle_1, joint.build(), true);
    let damp_handle = impulse_joint_set.insert(
        *point_handle_0,
        *point_handle_1,
        GenericJointBuilder::new(JointAxesMask::empty())
            .softness(SpringCoefficients::new(
                JOINT_SPRING_FREQUENCY,
                JOINT_SPRING_DAMPING_RATIO,
            ))
            .build(),
        true,
    );

    let damp_joint = &mut impulse_joint_set.get_mut(damp_handle, false).unwrap().data;

    let damping_strength = 18.0;
    damp_joint.set_motor_velocity(JointAxis::LinX, 0.0, damping_strength);
    damp_joint.set_motor_velocity(JointAxis::LinY, 0.0, damping_strength);
    damp_joint.set_motor_velocity(JointAxis::LinZ, 0.0, damping_strength);

    handle
}

fn create_rope_body(
    sim_data: &mut SimulationSceneData,
    universal_drag: Real,
    coordinate: Vec3,
    point_radius: Real,
) -> RigidBodyHandle {
    let mut rigid_body = RigidBodyBuilder::dynamic()
        .translation(coordinate)
        .lock_rotations()
        .build();

    rigid_body.activation_mut().time_until_sleep = 2.0;
    rigid_body.activation_mut().normalized_linear_threshold = 0.4;
    rigid_body.set_linear_damping(universal_drag);
    rigid_body.set_angular_damping(universal_drag);

    let handle = sim_data.rigid_body_set.insert(rigid_body);
    let collider = ColliderBuilder::new(SharedShape::cuboid(
        point_radius as Real,
        point_radius as Real,
        point_radius as Real,
    ))
    .friction(0.15)
    .mass(0.35)
    .collision_groups(ROPE_GROUP)
    .build();

    sim_data
        .collider_set
        .insert_with_parent(collider, handle, &mut sim_data.rigid_body_set);

    handle
}

/// Removes a rope
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_queryRope<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jlong,
) -> JDoubleArray<'local> {
    let Some(scene) = lookup_scene(handle) else {
        return JDoubleArray::default();
    };
    let Ok(sim_data) = scene.sim_data.read() else {
        return JDoubleArray::default();
    };
    let Ok(sable_data) = scene.sable_data.read() else {
        return JDoubleArray::default();
    };

    let Some(strand) = sable_data.rope_map.ropes.get(&(id as usize)) else {
        return JDoubleArray::default();
    };

    let mut flattened = Vec::with_capacity(strand.points.len() * 3);
    for &handle in &strand.points {
        let Some(body) = sim_data.rigid_body_set.get(handle) else {
            return JDoubleArray::default();
        };
        flattened.extend(body.translation().as_dvec3().to_array());
    }
    crate::double_array(&env, &flattened).unwrap_or_default()
}

/// Removes a rope
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_removeRope<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jlong,
) -> jlong {
    let Some(scene) = lookup_scene(handle) else {
        return 0;
    };
    let Ok(mut sim_data) = scene.sim_data.write() else {
        return 0;
    };
    let Ok(mut sable_data) = scene.sable_data.write() else {
        return 0;
    };

    let sim_data = &mut *sim_data;

    let Some(strand) = sable_data.rope_map.ropes.remove(&(id as usize)) else {
        return 0;
    };
    for handle in strand.points {
        sim_data.rigid_body_set.remove(
            handle,
            &mut sim_data.island_manager,
            &mut sim_data.collider_set,
            &mut sim_data.impulse_joint_set,
            &mut sim_data.multibody_joint_set,
            &mut sim_data.soft_body_set,
            true,
        );
    }
    0
}

/// Sets the joint
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setRopeFirstSegmentLength<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jlong,
    length: jdouble,
) {
    if !crate::finite(&[length]) {return;}

    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sim_data) = scene.sim_data.write() else {
        return;
    };
    let Ok(mut sable_data) = scene.sable_data.write() else {
        return;
    };

    let Some(strand) = sable_data.rope_map.ropes.get_mut(&(id as usize)) else {
        return;
    };

    let Some(joint) = sim_data.impulse_joint_set.get_mut(strand.joints[0], true) else {
        return;
    };
    strand.first_joint_length = length as Real;
    let first_joint = &mut joint.data;
    set_length(first_joint, length as Real);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_removeRopePointAtStart<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jlong,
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

    let Some(strand) = sable_data.rope_map.ropes.get_mut(&(id as usize)) else {
        return;
    };
    if strand.points.len() <= 2 {
        return;
    }
    if !sim_data.rigid_body_set.contains(strand.points[0])
        || !sim_data.impulse_joint_set.contains(strand.joints[1])
    {
        return;
    }
    let point = strand.points.remove(0);
    strand.joints.remove(0);
    sim_data.rigid_body_set.remove(
        point,
        &mut sim_data.island_manager,
        &mut sim_data.collider_set,
        &mut sim_data.impulse_joint_set,
        &mut sim_data.multibody_joint_set,
        &mut sim_data.soft_body_set,
        true,
    );

    let new_first_joint = &mut sim_data
        .impulse_joint_set
        .get_mut(strand.joints[0], false)
        .unwrap()
        .data;
    set_length(new_first_joint, strand.first_joint_length);

    if let Some(attachment) = strand.start_attachment.take() {
        sim_data.impulse_joint_set.remove(attachment.joint, true);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addRopePointAtStart<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jlong,
    x: jdouble,
    y: jdouble,
    z: jdouble,
) {
    if !crate::finite(&[x, y, z]) {return;}

    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sim_data) = scene.sim_data.write() else {
        return;
    };
    let Ok(mut sable_data) = scene.sable_data.write() else {
        return;
    };

    let universal_drag = scene.universal_drag;

    let Some(strand) = sable_data.rope_map.ropes.get_mut(&(id as usize)) else {
        return;
    };
    if strand.points.len() >= (i32::MAX / 3) as usize {
        return;
    }
    let point_radius = strand.point_radius;

    // set joint that will no longer be the first
    let Some(old) = sim_data.impulse_joint_set.get_mut(strand.joints[0], false) else {
        return;
    };
    let old_joint = &mut old.data;
    set_length(old_joint, 1.0);

    let handle = create_rope_body(
        &mut sim_data,
        universal_drag,
        Vec3::new(x as Real, y as Real, z as Real),
        point_radius,
    );
    strand.joints.insert(
        0,
        add_rope_joint(
            &mut sim_data.impulse_joint_set,
            &handle,
            strand.points.first().unwrap(),
            strand.first_joint_length,
        ),
    );
    strand.points.insert(0, handle);

    if let Some(attachment) = strand.start_attachment.take() {
        sim_data.impulse_joint_set.remove(attachment.joint, true);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_wakeUpRope<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    rope_id: jlong,
) {
    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sim_data) = scene.sim_data.write() else {
        return;
    };
    let Ok(sable_data) = scene.sable_data.read() else {
        return;
    };

    let Some(strand) = sable_data.rope_map.ropes.get(&(rope_id as usize)) else {
        return;
    };

    for point in &strand.points {
        if let Some(body) = sim_data.rigid_body_set.get_mut(*point) {
            body.wake_up(true);
        }
    }
}

/// Sets the attachment at a given end
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setRopeAttachment<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    rope_id: jlong,
    sub_level_id: jint,
    x: jdouble,
    y: jdouble,
    z: jdouble,
    end: jboolean,
) {
    if !crate::finite(&[x, y, z]) {return;}

    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sim_data) = scene.sim_data.write() else {
        return;
    };
    let Ok(mut sable_data) = scene.sable_data.write() else {
        return;
    };

    let SableSceneData {
        rope_map,
        ..
    } = &mut *sable_data;

    let Some(strand) = rope_map.ropes.get_mut(&(rope_id as usize)) else {
        return;
    };

    let rope_body = if end > 0 {
        strand.points.last()
    } else {
        strand.points.first()
    }
    .unwrap();
    let Some(sub_level_body) =
        crate::joints::endpoint(&sim_data, scene.ground_handle, sub_level_id)
    else {
        return;
    };

    let slot = if end > 0 {
        &mut strand.end_attachment
    } else {
        &mut strand.start_attachment
    };
    let owner = (sub_level_id != -1).then_some(sub_level_id as usize);
    let location = DVec3::new(x, y, z);
    if let Some(old) = slot
        && old.sub_level_id == owner
        && sim_data.impulse_joint_set.get(old.joint).is_some()
    {
        old.location = location;
        return;
    }
    let joint = RopeJointBuilder::new(0.0)
        .local_anchor1(Vec3::ZERO)
        .local_anchor2(Vec3::ZERO)
        .softness(SpringCoefficients::new(
            JOINT_SPRING_FREQUENCY,
            JOINT_SPRING_DAMPING_RATIO,
        ));
    let joint = sim_data
        .impulse_joint_set
        .insert(sub_level_body, *rope_body, joint.build(), true);

    if let Some(old) = slot.take() {
        sim_data.impulse_joint_set.remove(old.joint, true);
    }
    *slot = Some(RopeAttachment {
        sub_level_id: owner,
        joint,
        location,
    });
}
