// Formal source pin: formal/RapierVerify/JointSyncEpoch.lean sha256:e28aa82c90a94226eff058f95321d058da6329478d5532eb43f1ce7b0c1c3486
use crate::config::{JOINT_SPRING_DAMPING_RATIO, JOINT_SPRING_FREQUENCY};
use crate::lookup_scene;
use crate::scene::{LevelColliderID, SableSceneData};
use jni::JNIEnv;
use jni::objects::{JClass, JDoubleArray};
use jni::sys::{jboolean, jbyte, jdouble, jint, jlong};
use marten::Real;
use rapier3d::dynamics::{
    GenericJoint, GenericJointBuilder, ImpulseJointSet, JointAxesMask, JointAxis,
    RevoluteJointBuilder, SpringCoefficients,
};
use rapier3d::glamx::{DVec3, Quat};
use rapier3d::math::{Pose, Vec3};
use rapier3d::prelude::{FixedJointBuilder, ImpulseJointHandle};
use std::collections::HashMap;

type SableJointHandle = jlong;
fn joint_handle(id: jlong) -> ImpulseJointHandle {
    ImpulseJointHandle::from_raw_parts(id as u32, (id as u64 >> 32) as u32)
}

struct SubLevelJoint {
    id_a: Option<LevelColliderID>,
    id_b: Option<LevelColliderID>,

    pos_a: DVec3,
    pos_b: DVec3,

    rotation_a: Option<Quat>,
    rotation_b: Option<Quat>,

    contacts_enabled: bool,
}

#[derive(Default)]
pub struct SableJointSet {
    joints: HashMap<ImpulseJointHandle, SubLevelJoint>,
}

impl SableJointSet {
    pub fn retire_body(&mut self, id: LevelColliderID) {
        self.joints
            .retain(|_, joint| joint.id_a != Some(id) && joint.id_b != Some(id));
    }
}

pub fn sync_joints(sable: &mut SableSceneData, joints: &mut ImpulseJointSet) {
    sable.joint_set.joints.retain(|&handle, joint| {
        let Some(current) = joints.get(handle) else {
            return false;
        };
        let frame =
            |id: Option<LevelColliderID>, pos: DVec3, rotation: Option<Quat>, current: Pose| {
                let com = id
                    .and_then(|id| sable.level_colliders.get(&id))
                    .and_then(|info| info.center_of_mass)
                    .unwrap_or(DVec3::ZERO);
                Pose {
                    translation: (pos - com).as_vec3(),
                    rotation: rotation.unwrap_or(current.rotation),
                    ..current
                }
            };
        let data = &current.data;
        let a = frame(joint.id_a, joint.pos_a, joint.rotation_a, data.local_frame1);
        let b = frame(joint.id_b, joint.pos_b, joint.rotation_b, data.local_frame2);
        let bits = |f: Pose| {
            (
                f.translation.to_array().map(f32::to_bits),
                f.rotation.to_array().map(f32::to_bits),
            )
        };
        if joint.contacts_enabled != data.contacts_enabled
            || bits(a) != bits(data.local_frame1)
            || bits(b) != bits(data.local_frame2)
        {
            let data = &mut joints.get_mut(handle, true).unwrap().data;
            data.contacts_enabled = joint.contacts_enabled;
            data.local_frame1 = a;
            data.local_frame2 = b;
        }
        true
    });
}

pub(crate) fn endpoint(
    sim: &crate::SimulationSceneData,
    ground: rapier3d::prelude::RigidBodyHandle,
    id: jint,
) -> Option<rapier3d::prelude::RigidBodyHandle> {
    let handle = if id == -1 {
        ground
    } else {
        *sim.rigid_bodies.get(&(id as usize))?
    };
    sim.rigid_body_set.contains(handle).then_some(handle)
}

fn insert_joint(
    scene_id: jlong,
    ids: [jint; 2],
    positions: [DVec3; 2],
    rotations: [Option<Quat>; 2],
    contacts_enabled: bool,
    joint: impl Into<GenericJoint>,
) -> jlong {
    let Some(scene) = lookup_scene(scene_id) else {
        return -1;
    };
    let Ok(mut sim) = scene.sim_data.write() else {
        return -1;
    };
    let Ok(mut sable) = scene.sable_data.write() else {
        return -1;
    };
    let [Some(a), Some(b)] = ids.map(|id| endpoint(&sim, scene.ground_handle, id)) else {
        return -1;
    };
    let handle = sim.impulse_joint_set.insert(a, b, joint, true);
    let [id_a, id_b] = ids.map(|id| (id != -1).then_some(id as usize));
    let [pos_a, pos_b] = positions;
    let [rotation_a, rotation_b] = rotations;
    sable.joint_set.joints.insert(
        handle,
        SubLevelJoint {
            id_a,
            id_b,
            pos_a,
            pos_b,
            rotation_a,
            rotation_b,
            contacts_enabled,
        },
    );
    let (index, generation) = handle.into_raw_parts();
    i64::from(index) | (i64::from(generation) << 32)
}

fn edit_joint(
    scene_id: jlong,
    id: jlong,
    changed: impl FnOnce(&GenericJoint) -> bool,
    edit: impl FnOnce(&mut GenericJoint),
) {
    let Some(scene) = lookup_scene(scene_id) else {
        return;
    };
    let Ok(mut sim) = scene.sim_data.write() else {
        return;
    };
    let Ok(sable) = scene.sable_data.read() else {
        return;
    };
    let h = joint_handle(id);
    if sable.joint_set.joints.contains_key(&h)
        && sim
            .impulse_joint_set
            .get(h)
            .is_some_and(|j| changed(&j.data))
    {
        edit(&mut sim.impulse_joint_set.get_mut(h, true).unwrap().data);
    }
}

const AXES: [JointAxis; 6] = [
    JointAxis::LinX,
    JointAxis::LinY,
    JointAxis::LinZ,
    JointAxis::AngX,
    JointAxis::AngY,
    JointAxis::AngZ,
];

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setConstraintMotor<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    joint_id: jlong,
    axis: jint,
    target_pos: jdouble,
    stiffness: jdouble,
    damping: jdouble,
    has_max_force: jboolean,
    max_force: jdouble,
) {
    if !crate::finite(&[target_pos, stiffness, damping]) {return;}

    let Some(&joint_axis) = AXES.get(axis as usize) else {
        return;
    };
    let force = if has_max_force != 0 {
        max_force as Real
    } else {
        Real::MAX
    };
    if !force.is_finite() {
        return;
    }
    edit_joint(
        handle,
        joint_id,
        |data| {
            !data.motor(joint_axis).is_some_and(|m| {
                m.target_pos == target_pos as Real
                    && m.target_vel == 0.
                    && m.stiffness == stiffness as Real
                    && m.damping == damping as Real
                    && m.max_force == force
            })
        },
        |data| {
            data.set_motor_position(
                joint_axis,
                target_pos as Real,
                stiffness as Real,
                damping as Real,
            );
            data.motors[axis as usize].max_force = force;
        },
    );
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setConstraintLimit<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    joint_id: jlong,
    axis: jint,
    min: jdouble,
    max: jdouble,
) {
    if !crate::finite(&[min, max]) {return;}

    let Some(&joint_axis) = AXES.get(axis as usize) else {
        return;
    };
    if min > max {
        return;
    }
    edit_joint(
        handle,
        joint_id,
        |data| {
            !data
                .limits(joint_axis)
                .is_some_and(|l| l.min == min as Real && l.max == max as Real)
        },
        |data| {
            data.set_limits(joint_axis, [min as Real, max as Real]);
        },
    );
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_lockConstraintAxes<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    joint_id: jlong,
    mask: jbyte,
) {
    let Some(mask) = JointAxesMask::from_bits(mask as u8) else {
        return;
    };
    edit_joint(
        handle,
        joint_id,
        |data| !data.locked_axes.contains(mask),
        |data| {
            data.lock_axes(mask);
        },
    );
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_isConstraintValid<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    joint_id: jlong,
) -> jboolean {
    let Some(scene) = lookup_scene(handle) else {
        return 0;
    };
    let Ok(sim_data) = scene.sim_data.read() else {
        return 0;
    };

    let Ok(sable_data) = scene.sable_data.read() else {
        return 0;
    };
    let h = joint_handle(joint_id);
    (sable_data.joint_set.joints.contains_key(&h) && sim_data.impulse_joint_set.contains(h))
        as jboolean
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_getConstraintImpulses<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    joint_id: jlong,
    store: JDoubleArray<'local>,
) {
    if store.is_null() || !matches!(env.get_array_length(&store), Ok(n) if n >= 6) {
        return;
    }
    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(sim_data) = scene.sim_data.read() else {
        return;
    };
    let Ok(sable_data) = scene.sable_data.read() else {
        return;
    };

    let h = joint_handle(joint_id);
    if !sable_data.joint_set.joints.contains_key(&h) {
        return;
    };
    let Some(impulse_joint) = sim_data.impulse_joint_set.get(h) else {
        return;
    };
    let impulses = impulse_joint.impulses;

    let arr: [jdouble; 6] = [
        impulses[0] as jdouble,
        impulses[1] as jdouble,
        impulses[2] as jdouble,
        impulses[3] as jdouble,
        impulses[4] as jdouble,
        impulses[5] as jdouble,
    ];

    let _ = env.set_double_array_region(&store, 0, &arr);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setConstraintContactsEnabled<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    joint_id: jlong,
    enabled: jboolean,
) {
    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sable_data) = scene.sable_data.write() else {
        return;
    };
    let Some(joint) = sable_data.joint_set.joints.get_mut(&joint_handle(joint_id)) else {
        return;
    };

    joint.contacts_enabled = enabled > 0;
}

// removes a constraint
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_removeConstraint<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    joint_id: jlong,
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

    let h = joint_handle(joint_id);
    if sable_data.joint_set.joints.remove(&h).is_some() {
        sim_data.impulse_joint_set.remove(h, true);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addRotaryConstraint<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id_a: jint,
    id_b: jint,
    local_x_a: jdouble,
    local_y_a: jdouble,
    local_z_a: jdouble,
    local_x_b: jdouble,
    local_y_b: jdouble,
    local_z_b: jdouble,
    axis_x_a: jdouble,
    axis_y_a: jdouble,
    axis_z_a: jdouble,
    axis_x_b: jdouble,
    axis_y_b: jdouble,
    axis_z_b: jdouble,
) -> SableJointHandle {
    if !crate::finite(&[
        local_x_a, local_y_a, local_z_a, local_x_b, local_y_b, local_z_b,
    ]) || !crate::direction(&[axis_x_a, axis_y_a, axis_z_a])
        || !crate::direction(&[axis_x_b, axis_y_b, axis_z_b])
    {
        return -1;
    }

    let axis_a = Vec3::new(axis_x_a as Real, axis_y_a as Real, axis_z_a as Real).normalize();
    let axis_b = Vec3::new(axis_x_b as Real, axis_y_b as Real, axis_z_b as Real).normalize();
    let revolute = RevoluteJointBuilder::new(axis_a)
        .local_anchor1(Vec3::ZERO)
        .local_anchor2(Vec3::ZERO)
        .softness(SpringCoefficients::new(
            JOINT_SPRING_FREQUENCY,
            JOINT_SPRING_DAMPING_RATIO,
        ));

    insert_joint(
        handle,
        [id_a, id_b],
        [
            DVec3::new(local_x_a, local_y_a, local_z_a),
            DVec3::new(local_x_b, local_y_b, local_z_b),
        ],
        [
            Some(GenericJoint::complete_ang_frame(axis_a)),
            Some(GenericJoint::complete_ang_frame(axis_b)),
        ],
        true,
        revolute.build(),
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addFixedConstraint<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id_a: jint,
    id_b: jint,
    local_x_a: jdouble,
    local_y_a: jdouble,
    local_z_a: jdouble,
    local_x_b: jdouble,
    local_y_b: jdouble,
    local_z_b: jdouble,
    local_q_x: jdouble,
    local_q_y: jdouble,
    local_q_z: jdouble,
    local_q_w: jdouble,
) -> SableJointHandle {
    if !crate::finite(&[
        local_x_a, local_y_a, local_z_a, local_x_b, local_y_b, local_z_b,
    ]) || !crate::direction(&[local_q_x, local_q_y, local_q_z, local_q_w])
    {
        return -1;
    }

    let quat = Quat::from_xyzw(
        local_q_x as Real,
        local_q_y as Real,
        local_q_z as Real,
        local_q_w as Real,
    )
    .normalize();
    let mut revolute = FixedJointBuilder::new()
        .local_anchor1(Vec3::ZERO)
        .local_anchor2(Vec3::ZERO)
        .softness(SpringCoefficients::new(
            JOINT_SPRING_FREQUENCY,
            JOINT_SPRING_DAMPING_RATIO,
        ));
    revolute.0.data.local_frame1.rotation = quat;

    insert_joint(
        handle,
        [id_a, id_b],
        [
            DVec3::new(local_x_a, local_y_a, local_z_a),
            DVec3::new(local_x_b, local_y_b, local_z_b),
        ],
        [None; 2],
        false,
        revolute.build(),
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addFreeConstraint<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id_a: jint,
    id_b: jint,
    local_x_a: jdouble,
    local_y_a: jdouble,
    local_z_a: jdouble,
    local_x_b: jdouble,
    local_y_b: jdouble,
    local_z_b: jdouble,
    local_q_x: jdouble,
    local_q_y: jdouble,
    local_q_z: jdouble,
    local_q_w: jdouble,
) -> SableJointHandle {
    if !crate::finite(&[
        local_x_a, local_y_a, local_z_a, local_x_b, local_y_b, local_z_b,
    ]) || !crate::direction(&[local_q_x, local_q_y, local_q_z, local_q_w])
    {
        return -1;
    }

    let mut joint = GenericJointBuilder::new(JointAxesMask::empty()).softness(
        SpringCoefficients::new(JOINT_SPRING_FREQUENCY, JOINT_SPRING_DAMPING_RATIO),
    );

    let quat = Quat::from_xyzw(
        local_q_x as Real,
        local_q_y as Real,
        local_q_z as Real,
        local_q_w as Real,
    )
    .normalize();
    joint.0.local_frame1.rotation = quat;

    insert_joint(
        handle,
        [id_a, id_b],
        [
            DVec3::new(local_x_a, local_y_a, local_z_a),
            DVec3::new(local_x_b, local_y_b, local_z_b),
        ],
        [None; 2],
        true,
        joint.build(),
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addGenericConstraint<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id_a: jint,
    id_b: jint,
    local_x_a: jdouble,
    local_y_a: jdouble,
    local_z_a: jdouble,
    local_q_x_a: jdouble,
    local_q_y_a: jdouble,
    local_q_z_a: jdouble,
    local_q_w_a: jdouble,
    local_x_b: jdouble,
    local_y_b: jdouble,
    local_z_b: jdouble,
    local_q_x_b: jdouble,
    local_q_y_b: jdouble,
    local_q_z_b: jdouble,
    local_q_w_b: jdouble,
    locked_axes_mask: jint,
) -> SableJointHandle {
    if !crate::finite(&[
        local_x_a, local_y_a, local_z_a, local_x_b, local_y_b, local_z_b,
    ]) || !crate::direction(&[local_q_x_a, local_q_y_a, local_q_z_a, local_q_w_a])
        || !crate::direction(&[local_q_x_b, local_q_y_b, local_q_z_b, local_q_w_b])
    {
        return -1;
    }

    let locked_axes = JointAxesMask::from_bits_truncate(locked_axes_mask as u8);

    let rotation_a = Quat::from_xyzw(
        local_q_x_a as Real,
        local_q_y_a as Real,
        local_q_z_a as Real,
        local_q_w_a as Real,
    )
    .normalize();
    let rotation_b = Quat::from_xyzw(
        local_q_x_b as Real,
        local_q_y_b as Real,
        local_q_z_b as Real,
        local_q_w_b as Real,
    )
    .normalize();

    let mut joint = GenericJointBuilder::new(locked_axes).softness(SpringCoefficients::new(
        JOINT_SPRING_FREQUENCY,
        JOINT_SPRING_DAMPING_RATIO,
    ));
    joint.0.local_frame1.rotation = rotation_a;
    joint.0.local_frame2.rotation = rotation_b;

    insert_joint(
        handle,
        [id_a, id_b],
        [
            DVec3::new(local_x_a, local_y_a, local_z_a),
            DVec3::new(local_x_b, local_y_b, local_z_b),
        ],
        [Some(rotation_a), Some(rotation_b)],
        true,
        joint.build(),
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setConstraintFrame<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    joint_id: jlong,
    side: jint,
    local_x: jdouble,
    local_y: jdouble,
    local_z: jdouble,
    local_q_x: jdouble,
    local_q_y: jdouble,
    local_q_z: jdouble,
    local_q_w: jdouble,
) {
    if !crate::finite(&[local_x, local_y, local_z])
        || !crate::direction(&[local_q_x, local_q_y, local_q_z, local_q_w])
    {
        return;
    }

    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sable_data) = scene.sable_data.write() else {
        return;
    };
    let Some(joint) = sable_data.joint_set.joints.get_mut(&joint_handle(joint_id)) else {
        return;
    };

    let position = DVec3::new(local_x as f64, local_y as f64, local_z as f64);
    let rotation = Quat::from_xyzw(
        local_q_x as Real,
        local_q_y as Real,
        local_q_z as Real,
        local_q_w as Real,
    )
    .normalize();

    match side {
        0 => {
            joint.pos_a = position;
            joint.rotation_a = Some(rotation);
        }
        1 => {
            joint.pos_b = position;
            joint.rotation_b = Some(rotation);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ActiveLevelColliderInfo;
    use rapier3d::prelude::{ColliderHandle, RigidBodyBuilder, RigidBodySet};

    #[test]
    fn sync_tracks_companion_fields_and_preserves_steady_epoch() {
        let mut bodies = RigidBodySet::new();
        let a = bodies.insert(RigidBodyBuilder::fixed());
        let b = bodies.insert(RigidBodyBuilder::dynamic());
        let mut engine = ImpulseJointSet::new();
        let h = engine.insert(a, b, GenericJoint::default(), false);
        let mut sable = SableSceneData::default();
        let mut level = ActiveLevelColliderInfo::new(ColliderHandle::invalid());
        level.center_of_mass = Some(DVec3::new(1.0, 1.5, 2.0));
        sable.level_colliders.insert(1, level);
        let pos_a = DVec3::new(1.0, 2.0, 3.0);
        let pos_b = DVec3::new(-0.0, -2.0, 1.0);
        let rotation = Quat::from_axis_angle(Vec3::Y, 0.25);
        sable.joint_set.joints.insert(
            h,
            SubLevelJoint {
                id_a: Some(1),
                id_b: None,
                pos_a,
                pos_b,
                rotation_a: Some(GenericJoint::complete_ang_frame(Vec3::Z)),
                rotation_b: Some(rotation),
                contacts_enabled: false,
            },
        );

        // The set's Debug snapshot includes the private assembly epoch and
        // pending modified handles as well as the actual joint.
        let mut expected = engine.clone();
        let data = &mut expected.get_mut(h, true).unwrap().data;
        data.contacts_enabled = false;
        data.set_local_axis1(Vec3::Z);
        data.set_local_anchor1(Vec3::new(0.0, 0.5, 1.0));
        data.set_local_anchor2(pos_b.as_vec3());
        data.local_frame2.rotation = rotation;
        let steady = format!("{expected:?}");
        for _ in 0..8 {
            sync_joints(&mut sable, &mut engine);
            assert_eq!(format!("{engine:?}"), steady);
        }

        // A motor edit is immediate. A concurrent companion edit on the next
        // tick must preserve the new motor and touch the engine only once.
        for set in [&mut engine, &mut expected] {
            set.get_mut(h, false)
                .unwrap()
                .data
                .set_motor_position(JointAxis::AngX, 0.5, 4.0, 1.0);
        }
        sable.level_colliders.get_mut(&1).unwrap().center_of_mass = Some(DVec3::ZERO);
        let spec = sable.joint_set.joints.get_mut(&h).unwrap();
        spec.pos_b.x = 0.0;
        spec.rotation_a = None;
        spec.rotation_b = None;
        spec.contacts_enabled = true;
        let data = &mut expected.get_mut(h, true).unwrap().data;
        data.contacts_enabled = true;
        data.set_local_anchor1(pos_a.as_vec3());
        data.set_local_anchor2(spec.pos_b.as_vec3());
        sync_joints(&mut sable, &mut engine);
        assert_eq!(format!("{engine:?}"), format!("{expected:?}"));

        // An equal-valued signed zero edit still has a different stored bit.
        sable.joint_set.joints.get_mut(&h).unwrap().pos_b.x = -0.0;
        sync_joints(&mut sable, &mut engine);
        assert_eq!(
            engine.get(h).unwrap().data.local_anchor2().x.to_bits(),
            (-0.0f32).to_bits()
        );
        let steady = format!("{engine:?}");
        sync_joints(&mut sable, &mut engine);
        assert_eq!(format!("{engine:?}"), steady);
        engine.remove(h, false);
        sync_joints(&mut sable, &mut engine);
        assert!(sable.joint_set.joints.is_empty());
    }
}
