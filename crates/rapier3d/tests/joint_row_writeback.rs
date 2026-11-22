use rapier3d::prelude::*;

#[test]
fn coupled_swing_motor_preserves_other_joint_impulses() {
    fn solve(extra_motor: bool) -> Real {
        let mut world = PhysicsWorld::new();
        world.gravity = Vector::ZERO;
        world.integration_parameters.warmstart_joints = true;
        let fixed = world.bodies.insert(RigidBodyBuilder::fixed());
        let body = |world: &mut PhysicsWorld| world.bodies.insert(
            RigidBodyBuilder::dynamic().additional_mass(1.0).linvel(Vector::X)
        );
        let first = body(&mut world);
        let first_joint = world.impulse_joints.insert(fixed, first, GenericJoint::new(JointAxesMask::LIN_X), true);
        if extra_motor {
            let second = body(&mut world);
            let mut swing = GenericJoint::new(JointAxesMask::empty());
            swing.coupled_axes = JointAxesMask::ANG_X | JointAxesMask::ANG_Z;
            swing.set_motor_velocity(JointAxis::AngX, 2.0, 1.0);
            world.impulse_joints.insert(fixed, second, swing, true);
        }
        world.integration_parameters.num_solver_iterations = 1;
        world.step();
        world.impulse_joints.get(first_joint).unwrap().impulses[0]
    }
    let expected = solve(false);
    assert_ne!(expected, 0.0);
    assert_eq!(solve(true).to_bits(), expected.to_bits());
}

#[test]
fn multibody_external_rows_exclude_locked_motors_and_limits() {
    fn solve(redundant: bool) -> (Vector, Vec<u32>) {
        let mut world = PhysicsWorld::new();
        let root = world.bodies.insert(RigidBodyBuilder::fixed());
        let link = world.bodies.insert(RigidBodyBuilder::dynamic().additional_mass(1.0));
        world.multibody_joints.insert(root, link, RevoluteJointBuilder::new(Vector::Z), true).unwrap();
        let other = world.bodies.insert(RigidBodyBuilder::dynamic().additional_mass(1.0).linvel(Vector::new(1.0, 2.0, 0.0)));
        let mut joint = GenericJoint::new(JointAxesMask::LIN_X);
        joint.coupled_axes = JointAxesMask::LIN_Y | JointAxesMask::LIN_Z;
        joint.set_limits(JointAxis::LinY, [0.0, 0.5]);
        if redundant {
            joint.set_limits(JointAxis::LinX, [0.0, 0.1]);
            joint.set_motor_velocity(JointAxis::LinX, 1.0, 1.0);
            joint.set_limits(JointAxis::LinZ, [0.0, 0.5]);
        }
        let handle = world.impulse_joints.insert(link, other, joint, true);
        for _ in 0..3 { world.step(); }
        (world.bodies[other].linvel(), world.impulse_joints.get(handle).unwrap().impulses.iter().map(|x| x.to_bits()).collect())
    }
    assert_eq!(solve(true), solve(false));
}

#[test]
fn partially_locked_coupled_axes_preserve_unlocked_limits_and_motors() {
    for multibody in [false, true] {
        let mut world = PhysicsWorld::new();
        world.gravity = Vector::ZERO;
        let root = world.bodies.insert(RigidBodyBuilder::fixed());
        let anchor = if multibody {
            let link = world.bodies.insert(RigidBodyBuilder::dynamic());
            world.colliders.insert_with_parent(
                ColliderBuilder::ball(0.5).collision_groups(InteractionGroups::none()),
                link,
                &mut world.bodies,
            );
            world
                .multibody_joints
                .insert(root, link, RevoluteJointBuilder::new(Vector::Y), true)
                .unwrap();
            link
        } else {
            root
        };
        let other = world.bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(0.0, 2.0, 0.0))
                .angvel(Vector::new(0.0, 0.0, 4.0)),
        );
        world.colliders.insert_with_parent(
            ColliderBuilder::ball(0.5).collision_groups(InteractionGroups::none()),
            other,
            &mut world.bodies,
        );
        let mut joint = GenericJoint::new(JointAxesMask::LIN_X | JointAxesMask::ANG_X);
        joint.coupled_axes = JointAxesMask::LIN_X
            | JointAxesMask::LIN_Y
            | JointAxesMask::ANG_X
            | JointAxesMask::ANG_Z;
        joint.set_limits(JointAxis::LinY, [-0.5, 0.5]);
        joint.set_motor_velocity(JointAxis::LinY, -1.0, 5.0);
        joint.set_limits(JointAxis::AngZ, [-0.2, 0.2]);
        world.impulse_joints.insert(anchor, other, joint, true);
        for _ in 0..10 {
            world.step();
        }
        assert!(world.bodies[other].translation().y < 1.9);
        assert!(world.bodies[other].rotation().to_scaled_axis().z.abs() < 0.35);
    }
}

#[test]
fn coupled_motor_uses_the_limit_on_another_linear_axis() {
    fn impulse(multibody: bool, limit_axis: JointAxis) -> Real {
        let mut world = PhysicsWorld::new();
        world.gravity = Vector::ZERO;
        world.integration_parameters.num_solver_iterations = 1;
        let fixed = world.bodies.insert(RigidBodyBuilder::fixed());
        let anchor = if multibody {
            let link = world.bodies.insert(RigidBodyBuilder::dynamic());
            world.colliders.insert_with_parent(ColliderBuilder::ball(0.25), link, &mut world.bodies);
            world.multibody_joints.insert(fixed, link, RevoluteJointBuilder::new(Vector::Z), true).unwrap();
            link
        } else {
            fixed
        };
        let body = world.bodies.insert(RigidBodyBuilder::dynamic().translation(Vector::X).additional_mass(1.0));
        let mut joint = GenericJoint::new(JointAxesMask::empty());
        joint.coupled_axes = JointAxesMask::LIN_X | JointAxesMask::LIN_Y;
        joint.set_motor_velocity(JointAxis::LinX, 8.0, 100.0);
        joint.set_limits(limit_axis, [0.0, 1.03125]);
        let handle = world.impulse_joints.insert(anchor, body, joint, true);
        world.step();
        world.impulse_joints.get(handle).unwrap().data.motors[0].impulse
    }

    let expected = impulse(false, JointAxis::LinX);
    assert!(expected.abs() > 0.0);
    for multibody in [false, true] {
        assert_eq!(impulse(multibody, JointAxis::LinY), expected);
    }
}
