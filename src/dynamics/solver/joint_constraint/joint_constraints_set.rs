// Formal source pin: formal/RapierVerify/JointRowVelocityFold.lean sha256:e2f16fdf469b31367c5613d5e60a126992db73111c844a0d72799ef5a481ba11
use crate::alloc_prelude::*;
use crate::dynamics::solver::solver_body::SolverBodies;
use crate::dynamics::solver::{
    GenericJointConstraint, JointGenericExternalConstraintBuilder,
    JointGenericInternalConstraintBuilder,
};
use crate::dynamics::{JointGraphEdge, MultibodyJointSet, RigidBodySet};
use crate::math::DVector;
use parry::math::Real;

use crate::dynamics::solver::joint_constraint::generic_joint_constraint_builder::GenericJointConstraintBuilder;
use crate::dynamics::solver::joint_constraint::joint_constraint_builder::JointConstraintBuilder;
use crate::dynamics::solver::joint_constraint::joint_velocity_constraint::JointConstraint;
use {
    crate::dynamics::solver::joint_constraint::joint_constraint_builder::JointConstraintBuilderSimd,
    crate::math::{SIMD_WIDTH, SimdReal},
};

pub struct JointConstraintsSet {
    pub generic_jacobians: DVector,
    pub two_body_interactions: Vec<usize>,
    pub generic_two_body_interactions: Vec<usize>,

    pub generic_velocity_constraints: Vec<GenericJointConstraint>,
    pub velocity_constraints: Vec<JointConstraint<Real, 1>>,
    pub simd_velocity_constraints: Vec<JointConstraint<SimdReal, SIMD_WIDTH>>,

    pub generic_velocity_constraints_builder: Vec<GenericJointConstraintBuilder>,
    pub velocity_constraints_builder: Vec<JointConstraintBuilder>,
    pub simd_velocity_constraints_builder: Vec<JointConstraintBuilderSimd>,
}

impl JointConstraintsSet {
    pub fn solve_scalar_bundle(
        rows: &mut [JointConstraint<Real, 1>],
        bodies: &mut SolverBodies,
        unbiased: bool,
        warmstart: bool,
    ) {
        let Some(head) = rows.first() else { return };
        let (a, b) = (head.solver_vel1[0], head.solver_vel2[0]);
        debug_assert!(
            rows.iter()
                .all(|r| r.solver_vel1 == [a] && r.solver_vel2 == [b])
        );
        let (mut v1, mut v2) = (bodies.get_vel(a), bodies.get_vel(b));
        let slots = bodies.vels.len();
        JointConstraint::solve_rows(rows, &mut v1, &mut v2, unbiased, warmstart, |x, y| {
            if b as usize >= slots {
                *y = Default::default();
            }
            if a as usize >= slots {
                *x = Default::default();
            } else if a == b {
                *x = *y;
            }
        });
        bodies.set_vel(a, v1);
        bodies.set_vel(b, v2);
    }

    pub fn solve_wide_bundle(
        rows: &mut [JointConstraint<SimdReal, SIMD_WIDTH>],
        bodies: &mut SolverBodies,
        unbiased: bool,
        warmstart: bool,
    ) {
        use na::SimdValue;
        use parry::math::SimdBool;
        use simba::simd::SimdBool as _;

        let Some(head) = rows.first() else { return };
        let (a, b) = (head.solver_vel1, head.solver_vel2);
        debug_assert!(
            rows.iter()
                .all(|r| r.solver_vel1 == a && r.solver_vel2 == b)
        );
        let (mut v1, mut v2) = (bodies.gather_vels(a), bodies.gather_vels(b));
        let fixed1 = SimdBool::from(a.map(|id| id as usize >= bodies.vels.len()));
        let fixed2 = SimdBool::from(b.map(|id| id as usize >= bodies.vels.len()));
        let alias = SimdBool::from(core::array::from_fn(|i| a[i] == b[i]));
        JointConstraint::solve_rows(rows, &mut v1, &mut v2, unbiased, warmstart, |x, y| {
            if fixed2.any() {
                y.linear = y.linear.select(!fixed2, Default::default());
                y.angular = y.angular.select(!fixed2, Default::default());
            }
            if alias.any() {
                x.linear = y.linear.select(alias, x.linear);
                x.angular = y.angular.select(alias, x.angular);
            }
            if fixed1.any() {
                x.linear = x.linear.select(!fixed1, Default::default());
                x.angular = x.angular.select(!fixed1, Default::default());
            }
        });
        bodies.scatter_vels(a, v1);
        bodies.scatter_vels(b, v2);
    }

    pub fn new() -> Self {
        Self {
            generic_jacobians: DVector::zeros(0),
            two_body_interactions: vec![],
            generic_two_body_interactions: vec![],
            velocity_constraints: vec![],
            generic_velocity_constraints: vec![],
            simd_velocity_constraints: vec![],
            velocity_constraints_builder: vec![],
            generic_velocity_constraints_builder: vec![],
            simd_velocity_constraints_builder: vec![],
        }
    }

}

impl JointConstraintsSet {
    pub(crate) fn compute_generic_joint_constraints(
        &mut self,
        island_bodies: &[crate::dynamics::RigidBodyHandle],
        bodies: &RigidBodySet,
        multibodies: &MultibodyJointSet,
        joints_all: &[JointGraphEdge],
        j_id: &mut usize,
    ) {
        // Count the internal and external constraints builder.
        let num_external_constraint_builders = self.generic_two_body_interactions.len();
        let mut num_internal_constraint_builders = 0;
        for handle in island_bodies {
            if let Some(link_id) = multibodies.rigid_body_link(*handle) {
                if JointGenericInternalConstraintBuilder::num_constraints(multibodies, link_id) > 0
                {
                    num_internal_constraint_builders += 1;
                }
            }
        }
        let total_num_builders =
            num_external_constraint_builders + num_internal_constraint_builders;

        // Preallocate builders buffer.
        self.generic_velocity_constraints_builder
            .resize(total_num_builders, GenericJointConstraintBuilder::Empty);

        // Generate external constraints builders.
        let mut num_constraints = 0;
        for (joint_i, builder) in self
            .generic_two_body_interactions
            .iter()
            .zip(self.generic_velocity_constraints_builder.iter_mut())
        {
            let joint = &joints_all[*joint_i].weight;
            JointGenericExternalConstraintBuilder::generate(
                *joint_i,
                joint,
                bodies,
                multibodies,
                builder,
                j_id,
                &mut self.generic_jacobians,
                &mut num_constraints,
            );
        }

        // Generate internal constraints builder. They are indexed after the
        let mut curr_builder = self.generic_two_body_interactions.len();
        for handle in island_bodies {
            if curr_builder >= self.generic_velocity_constraints_builder.len() {
                break; // No more builder need to be generated.
            }

            if let Some(link_id) = multibodies.rigid_body_link(*handle) {
                let prev_num_constraints = num_constraints;
                JointGenericInternalConstraintBuilder::generate(
                    multibodies,
                    link_id,
                    &mut self.generic_velocity_constraints_builder[curr_builder],
                    j_id,
                    &mut self.generic_jacobians,
                    &mut num_constraints,
                );
                if num_constraints != prev_num_constraints {
                    curr_builder += 1;
                }
            }
        }

        // Resize constraints buffer now that we know the total count.
        self.generic_velocity_constraints
            .resize(num_constraints, GenericJointConstraint::invalid());
    }

}
