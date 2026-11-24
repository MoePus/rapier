use crate::ReportedCollision;
use crate::collider::LevelCollider;
use crate::scene::ReportedCollisionBuffer;
use rapier3d::dynamics::RigidBodySet;
use rapier3d::geometry::{ColliderSet, CollisionEvent, ContactPair};
use rapier3d::pipeline::EventHandler;
use rapier3d::prelude::*;
use std::sync::Arc;

pub struct SableEventHandler {
    pub reported_collisions: Arc<ReportedCollisionBuffer>,
}

impl EventHandler for SableEventHandler {
    fn handle_collision_event(
        &self,
        _bodies: &RigidBodySet,
        _colliders: &ColliderSet,
        _event: CollisionEvent,
        _contact_pair: Option<&ContactPair>,
    ) {
    }

    fn handle_soft_body_tear_event(&self, _: &SoftBodySet, _: &SoftBodyTearEvent) {}

    fn handle_contact_force_event(
        &self,
        _dt: Real,
        _bodies: &RigidBodySet,
        colliders: &ColliderSet,
        contact_pair: &ContactPair,
        total_force_magnitude: Real,
    ) {
        if total_force_magnitude < 0.1 {
            return;
        }

        let Some(a) = colliders[contact_pair.collider1]
            .shape()
            .as_shape::<LevelCollider>()
        else {
            return;
        };
        let Some(b) = colliders[contact_pair.collider2]
            .shape()
            .as_shape::<LevelCollider>()
        else {
            return;
        };
        let mut reported = self.reported_collisions.lock().unwrap();
        for manifold in contact_pair.manifolds() {
            if manifold.data.solver_contacts.is_empty() {
                continue;
            }
            for point in &manifold.points {
                if reported.len() == 100 {
                    return;
                }
                reported.push(ReportedCollision {
                    body_a: a.id.map(|id| id as i32),
                    body_b: b.id.map(|id| id as i32),
                    force_amount: total_force_magnitude as f64,
                    local_normal_a: manifold.local_n1.as_dvec3(),
                    local_normal_b: manifold.local_n2.as_dvec3(),
                    local_point_a: point.local_p1.as_dvec3(),
                    local_point_b: point.local_p2.as_dvec3(),
                });
            }
        }
    }
}
