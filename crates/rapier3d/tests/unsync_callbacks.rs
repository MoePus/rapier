//! The `unsync-callbacks` contract: a `PhysicsHooks` / `EventHandler` that is **not** `Sync`
//! compiles and runs, whatever `parallel` is doing.
//!
//! Most of the value here is that this file compiles at all: the hook and the handler
//! below hold a `Cell`, so `Sync` is not satisfied and any `Sync` bound creeping back onto
//! either trait turns into a build error. The assertions then confirm the callbacks were
//! actually reached rather than silently skipped.
//!
//! Run with `--features parallel,unsync-callbacks` for the combination that matters — the
//! engine has to keep the callbacks on the thread driving the step while the solver stays
//! threaded.
#![cfg(feature = "unsync-callbacks")]

use rapier3d::prelude::*;
use std::cell::Cell;

/// Counts its own invocations through a `Cell`, which is `Send` but not `Sync`.
#[derive(Default)]
struct UnsyncHooks {
    filtered: Cell<usize>,
}

impl PhysicsHooks for UnsyncHooks {
    fn filter_contact_pair(&self, _: &PairFilterContext) -> Option<SolverFlags> {
        self.filtered.set(self.filtered.get() + 1);
        Some(SolverFlags::COMPUTE_RIGID_IMPULSES)
    }
}

#[derive(Default)]
struct UnsyncEvents {
    collisions: Cell<usize>,
}

impl EventHandler for UnsyncEvents {
    fn handle_collision_event(
        &self,
        _bodies: &RigidBodySet,
        _colliders: &ColliderSet,
        _event: CollisionEvent,
        _contact_pair: Option<&ContactPair>,
    ) {
        self.collisions.set(self.collisions.get() + 1);
    }

    fn handle_contact_force_event(
        &self,
        _dt: Real,
        _bodies: &RigidBodySet,
        _colliders: &ColliderSet,
        _contact_pair: &ContactPair,
        _total_force_magnitude: Real,
    ) {
    }

    fn handle_soft_body_tear_event(&self, _soft_bodies: &SoftBodySet, _event: &SoftBodyTearEvent) {}
}

/// Enough falling boxes to push the step onto its parallel paths where `parallel` is on.
fn scene() -> (RigidBodySet, ColliderSet, IslandManager) {
    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();

    colliders.insert(
        ColliderBuilder::cuboid(100.0, 1.0, 100.0)
            .translation(Vector::new(0.0, -1.0, 0.0))
            .active_hooks(ActiveHooks::FILTER_CONTACT_PAIRS)
            .active_events(ActiveEvents::COLLISION_EVENTS)
            .build(),
    );

    for i in 0..8 {
        for j in 0..8 {
            for k in 0..8 {
                let rb = bodies.insert(
                    RigidBodyBuilder::dynamic()
                        .translation(Vector::new(
                            i as Real * 1.1 - 4.0,
                            j as Real * 1.1 + 1.0,
                            k as Real * 1.1 - 4.0,
                        ))
                        .build(),
                );
                colliders.insert_with_parent(
                    ColliderBuilder::cuboid(0.5, 0.5, 0.5)
                        .active_hooks(ActiveHooks::FILTER_CONTACT_PAIRS)
                        .active_events(ActiveEvents::COLLISION_EVENTS)
                        .build(),
                    rb,
                    &mut bodies,
                );
            }
        }
    }

    (bodies, colliders, IslandManager::new())
}

#[test]
fn non_sync_hooks_and_events_are_invoked() {
    let (mut bodies, mut colliders, mut islands) = scene();
    let mut pipeline = PhysicsPipeline::new();
    let mut broad_phase = BroadPhaseBvh::new();
    let mut narrow_phase = NarrowPhase::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut soft_bodies = SoftBodySet::new();
    let mut ccd_solver = CCDSolver::new();
    let params = IntegrationParameters::default();

    let hooks = UnsyncHooks::default();
    let events = UnsyncEvents::default();

    for _ in 0..60 {
        pipeline.step(
            Vector::new(0.0, -9.81, 0.0),
            &params,
            &mut islands,
            &mut broad_phase,
            &mut narrow_phase,
            &mut bodies,
            &mut colliders,
            &mut impulse_joints,
            &mut multibody_joints,
            &mut soft_bodies,
            &mut ccd_solver,
            &hooks,
            &events,
        );
    }

    assert!(
        hooks.filtered.get() > 0,
        "filter_contact_pair was never called"
    );
    assert!(
        events.collisions.get() > 0,
        "handle_collision_event was never called"
    );
}

/// A dedicated thread pool is still usable under `unsync-callbacks` — the caller enters it
/// themselves, since the pipeline's own pool API is compiled out along with the bound.
///
/// `ThreadPool::install` runs its body on the calling thread whenever that thread is already
/// a member of the same pool (rayon's `Registry::in_worker` only migrates for outsiders), and
/// every nested rayon construct then targets that pool. So stepping from inside the pool
/// gives the pool's threads *and* keeps the callbacks on one known thread. The callback is
/// built inside the closure because `install` needs its body to be `Send`, which a
/// thread-affine callback is not.
#[cfg(feature = "parallel")]
#[test]
fn dedicated_pool_is_usable_when_the_caller_enters_it() {
    let pool = rapier3d::rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();

    let (hook_calls, workers) = pool.install(|| {
        // Built here: nothing non-`Send` crosses into the pool.
        let hooks = UnsyncHooks::default();
        let events = UnsyncEvents::default();
        let (mut bodies, mut colliders, mut islands) = scene();
        let mut pipeline = PhysicsPipeline::new();
        let mut broad_phase = BroadPhaseBvh::new();
        let mut narrow_phase = NarrowPhase::new();
        let mut impulse_joints = ImpulseJointSet::new();
        let mut multibody_joints = MultibodyJointSet::new();
        let mut soft_bodies = SoftBodySet::new();
        let mut ccd_solver = CCDSolver::new();
        let params = IntegrationParameters::default();

        for _ in 0..30 {
            pipeline.step(
                Vector::new(0.0, -9.81, 0.0),
                &params,
                &mut islands,
                &mut broad_phase,
                &mut narrow_phase,
                &mut bodies,
                &mut colliders,
                &mut impulse_joints,
                &mut multibody_joints,
                &mut soft_bodies,
                &mut ccd_solver,
                &hooks,
                &events,
            );
        }
        // Reports the pool this thread currently belongs to — which is what we want to
        // observe: the step's parallel regions went to our pool, not the global one.
        (hooks.filtered.get(), rapier3d::rayon::current_num_threads())
    });

    assert_eq!(workers, 3, "the step ran against the global pool, not ours");
    assert!(hook_calls > 0, "filter_contact_pair was never called");
}

#[test]
fn callbacks_observe_scene_geometry_edits_in_pair_order() {
    use rapier3d::parry::query::details::NormalConstraints;
    use rapier3d::parry::query::{
        ClosestPoints, Contact, ContactManifoldsWorkspace, DefaultQueryDispatcher,
        NonlinearRigidMotion, PersistentQueryDispatcher, QueryDispatcher, ShapeCastHit,
        ShapeCastOptions, ShapeDistance, ShapeIntersection, Unsupported,
    };
    use rapier3d::parry::shape::{Ball, Shape};
    use std::sync::{
        Arc,
        atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed},
    };

    // The colliders bound the largest balls. The dispatcher queries their current radius.
    struct Balls {
        radius: Arc<AtomicU32>,
        queries: Arc<AtomicUsize>,
    }
    impl QueryDispatcher for Balls {
        fn intersection_test(
            &self,
            pos12: &Pose,
            g1: &dyn Shape,
            g2: &dyn Shape,
        ) -> Result<ShapeIntersection, Unsupported> {
            DefaultQueryDispatcher.intersection_test(pos12, g1, g2)
        }
        fn distance(
            &self,
            pos12: &Pose,
            g1: &dyn Shape,
            g2: &dyn Shape,
        ) -> Result<ShapeDistance, Unsupported> {
            DefaultQueryDispatcher.distance(pos12, g1, g2)
        }
        fn contact(
            &self,
            pos12: &Pose,
            g1: &dyn Shape,
            g2: &dyn Shape,
            prediction: Real,
        ) -> Result<Option<Contact>, Unsupported> {
            DefaultQueryDispatcher.contact(pos12, g1, g2, prediction)
        }
        fn closest_points(
            &self,
            pos12: &Pose,
            g1: &dyn Shape,
            g2: &dyn Shape,
            max_dist: Real,
        ) -> Result<ClosestPoints, Unsupported> {
            DefaultQueryDispatcher.closest_points(pos12, g1, g2, max_dist)
        }
        fn cast_shapes(
            &self,
            pos12: &Pose,
            local_vel12: Vector,
            g1: &dyn Shape,
            g2: &dyn Shape,
            options: ShapeCastOptions,
        ) -> Result<Option<ShapeCastHit>, Unsupported> {
            DefaultQueryDispatcher.cast_shapes(pos12, local_vel12, g1, g2, options)
        }
        fn cast_shapes_nonlinear(
            &self,
            motion1: &NonlinearRigidMotion,
            g1: &dyn Shape,
            motion2: &NonlinearRigidMotion,
            g2: &dyn Shape,
            start_time: Real,
            end_time: Real,
            stop_at_penetration: bool,
        ) -> Result<Option<ShapeCastHit>, Unsupported> {
            DefaultQueryDispatcher.cast_shapes_nonlinear(
                motion1,
                g1,
                motion2,
                g2,
                start_time,
                end_time,
                stop_at_penetration,
            )
        }
    }

    impl PersistentQueryDispatcher<ContactManifoldData, ContactData> for Balls {
        fn contact_manifolds(
            &self,
            pos12: &Pose,
            _: &dyn Shape,
            _: &dyn Shape,
            prediction: Real,
            manifolds: &mut Vec<ContactManifold>,
            workspace: &mut Option<ContactManifoldsWorkspace>,
        ) -> Result<(), Unsupported> {
            self.queries.fetch_add(1, Relaxed);
            let ball = Ball::new(Real::from_bits(self.radius.load(Relaxed)));
            DefaultQueryDispatcher
                .contact_manifolds(pos12, &ball, &ball, prediction, manifolds, workspace)
        }

        fn contact_manifold_convex_convex(
            &self,
            pos12: &Pose,
            a: &dyn Shape,
            b: &dyn Shape,
            n1: Option<&dyn NormalConstraints>,
            n2: Option<&dyn NormalConstraints>,
            prediction: Real,
            manifold: &mut ContactManifold,
        ) -> Result<(), Unsupported> {
            DefaultQueryDispatcher
                .contact_manifold_convex_convex(pos12, a, b, n1, n2, prediction, manifold)
        }
    }

    struct Resize {
        radius: Arc<AtomicU32>,
        edit: bool,
        calls: Cell<usize>,
    }
    impl PhysicsHooks for Resize {
        fn scene_geometry_revision(&self) -> u64 {
            self.radius.load(Relaxed).into()
        }

        fn modify_solver_contacts(&self, ctx: &mut ContactModificationContext) {
            let calls = self.calls.get();
            let expected = if self.edit && calls > 0 { -0.25 } else { -0.5 };
            assert_eq!(ctx.rigid().unwrap().solver_contacts[0].dist, expected);
            if self.edit && calls == 0 {
                self.radius.store(0.875_f32.to_bits(), Relaxed);
            }
            self.calls.set(calls + 1);
        }
    }

    for edit in [false, true] {
        let radius = Arc::new(AtomicU32::new(1.0_f32.to_bits()));
        let queries = Arc::new(AtomicUsize::new(0));
        let hooks = Resize {
            radius: radius.clone(),
            edit,
            calls: Cell::new(0),
        };
        let mut world = PhysicsWorld::new();
        world.narrow_phase = NarrowPhase::with_query_dispatcher(Balls {
            radius,
            queries: queries.clone(),
        });
        let pairs = 72;
        for i in 0..pairs {
            let origin = Vector::X * (i * 8) as Real;
            world.insert(
                RigidBodyBuilder::fixed().translation(origin),
                ColliderBuilder::ball(1.0),
            );
            world.insert(
                RigidBodyBuilder::dynamic().translation(origin + Vector::X * 1.5),
                ColliderBuilder::ball(1.0).active_hooks(ActiveHooks::MODIFY_SOLVER_CONTACTS),
            );
        }
        world.step_with_events(&hooks, &());
        assert_eq!(hooks.calls.get(), pairs);
        let repeats = if edit && cfg!(feature = "parallel") {
            pairs - 1
        } else {
            0
        };
        assert_eq!(queries.load(Relaxed), pairs + repeats);
    }
}
