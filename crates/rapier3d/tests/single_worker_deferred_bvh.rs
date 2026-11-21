//! A scene with frequent leaf updates must complete on a one-worker dedicated pool.
// The pool API this drives is compiled out by `unsync-callbacks`.
#![cfg(all(feature = "parallel", not(feature = "unsync-callbacks")))]

use rapier3d::prelude::*;
use std::sync::mpsc;
use std::time::Duration;

/// The scene below runs in milliseconds when healthy; a deadlocked step never returns,
/// so this only has to separate "running" from "wedged".
const TIMEOUT: Duration = Duration::from_secs(60);
const STEPS: usize = 120;

/// Falling balls over a ground: every body moves every step, so leaf updates accrue
/// the optimizer debt that makes `update` defer a pass.
fn scene() -> PhysicsWorld {
    let mut world = PhysicsWorld::new();
    world.insert(
        RigidBodyBuilder::fixed().translation(Vector::new(0.0, -1.0, 0.0)),
        ColliderBuilder::cuboid(100.0, 1.0, 100.0),
    );

    let n = 12i32;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                world.insert(
                    RigidBodyBuilder::dynamic()
                        .translation(Vector::new(
                            i as f32 * 1.5 - 9.0,
                            j as f32 * 1.5 + 1.0,
                            k as f32 * 1.5 - 9.0,
                        ))
                        .can_sleep(false),
                    ColliderBuilder::ball(0.5),
                );
            }
        }
    }
    world
}

/// Steps against a one-worker dedicated pool and requires the run to finish.
///
/// The stepping runs on a spawned thread so a regression fails the test instead of
/// hanging the harness forever.
#[test]
fn single_worker_pool_steps_to_completion() {
    let (tx, rx) = mpsc::channel();

    std::thread::spawn(move || {
        let mut world = scene();
        world
            .configure_thread_pool(1)
            .expect("failed to build the single-worker pool");

        for _ in 0..STEPS {
            world.step();
        }
        let _ = tx.send(());
    });

    match rx.recv_timeout(TIMEOUT) {
        Ok(()) => {}
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("scene did not complete within {TIMEOUT:?}"),
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("stepping thread died"),
    }
}
