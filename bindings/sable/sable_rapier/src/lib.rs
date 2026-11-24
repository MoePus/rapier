// Formal source pin: formal/RapierVerify/SparseVoxelIndex.lean sha256:8e565e690aac57fce11410f4bf3d559e9ede4c1d598d36fe8ba7e3d57f48cf78
#[cfg(test)]
mod tests;

pub mod algo;
mod boxes;
mod buoyancy;
mod collider;
mod config;
mod contraptions;
mod dispatcher;
mod event_handler;
mod groups;
mod hooks;
mod joints;
mod rope;
mod scene;
pub mod sparse;
mod voxel_collider;

use dashmap::DashMap;
use jni::JNIEnv;
use jni::objects::{JClass, JDoubleArray, JIntArray};
use jni::sys::{JNI_FALSE, JNI_TRUE, jboolean, jdouble, jint, jlong};
use rapier3d::glamx::{DVec3, Quat};
use std::io::ErrorKind::BrokenPipe;
use std::io::{self, Write};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, LazyLock, OnceLock, RwLock};

use fern::colors::{Color, ColoredLevelConfig};
use log::info;

use crate::buoyancy::compute_buoyancy;
use crate::collider::{LevelCollider, update_collider_aabb};
use crate::dispatcher::SableDispatcher;
use crate::event_handler::SableEventHandler;
use crate::glamx::IVec3;
use crate::groups::LEVEL_GROUP;
use crate::scene::{ChunkMap, ManifoldBlocks, SableSceneData, SimulationSceneData};
use crate::voxel_collider::VoxelColliderMap;
pub use hooks::SablePhysicsHooks;
use marten::Real;
use marten::level::{ALL_VOXEL_PHYSICS_STATES, BlockState, ChunkSection, VoxelPhysicsState};
use rapier3d::parry::query::{DefaultQueryDispatcher, QueryDispatcher};
use rapier3d::prelude::*;
use scene::{LevelColliderID, PhysicsScene, ReportedCollisionBuffer};
use sparse::{BlockRange, SectionIndex, SectionMask};

#[derive(Debug)]
pub struct ActiveLevelColliderInfo {
    pub collider: ColliderHandle,
    pub static_mount: Option<RigidBodyHandle>,
    pub fake_velocities: Option<RigidBodyVelocity<Real>>,
    pub local_bounds: Option<(IVec3, IVec3)>,
    pub center_of_mass: Option<DVec3>,
    pub surface: SectionIndex,
    pub chunk_map: ChunkMap,
    pub private_chunks: bool,
}

impl ActiveLevelColliderInfo {
    /// Creates a new handle for a sable object with rigidbody and collider handles
    #[must_use]
    pub fn new(collider: ColliderHandle) -> Self {
        Self {
            collider,
            static_mount: None,
            fake_velocities: None,
            chunk_map: ChunkMap::default(),
            private_chunks: false,
            local_bounds: None,
            center_of_mass: None,
            surface: SectionIndex::default(),
        }
    }

    /// Sets the local bounds for the object
    pub fn set_local_bounds(&mut self, min: IVec3, max: IVec3, collider_map: &VoxelColliderMap) {
        self.local_bounds = Some((min, max));
        let mut surface = SectionIndex::default();
        let range = BlockRange::new(min, max);
        self.chunk_map.occupied.sections(
            |a, b| range.meets(a, b),
            |origin, occupied| {
                let key = origin >> 4;
                let chunk = &self.chunk_map.blocks[&key];
                let mut mask = SectionMask::default();
                let axes = std::array::from_fn(|i| range.axis_mask(i, origin[i]));
                let mut any = false;
                occupied.query(IVec3::ZERO, axes, &mut |p| {
                    if has_surface(chunk.get_block(p.x, p.y, p.z), collider_map) {
                        mask.set(p, true);
                        any = true;
                    }
                    false
                });
                if any {
                    surface.edit(key, |m| *m = mask);
                }
                false
            },
        );
        self.surface = surface;
    }

    fn upload(
        &mut self,
        key: IVec3,
        ints: [i32; 4096],
        colliders: &VoxelColliderMap,
        materials: &mut std::collections::HashSet<u32>,
    ) {
        let (chunk, mask) = if let Some((min, max)) = self.local_bounds {
            let mut solid = SectionMask::default();
            let page = uploaded_section(ints, materials, |p, state| {
                if has_surface(state, colliders) {
                    solid.set(p, true);
                }
            });
            replace_surface(&mut self.surface, key << 4, solid, min, max);
            page
        } else {
            uploaded_section(ints, materials, |_, _| {})
        };
        self.chunk_map.insert(key, chunk, mask);
    }

    fn tree_height(&self) -> u32 {
        let (min, max) = self.local_bounds.unwrap();
        let extent = block_extent(min, max).into_iter().max().unwrap() as u64;
        (extent + 1).next_power_of_two().ilog2()
    }

    fn set_surface(&mut self, p: IVec3, value: bool) {
        if self.contains(p) {
            self.surface.edit(p >> 4, |m| m.set(p, value));
        }
    }

    fn contains(&self, p: IVec3) -> bool {
        self.local_bounds
            .is_some_and(|(lo, hi)| lo.cmple(p).all() && hi.cmpge(p).all())
    }
}

/// Global physics engine state shared across all scenes.
pub struct PhysicsState {
    /// The integration parameters, updated every time-step
    integration_parameters: IntegrationParameters,

    /// An array of i32 IDs -> block collider entries
    voxel_collider_map: VoxelColliderMap,
}

/// A collision to report to the Java side.
#[derive(Debug)]
pub struct ReportedCollision {
    body_a: Option<i32>,
    body_b: Option<i32>,
    local_point_a: DVec3,
    local_point_b: DVec3,
    local_normal_a: DVec3,
    local_normal_b: DVec3,
    force_amount: f64,
}

pub static PHYSICS_STATE: OnceLock<RwLock<PhysicsState>> = OnceLock::new();

static SCENES: LazyLock<DashMap<jlong, Arc<PhysicsScene>>> = LazyLock::new(DashMap::new);
static NEXT_SCENE: AtomicI64 = AtomicI64::new(1);

fn finite(values: &[f64]) -> bool { values.iter().all(|&v| (v as Real).is_finite()) }

fn direction(values: &[f64]) -> bool {
    let norm: Real = values.iter().map(|&v| (v as Real).powi(2)).sum();
    norm > 0. && norm.is_finite()
}

fn read_doubles<const N: usize>(env: &JNIEnv, array: &JDoubleArray) -> Option<[jdouble; N]> {
    if array.is_null() || env.get_array_length(array).ok()? < N as i32 {
        return None;
    }
    let mut values = [0.0; N];
    env.get_double_array_region(array, 0, &mut values).ok()?;
    values.iter().all(|&v| (v as Real).is_finite()).then_some(values)
}

fn unpack_pose(p: [f64; 7]) -> Option<Pose> {
    direction(&p[3..]).then(|| {
        Pose::from_parts(
            Vec3::new(p[0] as Real, p[1] as Real, p[2] as Real),
            Quat::from_xyzw(p[3] as Real, p[4] as Real, p[5] as Real, p[6] as Real).normalize(),
        )
    })
}

fn double_array<'a>(env: &JNIEnv<'a>, values: &[f64]) -> Option<JDoubleArray<'a>> {
    let array = env.new_double_array(values.len() as jint).ok()?;
    env.set_double_array_region(&array, 0, values).ok()?;
    Some(array)
}

fn id_in_use(sim: &SimulationSceneData, sable: &SableSceneData, id: jint) -> bool {
    sim.rigid_bodies.contains_key(&(id as usize))
        || sable.level_colliders.contains_key(&(id as usize))
}

fn read_section(env: &JNIEnv, array: &JIntArray) -> Option<[jint; 4096]> {
    if array.is_null() || env.get_array_length(array).ok()? < 4096 {
        return None;
    }
    let mut values = [0; 4096];
    env.get_int_array_region(array, 0, &mut values).ok()?;
    Some(values)
}

fn lookup_scene(handle: jlong) -> Option<Arc<PhysicsScene>> {
    let scene = voxel_scene(handle)?;
    (!scene.in_contact_callback()).then_some(scene)
}

impl PhysicsScene {
    fn in_contact_callback(&self) -> bool {
        let key = Arc::as_ptr(&self.sable_data) as usize;
        hooks::JAVA_CONTACT.with_borrow(|scenes| scenes.contains(&key))
    }

    pub(crate) fn record_voxel_edit(&self, region: DirtyRegion) {
        let rev = self.voxel_revision.fetch_add(1, Ordering::Release) + 1;
        if self.in_contact_callback()
            && let Ok(mut edits) = self.callback_edits.lock()
        {
            edits.push((rev, region));
        }
    }

    fn is_poisoned(&self) -> bool {
        if self.sim_data.is_poisoned()
            || self.sable_data.is_poisoned()
            || self.published.is_poisoned()
        {
            self.poisoned.store(true, Ordering::Release);
        }
        self.poisoned.load(Ordering::Acquire)
    }
}

fn registered_scene(handle: jlong) -> Option<Arc<PhysicsScene>> {
    SCENES.get(&handle).map(|entry| Arc::clone(entry.value()))
}

fn voxel_scene(handle: jlong) -> Option<Arc<PhysicsScene>> {
    registered_scene(handle).filter(|s| !s.is_poisoned())
}

fn stepping_scene(env: &mut JNIEnv, handle: jlong) -> Option<Arc<PhysicsScene>> {
    let scene = registered_scene(handle)?;
    if scene.is_poisoned() {
        let _ = env.throw_new(
            "java/lang/IllegalStateException",
            "Rapier scene is poisoned",
        );
        return None;
    }
    (!scene.in_contact_callback()).then_some(scene)
}

#[inline(always)]
fn get_physics_state() -> Option<std::sync::RwLockReadGuard<'static, PhysicsState>> {
    PHYSICS_STATE.get()?.read().ok()
}

fn get_physics_state_mut() -> Option<std::sync::RwLockWriteGuard<'static, PhysicsState>> {
    PHYSICS_STATE.get()?.write().ok()
}

fn body_mut<'a>(sim: &'a mut SimulationSceneData, id: jint) -> Option<&'a mut RigidBody> {
    sim.rigid_body_set
        .get_mut(*sim.rigid_bodies.get(&(id as LevelColliderID))?)
}

fn body<'a>(sim: &'a SimulationSceneData, id: jint) -> Option<&'a RigidBody> {
    sim.rigid_body_set
        .get(*sim.rigid_bodies.get(&(id as LevelColliderID))?)
}

fn body_state(body: &RigidBody) -> [f64; 13] {
    if !body.is_enabled() {
        return [f64::NAN; 13];
    }
    let p = body.translation();
    let q = body.rotation();
    let v = body.linvel();
    let w = body.angvel();
    [
        p.x, p.y, p.z, q.x, q.y, q.z, q.w, v.x, v.y, v.z, w.x, w.y, w.z,
    ]
    .map(f64::from)
}

fn with_body_states<T>(
    scene: &PhysicsScene,
    read: impl FnOnce(&dyn Fn(jint) -> Option<[f64; 13]>) -> T,
) -> Option<T> {
    if scene.is_poisoned() {
        return None;
    }
    match scene.sim_data.try_read() {
        Ok(sim) => Some(read(&|id| body(&sim, id).map(body_state))),
        Err(std::sync::TryLockError::WouldBlock) => {
            let table = scene.published.read().ok();
            Some(read(&|id| table.as_ref()?.get(&id).copied()))
        }
        Err(std::sync::TryLockError::Poisoned(_)) => {
            scene.poisoned.store(true, Ordering::Release);
            None
        }
    }
}

fn lookup_state(scene: &PhysicsScene, id: jint) -> Option<[f64; 13]> {
    with_body_states(scene, |get| get(id)).unwrap_or(Some([f64::NAN; 13]))
}

fn read_states(scene: &PhysicsScene, ids: &[jint], rows: &mut [f64]) -> jint {
    let mut fill = |get: &dyn Fn(jint) -> Option<[f64; 13]>| {
        let mut valid = 0;
        for (&id, row) in ids.iter().zip(rows.chunks_exact_mut(13)) {
            if let Some(state) = get(id).filter(|s| s.iter().all(|x| x.is_finite())) {
                row.copy_from_slice(&state);
                valid += 1;
            } else {
                row.fill(0.0);
                row[0] = f64::NAN;
            }
        }
        valid
    };
    with_body_states(scene, &mut fill).unwrap_or_else(|| fill(&|_| None))
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_readBodyStatesBatch(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    ids: JIntArray,
    count: jint,
    out: JDoubleArray,
) -> jint {
    let Some(len) = count.checked_mul(13) else {
        return 0;
    };
    if count < 0
        || ids.is_null()
        || out.is_null()
        || !matches!(env.get_array_length(&ids), Ok(n) if n >= count)
        || !matches!(env.get_array_length(&out), Ok(n) if n >= len)
    {
        return 0;
    }
    let Some(scene) = registered_scene(handle) else {
        return 0;
    };
    let mut keys = vec![0; count as usize];
    if env.get_int_array_region(&ids, 0, &mut keys).is_err() {
        return 0;
    }
    let mut rows = vec![0.; len as usize];
    let valid = read_states(&scene, &keys, &mut rows);
    if env.set_double_array_region(&out, 0, &rows).is_ok() {
        valid
    } else {
        0
    }
}

struct LogWriter;

impl Write for LogWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let mut stdout = io::stdout().lock();
        match stdout.write(buf) {
            Err(error) => {
                if error.kind() == BrokenPipe {
                    Ok(buf.len())
                } else {
                    Err(error)
                }
            }
            other => other,
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        let mut stdout = io::stdout().lock();

        match stdout.flush() {
            Err(error) => {
                if error.kind() == BrokenPipe {
                    Ok(())
                } else {
                    Err(error)
                }
            }
            other => other,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_initialize<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    x: jdouble,
    y: jdouble,
    z: jdouble,
    universal_drag: jdouble,
) -> jlong {
    if !crate::finite(&[x, y, z, universal_drag]) {return 0;}

    let Ok(vm) = env.get_java_vm() else { return 0 };
    PHYSICS_STATE.get_or_init(|| {
        let colors = ColoredLevelConfig::new()
            .info(Color::Green)
            .error(Color::Red)
            .debug(Color::Blue);

        let _ = fern::Dispatch::new()
            .format(move |out, message, record| {
                out.finish(format_args!(
                    "[{}] [{}] ({}) {}",
                    humantime::format_rfc3339(std::time::SystemTime::now()),
                    colors.color(record.level()),
                    record.target(),
                    message
                ))
            })
            .level(log::LevelFilter::Info)
            .level_for("jni", log::LevelFilter::Error)
            .chain(fern::Output::writer(Box::new(LogWriter), "\n"))
            .apply();

        let softness = SpringCoefficients::new(30.0, 5.0);
        RwLock::new(PhysicsState {
            integration_parameters: IntegrationParameters {
                dt: 1.0 / 20.0,

                max_ccd_substeps: 3,
                normalized_prediction_distance: 0.005,

                static_contact_softness: softness,
                contact_softness: softness,

                normalized_max_corrective_velocity: 50.0,
                normalized_allowed_linear_error: 0.0025,

                // Each manifold carries the block pair used by the contact callback.
                contact_clustering: false,
                contact_recycling: false,
                normalized_max_linear_velocity: Real::MAX,
                friction_in_bias_pass: true,
                ..IntegrationParameters::default()
            },
            voxel_collider_map: VoxelColliderMap::new(),
        })
    });

    let sable_data = Arc::new(RwLock::new(SableSceneData::default()));
    let ground = RigidBodyBuilder::fixed();

    let collider = ColliderBuilder::new(SharedShape::new(LevelCollider::new(None, &sable_data)))
        .collision_groups(LEVEL_GROUP)
        .build();

    let manifold_blocks = Arc::new(ManifoldBlocks::default());
    let reported_collisions = Arc::new(ReportedCollisionBuffer::new(Vec::with_capacity(16)));

    let dispatcher = SableDispatcher {
        sable_data: Arc::clone(&sable_data),
        manifold_blocks: Arc::clone(&manifold_blocks),
    };

    let mut rigid_body_set = RigidBodySet::new();
    let ground_handle = rigid_body_set.insert(ground);
    let mut collider_set = ColliderSet::new();
    collider_set.insert(collider);
    let scene = Arc::new_cyclic(|weak| PhysicsScene {
        voxel_revision: Default::default(),
        callback_edits: Default::default(),
        poisoned: Default::default(),
        published: Default::default(),
        sim_data: RwLock::new(SimulationSceneData {
            rigid_bodies: Default::default(),
            pipeline: PhysicsPipeline::new(),
            rigid_body_set,
            collider_set,
            island_manager: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::with_query_dispatcher(
                dispatcher.chain(DefaultQueryDispatcher),
            ),
            impulse_joint_set: ImpulseJointSet::new(),
            multibody_joint_set: MultibodyJointSet::new(),
            soft_body_set: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
            physics_hooks: SablePhysicsHooks {
                scene: weak.clone(),
                sable_data: Arc::clone(&sable_data),
                manifold_blocks: Arc::clone(&manifold_blocks),
                vm,
            },
            event_handler: SableEventHandler {
                reported_collisions: Arc::clone(&reported_collisions),
            },
        }),
        sable_data,
        ground_handle,
        reported_collisions,
        gravity: Vec3::new(x as Real, y as Real, z as Real),
        universal_drag: universal_drag as Real,
        manifold_blocks,
    });

    info!("Rapier scene initialized");
    let handle = NEXT_SCENE.fetch_add(1, Ordering::Relaxed);
    SCENES.insert(handle, scene);
    handle
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_dispose<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) {
    SCENES.remove(&handle);
}

/// Extracts a message from a caught panic payload
fn panic_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

/// Catches a panic and throws a JVM RuntimeException with the panic message
fn throw_on_panic(
    env: &mut JNIEnv,
    handle: jlong,
    result: Result<(), Box<dyn std::any::Any + Send>>,
) {
    if result.is_err()
        && let Some(scene) = SCENES.get(&handle)
    {
        scene.poisoned.store(true, Ordering::Release);
    }
    if let Err(payload) = result
        && matches!(env.exception_check(), Ok(false))
    {
        let msg = format!("Rapier native panic: {}", panic_message(&payload));
        let _ = env.throw_new("java/lang/RuntimeException", &msg);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_tick<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    _time_step: jdouble,
) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(scene) = stepping_scene(&mut env, handle) else {
            return;
        };
        let Ok(mut sim) = scene.sim_data.write() else {
            return;
        };

        {
            let Ok(mut sable) = scene.sable_data.write() else {
                return;
            };
            rope::sync_attachments(&mut sable, &mut sim.impulse_joint_set);
            joints::sync_joints(&mut sable, &mut sim.impulse_joint_set);
        }
        compute_buoyancy(&scene, &mut sim);
    }));

    throw_on_panic(&mut env, handle, result);
}

pub(crate) fn wake_edited_colliders(
    sim: &mut SimulationSceneData,
    data: &mut SableSceneData,
    margin: Real,
) {
    if data.dirty.is_empty() {
        return;
    }
    let mut affected = std::collections::HashSet::new();
    let mut worlds = Vec::with_capacity(data.dirty.len());
    let mut union_mins = Vec3::splat(Real::INFINITY);
    let mut union_maxs = Vec3::splat(Real::NEG_INFINITY);
    for (owner, lo, hi) in data.dirty.drain(..) {
        let world = if let Some(id) = owner {
            let Some(b) = data.level_colliders.get(&id) else {
                continue;
            };
            let Some(com) = b.center_of_mass else {
                continue;
            };
            let co = &sim.collider_set[b.collider];
            affected.insert(b.collider);
            collider::compute_local_aabb_from_bounds(lo, hi, com).transform_by(co.position())
        } else {
            collider::compute_local_aabb_from_bounds(lo, hi, DVec3::ZERO)
        };
        let world = Aabb::new(world.mins - margin, world.maxs + margin);
        union_mins = union_mins.min(world.mins);
        union_maxs = union_maxs.max(world.maxs);
        worlds.push(world);
    }
    if !worlds.is_empty() {
        let union = Aabb::new(union_mins, union_maxs);
        for (handle, co) in sim.collider_set.iter_enabled() {
            if co
                .parent()
                .and_then(|p| sim.rigid_body_set.get(p))
                .is_some_and(|rb| !rb.is_fixed())
            {
                let aabb = co.compute_aabb();
                if aabb.intersects(&union) && worlds.iter().any(|w| aabb.intersects(w)) {
                    affected.insert(handle);
                }
            }
        }
    }
    for handle in affected {
        let parent = sim.collider_set[handle].parent();
        if let Some(parent) = parent
            && sim.rigid_body_set.get(parent).is_some_and(|rb| rb.is_dynamic())
        {
            sim.rigid_body_set[parent].wake_up(true);
            sim.island_manager
                .wake_up(&mut sim.rigid_body_set, parent, true);
        } else {
            let co = &mut sim.collider_set[handle];
            co.set_position(*co.position());
        }
    }
}

/// Steps physics
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_step<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    time_step: jdouble,
) {
    if !crate::finite(&[time_step]) || time_step <= 0. {
        return;
    }

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(scene) = stepping_scene(&mut env, handle) else {
            return;
        };
        let Ok(mut sim) = scene.sim_data.write() else {
            return;
        };
        let Some(mut params) = get_physics_state().map(|s| s.integration_parameters) else {
            return;
        };
        params.dt = time_step as Real;
        let gravity = scene.gravity;

        let sim = &mut *sim;
        {
            let Ok(mut sable) = scene.sable_data.write() else {
                return;
            };
            wake_edited_colliders(sim, &mut sable, params.prediction_distance());
            rope::sync_attachments(&mut sable, &mut sim.impulse_joint_set);
            joints::sync_joints(&mut sable, &mut sim.impulse_joint_set);
        }
        if let Ok(mut edits) = scene.callback_edits.lock() {
            edits.clear();
        }
        scene.manifold_blocks.pairs.clear();
        scene.manifold_blocks.next.store(0, Ordering::Relaxed);

        sim.pipeline.step(
            gravity,
            &params,
            &mut sim.island_manager,
            &mut sim.broad_phase,
            &mut sim.narrow_phase,
            &mut sim.rigid_body_set,
            &mut sim.collider_set,
            &mut sim.impulse_joint_set,
            &mut sim.multibody_joint_set,
            &mut sim.soft_body_set,
            &mut sim.ccd_solver,
            &sim.physics_hooks,
            &sim.event_handler,
        );
        let Ok(mut published) = scene.published.write() else {
            return;
        };
        published.clear();
        for (&id, &handle) in &sim.rigid_bodies {
            published.insert(id as jint, body_state(&sim.rigid_body_set[handle]));
        }
    }));

    throw_on_panic(&mut env, handle, result);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_getPose<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
    store: JDoubleArray<'local>,
) {
    if store.is_null() || !matches!(env.get_array_length(&store), Ok(n) if n >= 7) {
        return;
    }
    let Some(scene) = registered_scene(handle) else {
        return;
    };
    if let Some(row) = lookup_state(&scene, id) {
        let _ = env.set_double_array_region(&store, 0, &row[..7]);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setCenterOfMass<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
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
    let Some(info) = sable_data.level_colliders.get_mut(&(id as LevelColliderID)) else {
        return;
    };
    if !sim_data.collider_set.contains(info.collider) {
        return;
    }
    info.center_of_mass = Some(DVec3::new(x, y, z));

    update_collider_aabb(&mut sim_data, info);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setLocalBounds<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
    min_x: jint,
    min_y: jint,
    min_z: jint,
    max_x: jint,
    max_y: jint,
    max_z: jint,
) {
    if min_x > max_x || min_y > max_y || min_z > max_z {
        return;
    }
    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sim_data) = scene.sim_data.write() else {
        return;
    };
    let Some(physics_state) = get_physics_state() else {
        return;
    };
    let collider_map = &physics_state.voxel_collider_map;
    let Ok(mut sable_data) = scene.sable_data.write() else {
        return;
    };
    let SableSceneData {
        level_colliders,
        section_owners,
        unclaimed,
        unclaimed_keys,
        dirty,
        ..
    } = &mut *sable_data;
    let id = id as LevelColliderID;
    let Some(info) = level_colliders.get_mut(&id) else {
        return;
    };
    let min = IVec3::new(min_x, min_y, min_z);
    let max = IVec3::new(max_x, max_y, max_z);
    let changed = info.local_bounds != Some((min, max));
    if changed && !info.private_chunks {
        let sections = BlockRange::new(min >> 4, max >> 4);
        let released: Vec<_> = info
            .chunk_map
            .blocks
            .keys()
            .copied()
            .filter(|&k| !sections.meets(k, k))
            .collect();
        for key in released {
            let (chunk, mask) = info.chunk_map.remove(key).unwrap();
            unclaimed.insert(key, chunk, mask);
            unclaimed_keys.edit(key, |m| m.set(IVec3::ZERO, true));
            section_owners.remove(&key);
        }
    }
    if changed {
        info.set_local_bounds(min, max, collider_map);
    }
    if !info.private_chunks {
        let mut claimed = Vec::new();
        let bounds = BlockRange::new(min & IVec3::splat(!15), max);
        unclaimed_keys.sections(
            |a, b| bounds.meets(a, b),
            |p, _| {
                claimed.push(p >> 4);
                false
            },
        );
        let clip = BlockRange::new(min, max);
        for key in claimed {
            let (chunk, mask) = unclaimed.remove(key).unwrap();
            let origin: IVec3 = key << 4;
            info.surface.edit(key, |surface| {
                mask.query(
                    IVec3::ZERO,
                    std::array::from_fn(|i| clip.axis_mask(i, origin[i])),
                    &mut |q| {
                        surface.set(q, has_surface(chunk.get_block(q.x, q.y, q.z), collider_map));
                        false
                    },
                );
            });
            info.chunk_map.insert(key, chunk, mask);
            unclaimed_keys.edit(key, |m| m.set(IVec3::ZERO, false));
            section_owners.insert(key, id);
            mark_dirty(dirty, (Some(id), origin, origin | IVec3::splat(15)));
        }
    }
    update_collider_aabb(&mut sim_data, info);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_createSubLevel<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
    pose: JDoubleArray<'local>,
) {
    let Some(pose_arr) = crate::read_doubles::<7>(&env, &pose) else {
        return;
    };

    let Some(pose) = crate::unpack_pose(pose_arr) else {
        return;
    };

    let mut rigid_body = RigidBodyBuilder::dynamic()
        .translation(pose.translation)
        .build();
    rigid_body.set_rotation(pose.rotation, false);
    let activation_params = rigid_body.activation_mut();
    activation_params.time_until_sleep = 2.0;
    activation_params.angular_threshold = 0.15;
    activation_params.normalized_linear_threshold = 0.15;

    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sim_data) = scene.sim_data.write() else {
        return;
    };
    rigid_body.set_linear_damping(scene.universal_drag);
    rigid_body.set_angular_damping(scene.universal_drag);
    rigid_body.enable_gyroscopic_forces(true);

    let Ok(mut sable_data) = scene.sable_data.write() else {
        return;
    };

    let sim_data = &mut *sim_data;

    if crate::id_in_use(sim_data, &sable_data, id) {
        return;
    }
    let handle = sim_data.rigid_body_set.insert(rigid_body);

    // make a level collider
    let collider = ColliderBuilder::new(SharedShape::new(LevelCollider::new(
        Some(id as LevelColliderID),
        &scene.sable_data,
    )))
    .friction(0.525)
    .enabled(false)
    .active_events(ActiveEvents::CONTACT_FORCE_EVENTS)
    .active_hooks(ActiveHooks::MODIFY_SOLVER_CONTACTS)
    .density(0.0)
    .collision_groups(LEVEL_GROUP)
    .build();

    let collider_handle =
        sim_data
            .collider_set
            .insert_with_parent(collider, handle, &mut sim_data.rigid_body_set);

    sable_data.level_colliders.insert(
        id as LevelColliderID,
        ActiveLevelColliderInfo::new(collider_handle),
    );

    sim_data.rigid_bodies.insert(id as LevelColliderID, handle);
    if let Ok(mut published) = scene.published.write() {
        published.insert(id, body_state(&sim_data.rigid_body_set[handle]));
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_removeSubLevel<
    'local,
>(
    mut _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
) {
    remove_body(handle, id, true);
}

fn remove_body(handle: jlong, id: jint, level: bool) {
    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sim) = scene.sim_data.write() else {
        return;
    };
    let Ok(mut sable) = scene.sable_data.write() else {
        return;
    };
    let id = id as LevelColliderID;
    let Some(&body) = sim.rigid_bodies.get(&id) else {
        return;
    };
    if sable.level_colliders.contains_key(&id) != level {
        return;
    }
    let sim = &mut *sim;
    let attached: Vec<_> = sim.rigid_body_set[body]
        .colliders()
        .iter()
        .filter_map(|&c| sim.collider_set[c].shape().as_shape::<LevelCollider>()?.id)
        .collect();
    sim.rigid_body_set
        .remove(
            body,
            &mut sim.island_manager,
            &mut sim.collider_set,
            &mut sim.impulse_joint_set,
            &mut sim.multibody_joint_set,
            &mut sim.soft_body_set,
            true,
        )
        .expect("registered rigid body");
    sim.rigid_bodies.remove(&id);
    if let Ok(mut published) = scene.published.write() {
        published.remove(&(id as jint));
    }
    sable.joint_set.retire_body(id);
    for id in attached {
        let info = sable.level_colliders.remove(&id).unwrap();
        if !info.private_chunks {
            for key in info.chunk_map.blocks.keys() {
                sable.section_owners.remove(key);
            }
        }
    }
}

fn block_extent(min: IVec3, max: IVec3) -> [i64; 3] {
    std::array::from_fn(|i| i64::from(max[i]) - i64::from(min[i]))
}

fn replace_surface(
    index: &mut SectionIndex,
    origin: IVec3,
    mask: SectionMask,
    min: IVec3,
    max: IVec3,
) {
    index.edit(origin >> 4, |m| {
        if origin.cmpge(min).all() && (origin | IVec3::splat(15)).cmple(max).all() {
            *m = mask;
        } else {
            *m = SectionMask::default();
            let range = BlockRange::new(min, max);
            let axes = std::array::from_fn(|i| range.axis_mask(i, origin[i]));
            mask.query(origin, axes, &mut |p| {
                m.set(p, true);
                false
            });
        }
    });
}

fn has_surface((id, state): BlockState, colliders: &VoxelColliderMap) -> bool {
    id != 0
        && !matches!(
            state,
            VoxelPhysicsState::Interior | VoxelPhysicsState::Empty
        )
        && !colliders.voxel_colliders[id as usize - 1].is_fluid
        && !colliders.voxel_colliders[id as usize - 1]
            .collision_boxes
            .is_empty()
}

fn has_liquid((id, _): BlockState, colliders: &VoxelColliderMap) -> bool {
    id != 0 && {
        let m = &colliders.voxel_colliders[id as usize - 1];
        m.is_fluid && m.volume > 0. && !m.collision_boxes.is_empty()
    }
}

fn valid_section_key(key: IVec3) -> bool {
    ((key << 4i32) >> 4i32) == key
}

pub(crate) type DirtyRegion = (Option<LevelColliderID>, IVec3, IVec3);

fn mark_dirty(dirty: &mut Vec<DirtyRegion>, region: DirtyRegion) {
    if dirty.last() != Some(&region) {
        dirty.push(region);
    }
}

impl SableSceneData {
    fn unload(&mut self, key: IVec3) {
        let owner = self.section_owners.remove(&key);
        match owner {
            Some(id) => {
                let b = self.level_colliders.get_mut(&id).unwrap();
                b.chunk_map.remove(key);
                b.surface.edit(key, |m| *m = SectionMask::default());
            }
            None if self.unclaimed.remove(key).is_some() => {
                self.unclaimed_keys.edit(key, |m| m.set(IVec3::ZERO, false));
                return;
            }
            None => {
                if self.main_level_chunks.remove(key).is_none() {
                    return;
                }
                self.terrain.edit(key, |m| *m = SectionMask::default());
                self.liquid.edit(key, |m| *m = SectionMask::default());
            }
        }
        mark_dirty(
            &mut self.dirty,
            (owner, key << 4, (key << 4) | IVec3::splat(15)),
        );
    }
}

fn valid_block(block: i32, materials: &VoxelColliderMap) -> bool {
    (block as u16 as usize) < ALL_VOXEL_PHYSICS_STATES.len()
        && (block as u32 >> 16) as usize <= materials.voxel_colliders.len()
}

fn decode_block(block: i32) -> BlockState {
    (
        (block as u32) >> 16,
        ALL_VOXEL_PHYSICS_STATES[(block as u16) as usize],
    )
}

fn uploaded_section(
    ints: [i32; 4096],
    materials: &mut std::collections::HashSet<u32>,
    mut visit: impl FnMut(IVec3, BlockState),
) -> (ChunkSection, SectionMask) {
    let mut occupied = SectionMask::default();
    let chunk = ChunkSection::new(ints, |i, state| {
        let p = IVec3::new((i & 15) as i32, (i >> 8) as i32, ((i >> 4) & 15) as i32);
        occupied.set(p, true);
        materials.insert(state.0);
        visit(p, state);
    });
    (chunk, occupied)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addChunk<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    x: jint,
    y: jint,
    z: jint,
    data: JIntArray<'local>,
    global: jboolean,
    object_id: jint,
) {
    let Some(ints) = crate::read_section(&env, &data) else {
        return;
    };

    let Some(scene) = voxel_scene(handle) else {
        return;
    };
    let Some(physics) = get_physics_state() else {
        return;
    };
    let colliders = &physics.voxel_collider_map;
    if !ints.iter().all(|&b| valid_block(b, colliders)) {
        return;
    }
    let key = IVec3::new(x, y, z);
    if !valid_section_key(key) {
        return;
    }
    let Ok(mut data) = scene.sable_data.write() else {
        return;
    };
    let owner = if global != 0 {
        None
    } else if object_id >= 0 {
        let id = object_id as usize;
        if !data
            .level_colliders
            .get(&id)
            .is_some_and(|b| !b.private_chunks)
        {
            return;
        }
        Some(id)
    } else {
        data.section_owners.get(&key).copied().or_else(|| {
            data.level_colliders
                .iter()
                .filter_map(|(&id, b)| {
                    (!b.private_chunks
                        && b.local_bounds.is_some_and(|(lo, hi)| {
                            (lo >> 4i32).cmple(key).all() && (hi >> 4i32).cmpge(key).all()
                        }))
                    .then_some(id)
                })
                .min()
        })
    };
    data.unload(key);
    let data = &mut *data;
    if global != 0 {
        let mut solid = SectionMask::default();
        let mut liquid = SectionMask::default();
        let (chunk, mask) = uploaded_section(ints, &mut data.uploaded_materials, |p, state| {
            if has_surface(state, colliders) {
                solid.set(p, true);
            }
            if has_liquid(state, colliders) {
                liquid.set(p, true);
            }
        });
        data.main_level_chunks.insert(key, chunk, mask);
        data.terrain.edit(key, |m| *m = solid);
        data.liquid.edit(key, |m| *m = liquid);
    } else if let Some(id) = owner {
        let body = data.level_colliders.get_mut(&id).unwrap();
        body.upload(key, ints, colliders, &mut data.uploaded_materials);
        data.section_owners.insert(key, id);
    } else {
        let (chunk, mask) = uploaded_section(ints, &mut data.uploaded_materials, |_, _| {});
        data.unclaimed.insert(key, chunk, mask);
        data.unclaimed_keys.edit(key, |m| m.set(IVec3::ZERO, true));
    }
    if global != 0 || owner.is_some() {
        let bounds = (owner, key << 4, (key << 4) | IVec3::splat(15));
        mark_dirty(&mut data.dirty, bounds);
        scene.record_voxel_edit(bounds);
    } else {
        scene.voxel_revision.fetch_add(1, Ordering::Release);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_removeChunk<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    x: jint,
    y: jint,
    z: jint,
    global: jboolean,
) {
    remove_section(handle, IVec3::new(x, y, z), (global != 0).then_some(-1));
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_removeOwnedChunk(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    x: jint,
    y: jint,
    z: jint,
    owner_id: jint,
) {
    remove_section(handle, IVec3::new(x, y, z), Some(owner_id));
}

fn remove_section(handle: jlong, key: IVec3, owner: Option<jint>) {
    let Some(scene) = voxel_scene(handle) else {
        return;
    };
    let Ok(mut data) = scene.sable_data.write() else {
        return;
    };
    let matches = match owner {
        Some(-1) => data.main_level_chunks.blocks.contains_key(&key),
        Some(id) if id >= 0 => data.section_owners.get(&key) == Some(&(id as usize)),
        None => data.unclaimed.blocks.contains_key(&key),
        _ => false,
    };
    if matches {
        let removed_owner = (owner != Some(-1))
            .then(|| data.section_owners.get(&key).copied())
            .flatten();
        data.unload(key);
        if owner.is_some() {
            scene.record_voxel_edit((removed_owner, key << 4, (key << 4) | IVec3::splat(15)));
        } else {
            scene.voxel_revision.fetch_add(1, Ordering::Release);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_changeBlock<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    x: jint,
    y: jint,
    z: jint,
    block: jint,
) {
    let Some(scene) = voxel_scene(handle) else {
        return;
    };
    let Some(physics) = get_physics_state() else {
        return;
    };
    let colliders = &physics.voxel_collider_map;
    let Ok(mut data) = scene.sable_data.write() else {
        return;
    };
    let p = IVec3::new(x, y, z);
    if !valid_block(block, colliders) {
        return;
    }
    let state = decode_block(block);
    let key = p >> 4;
    let owner = data.section_owners.get(&key).copied();
    let visible = match owner {
        Some(id) => {
            let body = data.level_colliders.get_mut(&id).unwrap();
            body.chunk_map.change(p, state);
            body.set_surface(p, has_surface(state, colliders));
            true
        }
        None if data.unclaimed.change(p, state) => false,
        None => {
            if !data.main_level_chunks.change(p, state) {
                return;
            }
            data.terrain
                .edit(key, |m| m.set(p, has_surface(state, colliders)));
            data.liquid
                .edit(key, |m| m.set(p, has_liquid(state, colliders)));
            true
        }
    };
    if state.0 != 0 {
        data.uploaded_materials.insert(state.0);
    }
    if visible {
        mark_dirty(&mut data.dirty, (owner, p, p));
        scene.record_voxel_edit((owner, p, p));
    } else {
        scene.voxel_revision.fetch_add(1, Ordering::Release);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setMassProperties<
    'local,
>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
    mass: jdouble,
    center_of_mass: JDoubleArray<'local>,
    inertia: JDoubleArray<'local>,
) {
    if !crate::finite(&[mass]) {return;}

    let Some(_com) = crate::read_doubles::<3>(&env, &center_of_mass) else {
        return;
    };

    let Some(inertia_arr) = crate::read_doubles::<9>(&env, &inertia) else {
        return;
    };

    let inertia_tensor = Mat3::from_cols(
        Vec3::new(
            inertia_arr[0] as Real,
            inertia_arr[1] as Real,
            inertia_arr[2] as Real,
        ),
        Vec3::new(
            inertia_arr[3] as Real,
            inertia_arr[4] as Real,
            inertia_arr[5] as Real,
        ),
        Vec3::new(
            inertia_arr[6] as Real,
            inertia_arr[7] as Real,
            inertia_arr[8] as Real,
        ),
    );

    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sim_data) = scene.sim_data.write() else {
        return;
    };
    let Some(rb) = body_mut(&mut sim_data, id) else {
        return;
    };

    rb.set_additional_mass_properties(
        MassProperties::with_inertia_matrix(Vec3::ZERO, mass as Real, inertia_tensor.into()),
        true,
    );
}

fn modify_body(handle: jlong, id: jint, allow_sleeping: bool, edit: impl FnOnce(&mut RigidBody)) {
    let Some(scene) = lookup_scene(handle) else {
        return;
    };
    let Ok(mut sim_data) = scene.sim_data.write() else {
        return;
    };
    let Some(rb) = body_mut(&mut sim_data, id) else {
        return;
    };

    if !allow_sleeping && rb.is_sleeping() {
        return;
    }
    edit(rb);
    let snapshot = body_state(rb);
    if let Ok(mut published) = scene.published.write() {
        published.insert(id, snapshot);
    }
}

/// Teleports the object to the given position.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_teleportObject<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
    x: jdouble,
    y: jdouble,
    z: jdouble,
    i: jdouble,
    j: jdouble,
    k: jdouble,
    r: jdouble,
) {
    if !crate::finite(&[x, y, z]) || !crate::direction(&[i, j, k, r]) {
        return;
    }

    modify_body(handle, id, true, |rb| {
    let mut pose = *rb.position();
    pose.translation = Vec3::new(x as Real, y as Real, z as Real);
    pose.rotation = Quat::from_xyzw(i as Real, j as Real, k as Real, r as Real).normalize();
    rb.set_enabled(true);
    rb.set_position(pose, true);
    });
}

/// Wakes up an object.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_wakeUpObject<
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
    let Some(rb) = body_mut(&mut sim_data, id) else {
        return;
    };
    rb.wake_up(true);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addLinearAngularVelocities<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
    linear_x: jdouble,
    linear_y: jdouble,
    linear_z: jdouble,
    angular_x: jdouble,
    angular_y: jdouble,
    angular_z: jdouble,
    wake_up: jboolean,
) {
    if !crate::finite(&[linear_x, linear_y, linear_z, angular_x, angular_y, angular_z]) {return;}

    modify_body(handle, id, wake_up != 0, |rb| {
    rb.set_linvel(
        rb.linvel() + Vec3::new(linear_x as Real, linear_y as Real, linear_z as Real),
        wake_up > 0,
    );
    rb.set_angvel(
        rb.angvel() + Vec3::new(angular_x as Real, angular_y as Real, angular_z as Real),
        wake_up > 0,
    );
    });
}

/// Clears & queries all collisions
///
///
/// A collision is formatted as follows:
/// [body_a, body_b, force_amount, local_normal_a, local_normal_b, local_point_a, local_point_b]
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_clearCollisions<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> JDoubleArray<'local> {
    let Some(scene) = lookup_scene(handle) else {
        return JDoubleArray::default();
    };
    let Ok(mut reported) = scene.reported_collisions.lock() else {
        return JDoubleArray::default();
    };
    let mut arr = Vec::with_capacity(reported.len() * 15);
    for collision in reported.iter() {
        arr.extend([
            collision.body_a.map_or(-1., f64::from),
            collision.body_b.map_or(-1., f64::from),
            collision.force_amount,
        ]);
        for v in [
            collision.local_normal_a,
            collision.local_normal_b,
            collision.local_point_a,
            collision.local_point_b,
        ] {
            arr.extend(v.to_array());
        }
    }
    let Some(double_array) = double_array(&_env, &arr) else {
        return JDoubleArray::default();
    };
    reported.clear();
    double_array
}

/// Applies a force to a body
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_applyForce<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
    x: jdouble,
    y: jdouble,
    z: jdouble,
    fx: jdouble,
    fy: jdouble,
    fz: jdouble,
    wake_up: jboolean,
) {
    if !crate::finite(&[x, y, z, fx, fy, fz]) {return;}

    modify_body(handle, id, wake_up != 0, |rb| {
    let force: Vec3 = rb
        .rotation()
        .mul_vec3(Vec3::new(fx as Real, fy as Real, fz as Real));
    let arm = rb.rotation().mul_vec3(Vec3::new(x as Real, y as Real, z as Real));

    rb.apply_impulse(force, wake_up > 0);

    let torque_impulse = arm.cross(force);
    rb.apply_torque_impulse(torque_impulse, wake_up > 0);
    });
}

/// Applies a force and torque
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_applyForceAndTorque<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
    fx: jdouble,
    fy: jdouble,
    fz: jdouble,
    tx: jdouble,
    ty: jdouble,
    tz: jdouble,
    wake_up: jboolean,
) {
    if !crate::finite(&[fx, fy, fz, tx, ty, tz]) {return;}

    modify_body(handle, id, wake_up != 0, |rb| {
    let force: Vec3 = rb
        .rotation()
        .mul_vec3(Vec3::new(fx as Real, fy as Real, fz as Real));
    rb.apply_impulse(force, wake_up > 0);

    let torque: Vec3 = rb
        .rotation()
        .mul_vec3(Vec3::new(tx as Real, ty as Real, tz as Real));
    rb.apply_torque_impulse(torque, wake_up > 0);
    });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_tryReadBodyMotion(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    id: jint,
    out: JDoubleArray,
) -> jboolean {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !matches!(env.exception_check(), Ok(false))
            || out.is_null()
            || !matches!(env.get_array_length(&out), Ok(n) if n >= 6)
        {
            return JNI_FALSE;
        }
        let Some(scene) = registered_scene(handle) else {
            return JNI_FALSE;
        };
        let mut row = [0.; 13];
        if read_states(&scene, &[id], &mut row) != 1 {return JNI_FALSE}
        match env.set_double_array_region(&out, 0, &row[7..]) {
            Ok(()) => JNI_TRUE,
            Err(_) => JNI_FALSE,
        }
    }))
    .unwrap_or(JNI_FALSE)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_getLinearVelocity<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
    store: JDoubleArray<'local>,
) {
    write_velocity(&_env, handle, id, store, 7);
}

/// Gets the angular velocity of a body
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_getAngularVelocity<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    id: jint,
    store: JDoubleArray<'local>,
) {
    write_velocity(&_env, handle, id, store, 10);
}

fn write_velocity(env: &JNIEnv, handle: jlong, id: jint, store: JDoubleArray, start: usize) {
    if store.is_null() || !matches!(env.get_array_length(&store), Ok(n) if n >= 3) {
        return;
    }
    let Some(scene) = voxel_scene(handle) else {
        return;
    };
    if let Some(row) = lookup_state(&scene, id) {
        let _ = env.set_double_array_region(&store, 0, &row[start..start + 3]);
    }
}
