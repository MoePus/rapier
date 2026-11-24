use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addChunk as add_chunk;
use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addLinearAngularVelocities as add_velocity;
use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_clearCollisions as clear_collisions;
use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_createSubLevel as create_sublevel;
use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_dispose as dispose;
use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_initialize as initialize;
use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setCenterOfMass as set_com;
use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setLocalBounds as set_bounds;
use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setMassProperties as set_mass;
use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_step as step;
use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_tryReadBodyMotion as motion;
use super::boxes::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_createBox as create_box;
use super::boxes::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_removeBox as remove_box;
use super::voxel_collider::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addVoxelColliderBox as voxel_box;
use super::voxel_collider::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_newVoxelCollider as new_voxel;
use super::*;
use jni::objects::JObject;
use jni::{InitArgsBuilder, JNIVersion, JavaVM};
use std::process::Command;

fn with_handle<R>(handle: jlong, f: impl FnOnce(&PhysicsScene) -> R) -> R {
    f(&lookup_scene(handle).unwrap())
}

fn level_shape(scene: jlong, id: Option<usize>) -> LevelCollider {
    LevelCollider::new(id, &voxel_scene(scene).unwrap().sable_data)
}

fn vm() -> &'static JavaVM {
    static VM: OnceLock<JavaVM> = OnceLock::new();
    VM.get_or_init(|| {
        JavaVM::new(
            InitArgsBuilder::new()
                .version(JNIVersion::V8)
                .build()
                .unwrap(),
        )
        .unwrap()
    })
}

fn doubles<'a>(env: &JNIEnv<'a>, values: &[f64]) -> JDoubleArray<'a> {
    let a = env.new_double_array(values.len() as i32).unwrap();
    env.set_double_array_region(&a, 0, values).unwrap();
    a
}

#[test]
fn empty_scene_steps_and_disposes() {
    let env = vm().attach_current_thread().unwrap();
    let scene = initialize(
        vm().get_env().unwrap(),
        JClass::default(),
        0.0,
        -9.81,
        0.0,
        0.0,
    );
    assert!(scene > 0);
    step(vm().get_env().unwrap(), JClass::default(), scene, 0.05);
    assert!(!env.exception_check().unwrap());
    let events = clear_collisions(vm().get_env().unwrap(), JClass::default(), scene);
    assert_eq!(env.get_array_length(&events).unwrap(), 0);
    dispose(vm().get_env().unwrap(), JClass::default(), scene);
    assert!(!SCENES.contains_key(&scene));
}

#[test]
fn body_motion_reads_only_live_generations() {
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let scene = initialize(jni(), class(), 0.0, 0.0, 0.0, 0.0);
    let make_box = |id| {
        create_box(
            jni(),
            class(),
            scene,
            id,
            1.0,
            0.5,
            0.5,
            0.5,
            doubles(&env, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        )
    };
    let query = |scene, id, count| {
        let mut values = vec![99.0; count];
        let out = doubles(&env, &values);
        let ok = motion(
            jni(),
            class(),
            scene,
            id,
            env.new_local_ref(&out).unwrap().into(),
        );
        assert!(!env.exception_check().unwrap());
        env.get_double_array_region(&out, 0, &mut values).unwrap();
        (ok, values)
    };

    make_box(7);
    assert_eq!(query(scene, 7, 6), (JNI_TRUE, vec![0.0; 6]));
    add_velocity(
        jni(),
        class(),
        scene,
        7,
        1.5,
        -2.0,
        3.25,
        -4.5,
        5.0,
        -6.25,
        JNI_TRUE,
    );
    assert_eq!(
        query(scene, 7, 7),
        (JNI_TRUE, vec![1.5, -2.0, 3.25, -4.5, 5.0, -6.25, 99.0])
    );
    assert_eq!(query(scene, 8, 6), (JNI_FALSE, vec![99.0; 6]));
    assert_eq!(query(scene, 7, 5), (JNI_FALSE, vec![99.0; 5]));
    assert_eq!(
        motion(jni(), class(), scene, 7, JDoubleArray::default()),
        JNI_FALSE
    );
    make_box(7);
    create_sublevel(
        jni(),
        class(),
        scene,
        7,
        doubles(&env, &[0., 0., 0., 0., 0., 0., 1.]),
    );
    create_box(
        jni(),
        class(),
        scene,
        9,
        1.,
        1.,
        1.,
        1.,
        doubles(&env, &[0.; 6]),
    );
    with_handle(scene, |s| {
        let sim = s.sim_data.read().unwrap();
        assert_eq!(sim.rigid_body_set.len(), 2);
        assert_eq!(sim.collider_set.len(), 2);
    });
    let joint = joints::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addFreeConstraint(
        jni(),
        class(),
        scene,
        -1,
        7,
        0.,
        0.,
        0.,
        0.,
        0.,
        0.,
        0.,
        0.,
        0.,
        1.,
    );
    let valid = || {
        joints::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_isConstraintValid(
            jni(),
            class(),
            scene,
            joint,
        )
    };
    assert_eq!(valid(), JNI_TRUE);
    let out = doubles(&env, &[0.; 6]);
    jni()
        .throw_new("java/lang/IllegalStateException", "motion")
        .unwrap();
    assert_eq!(motion(jni(), class(), scene, 7, out), JNI_FALSE);
    assert!(env.exception_check().unwrap());
    env.exception_clear().unwrap();
    let old = with_handle(scene, |s| s.sim_data.read().unwrap().rigid_bodies[&7]);
    remove_box(jni(), class(), scene, 7);
    assert_eq!(valid(), JNI_FALSE);
    let impulses = doubles(&env, &[99.; 6]);
    joints::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_getConstraintImpulses(
        jni(),
        class(),
        scene,
        joint,
        env.new_local_ref(&impulses).unwrap().into(),
    );
    let mut unchanged = [0.; 6];
    env.get_double_array_region(&impulses, 0, &mut unchanged)
        .unwrap();
    assert_eq!(unchanged, [99.; 6]);
    assert_eq!(query(scene, 7, 6), (JNI_FALSE, vec![99.0; 6]));

    make_box(8);
    with_handle(scene, |s| {
        let mut sim = s.sim_data.write().unwrap();
        let new = sim.rigid_bodies[&8];
        assert_eq!(old.into_raw_parts().0, new.into_raw_parts().0);
        assert_ne!(old, new);
        sim.rigid_bodies.insert(7, old);
    });
    assert_eq!(query(scene, 7, 6), (JNI_FALSE, vec![99.0; 6]));
    dispose(jni(), class(), scene);
    for invalid in [0, -1, jlong::MAX, scene] {
        assert_eq!(query(invalid, 8, 6), (JNI_FALSE, vec![99.0; 6]));
    }
}

fn compile_class<'a>(
    env: &mut JNIEnv<'a>,
    dir: &std::path::Path,
    source: &std::path::Path,
    name: &str,
) -> JClass<'a> {
    assert!(
        Command::new("javac")
            .arg("-d")
            .arg(dir)
            .arg(source)
            .status()
            .unwrap()
            .success()
    );
    let bytes = std::fs::read(dir.join(format!("{name}.class"))).unwrap();
    env.define_class(name, &JObject::null(), &bytes).unwrap()
}

#[test]
fn falling_voxel_calls_block_on_stepping_thread_and_reports_force() {
    let mut env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let dir = tempfile::tempdir().unwrap();
    let recorder = compile_class(
        &mut env,
        dir.path(),
        std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/java/BlockContact.java"
        )),
        "BlockContact",
    );
    let callback = env.new_object(recorder, "()V", &[]).unwrap();

    let scene = initialize(jni(), class(), 0.0, -9.81, 0.0, 0.0);
    let terrain = new_voxel(
        jni(),
        class(),
        0.8,
        1.0,
        0.0,
        JNI_FALSE,
        env.new_local_ref(&callback).unwrap(),
    );
    let moving = new_voxel(jni(), class(), 0.5, 1.0, 0.0, JNI_FALSE, JObject::null());
    for block in [terrain, moving] {
        voxel_box(
            jni(),
            class(),
            block,
            doubles(&env, &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        );
    }

    create_sublevel(
        jni(),
        class(),
        scene,
        11,
        doubles(&env, &[0.5, 2.0, 0.5, 0.0, 0.0, 0.0, 1.0]),
    );
    set_com(jni(), class(), scene, 11, 16.5, 0.5, 0.5);
    set_bounds(jni(), class(), scene, 11, 16, 0, 0, 16, 0, 0);
    set_mass(
        jni(),
        class(),
        scene,
        11,
        1.0,
        doubles(&env, &[0.0; 3]),
        doubles(&env, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
    );
    for (cx, block, global, owner) in [(0, terrain, JNI_TRUE, -1), (1, moving, JNI_FALSE, 11)] {
        let data = env.new_int_array(4096).unwrap();
        env.set_int_array_region(&data, 0, &[((block + 1) << 16) | 3])
            .unwrap();
        add_chunk(jni(), class(), scene, cx, 0, 0, data, global, owner);
    }

    // Keep enough independent terrain pairs awake for parallel narrow-phase dispatch.
    for id in 100..170 {
        create_box(
            jni(),
            class(),
            scene,
            id,
            1.0,
            0.25,
            0.25,
            0.25,
            doubles(&env, &[id as f64, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        );
    }
    for _ in 0..40 {
        step(jni(), class(), scene, 0.025);
        assert!(!env.exception_check().unwrap());
    }
    with_handle(scene, |s| {
        let sim = s.sim_data.read().unwrap();
        let body = body(&sim, 11).unwrap();
        assert!((body.translation().y - 1.5).abs() < 0.015);
    });
    assert!(env.get_field(&callback, "calls", "I").unwrap().i().unwrap() > 0);
    assert!(
        !env.get_field(&callback, "wrongThread", "Z")
            .unwrap()
            .z()
            .unwrap()
    );
    let events = clear_collisions(jni(), class(), scene);
    let mut values = vec![0.0; env.get_array_length(&events).unwrap() as usize];
    assert!(!values.is_empty());
    assert_eq!(values.len() % 15, 0);
    env.get_double_array_region(events, 0, &mut values).unwrap();
    for event in values.chunks_exact(15) {
        assert!(event[..2] == [-1.0, 11.0] || event[..2] == [11.0, -1.0]);
        assert!(event[2] >= 0.1);
        assert!(event.iter().all(|v| v.is_finite()));
    }
    dispose(jni(), class(), scene);
}

fn packed_voxel(env: &JNIEnv, fluid: bool, boxes: &[[f64; 6]]) -> i32 {
    let id = new_voxel(
        vm().get_env().unwrap(),
        JClass::default(),
        1.0,
        1.0,
        0.0,
        fluid as u8,
        JObject::null(),
    );
    for b in boxes {
        voxel_box(
            vm().get_env().unwrap(),
            JClass::default(),
            id,
            doubles(env, b),
        );
    }
    (id + 1) << 16
}

fn chunk_array<'a>(env: &JNIEnv<'a>, cells: &[(IVec3, i32)]) -> JIntArray<'a> {
    let mut ints = [0; 4096];
    for &(p, id) in cells {
        ints[((p.x & 15) + 16 * (p.z & 15) + 256 * (p.y & 15)) as usize] = id;
    }
    let arr = env.new_int_array(4096).unwrap();
    env.set_int_array_region(&arr, 0, &ints).unwrap();
    arr
}

fn upload(
    env: &JNIEnv,
    scene: jlong,
    origin: IVec3,
    cells: &[(IVec3, i32)],
    global: bool,
    owner: i32,
) {
    add_chunk(
        vm().get_env().unwrap(),
        JClass::default(),
        scene,
        origin.x >> 4,
        origin.y >> 4,
        origin.z >> 4,
        chunk_array(env, cells),
        global as u8,
        owner,
    );
}

fn raw_contacts(scene: jlong, a: &dyn Shape, b: &dyn Shape, pose: Pose) -> Vec<ContactManifold> {
    with_handle(scene, |s| {
        let mut manifolds = Vec::new();
        s.sim_data
            .read()
            .unwrap()
            .narrow_phase
            .query_dispatcher()
            .contact_manifolds(&pose, a, b, 0.005, &mut manifolds, &mut None)
            .unwrap();
        manifolds
    })
}

fn geometry(manifolds: &[ContactManifold]) -> Vec<u32> {
    let mut words = vec![manifolds.len() as u32];
    for m in manifolds {
        words.push(m.points.len() as u32);
        for v in [m.local_n1, m.local_n2] {
            words.extend(v.to_array().map(f32::to_bits));
        }
        for p in &m.points {
            words.extend(p.local_p1.to_array().map(f32::to_bits));
            words.extend(p.local_p2.to_array().map(f32::to_bits));
            words.extend([p.dist.to_bits(), p.fid1.0, p.fid2.0]);
        }
    }
    words
}

const UNIT_BOX: [f64; 6] = [0., 0., 0., 1., 1., 1.];

#[test]
fn rotated_blocks_preserve_surface_and_neighbor_contacts() {
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_changeBlock as change;
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let scene = initialize(jni(), class(), 0., 0., 0., 0.);
    let solid = packed_voxel(&env, false, &[UNIT_BOX]);
    let split = packed_voxel(
        &env,
        false,
        &[[0., 0., 0., 0.5, 1., 1.], [0.5, 0., 0., 1., 1., 1.]],
    );
    let fluid = packed_voxel(&env, true, &[UNIT_BOX]);
    let p = IVec3::new(-17, -3, -8);
    let t = IVec3::new(-2, 0, -1);
    let neighbor = t + IVec3::Y;
    create_sublevel(
        jni(),
        class(),
        scene,
        11,
        doubles(&env, &[0., 0., 0., 0., 0., 0., 1.]),
    );
    let com = p.as_dvec3() + DVec3::new(0.25, 0.375, 0.625);
    set_com(jni(), class(), scene, 11, com.x, com.y, com.z);
    set_bounds(jni(), class(), scene, 11, p.x, p.y, p.z, p.x + 1, p.y, p.z);
    upload(&env, scene, p, &[(p, split | 3)], false, 11);
    upload(&env, scene, t, &[(t, solid | 3)], true, -1);
    let source = level_shape(scene, Some(11));
    let terrain = level_shape(scene, None);
    let rot = Quat::from_rotation_y(37f32.to_radians());
    let center = (p.as_dvec3() + 0.5 - com).as_vec3();
    let pose = Pose::from_parts(
        t.as_vec3() + Vec3::new(0.5, 1.499, 0.5) - rot.mul_vec3(center),
        rot,
    );
    let query = || raw_contacts(scene, &terrain, &source, pose);
    let update = |p: IVec3, block| change(jni(), class(), scene, p.x, p.y, p.z, block);
    let base = query();
    assert_eq!(base.len(), 2);
    assert!(base.iter().all(|m| !m.points.is_empty()));
    let hash = geometry(&base)
        .into_iter()
        .fold(0xcbf29ce484222325u64, |h, x| {
            (h ^ x as u64).wrapping_mul(0x100000001b3)
        });
    assert_eq!(hash, 0x9df21a8e1f1ae1e3);
    for sa in 0..5 {
        for sb in 0..5 {
            update(t, 0);
            update(t, solid | sa);
            update(p, split | sb);
            let actual = query();
            let eligible = matches!((sa, sb), (1, 3) | (2, 2) | (2, 3) | (3, 1..=3));
            if eligible {
                assert_eq!(geometry(&actual), geometry(&base));
            } else {
                assert!(actual.is_empty(), "{sa} {sb}");
            }
        }
    }
    update(t, solid | 3);
    update(p, split | 3);
    for state in 0..5 {
        update(neighbor, solid | state);
        let hidden = query();
        assert!(
            hidden.iter().all(|m| m.local_n1 != Vec3::Y),
            "neighbor state {state}"
        );
    }
    update(neighbor, fluid | 4);
    assert_eq!(geometry(&query()[..2]), geometry(&base));
    update(neighbor, 0);
    update(p, 0);
    assert!(query().is_empty());
    update(p, solid | 3);
    assert_eq!(query().len(), 1);
    update(p, split | 3);
    assert_eq!(geometry(&query()), geometry(&base));
    dispose(jni(), class(), scene);
}

#[test]
fn separated_clusters_keep_one_terrain_contact() {
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let mut expected = None;
    for d in [0, 128, 512, 1024, 2048] {
        let scene = initialize(jni(), class(), 0., 0., 0., 0.);
        let id = packed_voxel(&env, false, &[UNIT_BOX]) | 3;
        let start = IVec3::splat(-4096);
        let end = start + IVec3::splat(d);
        create_sublevel(
            jni(),
            class(),
            scene,
            11,
            doubles(&env, &[0., 0., 0., 0., 0., 0., 1.]),
        );
        set_com(
            jni(),
            class(),
            scene,
            11,
            start.x as f64,
            start.y as f64,
            start.z as f64,
        );
        upload(&env, scene, IVec3::ZERO, &[(IVec3::ZERO, id)], true, -1);
        upload(&env, scene, start, &[(start, id)], false, -1);
        if d != 0 {
            upload(&env, scene, end, &[(end, id)], false, -1);
        }
        sparse::VISITS.set([0; 4]);
        set_bounds(
            jni(),
            class(),
            scene,
            11,
            start.x,
            start.y,
            start.z,
            end.x,
            end.y,
            end.z,
        );
        let setup = sparse::VISITS.replace([0; 4]);
        let pose = Pose::translation(0., 0.999, 0.);
        let contact = raw_contacts(
            scene,
            &level_shape(scene, None),
            &level_shape(scene, Some(11)),
            pose,
        );
        let work = sparse::VISITS.get();
        assert_eq!(contact.len(), 1);
        assert_eq!(contact[0].points.len(), 8);
        let same = geometry(&contact);
        assert_eq!(expected.get_or_insert_with(|| same.clone()), &same);
        with_handle(scene, |s| {
            let data = s.sable_data.read().unwrap();
            let pairs = algo::find_collision_pairs(
                &data.level_colliders[&11],
                None,
                &pose,
                0.005,
                &data,
            );
            assert_eq!(pairs, [(IVec3::ZERO, start)]);
        });
        assert!(
            setup[0] <= 5 && setup[1] <= 2 && setup[2] <= 2 && setup[3] <= 2,
            "{setup:?}"
        );
        assert!(
            work[0] <= 6 && work[1] <= 4 && work[2] <= 4 && work[3] <= 4,
            "{work:?}"
        );
        eprintln!("d={d} bounds={setup:?} contact={work:?} pairs=1 points=8");
        dispose(jni(), class(), scene);
    }
}

#[test]
fn material_callbacks_modify_each_original_manifold() {
    let mut env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("MaterialContact.java");
    std::fs::write(
        &source,
        r#"public final class MaterialContact {
    public long trace = 1;
    public boolean invalid;
    public int left, right;
    public double lastSpeed;
    public double[] onCollision(int x,int y,int z,int ox,int oy,int oz,
            double px,double py,double pz,double speed,boolean other) {
        lastSpeed = speed;
        if (x == -1) left++; else if (x == 0) right++;
        for (long n : new long[]{x,y,z,ox,oy,oz,Double.doubleToLongBits(px),
                Double.doubleToLongBits(py),Double.doubleToLongBits(pz),
                Double.doubleToLongBits(speed),other ? 1 : 0}) trace = trace * 31 + n;
        return new double[]{invalid ? Double.MAX_VALUE : 2,7,3,x == -1 ? 1 : 0};
    }
}"#,
    )
    .unwrap();
    let recorder = compile_class(&mut env, dir.path(), &source, "MaterialContact");
    let callback = env.new_object(recorder, "()V", &[]).unwrap();
    let scene = initialize(jni(), class(), 0., -9.81, 0., 0.);
    let mut terrain_material = 0;
    for (x, friction, restitution) in [(-1, 0.25, 0.125), (0, 0.75, 0.375)] {
        let id = new_voxel(
            jni(),
            class(),
            friction,
            1.,
            restitution,
            JNI_FALSE,
            env.new_local_ref(&callback).unwrap(),
        );
        terrain_material = id as u32 + 1;
        voxel_box(jni(), class(), id, doubles(&env, &UNIT_BOX));
        let p = IVec3::new(x, 0, 0);
        upload(&env, scene, p, &[(p, ((id + 1) << 16) | 3)], true, -1);
    }
    create_sublevel(
        jni(),
        class(),
        scene,
        11,
        doubles(&env, &[0., 1.499, 0.5, 0., 0., 0., 1.]),
    );
    set_com(jni(), class(), scene, 11, 32.5, 0.5, 0.5);
    set_bounds(jni(), class(), scene, 11, 32, 0, 0, 32, 0, 0);
    set_mass(
        jni(),
        class(),
        scene,
        11,
        1.,
        doubles(&env, &[0.; 3]),
        doubles(&env, &[1., 0., 0., 0., 1., 0., 0., 0., 1.]),
    );
    let cell = IVec3::new(32, 0, 0);
    let hull = packed_voxel(&env, false, &[UNIT_BOX]);
    upload(&env, scene, cell, &[(cell, hull | 3)], false, 11);
    step(jni(), class(), scene, 0.025);
    assert!(!env.exception_check().unwrap());
    let left = env.get_field(&callback, "left", "I").unwrap().i().unwrap();
    let right = env.get_field(&callback, "right", "I").unwrap().i().unwrap();
    let trace = env.get_field(&callback, "trace", "J").unwrap().j().unwrap();
    assert!(left > 0 && right > 0);
    with_handle(scene, |s| {
        let sim = s.sim_data.read().unwrap();
        let pair = sim
            .narrow_phase
            .contact_pairs()
            .find(|p| !p.manifolds().is_empty())
            .unwrap();
        let ms = pair.manifolds();
        assert_eq!(ms.len(), 2);
        assert!(ms[0].data.solver_contacts.is_empty());
        assert_eq!(ms[1].data.solver_contacts.len(), right as usize);
        assert_eq!(ms[0].data.restitution, 0.125);
        assert_eq!(ms[1].data.restitution, 0.375);
        assert_eq!(ms[0].data.friction * 3., ms[1].data.friction);
        let sign = if sim.collider_set[pair.collider1]
            .shape()
            .as_shape::<LevelCollider>()
            .unwrap()
            .id
            .is_none()
        {
            1.
        } else {
            -1.
        };
        assert!(
            ms[1]
                .data
                .solver_contacts
                .iter()
                .all(|c| c.tangent_velocity == Vec3::new(2., 0., 3.) * sign)
        );
    });
    let events = clear_collisions(jni(), class(), scene);
    let mut values = vec![0.; env.get_array_length(&events).unwrap() as usize];
    env.get_double_array_region(events, 0, &mut values).unwrap();
    assert!(!values.is_empty());
    assert_eq!((left, right, trace), (4, 4, -8497503215444260927));
    with_handle(scene, |s| {
        let sim = s.sim_data.read().unwrap();
        let active = sim
            .narrow_phase
            .contact_pairs()
            .flat_map(|pair| pair.manifolds())
            .filter(|m| !m.data.solver_contacts.is_empty())
            .flat_map(|m| &m.points);
        let coords: Vec<_> = active
            .map(|p| (p.local_p1.as_dvec3(), p.local_p2.as_dvec3()))
            .collect();
        assert_eq!(values.len(), coords.len() * 15);
        for (row, (a, b)) in values.chunks_exact(15).zip(coords) {
            assert_eq!(&row[9..12], &a.to_array());
            assert_eq!(&row[12..], &b.to_array());
        }
    });
    with_handle(scene, |scene| {
        use rapier3d::pipeline::{ModifiableContacts, ModifiableManifold};
        let mut sim = scene.sim_data.write().unwrap();
        let (b, moving) = {
            let mut data = scene.sable_data.write().unwrap();
            let info = data.level_colliders.get_mut(&11).unwrap();
            info.fake_velocities = Some(RigidBodyVelocity::new(Vec3::Y * 3., Vec3::ZERO));
            (info.collider, sim.rigid_bodies[&11])
        };
        sim.rigid_body_set[moving].set_linvel(Vec3::ZERO, false);
        sim.rigid_body_set[moving].set_angvel(Vec3::ZERO, false);
        let ground = sim
            .collider_set
            .iter()
            .find(|(_, c)| c.parent().is_none())
            .unwrap()
            .0;
        let manifold = sim
            .narrow_phase
            .contact_pairs()
            .flat_map(|p| p.manifolds())
            .find(|m| !m.data.solver_contacts.is_empty())
            .unwrap();
        let mut contacts = manifold.data.solver_contacts.clone();
        let mut index = manifold.data.user_data;
        let mut entry = scene.manifold_blocks.pairs.get_mut(&(index >> 1)).unwrap();
        entry[manifold.subshape1 as usize] = scene::SableManifoldInfo {
            pos_a: IVec3::ZERO,
            pos_b: IVec3::ZERO,
            col_a: terrain_material,
            col_b: 0,
        };
        drop(entry);
        env.set_field(
            &callback,
            "invalid",
            "Z",
            jni::objects::JValue::Bool(JNI_TRUE),
        )
        .unwrap();
        sim.physics_hooks
            .modify_solver_contacts(&mut ContactModificationContext {
                bodies: &sim.rigid_body_set,
                colliders: &sim.collider_set,
                collider1: ground,
                collider2: b,
                rigid_body1: None,
                rigid_body2: Some(moving),
                contacts: ModifiableContacts::Rigid(ModifiableManifold {
                    manifold,
                    solver_contacts: &mut contacts,
                    normal: &mut Vec3::Y.clone(),
                    friction: &mut 1.,
                    restitution: &mut 0.,
                    user_data: &mut index,
                }),
            });
        assert!(contacts.iter().all(|c| c.tangent_velocity.is_finite()));
        let hull_velocity = sim.collider_set[b]
            .position()
            .transform_vector(Vec3::Y * 3.);
        let tangent = -hull_velocity + Vec3::Y * hull_velocity.y;
        assert!(contacts.iter().all(|c| c.tangent_velocity == tangent));
        let expected = sim.collider_set[b]
            .position()
            .transform_vector(Vec3::Y * 3.)
            .y
            .abs();
        assert_eq!(
            env.get_field(&callback, "lastSpeed", "D")
                .unwrap()
                .d()
                .unwrap(),
            f64::from(expected)
        );
    });
    dispose(jni(), class(), scene);
}

#[test]
fn liquid_membership_drives_submerged_volume_until_air_or_unload() {
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_changeBlock as change;
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_removeChunk as unload;
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let scene = initialize(jni(), class(), 0., 0., 0., 0.);
    let water = packed_voxel(&env, true, &[UNIT_BOX]) | 4;
    let solid = packed_voxel(&env, false, &[UNIT_BOX]) | 3;
    let p = IVec3::new(32, 0, 0);
    create_sublevel(
        jni(),
        class(),
        scene,
        11,
        doubles(&env, &[0.5, 0.5, 0.5, 0., 0., 0., 1.]),
    );
    set_bounds(jni(), class(), scene, 11, 32, 0, 0, 32, 0, 0);
    set_com(jni(), class(), scene, 11, 32.5, 0.5, 0.5);
    upload(&env, scene, p, &[(p, solid)], false, 11);
    let force = || {
        with_handle(scene, |s| {
            compute_buoyancy(s, &mut s.sim_data.write().unwrap());
            let sim = s.sim_data.read().unwrap();
            let body = body(&sim, 11).unwrap();
            (body.user_force(), body.user_torque())
        })
    };
    upload(&env, scene, IVec3::ZERO, &[(IVec3::ZERO, water)], true, -1);
    let sleep = || {
        with_handle(scene, |s| {
            body_mut(&mut s.sim_data.write().unwrap(), 11)
                .unwrap()
                .sleep()
        })
    };
    let sleeping = || {
        with_handle(scene, |s| {
            body(&s.sim_data.read().unwrap(), 11).unwrap().is_sleeping()
        })
    };
    sleep();
    let full = (Vec3::Y * 10.5, Vec3::ZERO);
    assert_eq!(force(), full);
    assert!(!sleeping());
    sleep();
    assert_eq!(force(), full);
    assert!(sleeping());
    change(jni(), class(), scene, 0, 0, 0, solid);
    assert_eq!(force(), (Vec3::ZERO, Vec3::ZERO));
    change(jni(), class(), scene, 0, 0, 0, 0);
    assert_eq!(force(), (Vec3::ZERO, Vec3::ZERO));
    upload(&env, scene, IVec3::ZERO, &[(IVec3::ZERO, water)], true, -1);
    upload(&env, scene, IVec3::ZERO, &[], true, -1);
    assert_eq!(force(), (Vec3::ZERO, Vec3::ZERO));
    unload(jni(), class(), scene, 0, 0, 0, JNI_TRUE);
    assert_eq!(force(), (Vec3::ZERO, Vec3::ZERO));
    dispose(jni(), class(), scene);
}

#[test]
fn contraption_uploads_use_private_payload_and_bounds_membership() {
    use super::contraptions::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addKinematicContraptionChunkSection as private_chunk;
    use super::contraptions::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_createKinematicContraption as create;
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let scene = initialize(jni(), class(), 0., 0., 0., 0.);
    let block = packed_voxel(&env, false, &[UNIT_BOX]) | 3;
    let p = IVec3::new(-17, 0, 0);
    create(
        jni(),
        class(),
        scene,
        -1,
        3,
        doubles(&env, &[3., 7., 9., 0., 0., 0., 2.]),
    );
    set_com(jni(), class(), scene, 3, -16.5, 0.5, 0.5);
    set_bounds(jni(), class(), scene, 3, p.x, 0, 0, p.x, 0, 0);
    let collider = with_handle(scene, |s| {
        s.sable_data.read().unwrap().level_colliders[&3].collider
    });
    let shape_before = with_handle(scene, |s| {
        let sim = s.sim_data.read().unwrap();
        let c = &sim.collider_set[collider];
        assert_eq!(c.position().translation, Vec3::new(3., 7., 9.));
        assert_eq!(c.position().rotation, Quat::IDENTITY);
        c.shared_shape().clone()
    });
    set_com(jni(), class(), scene, 3, -16.5, 0.5, 0.5);
    with_handle(scene, |s| {
        assert!(Arc::ptr_eq(
            &shape_before.0,
            &s.sim_data.read().unwrap().collider_set[collider]
                .shared_shape()
                .0
        ));
    });
    let shape = level_shape(scene, Some(3));
    let terrain = level_shape(scene, None);
    let cube = Cuboid::new(Vec3::splat(0.5));
    let pose = Pose::translation(0., 0.999, 0.);
    let body_pose = Pose::translation(0.5, 1.499, 0.5);
    upload(&env, scene, IVec3::ZERO, &[(IVec3::ZERO, block)], true, -1);
    private_chunk(
        jni(),
        class(),
        scene,
        3,
        -2,
        0,
        0,
        chunk_array(&env, &[(p, block)]),
    );
    assert!(
        raw_contacts(scene, &shape, &cube, pose)
            .iter()
            .any(|m| !m.points.is_empty())
    );
    assert!(!raw_contacts(scene, &terrain, &shape, body_pose).is_empty());
    set_bounds(jni(), class(), scene, 3, p.x - 1, 0, 0, p.x, 0, 0);
    assert!(
        raw_contacts(scene, &terrain, &shape, body_pose)
            .iter()
            .any(|m| !m.points.is_empty())
    );
    private_chunk(jni(), class(), scene, 3, -2, 0, 0, chunk_array(&env, &[]));
    assert!(raw_contacts(scene, &terrain, &shape, body_pose).is_empty());
    assert!(raw_contacts(scene, &shape, &cube, pose).is_empty());
    dispose(jni(), class(), scene);
}

#[test]
fn section_queries_match_exhaustive_cells_after_edits() {
    use std::collections::BTreeSet;
    let mut index = SectionIndex::default();
    let mut expected = BTreeSet::new();
    let mut seed = 0x9364_af01u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed >> 8
    };
    for _ in 0..512 {
        let p = IVec3::new(
            (random() % 64) as i32 - 32,
            (random() % 64) as i32 - 32,
            (random() % 64) as i32 - 32,
        );
        index.edit(p >> 4, |m| m.set(p, true));
        expected.insert(p.to_array());
    }
    for i in 0..128 {
        let make = |n: u32| ((n % 64) as i32) - 32;
        let a = IVec3::new(make(random()), make(random()), make(random()));
        let b = IVec3::new(make(random()), make(random()), make(random()));
        let (lo, hi) = (a.min(b), a.max(b));
        let want: Vec<_> = expected
            .iter()
            .copied()
            .filter(|&p| lo.cmple(p.into()).all() && hi.cmpge(p.into()).all())
            .collect();
        let mut found = Vec::new();
        index.query(&BlockRange::new(lo, hi), |p| {
            found.push(p.to_array());
            false
        });
        found.sort_unstable();
        assert_eq!(found, want);
        if i % 3 == 0 {
            for p in found {
                expected.remove(&p);
                let p = IVec3::from(p);
                index.edit(p >> 4, |m| m.set(p, false));
            }
        }
    }
    for p in expected {
        let p = IVec3::from(p);
        index.edit(p >> 4, |m| m.set(p, false));
    }
    assert!(index.bounds().is_none());
}

#[test]
fn primitive_query_visits_only_positive_payload_in_coordinate_order() {
    let env = vm().attach_current_thread().unwrap();
    let class = JClass::default;
    let scene = initialize(vm().get_env().unwrap(), class(), 0., 0., 0., 0.);
    let solid = packed_voxel(&env, false, &[UNIT_BOX]);
    let fluid = packed_voxel(&env, true, &[UNIT_BOX]);
    let air = packed_voxel(&env, false, &[]);
    let terrain = level_shape(scene, None);
    // The two y sections interleave in global x/y/z order. A positive Interior or Empty
    // payload participates on the primitive route even though it has no surface membership.
    for (origin, cells) in [
        (
            IVec3::new(0, 0, 0),
            vec![
                (IVec3::new(1, 0, 0), solid | 4),
                (IVec3::new(0, 0, 0), solid),
            ],
        ),
        (
            IVec3::new(0, 16, 0),
            vec![
                (IVec3::new(0, 16, 0), solid | 1),
                (IVec3::new(1, 16, 0), fluid | 3),
            ],
        ),
        (
            IVec3::new(-2048, 0, 0),
            vec![(IVec3::new(-2048, 0, 0), air | 3)],
        ),
    ] {
        upload(&env, scene, origin, &cells, true, -1);
    }
    let cube = Cuboid::new(Vec3::new(2049., 9., 0.5));
    let pose = Pose::translation(0., 8.5, 0.5);
    sparse::VISITS.set([0; 4]);
    let contacts = raw_contacts(scene, &terrain, &cube, pose);
    let visits = sparse::VISITS.get();
    assert_eq!(contacts.len(), 3);
    assert_eq!(visits[3], 5);
    assert!(visits[0] <= 5 && visits[1] == 3);
    // Each single-voxel query uses the same Parry inputs as the corresponding manifold.
    let mut single = Vec::new();
    for p in [IVec3::ZERO, IVec3::new(0, 16, 0), IVec3::X] {
        let isolated = initialize(vm().get_env().unwrap(), class(), 0., 0., 0., 0.);
        upload(&env, isolated, p, &[(p, solid | 3)], true, -1);
        single.extend(raw_contacts(isolated, &terrain, &cube, pose));
        dispose(vm().get_env().unwrap(), class(), isolated);
    }
    assert_eq!(geometry(&contacts), geometry(&single));
    dispose(vm().get_env().unwrap(), class(), scene);
}

#[test]
fn distant_sections_keep_independent_payloads() {
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_changeBlock as change;
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let scene = initialize(jni(), class(), 0., 0., 0., 0.);
    let period = 1 << 24;
    let solid = packed_voxel(&env, false, &[UNIT_BOX]) | 3;
    let p = IVec3::new(-4, 3, 9);
    let image = p + IVec3::Y * period;
    upload(&env, scene, image, &[(image, solid)], true, -1);
    let query = |a, b| {
        with_handle(scene, |s| {
            let data = s.sable_data.read().unwrap();
            let mut visited = Vec::new();
            data.main_level_chunks
                .occupied
                .query(&BlockRange::new(a, b), |p| {
                    visited.push(p);
                    false
                });
            visited
        })
    };
    assert_eq!(query(p - IVec3::Y, image + IVec3::Y), [image]);
    assert_eq!(query(p + IVec3::Y, image - IVec3::Y), []);
    let z = image - IVec3::Y * (period * 2);
    assert!(query(z, z).is_empty());
    change(jni(), class(), scene, p.x, p.y, p.z, 0);
    assert_eq!(query(p, image), [image]);
    let water = packed_voxel(&env, true, &[UNIT_BOX]) | 4;
    upload(&env, scene, p, &[(p, water)], true, -1);
    with_handle(scene, |s| {
        let data = s.sable_data.read().unwrap();
        assert_eq!(data.terrain.bounds(), Some((image, image)));
        assert_eq!(data.liquid.bounds(), Some((p, p)));
    });
    dispose(jni(), class(), scene);
}

#[test]
fn translated_voxel_has_the_same_contact_points_in_both_orders() {
    let env = vm().attach_current_thread().unwrap();
    let scene = initialize(vm().get_env().unwrap(), JClass::default(), 0., 0., 0., 0.);
    let p = IVec3::new(19, -3, 6);
    let solid = packed_voxel(&env, false, &[UNIT_BOX]);
    upload(&env, scene, p, &[(p, solid | 3)], true, -1);
    let terrain = level_shape(scene, None);
    let ball = Ball::new(0.25);
    let pose = Pose::translation(19.5, -1.8, 6.5);
    let left = raw_contacts(scene, &terrain, &ball, pose);
    let right = raw_contacts(scene, &ball, &terrain, pose.inverse());
    assert_eq!((left.len(), right.len()), (1, 1));
    let (a, b) = (&left[0].points, &right[0].points);
    assert_eq!((a.len(), b.len()), (1, 1));
    assert_eq!(a[0].local_p1, b[0].local_p2);
    assert_eq!(a[0].local_p2, b[0].local_p1);
    dispose(vm().get_env().unwrap(), JClass::default(), scene);
}

#[test]
fn steady_rope_and_joint_preserve_assembly() {
    use rope::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_createRope as rope;
    use rope::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setRopeAttachment as attach;
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let scene = initialize(jni(), class(), 0., 0., 0., 0.);
    for n in [-1, 0, 1, 3, i32::MAX] {
        assert_eq!(
            rope(jni(), class(), scene, 0.1, 1., doubles(&env, &[0.; 6]), n),
            -1
        );
    }
    for (radius, x) in [(-1., 0.), (0., 0.), (0.1, f64::NAN), (0.1, f64::MAX)] {
        assert_eq!(
            rope(
                jni(),
                class(),
                scene,
                radius,
                1.,
                doubles(&env, &[0., 0., 0., x, 0., 0.]),
                2
            ),
            -1
        );
    }
    let strand = rope(
        jni(),
        class(),
        scene,
        0.1,
        1.,
        doubles(&env, &[0., 0., 0., 1., 0., 0.]),
        2,
    );
    create_box(
        jni(),
        class(),
        scene,
        1,
        1.,
        0.5,
        0.5,
        0.5,
        doubles(&env, &[0., 0., 0., 0., 0., 0., 1.]),
    );
    attach(jni(), class(), scene, strand, 1, 1., 2., 3., 0);
    joints::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addFreeConstraint(
        jni(),
        class(),
        scene,
        1,
        -1,
        0.,
        1.,
        0.,
        0.,
        0.,
        0.,
        0.,
        0.,
        0.,
        1.,
    );
    let tick =
        || Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_tick(jni(), class(), scene, 0.05);
    let snapshot = || {
        with_handle(scene, |scene| {
            format!("{:?}", scene.sim_data.read().unwrap().impulse_joint_set)
        })
    };
    tick();
    let steady = snapshot();
    tick();
    assert_eq!(steady, snapshot());
    attach(jni(), class(), scene, strand, 1, 1., 2., 3., 0);
    tick();
    assert_eq!(steady, snapshot());
    step(jni(), class(), scene, 0.025);
    with_handle(scene, |s| {
        body_mut(&mut s.sim_data.write().unwrap(), 1)
            .unwrap()
            .sleep()
    });
    attach(jni(), class(), scene, strand, 1, 0.5, 2., 3., 0);
    step(jni(), class(), scene, 0.025);
    with_handle(scene, |s| {
        assert!(!body(&s.sim_data.read().unwrap(), 1).unwrap().is_sleeping())
    });
    remove_box(jni(), class(), scene, 1);
    tick();
    assert!(!env.exception_check().unwrap());
    dispose(jni(), class(), scene);
}

#[test]
fn casts_stop_a_fast_box_at_the_voxel_floor() {
    use rapier3d::parry::query::{NonlinearRigidMotion, ShapeCastOptions};
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let scene = initialize(jni(), JClass::default(), 0., 0., 0., 0.);
    let block = packed_voxel(&env, false, &[UNIT_BOX]) | 3;
    upload(&env, scene, IVec3::ZERO, &[(IVec3::ZERO, block)], true, -1);
    let pose = Pose::translation(0.5, 3., 0.5);
    create_box(
        jni(),
        JClass::default(),
        scene,
        2,
        1.,
        0.1,
        0.1,
        0.1,
        doubles(&env, &[0.5, 3., 0.5, 0., 0., 0., 1.]),
    );
    add_velocity(
        jni(),
        JClass::default(),
        scene,
        2,
        0.,
        -160.,
        0.,
        0.,
        0.,
        0.,
        JNI_TRUE,
    );
    step(jni(), JClass::default(), scene, 0.05);
    assert!(!env.exception_check().unwrap());
    with_handle(scene, |s| {
        let sim = s.sim_data.read().unwrap();
        let rb = body(&sim, 2).unwrap();
        eprintln!("swept box y={} vy={}", rb.translation().y, rb.linvel().y);
        assert!((1.095..1.12).contains(&rb.translation().y));
        let d = sim.narrow_phase.query_dispatcher();
        let floor = level_shape(scene, None);
        let cube = Cuboid::new(Vec3::splat(0.1));
        let options = ShapeCastOptions::with_max_time_of_impact(4.);
        let f = d
            .cast_shapes(&pose, -Vec3::Y, &floor, &cube, options)
            .unwrap()
            .unwrap();
        let r = d
            .cast_shapes(&pose.inverse(), Vec3::Y, &cube, &floor, options)
            .unwrap()
            .unwrap();
        assert!((f.time_of_impact - 1.9).abs() < 1.0e-4);
        assert_eq!(f.time_of_impact, r.time_of_impact);
        for point in [f.witness1, r.witness2] {
            assert_eq!(point.y, 1.);
            assert!((0.39..0.61).contains(&point.x) && (0.39..0.61).contains(&point.z));
        }
        let inside = Pose::translation(0.5, 0.5, 0.5);
        assert_eq!(
            d.cast_shapes(&inside, Vec3::Y, &floor, &cube, options)
                .unwrap()
                .unwrap()
                .time_of_impact,
            0.
        );
        let ball = Ball::new(0.1);
        assert!(
            d.intersection_test(&inside, &floor, &ball)
                .unwrap()
                .intersecting
        );
        assert!(
            !d.intersection_test(&pose, &floor, &ball)
                .unwrap()
                .intersecting
        );
        let fixed = NonlinearRigidMotion::identity();
        let turn = NonlinearRigidMotion::new(
            Pose::translation(0.5, 2., 0.5),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::Z * std::f32::consts::PI,
        );
        let rod = Cuboid::new(Vec3::new(1.6, 0.05, 0.05));
        let f = d
            .cast_shapes_nonlinear(&fixed, &floor, &turn, &rod, 0., 1., true)
            .unwrap()
            .unwrap();
        let r = d
            .cast_shapes_nonlinear(&turn, &rod, &fixed, &floor, 0., 1., true)
            .unwrap()
            .unwrap();
        assert!((0.1..0.5).contains(&f.time_of_impact));
        assert_eq!(f.time_of_impact, r.time_of_impact);
        let q = sim.broad_phase.as_query_pipeline(
            d,
            &sim.rigid_body_set,
            &sim.collider_set,
            QueryFilter::only_fixed(),
        );
        assert!(q.cast_shape(&pose, -Vec3::Y, &cube, options).is_some());
        let (_, toi) = q
            .cast_ray(&Ray::new(pose.translation, -Vec3::Y), 4., true)
            .unwrap();
        assert_eq!(toi, 2.);
        let air = Vec3::new(2., 3., 0.5);
        assert!(q.cast_ray(&Ray::new(air, -Vec3::Y), 5., true).is_none());
        let (_, projection) = q.project_point(air, 10., true).unwrap();
        assert!(!projection.is_inside);
        assert_eq!(projection.point, Vec3::new(1., 1., 0.5));
        assert!(
            q.project_point(inside.translation, 1., true)
                .unwrap()
                .1
                .is_inside
        );
        assert_eq!(q.intersect_shape(inside, &ball).count(), 1);
    });
    dispose(jni(), JClass::default(), scene);
}

#[test]
fn warmstart_follows_voxels_and_subboxes_in_both_orders() {
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let scene = initialize(jni(), class(), 0., 0., 0., 0.);
    let block = packed_voxel(&env, false, &[UNIT_BOX]) | 3;
    let p = IVec3::X * 32;
    create_sublevel(
        jni(),
        class(),
        scene,
        7,
        doubles(&env, &[0., 0., 0., 0., 0., 0., 1.]),
    );
    set_bounds(jni(), class(), scene, 7, 32, 0, 0, 32, 0, 0);
    set_com(jni(), class(), scene, 7, 32.5, 0.5, 0.5);
    upload(&env, scene, p, &[(p, block)], false, 7);
    upload(&env, scene, IVec3::ZERO, &[(IVec3::X, block)], true, -1);
    let floor = level_shape(scene, None);
    let ship = level_shape(scene, Some(7));
    let cube = Cuboid::new(Vec3::splat(0.5));
    with_handle(scene, |s| {
        let sim = s.sim_data.read().unwrap();
        let data = s.sable_data.read().unwrap();
        let pose = Pose::translation(1.5, 1.49, 0.5);
        assert_eq!(
            algo::find_collision_pairs(&data.level_colliders[&7], None, &pose, 0.2, &data),
            [(IVec3::X, p)]
        );
        drop(data);
        let mut m = Vec::<ContactManifold>::new();
        sim.narrow_phase
            .query_dispatcher()
            .contact_manifolds(&pose, &floor, &ship, 0.2, &mut m, &mut None)
            .unwrap();
        assert_eq!(m[0].points.len(), 8);
    });
    upload(
        &env,
        scene,
        IVec3::ZERO,
        &[(IVec3::ZERO, block), (IVec3::X * 5, block)],
        true,
        -1,
    );
    with_handle(scene, |s| {
        let sim = s.sim_data.read().unwrap();
        let d = sim.narrow_phase.query_dispatcher();
        for shape in [&ship as &dyn Shape, &cube] {
            for swap in [false, true] {
                let mut m = Vec::<ContactManifold>::new();
                let mut workspace = None;
                for (x, impulse) in [(0.5, 0.), (0.5, 17.), (0.5, 17.), (5.5, 0.)] {
                    let pose = Pose::translation(x, 1.49, 0.5);
                    let (a, b, pose) = if swap {
                        (shape, &floor as &dyn Shape, pose.inverse())
                    } else {
                        (&floor as &dyn Shape, shape, pose)
                    };
                    d.contact_manifolds(&pose, a, b, 0.005, &mut m, &mut workspace)
                        .unwrap();
                    assert_eq!(m.len(), 1);
                    assert!(!m[0].points.is_empty());
                    for pt in &mut m[0].points {
                        assert_eq!(if swap { pt.local_p2.y } else { pt.local_p1.y }, 1.);
                        assert!((pt.dist + 0.01).abs() < 1.0e-5);
                        assert_eq!(pt.data.warmstart_impulse, impulse);
                        pt.data.warmstart_impulse = 17.;
                    }
                }
            }
        }
    });
    upload(
        &env,
        scene,
        IVec3::ZERO,
        &[(IVec3::ZERO, block), (IVec3::X, block)],
        true,
        -1,
    );
    let m = raw_contacts(scene, &floor, &cube, Pose::translation(0.501, 1.49, 0.5));
    assert!(!m.is_empty() && m.iter().all(|m| m.local_n1 == Vec3::Y));
    dispose(jni(), class(), scene);
}

#[test]
fn plate_contacts_have_positive_support_area() {
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let scene = initialize(jni(), class(), 0., 0., 0., 0.);
    let block = packed_voxel(&env, false, &[UNIT_BOX]) | 3;
    for id in [1, 2] {
        let x = id * 32;
        create_sublevel(
            jni(),
            class(),
            scene,
            id,
            doubles(&env, &[0., 0., 0., 0., 0., 0., 1.]),
        );
        set_bounds(jni(), class(), scene, id, x, 0, 0, x + 15, 0, 15);
        set_com(jni(), class(), scene, id, x as f64 + 0.5, 0.5, 0.5);
        let cells: Vec<_> = (0..16)
            .flat_map(|dx| (0..16).map(move |z| (IVec3::new(x + dx, 0, z), block)))
            .collect();
        upload(&env, scene, cells[0].0, &cells, false, id);
    }
    let m = raw_contacts(
        scene,
        &level_shape(scene, Some(1)),
        &level_shape(scene, Some(2)),
        Pose::translation(0., 0.99, 0.),
    );
    assert_eq!(m.len(), 256);
    assert!(m.iter().all(|m| !m.points.is_empty()));
    dispose(jni(), class(), scene);
}

#[test]
fn displacement_includes_interior_and_uses_the_submerged_centroid() {
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let scene = initialize(jni(), class(), 0., 0., 0., 0.);
    let water = packed_voxel(&env, true, &[UNIT_BOX]) | 3;
    let solid = packed_voxel(&env, false, &[UNIT_BOX]);
    let origin = IVec3::X * 16_777_216;
    let p = IVec3::X * 64;
    create_sublevel(
        jni(),
        class(),
        scene,
        1,
        doubles(&env, &[origin.x as f64, 0., 0., 0., 0., 0., 1.]),
    );
    // The COM places the ship's lower face at the integer world origin.
    set_com(jni(), class(), scene, 1, p.x as f64, 0., 0.);
    set_bounds(jni(), class(), scene, 1, 64, 0, 0, 79, 15, 15);
    let mut hull = Vec::new();
    let mut sea = Vec::new();
    for x in 0..16 {
        for y in 0..16 {
            for z in 0..16 {
                let q = IVec3::new(x, y, z);
                let state = if [x, y, z].iter().all(|v| (1..15).contains(v)) {
                    4
                } else {
                    3
                };
                hull.push((p + q, solid | state));
                sea.push((origin + q, water));
            }
        }
    }
    upload(&env, scene, p, &hull, false, 1);
    upload(&env, scene, origin, &sea, true, -1);
    let wrench = || {
        with_handle(scene, |s| {
            let mut sim = s.sim_data.write().unwrap();
            compute_buoyancy(s, &mut sim);
            let rb = body(&sim, 1).unwrap();
            (rb.user_force(), rb.user_torque())
        })
    };
    assert_eq!(wrench().0, Vec3::Y * (4096. * 10.5));
    upload(&env, scene, p, &[(p, solid | 3)], false, 1);
    upload(&env, scene, origin, &[(origin, water)], true, -1);
    set_com(jni(), class(), scene, 1, 63.25, 0., 0.);
    for width in [1, 16] {
        set_bounds(jni(), class(), scene, 1, 64, 0, 0, 63 + width, 0, 0);
        let (f, t) = wrench();
        assert_eq!(f, Vec3::Y * 2.625);
        assert_eq!(t, Vec3::new(-0.5, 0., 0.875) * 2.625);
    }
    dispose(jni(), class(), scene);
}

#[test]
fn collision_callback_removes_support_under_the_next_body() {
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_changeBlock as change_block;
    use super::voxel_collider::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_createVoxelMaterial as create_material;

    let mut env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("FloorContact.java");
    std::fs::write(
        &source,
        r#"public final class FloorContact {
    static native void changeBlock(long scene, int x, int y, int z, int block);
    final long scene;
    int first = -1;
    boolean sawOther;
    FloorContact(long scene) { this.scene = scene; }

    public double[] onCollision(int x, int y, int z, int ox, int oy, int oz,
            double px, double py, double pz, double speed, boolean other) {
        if (first == -1) {
            first = x;
            if (scene != 0) changeBlock(scene, 4 - x, y, z, 0);
        } else if (x != first) {
            sawOther = true;
        }
        return null;
    }
}"#,
    )
    .unwrap();
    let probe = compile_class(&mut env, dir.path(), &source, "FloorContact");
    env.register_native_methods(
        &probe,
        &[jni::NativeMethod {
            name: "changeBlock".into(),
            sig: "(JIIII)V".into(),
            fn_ptr: change_block as *mut std::ffi::c_void,
        }],
    )
    .unwrap();

    for remove in [false, true] {
        let scene = initialize(jni(), class(), 0., -9.81, 0., 0.);
        let callback = env
            .new_object(
                &probe,
                "(J)V",
                &[jni::objects::JValue::Long(if remove { scene } else { 0 })],
            )
            .unwrap();
        let material = create_material(
            jni(),
            class(),
            0.8,
            1.,
            0.,
            JNI_FALSE,
            env.new_local_ref(&callback).unwrap(),
            doubles(&env, &UNIT_BOX),
        );
        let floor = ((material + 1) << 16) | 3;
        upload(
            &env,
            scene,
            IVec3::ZERO,
            &[(IVec3::ZERO, floor), (4 * IVec3::X, floor)],
            true,
            -1,
        );
        upload(
            &env,
            scene,
            IVec3::X * 64,
            &[(IVec3::X * 64, packed_voxel(&env, false, &[UNIT_BOX]) | 3)],
            true,
            -1,
        );
        let hull = packed_voxel(&env, false, &[UNIT_BOX]) | 3;
        for (x, cell) in [(0, 16), (4, 32), (64, 48)] {
            create_sublevel(
                jni(),
                class(),
                scene,
                x,
                doubles(&env, &[f64::from(x) + 0.5, 1.499, 0.5, 0., 0., 0., 1.]),
            );
            set_com(jni(), class(), scene, x, f64::from(cell) + 0.5, 0.5, 0.5);
            set_bounds(jni(), class(), scene, x, cell, 0, 0, cell, 0, 0);
            set_mass(
                jni(),
                class(),
                scene,
                x,
                1.,
                doubles(&env, &[0.; 3]),
                doubles(&env, &[1., 0., 0., 0., 1., 0., 0., 0., 1.]),
            );
            let pos = cell * IVec3::X;
            upload(&env, scene, pos, &[(pos, hull)], false, x);
        }

        step(jni(), class(), scene, 0.025);
        assert!(!env.exception_check().unwrap());
        let first = env.get_field(&callback, "first", "I").unwrap().i().unwrap();
        assert!(matches!(first, 0 | 4));
        with_handle(scene, |s| {
            let sim = s.sim_data.read().unwrap();
            let contacts = |x| {
                let collider = body(&sim, x).unwrap().colliders()[0];
                sim.narrow_phase
                    .contact_pairs_with(collider)
                    .flat_map(|p| p.manifolds())
                    .map(|m| m.data.solver_contacts.len())
                    .sum::<usize>()
            };
            assert!(contacts(first) > 0);
            assert!(contacts(64) > 0);
            if remove {
                use rapier3d::pipeline::PhysicsHooks as _;
                let ground = sim
                    .collider_set
                    .iter()
                    .find_map(|(h, c)| {
                        c.shape()
                            .as_shape::<LevelCollider>()
                            .filter(|l| l.id.is_none())
                            .map(|_| h)
                    })
                    .unwrap();
                let far = body(&sim, 64).unwrap().colliders()[0];
                let near = body(&sim, 4 - first).unwrap().colliders()[0];
                let ctx = |c: ColliderHandle| rapier3d::pipeline::PairFilterContext {
                    bodies: &sim.rigid_body_set,
                    colliders: &sim.collider_set,
                    rigid_body1: None,
                    rigid_body2: sim.collider_set[c].parent(),
                    collider1: ground,
                    collider2: c,
                };
                assert!(sim.physics_hooks.pair_geometry_invalidated(0, &ctx(near), 0.005));
                assert!(!sim.physics_hooks.pair_geometry_invalidated(0, &ctx(far), 0.005));
            }
            let remaining = contacts(4 - first);
            if remove {
                assert_eq!(remaining, 0);
            } else {
                assert!(remaining > 0);
            }
        });
        assert_eq!(env.get_field(&callback, "sawOther", "Z").unwrap().z().unwrap(), !remove);
        dispose(jni(), class(), scene);
    }
}

#[test]
fn fragile_callback_edits_and_platform_contact_parity() {
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_changeBlock as change_block;
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_getAngularVelocity as get_angvel;
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_getLinearVelocity as get_linvel;
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_getPose as get_pose;
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_readBodyStatesBatch as read_batch;
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_removeChunk as remove_chunk;
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_removeOwnedChunk as remove_owned;
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_wakeUpObject as wake_up;
    use super::voxel_collider::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_createVoxelMaterial as create_material;
    use jni::NativeMethod;
    use std::ffi::c_void;

    let mut env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("ReentrantContact.java");
    std::fs::write(
        &source,
        r#"import java.util.Arrays;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;

public final class ReentrantContact {
    static native void changeBlock(long s, int x, int y, int z, int b);
    static native void addChunk(long s, int x, int y, int z, int[] d, boolean g, int o);
    static native void removeChunk(long s, int x, int y, int z, boolean g);
    static native void removeOwnedChunk(long s, int x, int y, int z, int o);
    static native void wakeUpObject(long s, int id);
    static native void getPose(long s, int id, double[] out);
    static native void getLinearVelocity(long s, int id, double[] out);
    static native void getAngularVelocity(long s, int id, double[] out);
    static native boolean tryReadBodyMotion(long s, int id, double[] out);
    static native int readBodyStatesBatch(long s, int[] ids, int n, double[] out);

    public final long scene;
    public final boolean fragile;
    public final Thread owner = Thread.currentThread();
    public int calls;
    public int adjacent;

    public ReentrantContact(long scene, boolean fragile) {
        this.scene = scene;
        this.fragile = fragile;
    }

    void checkReads() {
        double[] pose = new double[7], lin = new double[3], ang = new double[3];
        double[] motion = new double[6], batch = new double[26];
        Arrays.fill(batch, 9.0);
        getPose(scene, -7, pose);
        getLinearVelocity(scene, -7, lin);
        getAngularVelocity(scene, -7, ang);
        if (!tryReadBodyMotion(scene, -7, motion)) throw new AssertionError("motion");
        if (readBodyStatesBatch(scene, new int[]{-7, 999}, 2, batch) != 1) throw new AssertionError("batch");
        if (!Arrays.equals(pose, 0, 7, batch, 0, 7) || pose[6] == 0.0) throw new AssertionError("pose");
        if (!Arrays.equals(lin, 0, 3, motion, 0, 3) || !Arrays.equals(ang, 0, 3, motion, 3, 6))
            throw new AssertionError("vel");
        if (!Arrays.equals(motion, 0, 6, batch, 7, 13) || !Double.isNaN(batch[13]))
            throw new AssertionError("nan");
        for (int i = 14; i < 26; i++) if (batch[i] != 0.0) throw new AssertionError("tail");
    }

    public double[] onCollision(int x, int y, int z, int ox, int oy, int oz,
            double px, double py, double pz, double speed, boolean other) throws Exception {
        if (Thread.currentThread() != owner) throw new AssertionError("thread");
        if (other) {
            calls++;
            if (x != 4 || y != 0 || z != 3) adjacent++;
            if (fragile && calls == 1) {
                checkReads();
                FutureTask<Void> reader = new FutureTask<>(() -> { checkReads(); return null; });
                new Thread(reader).start();
                reader.get(3, TimeUnit.SECONDS);
                wakeUpObject(scene, -7);
                changeBlock(scene, x, y, z, 0);
                addChunk(scene, 4, 0, 0, new int[4096], true, -1);
                removeOwnedChunk(scene, 4, 0, 0, -1);
                removeChunk(scene, 4, 0, 0, true);
            }
        }
        return new double[4];
    }
}"#,
    )
    .unwrap();
    let probe_cls = compile_class(&mut env, dir.path(), &source, "ReentrantContact");
    env.register_native_methods(
        &probe_cls,
        &[
            NativeMethod {
                name: "changeBlock".into(),
                sig: "(JIIII)V".into(),
                fn_ptr: change_block as *mut c_void,
            },
            NativeMethod {
                name: "addChunk".into(),
                sig: "(JIII[IZI)V".into(),
                fn_ptr: add_chunk as *mut c_void,
            },
            NativeMethod {
                name: "removeChunk".into(),
                sig: "(JIIIZ)V".into(),
                fn_ptr: remove_chunk as *mut c_void,
            },
            NativeMethod {
                name: "removeOwnedChunk".into(),
                sig: "(JIIII)V".into(),
                fn_ptr: remove_owned as *mut c_void,
            },
            NativeMethod {
                name: "wakeUpObject".into(),
                sig: "(JI)V".into(),
                fn_ptr: wake_up as *mut c_void,
            },
            NativeMethod {
                name: "getPose".into(),
                sig: "(JI[D)V".into(),
                fn_ptr: get_pose as *mut c_void,
            },
            NativeMethod {
                name: "getLinearVelocity".into(),
                sig: "(JI[D)V".into(),
                fn_ptr: get_linvel as *mut c_void,
            },
            NativeMethod {
                name: "getAngularVelocity".into(),
                sig: "(JI[D)V".into(),
                fn_ptr: get_angvel as *mut c_void,
            },
            NativeMethod {
                name: "tryReadBodyMotion".into(),
                sig: "(JI[D)Z".into(),
                fn_ptr: motion as *mut c_void,
            },
            NativeMethod {
                name: "readBodyStatesBatch".into(),
                sig: "(J[II[D)I".into(),
                fn_ptr: read_batch as *mut c_void,
            },
        ],
    )
    .unwrap();

    for (fragile, platform) in [(false, false), (false, true), (true, false)] {
        let scene = initialize(jni(), class(), 0., -9.81, 0., 0.);
        let cb = env
            .new_object(
                &probe_cls,
                "(JZ)V",
                &[
                    jni::objects::JValue::Long(scene),
                    jni::objects::JValue::Bool(fragile as u8),
                ],
            )
            .unwrap();
        let ground = ((create_material(
            jni(),
            class(),
            0.8,
            1.,
            0.,
            JNI_FALSE,
            env.new_local_ref(&cb).unwrap(),
            doubles(&env, &UNIT_BOX),
        ) + 1)
            << 16)
            | 3;
        let hull = ((create_material(
            jni(),
            class(),
            0.8,
            1.,
            0.,
            JNI_FALSE,
            JObject::null(),
            doubles(&env, &UNIT_BOX),
        ) + 1)
            << 16)
            | 3;
        let mut floor = vec![(IVec3::new(10, 0, 10), ground)];
        for x in 1..=9 {
            for z in 2..=4 {
                if platform || (x == 4 && z == 3) {
                    floor.push((IVec3::new(x, 0, z), ground));
                }
            }
        }
        upload(&env, scene, IVec3::ZERO, &floor, true, -1);
        create_sublevel(
            jni(),
            class(),
            scene,
            -7,
            doubles(
                &env,
                &[4.5, if fragile { 1.499 } else { 2.0 }, 3.5, 0., 0., 0., 1.],
            ),
        );
        set_com(jni(), class(), scene, -7, 16.5, 0.5, 0.5);
        set_bounds(jni(), class(), scene, -7, 16, 0, 0, 16, 0, 0);
        set_mass(
            jni(),
            class(),
            scene,
            -7,
            1.,
            doubles(&env, &[0.; 3]),
            doubles(&env, &[1., 0., 0., 0., 1., 0., 0., 0., 1.]),
        );
        upload(&env, scene, IVec3::X * 16, &[(IVec3::X * 16, hull)], false, -7);
        create_box(
            jni(),
            class(),
            scene,
            22,
            1.,
            0.25,
            0.25,
            0.25,
            doubles(&env, &[10.5, 2., 10.5, 0., 0., 0., 1.]),
        );
        let mut saw_signed_id = false;
        for _ in 0..if fragile { 50 } else { 40 } {
            step(jni(), class(), scene, 0.025);
            assert!(!env.exception_check().unwrap());
            let events = clear_collisions(jni(), class(), scene);
            let mut raw = vec![0.; env.get_array_length(&events).unwrap() as usize];
            env.get_double_array_region(&events, 0, &mut raw).unwrap();
            for ev in raw.chunks_exact(15) {
                assert!(ev[0] == -7.0 || ev[1] == -7.0);
                saw_signed_id = true;
            }
        }
        let calls = env.get_field(&cb, "calls", "I").unwrap().i().unwrap();
        let adjacent = env.get_field(&cb, "adjacent", "I").unwrap().i().unwrap();
        let pose_out = doubles(&env, &[0.; 7]);
        get_pose(jni(), class(), scene, -7, env.new_local_ref(&pose_out).unwrap().into());
        let mut pose = [0.; 7];
        env.get_double_array_region(&pose_out, 0, &mut pose).unwrap();
        assert!(saw_signed_id);
        assert_eq!(adjacent, 0);
        if fragile {
            assert_eq!(calls, 4);
            assert!(pose[1] < -5.0, "y={}", pose[1]);
        } else {
            assert_eq!(calls, 108);
            assert!((pose[1] - 1.5).abs() < 0.015, "y={}", pose[1]);
        }
        dispose(jni(), class(), scene);
    }
}

#[test]
fn additive_entries_and_material_capacity() {
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_getPose as get_pose;
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_readBodyStatesBatch as read_batch;
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_removeOwnedChunk as remove_owned;
    use super::voxel_collider::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_createVoxelMaterial as create_material;

    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let scene = initialize(jni(), class(), 0., 0., 0., 0.);

    // Material validation and 16-bit handle ceiling.
    assert_eq!(
        create_material(jni(), class(), 1., 1., 0., JNI_FALSE, JObject::null(), JDoubleArray::default()),
        -1
    );
    for bad in [
        &[0.0][..],
        &[1.0, 0.0, 0.0, 0.0, 1.0, 1.0][..],
        &[0.0, 0.0, 0.0, f64::MAX, 1.0, 1.0][..],
    ] {
        assert_eq!(
            create_material(
                jni(),
                class(),
                1.,
                1.,
                0.,
                JNI_FALSE,
                JObject::null(),
                doubles(&env, bad)
            ),
            -1
        );
    }
    assert_eq!(
        create_material(
            jni(),
            class(),
            f64::NAN,
            1.,
            0.,
            JNI_FALSE,
            JObject::null(),
            doubles(&env, &UNIT_BOX)
        ),
        -1
    );
    let missing = env.new_string("material").unwrap();
    assert_eq!(
        create_material(
            jni(),
            class(),
            1.,
            1.,
            0.,
            JNI_FALSE,
            missing.into(),
            doubles(&env, &UNIT_BOX)
        ),
        -1
    );
    assert!(!env.exception_check().unwrap());
    let mut local_map = VoxelColliderMap::new();
    for expected in 0..(u16::MAX as jint) {
        let got = local_map.insert(marten::level::VoxelColliderData {
            geometry_revision: 0,
            collision_boxes: Vec::new(),
            is_fluid: false,
            friction: 1.0,
            volume: 1.0,
            restitution: 0.0,
            contact_events: None,
        });
        assert_eq!(got, expected);
    }
    assert_eq!(
        local_map.insert(marten::level::VoxelColliderData {
            geometry_revision: 0,
            collision_boxes: Vec::new(),
            is_fluid: false,
            friction: 1.0,
            volume: 1.0,
            restitution: 0.0,
            contact_events: None,
        }),
        -1
    );

    // Owned chunk removal on both global terrain/liquid and ship surface indices.
    let solid = ((create_material(
        jni(),
        class(),
        0.8,
        1.,
        0.,
        JNI_FALSE,
        JObject::null(),
        doubles(&env, &[0., 0., 0., 0.5, 1., 1., 0.5, 0., 0., 1., 1., 1.]),
    ) + 1)
        << 16)
        | 3;
    let water = ((create_material(
        jni(),
        class(),
        0.,
        1.,
        0.,
        JNI_TRUE,
        JObject::null(),
        doubles(&env, &UNIT_BOX),
    ) + 1)
        << 16)
        | 3;
    upload(
        &env,
        scene,
        IVec3::ZERO,
        &[(IVec3::ZERO, solid), (IVec3::X, water)],
        true,
        -1,
    );
    create_sublevel(jni(), class(), scene, 5, doubles(&env, &[0., 0., 0., 0., 0., 0., 1.]));
    set_com(jni(), class(), scene, 5, 16.5, 0.5, 0.5);
    set_bounds(jni(), class(), scene, 5, 16, 0, 0, 16, 0, 0);
    upload(&env, scene, IVec3::X * 16, &[(IVec3::X * 16, solid)], false, 5);
    remove_owned(jni(), class(), scene, 0, 0, 0, -1);
    remove_owned(jni(), class(), scene, 1, 0, 0, 5);
    with_handle(scene, |s| {
        let data = s.sable_data.read().unwrap();
        assert!(data.terrain.bounds().is_none());
        assert!(data.liquid.bounds().is_none());
        assert!(data.level_colliders[&5].surface.bounds().is_none());
    });

    // Batch state reads and NaN pose recovery visibility.
    create_box(jni(), class(), scene, 9, 1., 0.5, 0.5, 0.5, doubles(&env, &[1., 2., 3., 0., 0., 0., 1.]));
    with_handle(scene, |s| {
        let mut sim = s.sim_data.write().unwrap();
        let h = sim.rigid_bodies[&5];
        sim.rigid_body_set[h].set_linvel(Vec3::new(f32::NAN, 0., 0.), false);
    });
    let ids = env.new_int_array(3).unwrap();
    env.set_int_array_region(&ids, 0, &[9, 5, 77]).unwrap();
    let out = doubles(&env, &[42.0; 39]);
    assert_eq!(read_batch(jni(), class(), scene, JIntArray::default(), 1, env.new_local_ref(&out).unwrap().into()), 0);
    assert_eq!(read_batch(jni(), class(), scene, env.new_local_ref(&ids).unwrap().into(), -1, env.new_local_ref(&out).unwrap().into()), 0);
    assert_eq!(read_batch(jni(), class(), scene, env.new_local_ref(&ids).unwrap().into(), 3, env.new_local_ref(&out).unwrap().into()), 1);
    let mut states = [0.0; 39];
    env.get_double_array_region(&out, 0, &mut states).unwrap();
    assert_eq!(&states[..7], &[1., 2., 3., 0., 0., 0., 1.]);
    assert!(states[13].is_nan() && states[14..26].iter().all(|&v| v == 0.0));
    assert!(states[26].is_nan() && states[27..39].iter().all(|&v| v == 0.0));

    step(jni(), class(), scene, 0.05);
    assert!(!env.exception_check().unwrap());
    with_handle(scene, |s| {
        let sim = s.sim_data.read().unwrap();
        let rb = body(&sim, 5).unwrap();
        assert!(!rb.is_enabled());
        assert!(rb.position().is_finite());
        assert!(s.published.read().unwrap()[&5][0].is_nan());
    });
    assert_eq!(
        read_batch(
            jni(),
            class(),
            scene,
            env.new_local_ref(&ids).unwrap().into(),
            3,
            env.new_local_ref(&out).unwrap().into()
        ),
        1
    );
    env.get_double_array_region(&out, 0, &mut states).unwrap();
    assert!(states[13].is_nan());
    assert_eq!(
        motion(jni(), class(), scene, 5, doubles(&env, &[0.; 6])),
        JNI_FALSE
    );
    let pose_buf = doubles(&env, &[1.0; 7]);
    get_pose(
        jni(),
        class(),
        scene,
        5,
        env.new_local_ref(&pose_buf).unwrap().into(),
    );
    let mut pose = [0.0; 7];
    env.get_double_array_region(&pose_buf, 0, &mut pose)
        .unwrap();
    assert!(pose[0].is_nan());

    Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_teleportObject(
        jni(),
        class(),
        scene,
        5,
        3.,
        2.,
        1.,
        0.,
        0.,
        0.,
        2.,
    );
    assert_eq!(
        motion(jni(), class(), scene, 5, doubles(&env, &[0.; 6])),
        JNI_TRUE
    );
    with_handle(scene, |s| {
        let sim = s.sim_data.read().unwrap();
        assert_eq!(*body(&sim, 5).unwrap().rotation(), Quat::IDENTITY);
    });
    dispose(jni(), class(), scene);
}

#[test]
fn constraint_parameter_wakeups_and_local_lever_arm() {
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_applyForce as apply_force;
    use super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_tick as tick;
    use super::joints::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addGenericConstraint as add_generic;
    use super::joints::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_lockConstraintAxes as lock_axes;
    use super::joints::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setConstraintLimit as set_limit;
    use super::joints::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setConstraintMotor as set_motor;

    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;

    // Local lever arm avoids world-coordinate cancellation at 2^24.
    let spin_at = |x: f64| {
        let s = initialize(jni(), class(), 0., 0., 0., 0.);
        create_box(jni(), class(), s, 1, 1., 0.5, 0.5, 0.5, doubles(&env, &[x, 0., 0., 0., 0., 0., 1.]));
        apply_force(jni(), class(), s, 1, 0.125, 0., 0., 0., 4., 0., JNI_TRUE);
        let w = with_handle(s, |sc| body(&sc.sim_data.read().unwrap(), 1).unwrap().angvel());
        dispose(jni(), class(), s);
        w
    };
    let near = spin_at(0.0);
    assert!(near.z > 0.0);
    assert_eq!(near, spin_at(16_777_216.0));

    // Dry jointed ship preserves modification flags and wakes on constraint parameter changes.
    let scene = initialize(jni(), class(), 0., 0., 0., 0.);
    let solid = packed_voxel(&env, false, &[UNIT_BOX]) | 3;
    create_sublevel(jni(), class(), scene, 1, doubles(&env, &[0., 0., 0., 0., 0., 0., 1.]));
    set_com(jni(), class(), scene, 1, 16.5, 0.5, 0.5);
    set_bounds(jni(), class(), scene, 1, 16, 0, 0, 16, 0, 0);
    set_mass(
        jni(),
        class(),
        scene,
        1,
        1.,
        doubles(&env, &[0.; 3]),
        doubles(&env, &[1., 0., 0., 0., 1., 0., 0., 0., 1.]),
    );
    upload(&env, scene, IVec3::X * 16, &[(IVec3::X * 16, solid)], false, 1);
    let j = add_generic(jni(), class(), scene, -1, 1, 0., 0., 0., 0., 0., 0., 1., 16.5, 0.5, 0.5, 0., 0., 0., 1., 0);
    step(jni(), class(), scene, 0.025);
    with_handle(scene, |s| {
        let mut sim = s.sim_data.write().unwrap();
        let h = sim.rigid_bodies[&1];
        sim.rigid_body_set[h].sleep();
    });
    tick(jni(), class(), scene, 0.05);
    let snap = || {
        with_handle(scene, |s| {
            format!("{:?}", s.sim_data.read().unwrap().impulse_joint_set)
        })
    };
    let baseline = snap();
    tick(jni(), class(), scene, 0.05);
    assert_eq!(snap(), baseline);

    let sleep = || {
        with_handle(scene, |s| {
            body_mut(&mut s.sim_data.write().unwrap(), 1)
                .unwrap()
                .sleep()
        })
    };
    let sleeping = || {
        with_handle(scene, |s| {
            body(&s.sim_data.read().unwrap(), 1).unwrap().is_sleeping()
        })
    };
    for frame in [false, true] {
        sleep();
        let edit = || {
            if frame {
                joints::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setConstraintFrame(
                    jni(),
                    class(),
                    scene,
                    j,
                    0,
                    0.125,
                    0.,
                    0.,
                    0.,
                    0.,
                    0.,
                    2.,
                );
            } else {
                joints::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_setConstraintContactsEnabled(
                jni(),class(),scene,j,JNI_FALSE);
            }
        };
        edit();
        step(jni(), class(), scene, 0.025);
        assert!(!sleeping());
        sleep();
        edit();
        let unchanged = snap();
        tick(jni(), class(), scene, 0.05);
        assert_eq!(snap(), unchanged);
    }
    // Setting a motor wakes the sleeping body on the next step, while repeating is a no-op.
    set_motor(jni(), class(), scene, j, 0, 1.0, 20.0, 2.0, JNI_TRUE, 5.0);
    let after_motor = snap();
    assert_ne!(after_motor, baseline);
    set_motor(jni(), class(), scene, j, 0, 1.0, 20.0, 2.0, JNI_TRUE, 5.0);
    assert_eq!(snap(), after_motor);
    // Clearing max-force cap resets max_force to Real::MAX.
    set_motor(jni(), class(), scene, j, 0, 1.0, 20.0, 2.0, JNI_FALSE, 5.0);
    with_handle(scene, |s| {
        let sim = s.sim_data.read().unwrap();
        let (_, joint) = sim.impulse_joint_set.iter().next().unwrap();
        assert_eq!(joint.data.motors[0].max_force, Real::MAX);
    });
    step(jni(), class(), scene, 0.025);
    with_handle(scene, |s| {
        assert!(!body(&s.sim_data.read().unwrap(), 1).unwrap().is_sleeping());
    });

    // Limit and axis lock idempotence + wake-up.
    set_limit(jni(), class(), scene, j, 1, -0.5, 0.5);
    let after_limit = snap();
    set_limit(jni(), class(), scene, j, 1, -0.5, 0.5);
    assert_eq!(snap(), after_limit);
    lock_axes(jni(), class(), scene, j, 0b100);
    let after_lock = snap();
    assert_ne!(after_lock, after_limit);
    lock_axes(jni(), class(), scene, j, 0b100);
    assert_eq!(snap(), after_lock);

    dispose(jni(), class(), scene);
}

#[test]
fn voxel_ship_stops_on_a_single_voxel_floor() {
    use rapier3d::parry::query::{NonlinearRigidMotion, ShapeCastOptions};
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let scene = initialize(jni(), class(), 0., 0., 0., 0.);
    let p = IVec3::X * 32;
    let material = packed_voxel(&env, false, &[UNIT_BOX]) | 3;
    create_sublevel(
        jni(),
        class(),
        scene,
        1,
        doubles(&env, &[0.5, 3., 0.5, 0., 0., 0., 1.]),
    );
    set_bounds(jni(), class(), scene, 1, 32, 0, 0, 32, 0, 0);
    set_com(jni(), class(), scene, 1, 32.5, 0.5, 0.5);
    set_mass(
        jni(),
        class(),
        scene,
        1,
        1.,
        doubles(&env, &[0.; 3]),
        doubles(&env, &[1., 0., 0., 0., 1., 0., 0., 0., 1.]),
    );
    upload(&env, scene, p, &[(p, material)], false, 1);
    upload(
        &env,
        scene,
        IVec3::ZERO,
        &[(IVec3::ZERO, material)],
        true,
        -1,
    );
    with_handle(scene, |s| {
        let sim = s.sim_data.read().unwrap();
        let ship = LevelCollider::new(Some(1), &s.sable_data);
        let floor = LevelCollider::new(None, &s.sable_data);
        let pose = Pose::translation(0.5, 3., 0.5);
        let d = sim.narrow_phase.query_dispatcher();
        let options = ShapeCastOptions::with_max_time_of_impact(0.05);
        let v = Vec3::NEG_Y * 160.;
        let m = NonlinearRigidMotion::new(pose, Vec3::ZERO, v, Vec3::ZERO);
        let fixed = NonlinearRigidMotion::identity();
        for hit in [
            d.cast_shapes(&pose, v, &floor, &ship, options)
                .unwrap()
                .unwrap(),
            d.cast_shapes(&pose.inverse(), -v, &ship, &floor, options)
                .unwrap()
                .unwrap()
                .swapped(),
            d.cast_shapes_nonlinear(&fixed, &floor, &m, &ship, 0., 0.05, true)
                .unwrap()
                .unwrap(),
            d.cast_shapes_nonlinear(&m, &ship, &fixed, &floor, 0., 0.05, true)
                .unwrap()
                .unwrap()
                .swapped(),
        ] {
            assert!((hit.time_of_impact - 1.5 / 160.).abs() < 1.0e-4);
            assert!((hit.witness1.y - 1.).abs() < 1.0e-4 && (hit.witness2.y + 0.5).abs() < 1.0e-4);
            assert!(hit.normal1.y > 0.99 && hit.normal2.y < -0.99);
        }
    });
    // LevelColliders rely on contact prediction during simulation steps so callback-discarded
    // fragile blocks never clamp ship motion before `onCollision` runs, while explicit linear
    // and nonlinear shape casts stay exact and tightly bounded on long rotating hulls.
    add_velocity(
        jni(),
        class(),
        scene,
        1,
        0.,
        -6.,
        0.,
        0.,
        0.,
        0.,
        JNI_TRUE,
    );
    step(jni(), class(), scene, 0.05);
    assert!(!env.exception_check().unwrap());
    let start_before = with_handle(scene, |s| {
        body(&s.sim_data.read().unwrap(), 1).unwrap().translation().y
    });
    assert!((2.69..2.71).contains(&start_before));
    dispose(jni(), class(), scene);

    // Long rotating diagonal hull over a dense canopy: nonlinear shape-cast prunes airborne
    // sections and uses chord-plus-sagitta bounds, and buoyancy skips dry/sleeping hulls.
    let scene = initialize(jni(), class(), 0., 0., 0., 0.);
    let solid = packed_voxel(&env, false, &[UNIT_BOX]) | 3;
    let water = packed_voxel(&env, true, &[UNIT_BOX]) | 4;
    for sx in 0..4 {
        for sz in 0..4 {
            let mut cells = Vec::new();
            for x in 0..16 {
                for z in 0..16 {
                    let wx = sx * 16 + x;
                    let wz = sz * 16 + z;
                    cells.push((IVec3::new(wx, 0, wz), water));
                    cells.push((IVec3::new(wx, 10, wz), solid));
                }
            }
            upload(&env, scene, IVec3::new(sx * 16, 0, sz * 16), &cells, true, -1);
        }
    }
    create_sublevel(
        jni(),
        class(),
        scene,
        7,
        doubles(&env, &[32., 24., 32., 0., 0.38268343, 0., 0.92387953]),
    );
    set_bounds(jni(), class(), scene, 7, 0, 0, 0, 127, 0, 0);
    set_com(jni(), class(), scene, 7, 64., 0.5, 0.5);
    set_mass(
        jni(),
        class(),
        scene,
        7,
        10.,
        doubles(&env, &[0.; 3]),
        doubles(&env, &[100., 0., 0., 0., 100., 0., 0., 0., 100.]),
    );
    for s_idx in 0..8 {
        let mut cells = Vec::new();
        for x in 0..16 {
            cells.push((IVec3::new(s_idx * 16 + x, 0, 0), solid));
        }
        upload(&env, scene, IVec3::new(s_idx * 16, 0, 0), &cells, false, 7);
    }
    with_handle(scene, |s| {
        let mut sim = s.sim_data.write().unwrap();
        // Drain initial dirty markers, then measure steady-state airborne buoyancy visits.
        compute_buoyancy(s, &mut sim);
        crate::sparse::VISITS.set([0; 4]);
        compute_buoyancy(s, &mut sim);
        let airborne_visits = crate::sparse::VISITS.get();
        // Zero water cells emitted (`[3] == 0`) because the airborne hull is disjoint from y=0 water.
        assert_eq!(airborne_visits[3], 0);
        body_mut(&mut sim, 7).unwrap().sleep();
        crate::sparse::VISITS.set([0; 4]);
        compute_buoyancy(s, &mut sim);
        assert_eq!(crate::sparse::VISITS.get(), [0; 4]);

        // Nonlinear cast of the rotating 128-block hull over the 64x64 canopy at y=10:
        let ship = LevelCollider::new(Some(7), &s.sable_data);
        let world = LevelCollider::new(None, &s.sable_data);
        let rot = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_4);
        let m_ship = NonlinearRigidMotion::new(
            Pose::from_parts(Vec3::new(32., 12.2, 32.), rot),
            Vec3::ZERO,
            Vec3::new(0., -30., 0.),
            Vec3::new(0.05, 0.1, -0.03),
        );
        let fixed = NonlinearRigidMotion::identity();
        crate::sparse::VISITS.set([0; 4]);
        let hit = sim
            .narrow_phase
            .query_dispatcher()
            .cast_shapes_nonlinear(&fixed, &world, &m_ship, &ship, 0., 0.05, true)
            .unwrap()
            .unwrap();
        let cast_visits = crate::sparse::VISITS.get();
        assert!(hit.time_of_impact > 0.0 && hit.time_of_impact < 0.05);
        // Tight chord-plus-sagitta bounds examine only local canopy cells along the 128-block beam,
        // orders of magnitude below a full-orbit 128 * 4096 = 524,288 pair scan.
        assert!(cast_visits[3] < 2_500, "unexpected cast cell visits: {cast_visits:?}");
    });
    // Verify `wake_edited_colliders` preserves `VoxelManifolds` workspace (no ColliderChanges::SHAPE).
    let ws_scene = initialize(jni(), class(), 0., -9.81, 0., 0.);
    upload(
        &env,
        ws_scene,
        IVec3::ZERO,
        &[(IVec3::ZERO, solid), (IVec3::X, solid), (IVec3::X * 8, solid)],
        true,
        -1,
    );
    create_sublevel(
        jni(),
        class(),
        ws_scene,
        9,
        doubles(&env, &[0.5, 1.499, 0.5, 0., 0., 0., 1.]),
    );
    let ship_voxel = IVec3::X * 32;
    set_bounds(jni(), class(), ws_scene, 9, 32, 0, 0, 32, 0, 0);
    set_com(jni(), class(), ws_scene, 9, 32.5, 0.5, 0.5);
    set_mass(
        jni(),
        class(),
        ws_scene,
        9,
        1.,
        doubles(&env, &[0.; 3]),
        doubles(&env, &[1., 0., 0., 0., 1., 0., 0., 0., 1.]),
    );
    upload(&env, ws_scene, ship_voxel, &[(ship_voxel, solid)], false, 9);
    step(jni(), class(), ws_scene, 0.05);
    super::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_changeBlock(
        jni(),
        class(),
        ws_scene,
        1,
        0,
        0,
        0,
    );
    with_handle(ws_scene, |s| {
        let mut sim = s.sim_data.write().unwrap();
        let mut sable = s.sable_data.write().unwrap();
        super::wake_edited_colliders(&mut sim, &mut sable, 0.005);
        assert!(sim.collider_set.take_modified().is_empty());
        assert!(!body(&sim, 9).unwrap().is_sleeping());
    });
    step(jni(), class(), ws_scene, 0.05);
    with_handle(ws_scene, |s| {
        let sim = s.sim_data.read().unwrap();
        let co = s.sable_data.read().unwrap().level_colliders[&9].collider;
        let impulse: Real = sim
            .narrow_phase
            .contact_pairs_with(co)
            .flat_map(|p| p.manifolds())
            .flat_map(|m| &m.points)
            .map(|pt| pt.data.warmstart_impulse)
            .sum();
        assert!(impulse > 0.0);
    });
    dispose(jni(), class(), ws_scene);
    dispose(jni(), class(), scene);
}

#[test]
fn exposed_floor_rim_keeps_its_support_contacts() {
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let scene = initialize(jni(), class(), 0., 0., 0., 0.);
    let floor = packed_voxel(&env, false, &[UNIT_BOX]) | 3;
    let partial = packed_voxel(&env, false, &[[0., 0., 0., 1., 1., 0.55]]) | 3;
    let hull = packed_voxel(&env, false, &[[0., 0., 0.82, 0.1, 1., 0.92]]) | 3;
    let p = IVec3::X * 32;
    create_sublevel(
        jni(),
        class(),
        scene,
        1,
        doubles(&env, &[0., 0., 0., 0., 0., 0., 1.]),
    );
    set_bounds(jni(), class(), scene, 1, 32, 0, 0, 32, 0, 0);
    set_com(jni(), class(), scene, 1, 32., 0., 0.);
    upload(&env, scene, p, &[(p, hull)], false, 1);
    let data = &voxel_scene(scene).unwrap().sable_data;
    let support = || {
        raw_contacts(
            scene,
            &LevelCollider::new(None, data),
            &LevelCollider::new(Some(1), data),
            Pose::translation(0.998, 0.9995, 0.),
        )
        .into_iter()
        .filter(|m| m.local_n1 == Vec3::Y && !m.points.is_empty())
        .count()
    };
    upload(&env, scene, IVec3::ZERO, &[(IVec3::ZERO, floor)], true, -1);
    assert_eq!(support(), 1);
    upload(
        &env,
        scene,
        IVec3::ZERO,
        &[(IVec3::ZERO, floor), (IVec3::X, partial)],
        true,
        -1,
    );
    assert_eq!(support(), 1);
    dispose(jni(), class(), scene);
}

#[test]
fn section_transfers_preserve_the_current_payload() {
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let scene = initialize(jni(), class(), 0., 0., 0., 0.);
    let block = packed_voxel(&env, false, &[UNIT_BOX]) | 3;
    let p = IVec3::X * 32;
    let key = p >> 4;
    for id in [1, 2] {
        create_sublevel(
            jni(),
            class(),
            scene,
            id,
            doubles(&env, &[0., 0., 0., 0., 0., 0., 1.]),
        );
        set_com(jni(), class(), scene, id, 32., 0., 0.);
        set_bounds(jni(), class(), scene, id, 32, 0, 0, 47, 15, 15);
    }
    upload(&env, scene, p, &[(p, block)], false, 1);
    set_bounds(jni(), class(), scene, 1, 48, 0, 0, 63, 15, 15);
    with_handle(scene, |s| {
        let d = s.sable_data.read().unwrap();
        assert!(!d.section_owners.contains_key(&key));
        assert!(d.unclaimed.blocks.contains_key(&key));
        assert!(d.level_colliders[&1].surface.bounds().is_none());
    });
    set_bounds(jni(), class(), scene, 2, 32, 0, 0, 47, 15, 15);
    let unload = |id| remove_section(scene, key, Some(id));
    unload(1);
    unload(-1);
    remove_section(scene, key, None);
    let sphere = Ball::new(0.1);
    with_handle(scene, |s| {
        let sim = s.sim_data.read().unwrap();
        let d = s.sable_data.read().unwrap();
        assert_eq!(d.section_owners[&key], 2);
        assert_eq!(d.level_colliders[&2].surface.bounds(), Some((p, p)));
        drop(d);
        let query = sim.narrow_phase.query_dispatcher();
        let terrain = LevelCollider::new(None, &s.sable_data);
        assert!(
            !query
                .intersection_test(&Pose::translation(32.5, 0.5, 0.5), &terrain, &sphere)
                .unwrap()
                .intersecting
        );
    });
    upload(&env, scene, p, &[(p, block)], false, 1);
    upload(&env, scene, p, &[(p, block)], false, 2);
    unload(1);
    Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_removeSubLevel(jni(), class(), scene, 1);
    with_handle(scene, |s| {
        let d = s.sable_data.read().unwrap();
        assert_eq!(d.section_owners[&key], 2);
        assert!(d.level_colliders[&2].chunk_map.blocks.contains_key(&key));
    });
    upload(&env, scene, p, &[(p, block)], true, -1);
    unload(2);
    with_handle(scene, |s| {
        assert_eq!(s.sable_data.read().unwrap().terrain.bounds(), Some((p, p)))
    });
    dispose(jni(), class(), scene);
}

#[test]
fn empty_section_claims_and_invalid_replacements_preserve_page_ownership() {
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let scene = initialize(jni(), JClass::default(), 0., 0., 0., 0.);
    let p = IVec3::splat(-16);
    let key = p >> 4;
    upload(&env, scene, p, &[], false, -1);
    create_sublevel(
        jni(),
        JClass::default(),
        scene,
        5,
        doubles(&env, &[0., 0., 0., 0., 0., 0., 1.]),
    );
    set_bounds(
        jni(),
        JClass::default(),
        scene,
        5,
        -16,
        -16,
        -16,
        -1,
        -1,
        -1,
    );
    let material = packed_voxel(&env, false, &[UNIT_BOX]);
    upload(
        &env,
        scene,
        p,
        &[(p, material | 3), (IVec3::splat(-1), 65535)],
        true,
        -1,
    );
    with_handle(scene, |s| {
        let d = s.sable_data.read().unwrap();
        assert_eq!(d.section_owners[&key], 5);
        assert!(!d.unclaimed.blocks.contains_key(&key));
        assert!(!d.uploaded_materials.contains(&((material as u32) >> 16)));
        assert!(d.level_colliders[&5].chunk_map.blocks.contains_key(&key));
        assert!(d.level_colliders[&5].chunk_map.occupied.bounds().is_none());
        assert!(!d.main_level_chunks.blocks.contains_key(&key));
    });
    upload(&env, scene, p, &[(p, material | 3)], true, -1);
    upload(&env, scene, p, &[], true, -1);
    with_handle(scene, |s| {
        let d = s.sable_data.read().unwrap();
        assert_eq!(
            d.dirty,
            [(Some(5), p, IVec3::splat(-1)), (None, p, IVec3::splat(-1))]
        );
        assert!(d.main_level_chunks.blocks.contains_key(&key));
        assert!(d.terrain.bounds().is_none());
    });
    dispose(jni(), JClass::default(), scene);
}

#[test]
fn floor_edits_wake_overlapping_sleepers() {
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let scene = initialize(jni(), class(), 0., -10., 0., 0.);
    let block = packed_voxel(&env, false, &[UNIT_BOX]) | 3;
    upload(&env, scene, IVec3::ZERO, &[(IVec3::ZERO, block)], true, -1);
    create_box(
        jni(),
        class(),
        scene,
        1,
        1.,
        0.5,
        0.5,
        0.5,
        doubles(&env, &[0.5, 1.5, 0.5, 0., 0., 0., 1.]),
    );
    for _ in 0..120 {
        step(jni(), class(), scene, 0.05);
    }
    with_handle(scene, |s| {
        assert!(body(&s.sim_data.read().unwrap(), 1).unwrap().is_sleeping())
    });
    Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_changeBlock(
        jni(),
        class(),
        scene,
        0,
        0,
        0,
        0,
    );
    step(jni(), class(), scene, 0.05);
    with_handle(scene, |s| {
        let sim = s.sim_data.read().unwrap();
        let rb = body(&sim, 1).unwrap();
        assert!(!rb.is_sleeping());
        assert!(rb.linvel().y < -0.4);
    });
    dispose(jni(), class(), scene);
}

#[test]
fn material_edits_refresh_uploaded_voxels_and_contact_impulses() {
    use voxel_collider::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_clearVoxelColliderBoxes as clear;
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let handle = initialize(jni(), class(), 0., 0., 0., 0.);
    let scene = voxel_scene(handle).unwrap();
    let material = packed_voxel(&env, false, &[]);
    let index = (material >> 16) - 1;
    upload(
        &env,
        handle,
        IVec3::ZERO,
        &[(IVec3::ZERO, material | 3)],
        true,
        -1,
    );
    use rapier3d::pipeline::PhysicsHooks as _;
    let rev = || {
        scene
            .sim_data
            .read()
            .unwrap()
            .physics_hooks
            .scene_geometry_revision()
    };
    let before = rev();
    assert!(scene.sable_data.read().unwrap().terrain.bounds().is_none());
    voxel_box(jni(), class(), index, doubles(&env, &UNIT_BOX));
    assert!(rev() > before);
    assert_eq!(
        scene.sable_data.read().unwrap().terrain.bounds(),
        Some((IVec3::ZERO, IVec3::ZERO))
    );
    let floor = LevelCollider::new(None, &scene.sable_data);
    let cube = Cuboid::new(Vec3::splat(0.5));
    let pose = Pose::translation(0.5, 1.499, 0.5);
    let mut m = Vec::<ContactManifold>::new();
    let mut workspace = None;
    let contacts = |m: &mut Vec<ContactManifold>, workspace: &mut _| {
        let sim = scene.sim_data.read().unwrap();
        sim.narrow_phase
            .query_dispatcher()
            .contact_manifolds(&pose, &floor, &cube, 0.005, m, workspace)
            .unwrap();
    };
    contacts(&mut m, &mut workspace);
    for pt in &mut m[0].points {
        pt.data.warmstart_impulse = 17.;
    }
    clear(jni(), class(), index);
    assert!(scene.sable_data.read().unwrap().terrain.bounds().is_none());
    voxel_box(
        jni(),
        class(),
        index,
        doubles(&env, &[0., 0.1, 0., 1., 1., 1.]),
    );
    contacts(&mut m, &mut workspace);
    assert!(!m[0].points.is_empty());
    assert!(m[0].points.iter().all(|pt| pt.data.warmstart_impulse == 0.));
    let water = packed_voxel(&env, true, &[UNIT_BOX]);
    upload(
        &env,
        handle,
        IVec3::ZERO,
        &[(IVec3::ZERO, water | 4)],
        true,
        -1,
    );
    assert!(scene.sable_data.read().unwrap().liquid.bounds().is_some());
    clear(jni(), class(), (water >> 16) - 1);
    assert!(scene.sable_data.read().unwrap().liquid.bounds().is_none());
    dispose(jni(), class(), handle);
}

#[test]
fn whole_i32_domain_encloses_opposite_section_extremes() {
    let mut scene = SableSceneData::default();
    let mut hull = ActiveLevelColliderInfo::new(ColliderHandle::default());
    hull.local_bounds = Some((IVec3::MIN, IVec3::MAX));
    let near_max = IVec3::MAX - IVec3::splat(23);
    hull.center_of_mass = Some(near_max.as_dvec3());
    hull.surface
        .edit(IVec3::MAX >> 4, |m| m.set(IVec3::MAX, true));
    let target = IVec3::splat(23);
    scene.terrain.edit(target >> 4, |m| m.set(target, true));
    assert_eq!(
        algo::find_collision_pairs(&hull, None, &Pose::IDENTITY, 0.005, &scene),
        [(target, IVec3::MAX)]
    );
}

#[test]
fn poisoned_simulation_rejects_published_motion() {
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let handle = initialize(jni(), class(), 0., 0., 0., 0.);
    create_box(
        jni(),
        class(),
        handle,
        1,
        1.,
        0.5,
        0.5,
        0.5,
        doubles(&env, &[0., 1., 0., 0., 0., 0., 1.]),
    );
    let scene = voxel_scene(handle).unwrap();
    let out = doubles(&env, &[0.; 6]);
    {
        let _sim = scene.sim_data.write().unwrap();
        assert_eq!(
            motion(
                jni(),
                class(),
                handle,
                1,
                env.new_local_ref(&out).unwrap().into()
            ),
            JNI_TRUE
        );
    }
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _sim = scene.sim_data.write().unwrap();
            panic!("simulation interrupted");
        }))
        .is_err()
    );
    assert_eq!(motion(jni(), class(), handle, 1, out), JNI_FALSE);
    assert!(scene.poisoned.load(Ordering::Acquire));
    step(jni(), class(), handle, 0.05);
    assert!(env.exception_check().unwrap());
    env.exception_clear().unwrap();
    dispose(jni(), class(), handle);
}

#[test]
fn rotating_voxel_sweeps_into_a_floor_between_its_endpoints() {
    use rapier3d::parry::query::NonlinearRigidMotion;
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let handle = initialize(jni(), class(), 0., 0., 0., 0.);
    let block = packed_voxel(&env, false, &[UNIT_BOX]) | 3;
    let ship_cell = IVec3::X * 34;
    upload(&env, handle, IVec3::ZERO, &[(IVec3::ZERO, block)], true, -1);
    create_sublevel(
        jni(),
        class(),
        handle,
        1,
        doubles(&env, &[0.5, 3., 0.5, 0., 0., 0., 1.]),
    );
    set_bounds(jni(), class(), handle, 1, 34, 0, 0, 34, 0, 0);
    set_com(jni(), class(), handle, 1, 32.5, 0.5, 0.5);
    upload(&env, handle, ship_cell, &[(ship_cell, block)], false, 1);
    with_handle(handle, |s| {
        let sim = s.sim_data.read().unwrap();
        let d = sim.narrow_phase.query_dispatcher();
        let floor = LevelCollider::new(None, &s.sable_data);
        let ship = LevelCollider::new(Some(1), &s.sable_data);
        let fixed = NonlinearRigidMotion::identity();
        let spin = NonlinearRigidMotion::new(
            Pose::translation(0.5, 3., 0.5),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::NEG_Z * std::f32::consts::PI,
        );
        for hit in [
            d.cast_shapes_nonlinear(&fixed, &floor, &spin, &ship, 0., 1., true)
                .unwrap()
                .unwrap(),
            d.cast_shapes_nonlinear(&spin, &ship, &fixed, &floor, 0., 1., true)
                .unwrap()
                .unwrap()
                .swapped(),
        ] {
            assert!((0.2..0.5).contains(&hit.time_of_impact));
            let contact = spin
                .position_at_time(hit.time_of_impact)
                .transform_point(hit.witness2);
            assert!(contact.distance(hit.witness1) < 0.001);
            assert!((0.0..=1.001).contains(&contact.y));
        }
    });
    dispose(jni(), class(), handle);
}

#[test]
fn mounted_contraption_starts_at_the_supplied_world_pose() {
    use contraptions::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_createKinematicContraption as create;
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let handle = initialize(jni(), class(), 0., 0., 0., 0.);
    create_box(
        jni(),
        class(),
        handle,
        1,
        1.,
        0.5,
        0.5,
        0.5,
        doubles(&env, &[3., 1., 2., 0., 2., 0., 0.]),
    );
    create(
        jni(),
        class(),
        handle,
        1,
        2,
        doubles(&env, &[10., 2., 4., 0., 0., 0., 3.]),
    );
    with_handle(handle, |s| {
        let sim = s.sim_data.read().unwrap();
        let d = s.sable_data.read().unwrap();
        let c = &sim.collider_set[d.level_colliders[&2].collider];
        assert_eq!(c.position().translation, Vec3::new(10., 2., 4.));
        assert_eq!(c.position().rotation, Quat::IDENTITY);
        assert_eq!(
            c.position_wrt_parent().unwrap().translation,
            Vec3::new(-7., 1., -2.)
        );
    });
    remove_box(jni(), class(), handle, 1);
    with_handle(handle, |s| {
        assert!(
            !s.sable_data
                .read()
                .unwrap()
                .level_colliders
                .contains_key(&2)
        )
    });
    dispose(jni(), class(), handle);
}

#[test]
fn rotary_frames_use_unit_axes_after_companion_sync() {
    let env = vm().attach_current_thread().unwrap();
    let jni = || vm().get_env().unwrap();
    let class = JClass::default;
    let handle = initialize(jni(), class(), 0., 0., 0., 0.);
    create_box(
        jni(),
        class(),
        handle,
        1,
        1.,
        0.5,
        0.5,
        0.5,
        doubles(&env, &[0., 0., 0., 0., 0., 0., 1.]),
    );
    let joint = joints::Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_addRotaryConstraint(
        jni(),
        class(),
        handle,
        -1,
        1,
        0.,
        0.,
        0.,
        0.,
        0.,
        0.,
        0.,
        4.,
        0.,
        0.,
        0.,
        -3.,
    );
    assert!(joint >= 0);
    Java_dev_ryanhcode_sable_physics_impl_rapier_Rapier3D_tick(jni(), class(), handle, 0.05);
    with_handle(handle, |s| {
        let sim = s.sim_data.read().unwrap();
        let data = &sim.impulse_joint_set.iter().next().unwrap().1.data;
        assert!(data.local_axis1().distance(Vec3::Y) < 1.0e-6);
        assert!(data.local_axis2().distance(Vec3::NEG_Z) < 1.0e-6);
        assert!(
            data.local_frame1.rotation.is_normalized()
                && data.local_frame2.rotation.is_normalized()
        );
    });
    dispose(jni(), class(), handle);
}
