use criterion::{Criterion, criterion_group, criterion_main};
use marten::Real;
use rapier3d::glamx::{DVec3, IVec3};
use rapier3d::math::Pose3;
use rapier3d::prelude::ColliderHandle;
use sable_rapier::ActiveLevelColliderInfo;
use sable_rapier::algo::find_collision_pairs;
use sable_rapier::sparse::SectionIndex;
use std::hint::black_box;

fn setup_sphere() -> SectionIndex {
    let mut surface = SectionIndex::default();
    for x in 0..128 {
        for y in 0..128 {
            for z in 0..128 {
                let dx = x as f64 - 64.5;
                let dy = y as f64 - 64.5;
                let dz = z as f64 - 64.5;
                if dx * dx + dy * dy + dz * dz <= 63.5 * 63.5 {
                    let p = IVec3::new(x, y, z);
                    surface.edit(p >> 4, |mask| mask.set(p, true));
                }
            }
        }
    }
    surface
}

fn sphere(min: IVec3, max: IVec3, com: DVec3) -> ActiveLevelColliderInfo {
    ActiveLevelColliderInfo {
        local_bounds: Some((min, max)),
        center_of_mass: Some(com),
        surface: setup_sphere(),
        ..ActiveLevelColliderInfo::new(ColliderHandle::default())
    }
}

fn benchmark_find_collision_pairs(c: &mut Criterion) {
    let sable_body_a = sphere(IVec3::ZERO, IVec3::splat(128), DVec3::splat(62.5));
    let sable_body_b = sphere(
        IVec3::new(128, 0, 0),
        IVec3::new(256, 128, 128),
        DVec3::new(192.5, 64.5, 64.5),
    );
    let scene = Default::default();
    let prediction = 0.0 as Real;

    let mut group = c.benchmark_group("find_pairs");
    for penetration in [0.0, 0.5, 1.0] {
        group.throughput(criterion::Throughput::Elements(1));
        group.bench_with_input(
            criterion::BenchmarkId::from_parameter(penetration),
            &penetration,
            |b, &penetration| {
                let pose = Pose3::translation(124.25 - penetration * 8.0, 0.0, 0.0);
                b.iter(|| {
                    let result = find_collision_pairs(
                        &sable_body_a,
                        Some(&sable_body_b),
                        &pose,
                        prediction,
                        &scene,
                    );
                    black_box(result)
                });
            },
        );
    }
}

criterion_group!(benches, benchmark_find_collision_pairs);
criterion_main!(benches);