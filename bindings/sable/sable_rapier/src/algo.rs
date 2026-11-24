// Formal source pin: formal/RapierVerify/SparseVoxelIndex.lean sha256:8e565e690aac57fce11410f4bf3d559e9ede4c1d598d36fe8ba7e3d57f48cf78
use crate::ActiveLevelColliderInfo;
use crate::scene::SableSceneData;
use crate::sparse::BlockRange;
use rapier3d::glamx::{DVec3, IVec3, Pose3, Vec3, Vec3A};
use rapier3d::na::SimdComplexField;

/// Emit body cells in local octant order. Terrain cells within each body cell are ordered by
/// 64-block tile, then by coordinate. Both orders affect material callbacks.
pub fn find_collision_pairs(
    body: &ActiveLevelColliderInfo,
    other: Option<&ActiveLevelColliderInfo>,
    pose: &Pose3,
    prediction: f32,
    scene: &SableSceneData,
) -> Vec<(IVec3, IVec3)> {
    let target = other.map_or(&scene.terrain, |b| &b.surface);
    let Some((target_lo, target_hi)) = target.bounds() else {
        return Vec::new();
    };
    let min = body.local_bounds.unwrap().0;
    let source_com = body.center_of_mass.unwrap();
    let com = other.map_or(DVec3::ZERO, |b| b.center_of_mass.unwrap());
    let grid = other.map_or(IVec3::ZERO, |b| b.local_bounds.unwrap().0);
    let max_shift = other.map_or(6, |b| b.tree_height() as i32);
    let height = body.tree_height();

    let limits = |lower: Vec3, upper: Vec3, dist: f32| {
        let shift = (((2.0 * dist).simd_ln() / 2.0f32.simd_ln()).floor() as i32).min(max_shift);
        let mask = (1i64 << shift) - 1;
        let lo = ((lower - dist).as_dvec3() + com).floor().as_ivec3();
        let hi = ((upper + dist).as_dvec3() + com).floor().as_ivec3();
        (
            IVec3::from_array(std::array::from_fn(|i| {
                (i64::from(grid[i]) + ((i64::from(lo[i]) - i64::from(grid[i])) & !mask))
                    .max(i32::MIN as i64) as i32
            })),
            IVec3::from_array(std::array::from_fn(|i| {
                (i64::from(grid[i]) + ((i64::from(hi[i]) - i64::from(grid[i])) | mask))
                    .min(i32::MAX as i64) as i32
            })),
        )
    };
    let envelope = |p: IVec3, depth: u32| {
        let size = 1i64 << depth;
        let center = DVec3::from_array(std::array::from_fn(|i| {
            let aligned = (i64::from(p[i]) - i64::from(min[i])) & !(size - 1);
            (i64::from(min[i]) + aligned) as f64 + size as f64 * 0.5 - source_com[i]
        }));
        let center = pose.transform_point(center.as_vec3());
        limits(center, center, size as f32 * 0.5 * 1.7321 + prediction)
    };
    let r = pose.rotation;
    let axis = Vec3A::new(r.x, r.y, r.z);
    let scale = r.w * r.w - axis.dot(axis);
    let mut pairs = Vec::new();
    body.surface.sections(
        |a, b| {
            let (lo, hi) = if a == b {
                envelope(a, 0)
            } else {
                let a = Vec3A::from((a.as_dvec3() + 0.5 - source_com).as_vec3());
                let b = Vec3A::from((b.as_dvec3() + 0.5 - source_com).as_vec3());
                // Enclose each rounded term of q*v separately. Each component of a term
                // is monotone in each input coordinate, so its extrema occur at corners.
                let positive = axis.cmpge(Vec3A::ZERO);
                let da = axis * (Vec3A::select(positive, a, b).dot(axis) * 2.0);
                let db = axis * (Vec3A::select(positive, b, a).dot(axis) * 2.0);
                let mut cross_lo = Vec3A::splat(f32::INFINITY);
                let mut cross_hi = Vec3A::splat(f32::NEG_INFINITY);
                for x in [a.x, b.x] {
                    for y in [a.y, b.y] {
                        for z in [a.z, b.z] {
                            let v = axis.cross(Vec3A::new(x, y, z)) * (r.w * 2.0);
                            cross_lo = cross_lo.min(v);
                            cross_hi = cross_hi.max(v);
                        }
                    }
                }
                let lower = (a * scale).min(b * scale) + da.min(db) + cross_lo;
                let upper = (a * scale).max(b * scale) + da.max(db) + cross_hi;
                limits(
                    Vec3::from(lower) + pose.translation,
                    Vec3::from(upper) + pose.translation,
                    0.5 * 1.7321 + prediction,
                )
            };
            let q = BlockRange::new(lo, hi);
            q.meets(target_lo, target_hi) && target.query(&q, |_| true)
        },
        |origin, mask| {
            mask.query(origin, [u16::MAX; 3], &mut |p| {
                let (lo, hi) = envelope(p, 0);
                let start = pairs.len();
                target.query(&BlockRange::new(lo, hi), |cell| {
                    pairs.push((cell, p));
                    false
                });
                if pairs.len() > start {
                    // A witness inside an ancestor envelope certifies its nonempty query directly.
                    // With rounded transforms a leaf envelope need not nest inside every ancestor.
                    let witness = pairs[start].0;
                    for depth in 1..=height {
                        let (lo, hi) = envelope(p, depth);
                        if !(lo.cmple(witness).all() && witness.cmple(hi).all())
                            && !target.query(&BlockRange::new(lo, hi), |_| true)
                        {
                            pairs.truncate(start);
                            break;
                        }
                    }
                }
                false
            })
        },
    );
    pairs.sort_unstable_by(|(ta, a), (tb, b)| {
        let a = a.as_uvec3().wrapping_sub(min.as_uvec3());
        let b = b.as_uvec3().wrapping_sub(min.as_uvec3());
        let d = a ^ b;
        if d != rapier3d::glamx::UVec3::ZERO {
            let axis = (0..3)
                .max_by_key(|&i| (32 - d[i].leading_zeros(), i))
                .unwrap();
            return a[axis].cmp(&b[axis]);
        }
        if other.is_none() {
            let order = (*ta >> 6i32).to_array().cmp(&(*tb >> 6i32).to_array());
            if !order.is_eq() {
                return order;
            }
        }
        ta.to_array().cmp(&tb.to_array())
    });
    pairs
}
