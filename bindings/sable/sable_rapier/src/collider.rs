use crate::ActiveLevelColliderInfo;
use crate::scene::{LevelColliderID, SableSceneData, SimulationSceneData};
use rapier3d::dynamics::MassProperties;
use rapier3d::geometry::{Shape, ShapeType, SharedShape, TypedShape};
use rapier3d::glamx::{DVec3, IVec3};
use rapier3d::parry::bounding_volume::{Aabb, BoundingSphere};
use rapier3d::parry::query::{PointProjection, RayIntersection};
use rapier3d::prelude::*;
use std::f32::consts::PI;
use std::sync::{Arc, RwLock, Weak};

const WORLD_SIZE: Real = 30_000_000.0;

#[derive(Debug, Clone)]
pub struct LevelCollider {
    pub id: Option<LevelColliderID>,
    scene: Weak<RwLock<SableSceneData>>,
    bounds: Option<(IVec3, IVec3, DVec3)>,
}

impl LevelCollider {
    pub fn new(id: Option<LevelColliderID>, scene: &Arc<RwLock<SableSceneData>>) -> Self {
        Self {
            id,
            scene: Arc::downgrade(scene),
            bounds: None,
        }
    }

    fn query_boxes(
        &self,
        mut meets: impl FnMut(Aabb) -> bool,
        mut visit: impl FnMut(Vec3, Cuboid),
    ) {
        let Some(scene) = self.scene.upgrade() else {
            return;
        };
        let Some(physics) = crate::get_physics_state() else {
            return;
        };
        let Ok(scene) = scene.read() else { return };
        let (chunks, com, range) = if let Some(id) = self.id {
            let Some(body) = scene.level_colliders.get(&id) else {
                return;
            };
            let (Some((lo, hi)), Some(com)) = (body.local_bounds, body.center_of_mass) else {
                return;
            };
            (&body.chunk_map, com, crate::BlockRange::new(lo, hi))
        } else {
            (
                &scene.main_level_chunks,
                DVec3::ZERO,
                crate::BlockRange::new(IVec3::MIN, IVec3::MAX),
            )
        };
        chunks.occupied.sections(
            |lo, hi| range.meets(lo, hi) && meets(compute_local_aabb_from_bounds(lo, hi, com)),
            |origin, mask| {
                mask.query(
                    origin,
                    std::array::from_fn(|i| range.axis_mask(i, origin[i])),
                    &mut |p| {
                        chunks.boxes(p, com, &physics, |_, _, center, cube, _| {
                            visit(center, cube);
                            false
                        });
                        false
                    },
                )
            },
        );
    }

    fn projection(&self, pt: Vector, solid: bool) -> (PointProjection, FeatureId) {
        let distance = std::cell::Cell::new(Real::INFINITY);
        let mut result = (
            PointProjection::new(false, Vec3::splat(Real::INFINITY)),
            FeatureId::Unknown,
        );
        self.query_boxes(
            |aabb| {
                aabb.project_local_point(pt, true)
                    .point
                    .distance_squared(pt)
                    <= distance.get()
            },
            |center, cube| {
                let local = pt - center;
                let (mut proj, feature) = cube.project_local_point_and_get_feature(local);
                if proj.is_inside && solid {
                    proj.point = local
                }
                let d = proj.point.distance_squared(local);
                if (proj.is_inside || !result.0.is_inside)
                    && (d < distance.get() || proj.is_inside && !result.0.is_inside)
                {
                    proj.point += center;
                    distance.set(d);
                    result = (proj, feature);
                }
            },
        );
        result
    }
}

pub fn compute_local_aabb_from_bounds(min: IVec3, max: IVec3, com: DVec3) -> Aabb {
    Aabb::new(
        (min.as_dvec3() - com).as_vec3(),
        (max.as_dvec3() + 1.0 - com).as_vec3(),
    )
}

pub fn update_collider_aabb(sim: &mut SimulationSceneData, info: &ActiveLevelColliderInfo) {
    let (Some((min, max)), Some(com)) = (info.local_bounds, info.center_of_mass) else {
        return;
    };

    let collider = &sim.collider_set[info.collider];
    let existing = collider.shape().as_shape::<LevelCollider>().unwrap();
    if existing.bounds.is_some_and(|(a, b, c)| {
        a == min && b == max && c.to_array().map(f64::to_bits) == com.to_array().map(f64::to_bits)
    }) {
        return;
    }
    let shape = LevelCollider {
        bounds: Some((min, max, com)),
        ..existing.clone()
    };
    let collider = &mut sim.collider_set[info.collider];
    collider.set_enabled(true);
    collider.set_shape(SharedShape::new(shape));
}

impl RayCast for LevelCollider {
    fn cast_local_ray_and_get_normal(
        &self,
        ray: &rapier3d::parry::query::Ray,
        max_time_of_impact: Real,
        solid: bool,
    ) -> Option<rapier3d::parry::query::RayIntersection> {
        let limit = std::cell::Cell::new(max_time_of_impact);
        let mut best: Option<RayIntersection> = None;
        self.query_boxes(
            |bounds| bounds.cast_local_ray(ray, limit.get(), true).is_some(),
            |center, cube| {
                let ray = Ray::new(ray.origin - center, ray.dir);
                if let Some(hit) = cube.cast_local_ray_and_get_normal(&ray, limit.get(), solid) {
                    limit.set(hit.time_of_impact);
                    best = Some(hit);
                }
            },
        );
        best
    }
}

impl PointQuery for LevelCollider {
    fn project_local_point(
        &self,
        pt: Vector,
        solid: bool,
    ) -> rapier3d::parry::query::PointProjection {
        self.projection(pt, solid).0
    }

    fn project_local_point_and_get_feature(
        &self,
        pt: Vector,
    ) -> (rapier3d::parry::query::PointProjection, FeatureId) {
        self.projection(pt, false)
    }
}

impl Shape for LevelCollider {
    fn compute_local_aabb(&self) -> Aabb {
        if self.id.is_none() {
            Aabb::new(
                Vec3::new(-WORLD_SIZE, -WORLD_SIZE, -WORLD_SIZE),
                Vec3::new(WORLD_SIZE, WORLD_SIZE, WORLD_SIZE),
            )
        } else {
            self.bounds
                .map(|(lo, hi, com)| compute_local_aabb_from_bounds(lo, hi, com))
                .unwrap_or_else(|| Aabb::new(Vec3::ZERO, Vec3::ZERO))
        }
    }

    fn compute_local_bounding_sphere(&self) -> BoundingSphere {
        let aabb = self.compute_local_aabb();
        BoundingSphere::new(aabb.center(), aabb.half_extents().length())
    }

    fn clone_dyn(&self) -> Box<dyn Shape> {
        Box::new(self.clone())
    }

    fn scale_dyn(&self, scale: Vector, _num_subdivisions: u32) -> Option<Box<dyn Shape>> {
        (scale == Vector::ONE).then(|| self.clone_dyn())
    }

    fn mass_properties(&self, _density: Real) -> MassProperties {
        MassProperties {
            inv_mass: 0.0,
            inv_principal_inertia: AngVector::new(0.0, 0.0, 0.0),
            local_com: Vec3::ZERO,
            principal_inertia_local_frame: Default::default(),
        }
    }

    fn shape_type(&self) -> ShapeType {
        ShapeType::Custom
    }

    fn as_typed_shape(&self) -> TypedShape<'_> {
        TypedShape::Custom(self)
    }

    fn ccd_thickness(&self) -> Real {
        Real::MAX
    }

    fn ccd_angular_thickness(&self) -> Real {
        PI / 8.0
    }
}
