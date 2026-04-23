#pragma once
#include "core/vec3.cuh"
#include "core/ray.cuh"

struct HitRecord {
    float t;
    vec3 point;
    vec3 normal;
    bool front_face;
    int material_id;

    __device__ void set_face_normal(const Ray& r, const vec3& outward_normal) {
        front_face = dot(r.direction, outward_normal) < 0.0f;
        normal = front_face ? outward_normal : -outward_normal;
    }
};

// ---------- Geometry type tag ----------
enum class GeomType : int { SPHERE = 0, PLANE, CYLINDER, BOX, TRIANGLE };

struct SphereData   { vec3 center; float radius; };
struct PlaneData    { vec3 point;  vec3 normal; };
struct CylinderData { vec3 center; vec3 axis; float radius; float half_height; };
struct BoxData      { vec3 center; vec3 half_size; };
struct TriangleData { int v0, v1, v2; int n0, n1, n2; };

struct SceneObject {
    GeomType type;
    int material_id;
    union {
        SphereData   sphere;
        PlaneData    plane;
        CylinderData cylinder;
        BoxData      box;
        TriangleData triangle;
    };
};

// ---------- AABB for BVH ----------
struct AABB {
    vec3 lo, hi;

    __host__ __device__ AABB() : lo(1e30f), hi(-1e30f) {}
    __host__ __device__ AABB(const vec3& a, const vec3& b) : lo(vmin(a, b)), hi(vmax(a, b)) {}

    __host__ __device__ AABB merge(const AABB& other) const {
        return AABB(vmin(lo, other.lo), vmax(hi, other.hi));
    }
    __host__ __device__ float surface_area() const {
        vec3 d = hi - lo;
        return 2.0f * (d.x * d.y + d.y * d.z + d.z * d.x);
    }
    __device__ bool hit(const Ray& r, float t_min, float t_max) const {
        for (int a = 0; a < 3; a++) {
            float org = (&r.origin.x)[a];
            float dir = (&r.direction.x)[a];
            float inv_d = 1.0f / dir;
            float t0 = ((&lo.x)[a] - org) * inv_d;
            float t1 = ((&hi.x)[a] - org) * inv_d;
            if (inv_d < 0.0f) { float tmp = t0; t0 = t1; t1 = tmp; }
            t_min = t0 > t_min ? t0 : t_min;
            t_max = t1 < t_max ? t1 : t_max;
            if (t_max <= t_min) return false;
        }
        return true;
    }
};

// compute_aabb() is defined in bvh.cuh
