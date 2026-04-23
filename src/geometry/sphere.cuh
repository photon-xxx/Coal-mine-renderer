#pragma once
#include "geometry/hittable.cuh"

__device__ inline bool hit_sphere(const SphereData& s, const Ray& r,
                                   float t_min, float t_max, HitRecord& rec) {
    vec3 oc = r.origin - s.center;
    float a = dot(r.direction, r.direction);
    float half_b = dot(oc, r.direction);
    float c = dot(oc, oc) - s.radius * s.radius;
    float disc = half_b * half_b - a * c;
    if (disc < 0.0f) return false;

    float sqrtd = sqrtf(disc);
    float root = (-half_b - sqrtd) / a;
    if (root < t_min || root > t_max) {
        root = (-half_b + sqrtd) / a;
        if (root < t_min || root > t_max) return false;
    }

    rec.t = root;
    rec.point = r.at(root);
    vec3 outward_n = (rec.point - s.center) / s.radius;
    rec.set_face_normal(r, outward_n);
    return true;
}
