#pragma once
#include "geometry/hittable.cuh"

__device__ inline bool hit_plane(const PlaneData& p, const Ray& r,
                                  float t_min, float t_max, HitRecord& rec) {
    float denom = dot(p.normal, r.direction);
    if (fabsf(denom) < 1e-8f) return false;

    float t = dot(p.point - r.origin, p.normal) / denom;
    if (t < t_min || t > t_max) return false;

    rec.t = t;
    rec.point = r.at(t);
    rec.set_face_normal(r, p.normal);
    return true;
}
