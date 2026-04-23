#pragma once
#include "geometry/hittable.cuh"

__device__ inline bool hit_triangle(const TriangleData& tri,
                                     const vec3* verts, const vec3* norms,
                                     const Ray& r,
                                     float t_min, float t_max, HitRecord& rec) {
    vec3 v0 = verts[tri.v0];
    vec3 v1 = verts[tri.v1];
    vec3 v2 = verts[tri.v2];

    vec3 e1 = v1 - v0;
    vec3 e2 = v2 - v0;
    vec3 h = cross(r.direction, e2);
    float a = dot(e1, h);

    if (fabsf(a) < 1e-8f) return false;

    float f = 1.0f / a;
    vec3 s = r.origin - v0;
    float u = f * dot(s, h);
    if (u < 0.0f || u > 1.0f) return false;

    vec3 q = cross(s, e1);
    float v = f * dot(r.direction, q);
    if (v < 0.0f || u + v > 1.0f) return false;

    float t = f * dot(e2, q);
    if (t < t_min || t > t_max) return false;

    rec.t = t;
    rec.point = r.at(t);

    float w = 1.0f - u - v;
    vec3 interp_normal = normalize(norms[tri.n0] * w + norms[tri.n1] * u + norms[tri.n2] * v);
    rec.set_face_normal(r, interp_normal);

    return true;
}
