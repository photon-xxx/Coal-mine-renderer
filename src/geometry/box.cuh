#pragma once
#include "geometry/hittable.cuh"

// Axis-aligned box centered at `center` with half-extents `half_size`.
__device__ inline bool hit_box(const BoxData& b, const Ray& r,
                                float t_min, float t_max, HitRecord& rec) {
    vec3 lo = b.center - b.half_size;
    vec3 hi = b.center + b.half_size;

    float tmin = t_min, tmax = t_max;
    int hit_axis = -1;
    int hit_sign = 0;

    for (int a = 0; a < 3; a++) {
        float inv_d = 1.0f / (&r.direction.x)[a];
        float t0 = ((&lo.x)[a] - (&r.origin.x)[a]) * inv_d;
        float t1 = ((&hi.x)[a] - (&r.origin.x)[a]) * inv_d;
        int s0 = (inv_d >= 0.0f) ? -1 : 1;
        if (inv_d < 0.0f) { float tmp = t0; t0 = t1; t1 = tmp; }
        if (t0 > tmin) { tmin = t0; hit_axis = a; hit_sign = s0; }
        if (t1 < tmax) { tmax = t1; }
        if (tmax <= tmin) return false;
    }

    if (hit_axis < 0) return false;

    rec.t = tmin;
    rec.point = r.at(tmin);
    vec3 outward_n(0);
    (&outward_n.x)[hit_axis] = (float)hit_sign;
    rec.set_face_normal(r, outward_n);
    return true;
}
