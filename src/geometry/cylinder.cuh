#pragma once
#include "geometry/hittable.cuh"

// Finite cylinder aligned along `axis` (unit vector), centered at `center`.
// Extends from -half_height to +half_height along the axis.
// Includes top and bottom caps.
__device__ inline bool hit_cylinder(const CylinderData& cyl, const Ray& r,
                                     float t_min, float t_max, HitRecord& rec) {
    vec3 axis = normalize(cyl.axis);
    vec3 oc = r.origin - cyl.center;

    float d_dot_a = dot(r.direction, axis);
    float oc_dot_a = dot(oc, axis);

    vec3 d_perp = r.direction - d_dot_a * axis;
    vec3 oc_perp = oc - oc_dot_a * axis;

    float a = dot(d_perp, d_perp);
    float half_b = dot(d_perp, oc_perp);
    float c = dot(oc_perp, oc_perp) - cyl.radius * cyl.radius;

    bool found = false;
    float best_t = t_max;
    vec3 best_normal;

    // Side surface
    float disc = half_b * half_b - a * c;
    if (disc >= 0.0f && a > 1e-8f) {
        float sqrtd = sqrtf(disc);
        for (int i = 0; i < 2; i++) {
            float t = (-half_b + (i == 0 ? -sqrtd : sqrtd)) / a;
            if (t >= t_min && t < best_t) {
                vec3 p = r.at(t);
                float h = dot(p - cyl.center, axis);
                if (h >= -cyl.half_height && h <= cyl.half_height) {
                    best_t = t;
                    best_normal = normalize((p - cyl.center) - h * axis);
                    found = true;
                }
            }
        }
    }

    // Caps (top and bottom)
    for (int side = -1; side <= 1; side += 2) {
        vec3 cap_center = cyl.center + (float)side * cyl.half_height * axis;
        vec3 cap_normal = (float)side * axis;
        float denom = dot(r.direction, cap_normal);
        if (fabsf(denom) < 1e-8f) continue;

        float t = dot(cap_center - r.origin, cap_normal) / denom;
        if (t >= t_min && t < best_t) {
            vec3 p = r.at(t);
            if ((p - cap_center).length_squared() <= cyl.radius * cyl.radius) {
                best_t = t;
                best_normal = cap_normal;
                found = true;
            }
        }
    }

    if (!found) return false;
    rec.t = best_t;
    rec.point = r.at(best_t);
    rec.set_face_normal(r, best_normal);
    return true;
}
