#pragma once
#include "core/vec3.cuh"
#include "core/ray.cuh"

struct Camera {
    vec3 origin;
    vec3 lower_left_corner;
    vec3 horizontal;
    vec3 vertical;
    vec3 u, v, w;

    __host__ void init(vec3 lookfrom, vec3 lookat, vec3 vup,
                       float vfov_deg, float aspect_ratio) {
        float theta = vfov_deg * 3.14159265f / 180.0f;
        float h = tanf(theta / 2.0f);
        float viewport_height = 2.0f * h;
        float viewport_width = aspect_ratio * viewport_height;

        w = normalize(lookfrom - lookat);
        u = normalize(cross(vup, w));
        v = cross(w, u);

        origin = lookfrom;
        horizontal = viewport_width * u;
        vertical = viewport_height * v;
        lower_left_corner = origin - horizontal * 0.5f - vertical * 0.5f - w;
    }

    __device__ Ray get_ray(float s, float t) const {
        vec3 dir = normalize(lower_left_corner + s * horizontal + t * vertical - origin);
        return Ray(origin, dir);
    }
};
