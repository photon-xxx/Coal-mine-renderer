#pragma once
#include <curand_kernel.h>
#include "core/vec3.cuh"

__device__ inline float random_float(curandState* state) {
    return curand_uniform(state);
}

__device__ inline float random_float(curandState* state, float lo, float hi) {
    return lo + (hi - lo) * curand_uniform(state);
}

__device__ inline vec3 random_in_unit_sphere(curandState* state) {
    vec3 p;
    do {
        p = vec3(random_float(state, -1, 1),
                 random_float(state, -1, 1),
                 random_float(state, -1, 1));
    } while (p.length_squared() >= 1.0f);
    return p;
}

__device__ inline vec3 random_unit_vector(curandState* state) {
    return normalize(random_in_unit_sphere(state));
}

__device__ inline vec3 random_cosine_hemisphere(curandState* state, const vec3& normal) {
    vec3 dir = normalize(normal + random_unit_vector(state));
    return dot(dir, normal) > 0.0f ? dir : -dir;
}

__device__ inline vec3 random_on_hemisphere(curandState* state, const vec3& normal) {
    vec3 on_sphere = random_unit_vector(state);
    return dot(on_sphere, normal) > 0.0f ? on_sphere : -on_sphere;
}

// Build an orthonormal basis from a normal vector
__device__ inline void build_onb(const vec3& n, vec3& tangent, vec3& bitangent) {
    vec3 a = fabsf(n.x) > 0.9f ? vec3(0, 1, 0) : vec3(1, 0, 0);
    bitangent = normalize(cross(n, a));
    tangent = cross(bitangent, n);
}

// Cosine-weighted hemisphere sampling (returns direction in world space)
__device__ inline vec3 cosine_sample_hemisphere(curandState* state, const vec3& normal) {
    float r1 = random_float(state);
    float r2 = random_float(state);
    float phi = 2.0f * 3.14159265f * r1;
    float cos_theta = sqrtf(1.0f - r2);
    float sin_theta = sqrtf(r2);

    vec3 tangent, bitangent;
    build_onb(normal, tangent, bitangent);

    return normalize(sin_theta * cosf(phi) * tangent +
                     sin_theta * sinf(phi) * bitangent +
                     cos_theta * normal);
}
