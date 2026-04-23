#pragma once
#include "core/vec3.cuh"
#include <cuda_runtime.h>

__device__ inline void world_to_uv(const vec3& p, const vec3& normal, float tiling,
                                    float& u, float& v) {
    vec3 an = vabs(normal);
    if (an.y >= an.x && an.y >= an.z) {
        u = p.x * tiling;
        v = p.z * tiling;
    } else if (an.x >= an.z) {
        u = p.z * tiling;
        v = p.y * tiling;
    } else {
        u = p.x * tiling;
        v = p.y * tiling;
    }
}

__device__ inline vec3 sample_image_color(cudaTextureObject_t texObj, float u, float v,
                                           const vec3& tint) {
    float4 val = tex2D<float4>(texObj, u, v);
    return vec3(val.x, val.y, val.z) * tint;
}

__device__ inline vec3 sample_normal_map(cudaTextureObject_t texObj, float u, float v,
                                          const vec3& geometric_normal, float strength) {
    float4 val = tex2D<float4>(texObj, u, v);
    vec3 n_ts(val.x * 2.0f - 1.0f, val.y * 2.0f - 1.0f, val.z * 2.0f - 1.0f);

    n_ts.x *= strength;
    n_ts.y *= strength;
    n_ts = normalize(n_ts);

    vec3 N = normalize(geometric_normal);
    vec3 T, B;
    if (fabsf(N.y) > 0.999f)
        T = normalize(cross(vec3(1, 0, 0), N));
    else
        T = normalize(cross(vec3(0, 1, 0), N));
    B = cross(N, T);

    return normalize(T * n_ts.x + B * n_ts.y + N * n_ts.z);
}
