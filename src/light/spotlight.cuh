#pragma once
#include "core/vec3.cuh"

struct SpotLight {
    vec3 position;
    vec3 direction;     // normalized, points from light toward scene
    vec3 color;         // light color (warm yellow for mine lamp)
    float intensity;    // radiant intensity
    float inner_cos;    // cos(inner cone angle) -- full intensity inside
    float outer_cos;    // cos(outer cone angle) -- falloff to zero outside
};

// Evaluate spotlight contribution for a surface point.
// Returns radiance arriving at `point` from the light, and sets `wi` to light direction.
__device__ inline vec3 eval_spotlight(const SpotLight& light, const vec3& point,
                                       vec3& wi, float& dist) {
    vec3 to_light = light.position - point;
    dist = to_light.length();
    wi = to_light / dist;

    // Cone attenuation
    float cos_angle = dot(-wi, light.direction);
    if (cos_angle < light.outer_cos) return vec3(0);

    float cone_atten = clampf(
        (cos_angle - light.outer_cos) / (light.inner_cos - light.outer_cos),
        0.0f, 1.0f
    );

    // Inverse square falloff
    float atten = light.intensity / (dist * dist);

    return light.color * atten * cone_atten;
}

inline SpotLight make_mine_lamp(vec3 pos, vec3 target, float intensity = 80.0f) {
    SpotLight l{};
    l.position = pos;
    l.direction = normalize(target - pos);
    l.color = vec3(1.0f, 0.85f, 0.6f); // warm yellow ~4000K
    l.intensity = intensity;
    l.inner_cos = cosf(15.0f * 3.14159265f / 180.0f); // 15 deg
    l.outer_cos = cosf(30.0f * 3.14159265f / 180.0f); // 30 deg
    return l;
}
