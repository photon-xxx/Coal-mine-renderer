#pragma once
#include "texture/perlin.cuh"

// Realistic coal color: bituminous coal albedo is ~0.01-0.04 in linear space.
// Slight blue-black tint; occasional lighter micro-veins.
__device__ inline vec3 coal_color(const PerlinData* pd, const vec3& p) {
    // Base: near-black with multi-scale turbulence variation
    float t_coarse = turbulence(pd, p * 0.8f, 5);   // large-scale block variation
    float t_fine   = turbulence(pd, p * 6.0f,  3);  // fine surface grain
    float t_micro  = turbulence(pd, p * 25.0f, 2);  // micro detail

    float lum = 0.01f + 0.008f * t_coarse + 0.004f * t_fine + 0.002f * t_micro;
    lum = clampf(lum, 0.004f, 0.04f);

    // Characteristic blue-black of high-grade bituminous coal
    // Occasional lighter calcite/pyrite veins where turbulence is high
    float vein = clampf((t_coarse - 0.6f) * 5.0f, 0.0f, 1.0f);
    vec3 base_color(lum * 0.82f, lum * 0.86f, lum);         // blue-black
    vec3 vein_color(lum * 1.8f, lum * 1.6f, lum * 1.3f);   // light grey veins
    return lerp(base_color, vein_color, vein * 0.15f);
}

// Bump normal for coal: large jagged chunks + medium fracture planes + fine roughness.
// strength=1.0 gives realistic heavy coal seam relief.
__device__ inline vec3 coal_bump_normal(const PerlinData* pd, const vec3& normal,
                                         const vec3& p, float strength = 1.0f) {
    float eps = 0.003f;

    // Macro scale: large jutting coal blocks (dominates the silhouette)
    float s = 1.2f;
    float g_lx = turbulence(pd, (p + vec3(eps, 0, 0)) * s, 5)
               - turbulence(pd, (p - vec3(eps, 0, 0)) * s, 5);
    float g_ly = turbulence(pd, (p + vec3(0, eps, 0)) * s, 5)
               - turbulence(pd, (p - vec3(0, eps, 0)) * s, 5);
    float g_lz = turbulence(pd, (p + vec3(0, 0, eps)) * s, 5)
               - turbulence(pd, (p - vec3(0, 0, eps)) * s, 5);

    // Meso scale: block-face texture + stratification
    float s2 = 5.0f;
    float g_mx = turbulence(pd, (p + vec3(eps, 0, 0)) * s2, 4)
               - turbulence(pd, (p - vec3(eps, 0, 0)) * s2, 4);
    float g_my = turbulence(pd, (p + vec3(0, eps, 0)) * s2, 4)
               - turbulence(pd, (p - vec3(0, eps, 0)) * s2, 4);
    float g_mz = turbulence(pd, (p + vec3(0, 0, eps)) * s2, 4)
               - turbulence(pd, (p - vec3(0, 0, eps)) * s2, 4);

    // Micro scale: surface grain (makes coal look rough up close)
    float s3 = 22.0f;
    float g_fx = perlin_noise(pd, (p + vec3(eps, 0, 0)) * s3)
               - perlin_noise(pd, (p - vec3(eps, 0, 0)) * s3);
    float g_fy = perlin_noise(pd, (p + vec3(0, eps, 0)) * s3)
               - perlin_noise(pd, (p - vec3(0, eps, 0)) * s3);
    float g_fz = perlin_noise(pd, (p + vec3(0, 0, eps)) * s3)
               - perlin_noise(pd, (p - vec3(0, 0, eps)) * s3);

    vec3 perturbed = normal
        + strength * 1.5f * vec3(g_lx, g_ly, g_lz)   // macro chunks
        + strength * 0.6f * vec3(g_mx, g_my, g_mz)   // meso texture
        + strength * 0.2f * vec3(g_fx, g_fy, g_fz);  // micro grain

    return normalize(perturbed);
}
