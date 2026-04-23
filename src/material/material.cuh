#pragma once
#include "core/vec3.cuh"

enum class MatType : int { LAMBERTIAN = 0, METAL, EMISSIVE };
enum class TexType : int { SOLID = 0, COAL, IMAGE };

struct Texture {
    TexType type;
    vec3 color;           // for SOLID
    int color_tex_id;     // for IMAGE: index into DeviceScene.image_tex_objects
    int normal_tex_id;    // for IMAGE: normal map index (-1 = none)
    float tiling;         // for IMAGE: UV tiling scale
    vec3 tint;            // for IMAGE: color multiplier (darken rock -> coal)
    float normal_strength;// for IMAGE: normal map perturbation strength
};

inline Texture make_image_texture(int color_id, int normal_id, float tiling,
                                   vec3 tint, float normal_str = 0.5f) {
    Texture t{};
    t.type = TexType::IMAGE;
    t.color_tex_id = color_id;
    t.normal_tex_id = normal_id;
    t.tiling = tiling;
    t.tint = tint;
    t.normal_strength = normal_str;
    return t;
}

struct Material {
    MatType type;
    int texture_id;         // index into textures array (-1 for none)
    vec3 albedo;            // fallback color if no texture
    float roughness;        // for METAL (0 = mirror, 1 = diffuse)
    vec3 emission;          // for EMISSIVE
    float emission_strength;
    float metallic_f0;      // base reflectivity for metals (default 0.56 for steel)
};

inline Material make_lambertian(vec3 albedo, int tex_id = -1) {
    Material m{};
    m.type = MatType::LAMBERTIAN;
    m.albedo = albedo;
    m.texture_id = tex_id;
    m.roughness = 1.0f;
    return m;
}

inline Material make_metal(vec3 albedo, float roughness, float f0 = 0.56f) {
    Material m{};
    m.type = MatType::METAL;
    m.albedo = albedo;
    m.roughness = roughness;
    m.metallic_f0 = f0;
    m.texture_id = -1;
    return m;
}

inline Material make_emissive(vec3 color, float strength) {
    Material m{};
    m.type = MatType::EMISSIVE;
    m.emission = color;
    m.emission_strength = strength;
    m.texture_id = -1;
    return m;
}
