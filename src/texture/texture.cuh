#pragma once
#include "material/material.cuh"
#include "texture/perlin.cuh"
#include "texture/coal_texture.cuh"
#include "texture/image_texture.cuh"

__device__ inline vec3 eval_texture(const Texture& tex, const PerlinData* pd, const vec3& p,
                                     const vec3& normal,
                                     cudaTextureObject_t* image_tex_objects) {
    switch (tex.type) {
        case TexType::SOLID:
            return tex.color;
        case TexType::COAL:
            return coal_color(pd, p);
        case TexType::IMAGE: {
            if (tex.color_tex_id >= 0 && image_tex_objects) {
                float u, v;
                world_to_uv(p, normal, tex.tiling, u, v);
                return sample_image_color(image_tex_objects[tex.color_tex_id], u, v, tex.tint);
            }
            return tex.tint;
        }
    }
    return vec3(1, 0, 1);
}
