#pragma once
#include "core/vec3.cuh"

#define PERLIN_SIZE 256

struct PerlinData {
    vec3  ranvec[PERLIN_SIZE];
    int   perm_x[PERLIN_SIZE];
    int   perm_y[PERLIN_SIZE];
    int   perm_z[PERLIN_SIZE];
};

// Trilinear Perlin interpolation
__device__ inline float perlin_interp(const vec3 c[2][2][2], float u, float v, float w) {
    float uu = u * u * (3 - 2 * u);
    float vv = v * v * (3 - 2 * v);
    float ww = w * w * (3 - 2 * w);
    float accum = 0.0f;
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            for (int k = 0; k < 2; k++) {
                vec3 weight(u - i, v - j, w - k);
                accum += (i * uu + (1 - i) * (1 - uu)) *
                         (j * vv + (1 - j) * (1 - vv)) *
                         (k * ww + (1 - k) * (1 - ww)) *
                         dot(c[i][j][k], weight);
            }
    return accum;
}

__device__ inline float perlin_noise(const PerlinData* pd, const vec3& p) {
    float u = p.x - floorf(p.x);
    float v = p.y - floorf(p.y);
    float w = p.z - floorf(p.z);

    int i = (int)floorf(p.x);
    int j = (int)floorf(p.y);
    int k = (int)floorf(p.z);

    vec3 c[2][2][2];
    for (int di = 0; di < 2; di++)
        for (int dj = 0; dj < 2; dj++)
            for (int dk = 0; dk < 2; dk++) {
                int idx = pd->perm_x[(i + di) & 255]
                        ^ pd->perm_y[(j + dj) & 255]
                        ^ pd->perm_z[(k + dk) & 255];
                c[di][dj][dk] = pd->ranvec[idx];
            }
    return perlin_interp(c, u, v, w);
}

// Turbulence (sum of multi-frequency perlin)
__device__ inline float turbulence(const PerlinData* pd, const vec3& p, int depth = 7) {
    float accum = 0.0f;
    vec3 temp_p = p;
    float weight = 1.0f;
    for (int i = 0; i < depth; i++) {
        accum += weight * perlin_noise(pd, temp_p);
        weight *= 0.5f;
        temp_p = temp_p * 2.0f;
    }
    return fabsf(accum);
}

// Initialize Perlin data on host, then copy to device
#include <cstdlib>
inline void init_perlin_host(PerlinData& pd, unsigned seed = 42) {
    srand(seed);
    for (int i = 0; i < PERLIN_SIZE; i++) {
        pd.ranvec[i] = normalize(vec3(
            (float)rand() / RAND_MAX * 2.0f - 1.0f,
            (float)rand() / RAND_MAX * 2.0f - 1.0f,
            (float)rand() / RAND_MAX * 2.0f - 1.0f
        ));
        pd.perm_x[i] = i;
        pd.perm_y[i] = i;
        pd.perm_z[i] = i;
    }
    auto shuffle = [&](int* arr) {
        for (int i = PERLIN_SIZE - 1; i > 0; i--) {
            int target = rand() % (i + 1);
            int tmp = arr[i]; arr[i] = arr[target]; arr[target] = tmp;
        }
    };
    shuffle(pd.perm_x);
    shuffle(pd.perm_y);
    shuffle(pd.perm_z);
}
