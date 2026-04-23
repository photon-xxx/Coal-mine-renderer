#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include "util/image_io.h"
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

static std::vector<unsigned char> to_u8(const float* pixels, int width, int height) {
    std::vector<unsigned char> data((size_t)width * height * 3);
    size_t n = (size_t)width * height * 3;
    for (size_t i = 0; i < n; i++) {
        float v = std::fmax(0.0f, std::fmin(1.0f, pixels[i]));
        data[i] = static_cast<unsigned char>(v * 255.0f + 0.5f);
    }
    return data;
}

bool write_png(const char* filename, const float* pixels, int width, int height) {
    auto data = to_u8(pixels, width, height);
    return stbi_write_png(filename, width, height, 3, data.data(), width * 3) != 0;
}

bool write_ppm(const char* filename, const float* pixels, int width, int height) {
    auto data = to_u8(pixels, width, height);
    FILE* fp = std::fopen(filename, "wb");
    if (!fp) return false;
    std::fprintf(fp, "P6\n%d %d\n255\n", width, height);
    size_t n = (size_t)width * (size_t)height * 3;
    bool ok = std::fwrite(data.data(), 1, n, fp) == n;
    std::fclose(fp);
    return ok;
}

bool write_image(const char* filename, const float* pixels, int width, int height) {
    size_t len = std::strlen(filename);
    if (len >= 4 && std::strcmp(filename + len - 4, ".ppm") == 0)
        return write_ppm(filename, pixels, width, height);
    return write_png(filename, pixels, width, height);
}
