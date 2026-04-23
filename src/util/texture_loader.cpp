#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "util/texture_loader.h"
#include <cstdio>
#include <string>
#include <unordered_map>

// 进程级贴图缓存.
//   动画模式下同一份场景会被重建 N 次 (每帧一次), 没有缓存的话每帧都会
//   从磁盘解码 PNG/JPG (stbi_load) + 转 float32, 1024×1024 JPG 在 2-3s 以上.
//   缓存后除第一次解码, 后续 N-1 次只做 vector 拷贝 (~16MB/贴图), 快 100×.
static std::unordered_map<std::string, LoadedImage>& texture_cache() {
    static std::unordered_map<std::string, LoadedImage> cache;
    return cache;
}

LoadedImage load_texture_image(const char* filepath) {
    std::string key(filepath);
    auto& cache = texture_cache();
    auto it = cache.find(key);
    if (it != cache.end()) {
        // 命中 (返回拷贝: HostScene::add_image_texture 会再 push 进自己的 vector)
        return it->second;
    }

    LoadedImage img{};
    int channels;
    unsigned char* data = stbi_load(filepath, &img.width, &img.height, &channels, 4);
    if (!data) {
        printf("ERROR: Failed to load texture: %s (%s)\n", filepath, stbi_failure_reason());
        return img;
    }
    int n = img.width * img.height * 4;
    img.rgba.resize(n);
    for (int i = 0; i < n; i++) {
        img.rgba[i] = data[i] / 255.0f;
    }
    stbi_image_free(data);
    printf("Loaded texture: %s (%dx%d, %d channels)\n", filepath, img.width, img.height, channels);

    cache.emplace(key, img);   // 缓存 (拷贝一次到永久存储)
    return img;
}
