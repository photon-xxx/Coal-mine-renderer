#pragma once
#include <vector>

struct LoadedImage {
    std::vector<float> rgba;
    int width = 0, height = 0;
    bool valid() const { return !rgba.empty(); }
};

LoadedImage load_texture_image(const char* filepath);
