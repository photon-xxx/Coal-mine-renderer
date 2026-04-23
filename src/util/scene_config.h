#pragma once
#include "core/vec3.cuh"
#include <string>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstdlib>

struct LightParams {
    vec3 pos, target;
    float intensity;
    float inner_deg, outer_deg;
};

struct SceneParams {
    vec3 cam_pos{1.0f, 1.2f, 3.0f};
    vec3 cam_lookat{-0.3f, 1.3f, -3.0f};
    float cam_fov = 65.0f;

    float tunnel_height = 2.8f;
    float tunnel_width  = 7.0f;
    float tunnel_depth  = 8.0f;

    LightParams lights[4] = {
        {{0,2.7f,0},     {0,0.5f,-4},   180, 30, 60},
        {{-0.5f,2.7f,-3},{0,0.5f,-6},   120, 30, 55},
        {{0.5f,2.5f,3},  {0,1,-2},       25, 35, 65},
        {{0,0,0},        {0,0,0},          0,  0,  0}
    };
    int num_lights = 3;

    // 每个液压支架上矿灯 (指向传送带) 的发光强度。
    // 总灯数 = 支架数 (~20)。0 = 不添加支架 SpotLight, 仅保留灯罩几何外观。
    float support_lamp_intensity = 15.0f;

    bool fog_enabled = true;
    float fog_density = 0.025f;
    float fog_scatter = 0.5f;
    float fog_hg_g = 0.6f;
    vec3 fog_color{0.75f, 0.72f, 0.68f};
    float fog_noise_scale = 0.3f;
    float fog_noise_strength = 0.4f;

    vec3 coal_tint{0.025f, 0.025f, 0.03f};
    float coal_tiling = 0.5f;
    float normal_strength = 0.5f;

    std::string tex_color  = "textures/Rock050_1K-JPG_Color.jpg";
    std::string tex_normal = "textures/Rock050_1K-JPG_NormalGL.jpg";

    // ---- Animation state (设置于 main.cu, 不从 cfg 文件读) ----
    //   shearer_z_offset: 采煤机沿巷道 Z 轴的平移 (m), 正值 = 向巷道口.
    //   drum_rotation:    滚筒围绕其 X 轴的相位角 (rad). 仅影响螺旋叶片,
    //                     主圆柱因对称性无视觉变化.
    //   conveyor_offset:  传送带上方散煤的累积位移 (m, +Z = 向巷道口方向).
    //                     生成时位置 z + offset 后对带长做 wrap 环绕, 实现
    //                     "深端补进, 近端消失" 的流动观感.
    float shearer_z_offset = 0.0f;
    float drum_rotation    = 0.0f;
    float conveyor_offset  = 0.0f;
};

inline vec3 cfg_parse_vec3(const std::string& s) {
    vec3 v{};
    std::istringstream iss(s);
    iss >> v.x >> v.y >> v.z;
    return v;
}

inline SceneParams load_scene_config(const char* path) {
    SceneParams p;
    std::ifstream f(path);
    if (!f.is_open()) {
        printf("Config not found: %s -- using defaults\n", path);
        return p;
    }
    printf("Loading config: %s\n", path);

    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string key;
        iss >> key;
        std::string rest;
        std::getline(iss, rest);
        size_t start = rest.find_first_not_of(" \t");
        if (start == std::string::npos) continue;
        rest = rest.substr(start);

        if      (key == "cam_pos")       p.cam_pos = cfg_parse_vec3(rest);
        else if (key == "cam_lookat")    p.cam_lookat = cfg_parse_vec3(rest);
        else if (key == "cam_fov")       p.cam_fov = std::stof(rest);
        else if (key == "tunnel_height") p.tunnel_height = std::stof(rest);
        else if (key == "tunnel_width")  p.tunnel_width = std::stof(rest);
        else if (key == "tunnel_depth")  p.tunnel_depth = std::stof(rest);
        else if (key == "num_lights")    p.num_lights = std::min(std::stoi(rest), 4);
        else if (key == "fog_enabled")   p.fog_enabled = (rest != "0");
        else if (key == "fog_density")   p.fog_density = std::stof(rest);
        else if (key == "fog_scatter")   p.fog_scatter = std::stof(rest);
        else if (key == "fog_hg_g")      p.fog_hg_g = std::stof(rest);
        else if (key == "fog_color")     p.fog_color = cfg_parse_vec3(rest);
        else if (key == "fog_noise_scale")    p.fog_noise_scale = std::stof(rest);
        else if (key == "fog_noise_strength") p.fog_noise_strength = std::stof(rest);
        else if (key == "coal_tint")     p.coal_tint = cfg_parse_vec3(rest);
        else if (key == "coal_tiling")   p.coal_tiling = std::stof(rest);
        else if (key == "normal_strength") p.normal_strength = std::stof(rest);
        else if (key == "tex_color")     p.tex_color = rest;
        else if (key == "tex_normal")    p.tex_normal = rest;
        else if (key == "support_lamp_intensity") p.support_lamp_intensity = std::stof(rest);
        else {
            // Parse light<N>_xxx
            for (int li = 0; li < 4; li++) {
                char prefix[16];
                snprintf(prefix, sizeof(prefix), "light%d_", li);
                std::string pfx(prefix);
                if (key == pfx + "pos")       { p.lights[li].pos = cfg_parse_vec3(rest); break; }
                if (key == pfx + "target")    { p.lights[li].target = cfg_parse_vec3(rest); break; }
                if (key == pfx + "intensity") { p.lights[li].intensity = std::stof(rest); break; }
                if (key == pfx + "inner_deg") { p.lights[li].inner_deg = std::stof(rest); break; }
                if (key == pfx + "outer_deg") { p.lights[li].outer_deg = std::stof(rest); break; }
            }
        }
    }
    return p;
}
