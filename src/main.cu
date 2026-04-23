#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <chrono>
#include <iostream>
#include <sstream>
#include <vector>
#include <cuda_runtime.h>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

#include "core/vec3.cuh"
#include "core/camera.cuh"
#include "render/renderer.cuh"
#include "scene/scene_data.cuh"
#include "scene/test_scenes.cuh"
#include "scene/coal_mine.cuh"
#include "util/image_io.h"
#include "util/scene_config.h"

struct AppConfig {
    std::string scene = "m0";
    int width = 800;
    int height = 600;
    int spp = 64;
    int max_depth = 8;
    float exposure = 1.0f;
    std::string output = "";
    std::string texdir = "textures/";
    std::string config_file = "";
    bool preview = false;
    bool server = false;

    // ---- Server-mode preview quality ----
    //   preview_spp == 0  → 快速几何预览 (headlight, 假深度雾), ~20 ms.
    //   preview_spp >= 1  → 真路径追踪预览, 用场景体积雾, 光效和终渲一致但极低 SPP.
    //   默认 4 spp × 2 depth 在 800×600 下约 300–800 ms (m7 含雾).
    int preview_spp   = 4;
    int preview_depth = 2;

    // Optional camera overrides (applied only if the corresponding *_set flag is true).
    bool cam_pos_set = false;
    bool cam_lookat_set = false;
    bool cam_fov_set = false;
    vec3 cam_pos{};
    vec3 cam_lookat{};
    float cam_fov = 65.0f;

    // ---- Animation ----
    //   --anim N              : 连续渲染 N 帧, 输出到 output/anim_<scene>/frame_XXXX.png
    //   --frame I --total T   : 单帧模式, 只渲染总长 T 中的第 I 帧 (供并行/续渲使用)
    //   --sweep A             : 机身沿巷道的平移幅度 (m), 半波幅
    //   --drum-turns K        : 一个循环周期里滚筒转 K 圈
    int   anim_frames = 0;
    int   frame = -1;
    int   total_frames = 0;
    // sweep=2.0m: 半波幅, 总峰峰=4m. 基准 sh_z=-4.5 + drum 偏前 1.1m,
    //   故滚筒中心 z 在 [-2.25, +0.85] 之间摆动, 永远落在 camera (z=1.44) 前方.
    //   想要更大动作可 --sweep 2.5 (此时最前 z≈1.35, 滚筒近乎贴脸, 很有压迫感).
    float sweep = 2.0f;
    float drum_turns = 4.0f;
    // belt_cycles: 一轮动画 (总 anim_frames 帧) 里传送带整体推进的带长倍数.
    //   传送带长 ~38m, belt_cycles=0.15 → 3 秒移动 ~5.7m ≈ 真实 1.9 m/s.
    //   整数值可让"带上煤的分布"在循环首尾完全吻合, 非整数有极轻微分布
    //   偏移 (单个煤块不对应, 但总体观感一致, 视频播放看不出).
    float belt_cycles = 0.15f;
};

static AppConfig parse_args(int argc, char** argv) {
    AppConfig cfg;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--scene") == 0 && i + 1 < argc)         cfg.scene = argv[++i];
        else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc)    cfg.width = atoi(argv[++i]);
        else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc)   cfg.height = atoi(argv[++i]);
        else if (strcmp(argv[i], "--spp") == 0 && i + 1 < argc)      cfg.spp = atoi(argv[++i]);
        else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc)    cfg.max_depth = atoi(argv[++i]);
        else if (strcmp(argv[i], "--exposure") == 0 && i + 1 < argc) cfg.exposure = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc)   cfg.output = argv[++i];
        else if (strcmp(argv[i], "--texdir") == 0 && i + 1 < argc)   cfg.texdir = argv[++i];
        else if (strcmp(argv[i], "--config") == 0 && i + 1 < argc)   cfg.config_file = argv[++i];
        else if (strcmp(argv[i], "--preview") == 0) cfg.preview = true;
        else if (strcmp(argv[i], "--server") == 0)  cfg.server = true;
        else if (strcmp(argv[i], "--preview-spp") == 0 && i + 1 < argc)
            cfg.preview_spp = atoi(argv[++i]);
        else if (strcmp(argv[i], "--preview-depth") == 0 && i + 1 < argc)
            cfg.preview_depth = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cam-pos") == 0 && i + 3 < argc) {
            cfg.cam_pos.x = (float)atof(argv[++i]);
            cfg.cam_pos.y = (float)atof(argv[++i]);
            cfg.cam_pos.z = (float)atof(argv[++i]);
            cfg.cam_pos_set = true;
        }
        else if (strcmp(argv[i], "--cam-lookat") == 0 && i + 3 < argc) {
            cfg.cam_lookat.x = (float)atof(argv[++i]);
            cfg.cam_lookat.y = (float)atof(argv[++i]);
            cfg.cam_lookat.z = (float)atof(argv[++i]);
            cfg.cam_lookat_set = true;
        }
        else if (strcmp(argv[i], "--cam-fov") == 0 && i + 1 < argc) {
            cfg.cam_fov = (float)atof(argv[++i]);
            cfg.cam_fov_set = true;
        }
        else if (strcmp(argv[i], "--anim") == 0 && i + 1 < argc)
            cfg.anim_frames = atoi(argv[++i]);
        else if (strcmp(argv[i], "--frame") == 0 && i + 1 < argc)
            cfg.frame = atoi(argv[++i]);
        else if (strcmp(argv[i], "--total-frames") == 0 && i + 1 < argc)
            cfg.total_frames = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sweep") == 0 && i + 1 < argc)
            cfg.sweep = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--drum-turns") == 0 && i + 1 < argc)
            cfg.drum_turns = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--belt-cycles") == 0 && i + 1 < argc)
            cfg.belt_cycles = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--help") == 0) {
            printf("Usage: CoalMineRenderer [options]\n");
            printf("  --scene     <m0|m1|m2|m3|m4|m5|m6|m7|m8|m9|obj_test>\n");
            printf("  --width     <pixels>    (default: 800)\n");
            printf("  --height    <pixels>    (default: 600)\n");
            printf("  --spp       <samples>   (default: 64)\n");
            printf("  --depth     <bounces>   (default: 8)\n");
            printf("  --exposure  <float>     (default: 1.0)\n");
            printf("  --output    <path>      (.png or .ppm, default: output/<scene>.png)\n");
            printf("  --texdir    <dir>       (default: textures/)\n");
            printf("  --config    <file.cfg>  (M6-M9 auto-load config/mine_scene.cfg)\n");
            printf("  --preview               fast geometry preview (no PT/fog)\n");
            printf("  --server                interactive server mode (stdin-driven, used by viewer.py)\n");
            printf("  --preview-spp   <N>     SPP used by server preview; 0=geom, >=1=PT w/ fog (default 4)\n");
            printf("  --preview-depth <N>     max bounces for PT preview (default 2)\n");
            printf("  --cam-pos    <x y z>    override camera position\n");
            printf("  --cam-lookat <x y z>    override camera look-at point\n");
            printf("  --cam-fov    <deg>      override vertical FOV\n");
            printf("  --anim       <N>        render N animation frames (30fps -> ~N/30 sec clip)\n");
            printf("  --frame      <I>        render single frame I of animation (use with --total-frames)\n");
            printf("  --total-frames <N>      loop length for --frame (needed so I/N maps to the right phase)\n");
            printf("  --sweep      <meters>   shearer sinusoidal sweep amplitude  (default: 2.0)\n");
            printf("  --drum-turns <turns>    drum rotations per anim loop       (default: 4.0)\n");
            printf("  --belt-cycles <cycles>  conveyor belt content shifts by   (default: 0.15)\n");
            printf("                          N belt-lengths per anim loop (0.15 ≈ 1.9 m/s)\n");
            exit(0);
        }
    }
    if (cfg.output.empty())
        cfg.output = "output/" + cfg.scene + ".png";
    // 煤矿场景 (m6-m9) 默认加载 config/mine_scene.cfg；显式 --config 仍可覆盖。
    // 测试场景 (m0-m5) 不吃这份配置。
    if (cfg.config_file.empty()) {
        const std::string& s = cfg.scene;
        if (s == "m6" || s == "m7" || s == "m8" || s == "m9") {
            cfg.config_file = "config/mine_scene.cfg";
        }
    }
    return cfg;
}

static void apply_cam_overrides(SceneParams& p, const AppConfig& cfg) {
    if (cfg.cam_pos_set)    p.cam_pos = cfg.cam_pos;
    if (cfg.cam_lookat_set) p.cam_lookat = cfg.cam_lookat;
    if (cfg.cam_fov_set)    p.cam_fov = cfg.cam_fov;
}

// 把帧号映射到 (shearer_z_offset, drum_rotation, conveyor_offset).
//   机身: 正弦往复 — sweep * sin(2π·t)  →  无缝循环
//   滚筒: 匀速旋转 — 2π·drum_turns·t    →  循环结束位置 = 起点 (drum_turns 整数时)
//   传送带: 匀速线性位移 — belt_cycles * belt_length * t;  wrap 在 coal_mine.cu 里.
//           belt_length 硬编在 coal_mine.cu (= 2 × conv_len = 2 × td × 0.48 = 0.96·td).
//           这里用近似 tunnel_depth * 0.96 换算.
static void apply_animation_state(SceneParams& p, const AppConfig& cfg, int frame, int total) {
    if (total <= 0) return;
    float t = (float)frame / (float)total;
    const float TWO_PI = 6.28318530718f;
    p.shearer_z_offset = cfg.sweep * sinf(TWO_PI * t);
    p.drum_rotation    = TWO_PI * cfg.drum_turns * t;
    float belt_length  = p.tunnel_depth * 0.96f;        // 和 coal_mine.cu 里 2·conv_len 一致
    p.conveyor_offset  = cfg.belt_cycles * belt_length * t;
}

static HostScene build_host_scene(const AppConfig& cfg, const SceneParams& scene_cfg) {
    if      (cfg.scene == "m1") return build_m1_scene(cfg.width, cfg.height);
    else if (cfg.scene == "m2") return build_m2_scene(cfg.width, cfg.height);
    else if (cfg.scene == "m3") return build_m3_scene(cfg.width, cfg.height);
    else if (cfg.scene == "m4") return build_m4_scene(cfg.width, cfg.height, cfg.texdir);
    else if (cfg.scene == "m5") return build_m5_scene(cfg.width, cfg.height);
    else if (cfg.scene == "m6") return build_m6_scene(cfg.width, cfg.height, scene_cfg);
    else if (cfg.scene == "m7") return build_m7_scene(cfg.width, cfg.height, scene_cfg);
    else if (cfg.scene == "m8") return build_m8_scene(cfg.width, cfg.height, scene_cfg);
    else if (cfg.scene == "m9") return build_m9_scene(cfg.width, cfg.height, scene_cfg);
    else if (cfg.scene == "obj_test") return build_obj_test_scene(cfg.width, cfg.height);
    else {
        fprintf(stderr, "Unknown scene: %s\n", cfg.scene.c_str());
        exit(1);
    }
}

// 单次"构建场景 + 渲染 + 写文件"的完整流程. 动画循环复用此函数.
static bool render_once(const AppConfig& cfg, const SceneParams& scene_cfg,
                         const std::string& out_path) {
    int num_pixels = cfg.width * cfg.height;
    float* d_fb = nullptr;
    cudaMalloc(&d_fb, (size_t)num_pixels * 3 * sizeof(float));

    auto t0 = std::chrono::high_resolution_clock::now();

    if (cfg.scene == "m0") {
        render_gradient(d_fb, cfg.width, cfg.height);
    } else {
        HostScene host_scene = build_host_scene(cfg, scene_cfg);
        SceneGPU gpu = upload_scene(host_scene);

        if (cfg.preview) {
            render_preview(d_fb, cfg.width, cfg.height, host_scene.camera, gpu.scene);
        } else {
            RenderConfig rcfg;
            rcfg.width  = cfg.width;
            rcfg.height = cfg.height;
            rcfg.spp    = cfg.spp;
            rcfg.max_depth = cfg.max_depth;
            rcfg.exposure = cfg.exposure;
            if (cfg.scene == "m8" || cfg.scene == "m9") {
                rcfg.apply_bloom = 1;
                rcfg.apply_vignette = 1;
                rcfg.bloom_threshold = 0.8f;
                rcfg.bloom_strength = 0.25f;
            }
            render_scene(d_fb, rcfg, host_scene.camera, gpu.scene);
        }
        free_scene_gpu(gpu);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();
    fprintf(stderr, "  render %.2fs", elapsed);

    std::vector<float> h_pixels((size_t)num_pixels * 3);
    cudaMemcpy(h_pixels.data(), d_fb, (size_t)num_pixels * 3 * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaFree(d_fb);

    bool ok = write_image(out_path.c_str(), h_pixels.data(), cfg.width, cfg.height);
    if (ok) fprintf(stderr, "  ->  %s\n", out_path.c_str());
    else    fprintf(stderr, "  [FAIL writing %s]\n", out_path.c_str());
    return ok;
}

// 动画模式: 渲染 [0, anim_frames-1] 共 N 帧, 每帧独立重建场景.
static int run_animation(AppConfig cfg, SceneParams scene_cfg) {
    int N = cfg.anim_frames;
    std::string anim_dir = "output/anim_" + cfg.scene;
#ifdef _WIN32
    _mkdir(anim_dir.c_str());
#else
    mkdir(anim_dir.c_str(), 0755);
#endif

    fprintf(stderr, "\n=== Animation: %d frames, sweep=%.2fm, drum=%.1f turns, belt=%.2f cycles ===\n",
            N, cfg.sweep, cfg.drum_turns, cfg.belt_cycles);
    fprintf(stderr, "Output dir: %s/\n", anim_dir.c_str());
    fprintf(stderr, "Encode to mp4 after render:\n");
    fprintf(stderr, "  ffmpeg -r 30 -i %s/frame_%%04d.png -c:v libx264 -pix_fmt yuv420p %s.mp4\n\n",
            anim_dir.c_str(), anim_dir.c_str());

    auto t_start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N; i++) {
        SceneParams frame_cfg = scene_cfg;
        apply_animation_state(frame_cfg, cfg, i, N);

        char fname[64];
        snprintf(fname, sizeof(fname), "frame_%04d.png", i);
        std::string out_path = anim_dir + "/" + fname;

        fprintf(stderr, "[%3d/%d] z_off=%+.3f rot=%+.3f belt=%+.2f",
                i + 1, N, frame_cfg.shearer_z_offset,
                frame_cfg.drum_rotation, frame_cfg.conveyor_offset);
        render_once(cfg, frame_cfg, out_path);
    }
    auto t_end = std::chrono::high_resolution_clock::now();
    double total = std::chrono::duration<double>(t_end - t_start).count();
    fprintf(stderr, "\n=== %d frames in %.1fs  (%.2fs/frame avg) ===\n",
            N, total, total / N);
    return 0;
}

// ------------------------------------------------------------------
// Interactive server mode.
//
// Protocol (line-oriented, one request per line on stdin):
//   render <w> <h> <px> <py> <pz> <lx> <ly> <lz> <fov> <output_path>
//   quit
//
// On startup:
//   "READY\n"           is written to stdout once CUDA + scene are ready
//
// After each render request:
//   "OK <path> <ms>\n"  on success
//   "ERR <msg>\n"       on failure
//
// Preview mode is used for fast response; a persistent CUDA context
// means no init cost per frame.
// ------------------------------------------------------------------
static int run_server(const AppConfig& cfg, const SceneParams& scene_cfg) {
    fprintf(stderr, "[server] initializing...\n");

    HostScene host_scene = build_host_scene(cfg, scene_cfg);
    SceneGPU gpu = upload_scene(host_scene);
    fprintf(stderr, "[server] scene uploaded: %d objects, %d lights\n",
            (int)host_scene.objects.size(), (int)host_scene.lights.size());

    float* d_fb = nullptr;
    int fb_w = 0, fb_h = 0;

    printf("READY\n");
    fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;

        if (cmd == "quit" || cmd == "exit") break;

        if (cmd != "render") {
            printf("ERR unknown command: %s\n", cmd.c_str());
            fflush(stdout);
            continue;
        }

        int w, h;
        float px, py, pz, lx, ly, lz, fov;
        std::string out_path;
        if (!(iss >> w >> h >> px >> py >> pz >> lx >> ly >> lz >> fov >> out_path)) {
            printf("ERR bad arguments\n");
            fflush(stdout);
            continue;
        }
        if (w <= 0 || h <= 0 || w > 4096 || h > 4096) {
            printf("ERR bad dimensions\n");
            fflush(stdout);
            continue;
        }

        if (w != fb_w || h != fb_h) {
            if (d_fb) cudaFree(d_fb);
            cudaMalloc(&d_fb, (size_t)w * h * 3 * sizeof(float));
            fb_w = w;
            fb_h = h;
        }

        Camera cam;
        float aspect = (float)w / (float)h;
        cam.init(vec3(px, py, pz), vec3(lx, ly, lz), vec3(0, 1, 0), fov, aspect);

        auto t0 = std::chrono::high_resolution_clock::now();
        if (cfg.preview_spp <= 0) {
            // Fastest mode: geometry-only headlight, no volume.
            render_preview(d_fb, w, h, cam, gpu.scene);
        } else {
            // PT preview: same kernel as offline but at tiny SPP/depth.
            //   Scene's volumetric fog + spotlights participate, so viewer
            //   matches the look of the final render (just noisier).
            RenderConfig rcfg;
            rcfg.width = w;
            rcfg.height = h;
            rcfg.spp = cfg.preview_spp;
            rcfg.max_depth = cfg.preview_depth;
            rcfg.exposure = cfg.exposure;
            render_scene(d_fb, rcfg, cam, gpu.scene);
        }
        cudaDeviceSynchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::vector<float> h_pixels((size_t)w * h * 3);
        cudaMemcpy(h_pixels.data(), d_fb, (size_t)w * h * 3 * sizeof(float),
                   cudaMemcpyDeviceToHost);

        if (!write_image(out_path.c_str(), h_pixels.data(), w, h)) {
            printf("ERR write failed: %s\n", out_path.c_str());
        } else {
            printf("OK %s %.1f\n", out_path.c_str(), ms);
        }
        fflush(stdout);
    }

    if (d_fb) cudaFree(d_fb);
    free_scene_gpu(gpu);
    fprintf(stderr, "[server] shutting down\n");
    return 0;
}

int main(int argc, char** argv) {
    AppConfig cfg = parse_args(argc, argv);

#ifdef _WIN32
    _mkdir("output");
#else
    mkdir("output", 0755);
#endif

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    fprintf(stderr, "GPU: %s (%.1f GB)\n", prop.name, prop.totalGlobalMem / 1e9);

    // Load scene config (for M6-M9 mine scenes) and apply any CLI camera overrides.
    SceneParams scene_cfg;
    if (!cfg.config_file.empty()) {
        scene_cfg = load_scene_config(cfg.config_file.c_str());
    }
    if (scene_cfg.tex_color.find('/') == std::string::npos && !cfg.texdir.empty()) {
        scene_cfg.tex_color = cfg.texdir + scene_cfg.tex_color;
        scene_cfg.tex_normal = cfg.texdir + scene_cfg.tex_normal;
    }
    apply_cam_overrides(scene_cfg, cfg);

    if (cfg.server) {
        return run_server(cfg, scene_cfg);
    }

    fprintf(stderr, "Scene: %s  Resolution: %dx%d  SPP: %d  Depth: %d\n",
            cfg.scene.c_str(), cfg.width, cfg.height, cfg.spp, cfg.max_depth);

    // Animation mode: render a sequence of frames into output/anim_<scene>/
    if (cfg.anim_frames > 0) {
        return run_animation(cfg, scene_cfg);
    }

    // Single-frame animation mode: pick one phase out of --total-frames
    //   Use case: parallel rendering across machines, or resuming a crashed batch.
    if (cfg.frame >= 0 && cfg.total_frames > 0) {
        apply_animation_state(scene_cfg, cfg, cfg.frame, cfg.total_frames);
        char fname[64];
        snprintf(fname, sizeof(fname), "frame_%04d.png", cfg.frame);
        std::string out = cfg.output.empty()
                              ? ("output/anim_" + cfg.scene + "/" + fname)
                              : cfg.output;
#ifdef _WIN32
        _mkdir(("output/anim_" + cfg.scene).c_str());
#else
        mkdir(("output/anim_" + cfg.scene).c_str(), 0755);
#endif
        fprintf(stderr, "[frame %d/%d] z_off=%+.3f rot=%+.3f belt=%+.2f\n",
                cfg.frame, cfg.total_frames,
                scene_cfg.shearer_z_offset, scene_cfg.drum_rotation,
                scene_cfg.conveyor_offset);
        return render_once(cfg, scene_cfg, out) ? 0 : 1;
    }

    // Default: single static frame
    auto t_start = std::chrono::high_resolution_clock::now();
    bool ok = render_once(cfg, scene_cfg, cfg.output);
    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    fprintf(stderr, "Total time: %.2f seconds\n", elapsed);
    return ok ? 0 : 1;
}
