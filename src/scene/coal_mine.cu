#include "scene/coal_mine.cuh"
#include "util/texture_loader.h"
#include <cmath>

// ============================================================
// Hydraulic Support — 液压支架精确几何构建
//
// 结构参照 ZY3200/12/26 型综采液压支架：
//   ┌───────────────────────┐  ← 顶梁 (canopy)
//   │  ┌─────────────────┐  │
//   │  │   front ext.    │  │
//   └──┤                 ├──┘
//       │    ╔═══╗  ╔═══╗│      ← 三级伸缩立柱 (telescoping legs)
//       │    ║ 3 ║  ║ 3 ║│         外管 → 中管 → 内管
//       │    ╠═══╣  ╠═══╣│
//       │    ║ 2 ║  ║ 2 ║│
//    ╲  │    ╠═══╣  ╠═══╣│
//     ╲ │    ║ 1 ║  ║ 1 ║│      ← 掩护梁 + 连杆 (shield + linkage)
//      ╲│    ╚═══╝  ╚═══╝│
//       └────────────────┘
//   ┌───────────────────────┐  ← 底座 (base)
//   └───────────────────────┘
//
// pos: 支架底座中心在地面上的位置
// th:  巷道高度 (支架完全撑开)
// ============================================================

struct SupportMaterials {
    int body;           // 顶梁、底座、掩护梁的结构钢
    int leg_outer;      // 立柱外管 (最粗)
    int leg_mid;        // 立柱中管
    int leg_inner;      // 立柱内管 (最细)
    int linkage;        // 连杆、横撑
    int lampshade;      // 灯罩材质
    int light_bulb;     // 发光灯泡材质
};

static void add_angled_cylinder(HostScene& s, vec3 p0, vec3 p1,
                                 float radius, int mat_id) {
    vec3 dir = p1 - p0;
    float len = dir.length();
    if (len < 1e-6f) return;
    vec3 axis = normalize(dir);
    vec3 center = (p0 + p1) * 0.5f;
    s.add_cylinder(center, axis, radius, len * 0.5f, mat_id);
}

static void build_hydraulic_support(HostScene& s, vec3 pos, float th,
                                     float hw, const SupportMaterials& mat,
                                     vec3 conveyor_target,
                                     float lamp_intensity) {
    // pos: 支架基准点 (底座中心偏后), hw: 巷道半宽
    // conveyor_target: 矿灯照射目标点 (传送带方向)
    // lamp_intensity: 该支架矿灯的强度 (0 = 不添加 SpotLight, 仅灯罩几何)
    // 顶梁覆盖全部巷道宽度, 底座覆盖一半 (从后墙到中线)
    float sx = -pos.x;  // 从支架pos到世界x=0的偏移

    // ==================== 底座 (Base) ====================
    // 覆盖后墙到巷道中线 (50%宽度 = hw)
    float base_cx = ((-hw - pos.x) + (0 - pos.x)) * 0.5f;  // 本地中心x
    float base_hx = hw * 0.5f;                               // 半宽
    s.add_box(pos + vec3(base_cx, 0.04f, 0),
              vec3(base_hx, 0.04f, 0.72f), mat.body);
    // 纵向加强筋
    s.add_box(pos + vec3(base_cx, 0.06f, -0.55f),
              vec3(base_hx - 0.05f, 0.02f, 0.03f), mat.body);
    s.add_box(pos + vec3(base_cx, 0.06f, 0.55f),
              vec3(base_hx - 0.05f, 0.02f, 0.03f), mat.body);

    // ==================== 顶梁 (Canopy) ====================
    // 覆盖全部巷道宽度 (100% = 2*hw)
    float canopy_cx = sx * 0.5f;  // 本地中心使得全局中心在x=0
    s.add_box(pos + vec3(canopy_cx, th - 0.05f, 0),
              vec3(hw, 0.05f, 0.72f), mat.body);
    // 侧肋 (沿x全长)
    s.add_box(pos + vec3(canopy_cx, th - 0.08f, -0.62f),
              vec3(hw - 0.10f, 0.03f, 0.03f), mat.body);
    s.add_box(pos + vec3(canopy_cx, th - 0.08f, 0.62f),
              vec3(hw - 0.10f, 0.03f, 0.03f), mat.body);

    // ==================== 两对垂直液压立柱 (4根/架) ====================
    float base_top = 0.08f;
    float canopy_bot = th - 0.10f;
    float leg_total = canopy_bot - base_top;

    float h1 = leg_total * 0.38f;  // 底节 (最粗)
    float h2 = leg_total * 0.33f;  // 中节
    float h3 = leg_total * 0.29f;  // 顶节 (最细)

    float r1 = 0.180f;  // 底节 (最粗, 靠近底座)
    float r2 = 0.130f;  // 中节
    float r3 = 0.090f;  // 顶节 (最细, 靠近顶梁)

    // 前排一对 (x=+0.80, 靠巷道中心) + 后排一对 (x=+0.10)
    float leg_x[2] = {0.80f, 0.10f};
    float leg_z[2] = {-0.32f, 0.32f};

    // 立柱略微向煤壁方向倾斜 (~5°), 三节共轴
    vec3 leg_dir = normalize(vec3(0.09f, 1.0f, 0.0f));

    for (int ix = 0; ix < 2; ix++) {
        for (int iz = 0; iz < 2; iz++) {
            float x = leg_x[ix];
            float z = leg_z[iz];

            // 底端起点
            vec3 foot = pos + vec3(x, base_top, z);
            // 沿倾斜轴计算每节中心
            vec3 c1 = foot + leg_dir * (h1 * 0.5f);
            vec3 c2 = foot + leg_dir * (h1 + h2 * 0.5f);
            vec3 c3 = foot + leg_dir * (h1 + h2 + h3 * 0.5f);

            s.add_cylinder(c1, leg_dir, r1, h1 * 0.5f, mat.leg_outer);
            s.add_cylinder(c2, leg_dir, r2, h2 * 0.5f, mat.leg_mid);
            s.add_cylinder(c3, leg_dir, r3, h3 * 0.5f, mat.leg_inner);

            vec3 ring1 = foot + leg_dir * h1;
            vec3 ring2 = foot + leg_dir * (h1 + h2);
            s.add_cylinder(ring1, leg_dir, r1 + 0.015f, 0.020f, mat.linkage);
            s.add_cylinder(ring2, leg_dir, r2 + 0.012f, 0.018f, mat.linkage);
        }
    }

    // 矿灯：位于前排液压立柱与顶梁的连接处, 灯罩朝向传送带方向倾斜
    vec3 lamp_mount = pos + vec3(leg_x[0], canopy_bot - 0.02f, 0.0f);
    vec3 lamp_dir = normalize(conveyor_target - lamp_mount);

    // 锥形反光灯罩 (真正的喇叭/碗形): 沿 lamp_dir 从 2cm 张开到 8cm, 共 6 层,
    // 总长 10cm, 形成清晰可见的"矿灯罩"视觉。罩子暗色, 吸收边缘漏光。
    //   几何开口半角 = atan(0.08 / 0.10) ≈ 38.7°
    //   但真实灯罩内部有反光面将光聚成更窄的光束, 所以 SpotLight 用 15°/30°。
    const int shade_layers = 6;
    float shade_r_base = 0.020f;
    float shade_r_rim  = 0.080f;
    float shade_total_len = 0.10f;
    float layer_h_new = shade_total_len / (float)shade_layers;
    for (int si = 0; si < shade_layers; si++) {
        float t_a = (float)si / (float)shade_layers;
        float t_b = (float)(si + 1) / (float)shade_layers;
        // 每层半径 = 本层中点的线性插值
        float r = shade_r_base + (shade_r_rim - shade_r_base) * (0.5f * (t_a + t_b));
        vec3 p = lamp_mount + lamp_dir * (layer_h_new * ((float)si + 0.5f));
        s.add_cylinder(p, lamp_dir, r, layer_h_new * 0.5f, mat.lampshade);
    }
    // 灯泡: 位于灯罩开口正中 (灯罩内壁会因反射略亮, 灯泡本体是清晰亮点)
    vec3 bulb_pos = lamp_mount + lamp_dir * (shade_total_len * 0.92f);
    s.add_sphere(bulb_pos, 0.045f, mat.light_bulb);

    // 支架矿灯: 每盏"灯"实际由两个 SpotLight 组成, 模拟真实反光杯的两种出光:
    //   (1) 主光束 SpotLight: 15°/30° 窄锥, 强度 = lamp_intensity (100%),
    //       聚光杯聚出来的主束, 负责在雾里形成**清晰可见的 Tyndall 光柱**,
    //       以及直接打亮传送带和煤壁。
    //   (2) 散射环境 SpotLight: 60°/120° 大张角, 强度 = lamp_intensity * 15%,
    //       模拟灯罩漏光 + 罩内侧反射溢出的散光, 让锥外的支架/顶板/相机侧
    //       也有少量直接光, 避免全黑。两者叠加 → 既有光束又有环境照明。
    if (lamp_intensity > 0.0f) {
        const float PI = 3.14159265f;
        vec3 lamp_color = vec3(0.96f, 0.97f, 1.00f);   // ~5500K 冷白 LED

        // (1) 主光束 — 窄聚光
        SpotLight beam{};
        beam.position = bulb_pos;
        beam.direction = lamp_dir;
        beam.color = lamp_color;
        beam.intensity = lamp_intensity;
        beam.inner_cos = cosf(15.0f * PI / 180.0f);
        beam.outer_cos = cosf(30.0f * PI / 180.0f);
        s.lights.push_back(beam);

        // (2) 散射环境光 — 大张角 + 低强度, 负责补锥外死黑
        SpotLight fill{};
        fill.position = bulb_pos;
        fill.direction = lamp_dir;
        fill.color = lamp_color;
        fill.intensity = lamp_intensity * 0.15f;
        fill.inner_cos = cosf(60.0f  * PI / 180.0f);
        fill.outer_cos = cosf(120.0f * PI / 180.0f);    // 接近半球散光
        s.lights.push_back(fill);
    }
}

static void build_mine_geometry(HostScene& s, const SceneParams& cfg) {
    // 煤壁 / 地面纹理 (由 cfg 控制, 默认 tarred_gravel)
    LoadedImage color_img  = load_texture_image(cfg.tex_color.c_str());
    LoadedImage normal_img = load_texture_image(cfg.tex_normal.c_str());

    int color_id = -1, normal_id = -1;
    if (color_img.valid())
        color_id = s.add_image_texture(color_img.rgba, color_img.width, color_img.height);
    if (normal_img.valid())
        normal_id = s.add_image_texture(normal_img.rgba, normal_img.width, normal_img.height);

    // 堆煤区独立纹理 (gravel_stones)
    LoadedImage rubble_color_img  = load_texture_image("textures/gravel_stones_diff_1k.jpg");
    LoadedImage rubble_normal_img = load_texture_image("textures/gravel_stones_nor_gl_1k.jpg");

    int rub_c_id = -1, rub_n_id = -1;
    if (rubble_color_img.valid())
        rub_c_id = s.add_image_texture(rubble_color_img.rgba, rubble_color_img.width, rubble_color_img.height);
    if (rubble_normal_img.valid())
        rub_n_id = s.add_image_texture(rubble_normal_img.rgba, rubble_normal_img.width, rubble_normal_img.height);

    int coal_tid, floor_tid;
    if (color_id >= 0) {
        Texture coal_tex = make_image_texture(color_id, normal_id,
            cfg.coal_tiling, cfg.coal_tint, cfg.normal_strength);
        coal_tid = s.add_texture(coal_tex);
        Texture floor_tex = make_image_texture(color_id, normal_id,
            cfg.coal_tiling * 0.7f,
            vec3(cfg.coal_tint.x * 0.9f, cfg.coal_tint.y * 0.9f, cfg.coal_tint.z * 0.9f),
            cfg.normal_strength);
        floor_tid = s.add_texture(floor_tex);
    } else {
        printf("WARNING: Rock050 not found, using procedural coal.\n");
        s.use_perlin = true;
        Texture pt{}; pt.type = TexType::COAL;
        coal_tid = s.add_texture(pt);
        floor_tid = coal_tid;
    }

    int coal_mat  = s.add_material(make_lambertian(vec3(0.02f), coal_tid));
    int floor_mat = s.add_material(make_lambertian(vec3(0.03f), floor_tid));

    // ------------------------------------------------------------------
    // 材质配置策略 (方案 B - 纯色 Lambertian 脏旧漆感):
    //   · 液压立柱三节 (leg_outer/mid/inner) 保留金属 —— 常摩擦, 表面会
    //     被不断打磨出光泽。
    //   · 其他所有钢构件全部改成 Lambertian + 深暗色, 模拟长期积煤尘、
    //     带锈、哑光油漆的表观。煤矿环境里这些面视觉上就是"吸光黑棕"。
    // ------------------------------------------------------------------
    SupportMaterials sup_mat;
    sup_mat.body      = s.add_material(make_lambertian(vec3(0.10f, 0.09f, 0.08f))); // 顶梁/底座: 积尘哑光漆 (偏黑棕)
    sup_mat.leg_outer = s.add_material(make_metal(vec3(0.72f, 0.70f, 0.68f), 0.25f, 0.60f));
    sup_mat.leg_mid   = s.add_material(make_metal(vec3(0.78f, 0.76f, 0.74f), 0.18f, 0.62f));
    sup_mat.leg_inner = s.add_material(make_metal(vec3(0.82f, 0.80f, 0.78f), 0.12f, 0.65f));
    sup_mat.linkage   = s.add_material(make_lambertian(vec3(0.18f, 0.12f, 0.08f))); // 连杆/横撑: 锈棕
    sup_mat.lampshade = s.add_material(make_lambertian(vec3(0.08f, 0.08f, 0.08f))); // 深色外壳
    sup_mat.light_bulb= s.add_material(make_emissive(vec3(1.00f, 0.98f, 0.92f), 800.0f)); // 灯泡极亮自发光: 雾中仍是清晰亮点, 同时为环境贡献间接光

    int steel_dark = s.add_material(make_lambertian(vec3(0.09f, 0.07f, 0.06f)));  // 输送机槽/端罩: 锈黑
    int steel_worn = s.add_material(make_lambertian(vec3(0.14f, 0.11f, 0.08f)));  // 挡板/托辊: 中等脏度
    int pipe_mat   = s.add_material(make_lambertian(vec3(0.16f, 0.11f, 0.07f)));  // 管道: 锈棕 (预留, 当前未用)
    int red_mat    = s.add_material(make_lambertian(vec3(0.35f, 0.10f, 0.07f)));  // 警示色红 (压暗)

    float hw = cfg.tunnel_width * 0.5f;
    float th = cfg.tunnel_height;
    float td = cfg.tunnel_depth;

    // Tunnel walls
    s.add_plane(vec3(0, 0, 0),    vec3(0, 1, 0),  floor_mat);
    s.add_plane(vec3(0, th, 0),   vec3(0, -1, 0), coal_mat);
    s.add_plane(vec3(0, 0, -td),  vec3(0, 0, 1),  coal_mat);
    s.add_plane(vec3(-hw, 0, 0),  vec3(1, 0, 0),  coal_mat);
    s.add_plane(vec3(hw, 0, 0),   vec3(-1, 0, 0), coal_mat);

    // 巷道四等分布局: 支架(1/2, x=-3.5~0) | 输送机(1/4, x=0~1.75) | 堆煤(1/8, x=1.75~2.625) | 待采煤壁(1/8, x=2.625~3.5)
    float quarter = cfg.tunnel_width * 0.25f;    // 1.75m
    float eighth = quarter * 0.5f;               // 0.875m
    float support_x = -hw + 0.90f;               // 基座后缘紧靠左墙
    float conv_x = quarter * 0.5f;               // 输送机中心 x=0.875
    float seam_x = hw - eighth * 0.5f;           // 煤壁中心 x=3.0625

    // 刮板输送机顶面高度 (下面会用到, 矿灯也瞄准这里)
    float conv_top_y = 0.20f;

    // Hydraulic supports — 间距0.5m
    float support_spacing = 1.94f;  // 1.44(支架z宽) + 0.50(间距)
    int num_supports = (int)((td - 0.5f) / support_spacing);
    for (int i = 0; i < num_supports; i++) {
        float z = -0.72f - i * support_spacing;
        // 矿灯照射点: 近乎"正下方"偏前 0.5m 打到传送带。
        // 原因: 参考图里灯是"从任意角度都能看到的亮点 + 小晕光", 不是长光柱。
        //       向下照 → 灯本体朝下 → 相机从侧方能看到灯边缘 → 成为亮点;
        //       侧方散射点也落在宽光锥内 → fog 采样可见 → 自然晕光。
        vec3 conveyor_target = vec3(conv_x, conv_top_y, z - 0.5f);
        build_hydraulic_support(s, vec3(support_x, 0, z), th, hw, sup_mat,
                                conveyor_target, cfg.support_lamp_intensity);
    }

    // ==========================================
    // 刮板输送机 (AFC) — 第三个1/4区域, 地面
    //   · 中央槽体 + 与槽分离的支架侧挡板 (两者之间留可见缝隙, 像实物一样分两部分)
    // ==========================================
    float conv_len = td * 0.48f; // 覆盖大部分巷道深度
    float trough_hx = 0.45f;
    float trough_hy = 0.08f;
    float trough_cy = conv_top_y - trough_hy; // 槽中心, 顶面 = conv_top_y
    // 中央槽体
    s.add_box(vec3(conv_x, trough_cy, -conv_len),
              vec3(trough_hx, trough_hy, conv_len), steel_dark);

    // 支架侧挡板 (与槽之间隔 ~4cm 缝隙), 比槽体稍高一截
    float guard_gap = 0.04f;
    float guard_hx = 0.03f;
    float guard_inner_x = conv_x - trough_hx - guard_gap; // 挡板内侧 x
    float guard_cx = guard_inner_x - guard_hx;            // 挡板中心 x
    s.add_box(vec3(guard_cx, 0.30f, -conv_len),
              vec3(guard_hx, 0.18f, conv_len), steel_worn);
    // 挡板底部延伸到地面的薄脚座 (避免缝隙一眼看到地板)
    s.add_box(vec3(guard_cx, 0.06f, -conv_len),
              vec3(guard_hx, 0.06f, conv_len), steel_dark);

    int num_rollers = (int)(td / 1.2f);
    for (int i = 0; i < num_rollers; i++) {
        float z = -0.5f - i * 1.2f;
        s.add_cylinder(vec3(conv_x, 0.06f, z), vec3(0, 0, 1), 0.06f, trough_hx, steel_worn);
    }

    // 待采煤壁区 — 未开采的实体煤壁 (x=2.625 ~ 3.5)
    s.add_box(vec3(seam_x, th * 0.5f, -td * 0.5f),
              vec3(eighth * 0.5f, th * 0.5f, td * 0.5f), coal_mat);

    // ==========================================
    // 堆煤区 — 从煤壁脚下斜坡延伸到传送带侧
    //   实际综采工作面落下的碎煤会堆成靠向煤壁的斜坡。
    //   这里用两块三角形拼成一个斜面 + 两端封口三角形。
    //   TODO: 后续可替换为碎石纹理 (make_image_texture) 增强真实感。
    // ==========================================
    int rubble_mat;
    if (rub_c_id >= 0) {
        Texture rub_tex = make_image_texture(
            rub_c_id, rub_n_id,
            4.0f,                              // tiling: 堆煤更密, 每米 4 格
            vec3(0.45f, 0.40f, 0.35f),         // tint: 放亮让石头形状读得清
            2.2f                               // normal strength: 强凹凸
        );
        int rub_tid = s.add_texture(rub_tex);
        rubble_mat = s.add_material(make_lambertian(vec3(0.05f), rub_tid));
    } else {
        rubble_mat = s.add_material(make_lambertian(vec3(0.055f, 0.050f, 0.048f)));
    }
    float rubble_x_lo = quarter;                   // 1.75 (传送带一侧)
    float rubble_x_hi = quarter + eighth;          // 2.625 (煤壁脚下)
    float rubble_y_lo = 0.06f;                     // 靠传送带那端几乎贴地
    float rubble_y_hi = th * 0.50f;                // 靠煤壁那端约半高
    float rubble_z_near = 0.0f;
    float rubble_z_far  = -td;

    vec3 A0(rubble_x_lo, rubble_y_lo, rubble_z_near);
    vec3 B0(rubble_x_hi, rubble_y_hi, rubble_z_near);
    vec3 C0(rubble_x_hi, rubble_y_hi, rubble_z_far);
    vec3 D0(rubble_x_lo, rubble_y_lo, rubble_z_far);
    // 斜面顶 (法线朝向 -X+Y, 即上方+传送带方向)
    s.add_quad(A0, B0, C0, D0, rubble_mat);
    // 两端封口 (让斜坡看起来像实体堆): 垂直三角形沿 z 两端
    s.add_triangle(vec3(rubble_x_lo, 0.0f, rubble_z_near),
                   vec3(rubble_x_hi, 0.0f, rubble_z_near),
                   B0, rubble_mat);
    s.add_triangle(vec3(rubble_x_lo, 0.0f, rubble_z_near),
                   B0, A0, rubble_mat);
    s.add_triangle(vec3(rubble_x_hi, 0.0f, rubble_z_far),
                   vec3(rubble_x_lo, 0.0f, rubble_z_far),
                   D0, rubble_mat);
    s.add_triangle(vec3(rubble_x_hi, 0.0f, rubble_z_far),
                   D0, C0, rubble_mat);

    // ==========================================
    // 散落煤块 — 程序生成的密集碎煤堆 (参考视频里是非常密的小角块)
    //   策略: 3 级撒布 (大-中-小), 几乎全用棱角体 (四面体 + 盒),
    //         用堆叠抖动形成多层, 目标是把底下斜坡完全盖住。
    //   用确定性 LCG, 保证每次构建分布一致。
    // ==========================================
    // 4 种煤块材质 (Lambertian, 不同深度的黑/灰/锈棕; 碎煤堆里主要就是这些色)
    int chunk_coal_mat   = s.add_material(make_lambertian(vec3(0.020f, 0.019f, 0.018f))); // 沥黑煤
    int chunk_coal2_mat  = s.add_material(make_lambertian(vec3(0.045f, 0.042f, 0.040f))); // 略亮煤
    int chunk_shale_mat  = s.add_material(make_lambertian(vec3(0.085f, 0.075f, 0.065f))); // 泥页岩灰
    int chunk_rust_mat   = s.add_material(make_lambertian(vec3(0.145f, 0.095f, 0.065f))); // 含铁锈棕

    // 坡面上的 (s, z) → 世界坐标, s ∈ [0, 1] (0 = 坡底/传送带侧, 1 = 坡顶/煤壁侧)
    auto slope_pos = [=](float ss, float zz) {
        float x = rubble_x_lo + (rubble_x_hi - rubble_x_lo) * ss;
        float y = rubble_y_lo + (rubble_y_hi - rubble_y_lo) * ss;
        return vec3(x, y, zz);
    };
    // 坡面外法线方向 (煤块应沿此方向"凸出"于坡面)
    vec3 slope_normal = normalize(vec3(-(rubble_y_hi - rubble_y_lo),
                                       (rubble_x_hi - rubble_x_lo), 0.0f));

    // 简单 LCG PRNG (种子固定, 结果可复现)
    uint32_t rng = 0x9e3779b9u;
    auto rndf = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return (float)(rng & 0xFFFFFFu) / (float)0x1000000u;
    };

    const float PI_CHUNK = 3.14159265f;

    // ----- 形状生成 (内嵌 lambda) -----
    //   shape_kind: 0=盒, 1=四面体, 2=球(少量)
    auto emit_chunk = [&](vec3 c, float r, int shape_kind, int mat) {
        if (shape_kind == 0) {
            // 盒子; 三轴独立半尺寸 → 长方块感觉
            float hx = r * (0.55f + rndf() * 0.80f);
            float hy = r * (0.40f + rndf() * 0.55f);
            float hz = r * (0.55f + rndf() * 0.80f);
            s.add_box(c, vec3(hx, hy, hz), mat);
        } else if (shape_kind == 1) {
            // 四面体 (底 3 顶点在 c 下方一点, 顶点在上方稍抖), 方位随机
            float a0 = rndf() * 2.0f * PI_CHUNK;
            float a1 = a0 + 2.0f * PI_CHUNK / 3.0f;
            float a2 = a0 + 4.0f * PI_CHUNK / 3.0f;
            float rb = r * (0.95f + rndf() * 0.30f);   // 底半径
            float y_base = -r * (0.25f + rndf() * 0.30f);
            float y_top  =  r * (0.70f + rndf() * 0.50f);
            vec3 p0 = c + vec3(cosf(a0) * rb, y_base, sinf(a0) * rb);
            vec3 p1 = c + vec3(cosf(a1) * rb, y_base, sinf(a1) * rb);
            vec3 p2 = c + vec3(cosf(a2) * rb, y_base, sinf(a2) * rb);
            vec3 p3 = c + vec3((rndf() - 0.5f) * r * 0.4f,
                                y_top,
                                (rndf() - 0.5f) * r * 0.4f);
            s.add_triangle(p0, p2, p1, mat);
            s.add_triangle(p0, p1, p3, mat);
            s.add_triangle(p1, p2, p3, mat);
            s.add_triangle(p2, p0, p3, mat);
        } else {
            s.add_sphere(c, r * 0.85f, mat);
        }
    };

    auto pick_shape = [&]() {
        // 参考视频里几乎全是棱角, 球体压到 5%, 主力是盒 + 四面体
        float p = rndf();
        if (p < 0.45f) return 0;      // 盒
        if (p < 0.95f) return 1;      // 四面体
        return 2;                     // 球 (少量鹅卵感)
    };
    auto pick_mat = [&]() {
        float p = rndf();
        if (p < 0.55f) return chunk_coal_mat;
        if (p < 0.80f) return chunk_coal2_mat;
        if (p < 0.93f) return chunk_shale_mat;
        return chunk_rust_mat;
    };

    // ----- 3 级撒布 -----
    //   全部是小碎 (<= 3cm); 目标是从相机距离看只形成粗糙不规则的"表面",
    //   个体煤块在宏观下退化成亚像素噪点, 只在近距离才能分辨砾石形状。
    //   base 斜坡上已经有 gravel 贴图 + 法线, 这里做的是"把平面变凹凸"。
    struct Tier { int count; float r_min; float r_max; float lift_base; float lift_jitter; };
    Tier tiers[3] = {
        {  800, 0.018f, 0.030f, 0.005f, 0.015f },   // "中": 2-3cm, 形成主要起伏
        { 2500, 0.008f, 0.018f,-0.002f, 0.010f },   // "小": 1-2cm
        { 4000, 0.004f, 0.010f,-0.003f, 0.006f },   // "微": 4-10mm, 填充表面
    };

    for (int t = 0; t < 3; ++t) {
        const Tier& T = tiers[t];
        for (int i = 0; i < T.count; ++i) {
            // 沿坡面均匀抽样 (不再偏向坡底 — 参考图里煤堆整个斜坡都堆满)
            float ss = rndf();
            float zz = rubble_z_far + (rubble_z_near - rubble_z_far) * rndf();

            // 小扰动打破栅格
            ss += (rndf() - 0.5f) * 0.06f;
            zz += (rndf() - 0.5f) * 0.20f;
            ss = fmaxf(0.0f, fminf(1.0f, ss));

            vec3 base = slope_pos(ss, zz);

            // 尺寸: 在 tier 范围内对数倾向 (平方)
            float u = rndf();
            float r = T.r_min + u * u * (T.r_max - T.r_min);

            // 沿法线抬高 + 沿法线随机抖动 (有些露出多, 有些只冒一点点) → 多层堆叠感
            float lift_amt = T.lift_base + rndf() * T.lift_jitter;
            vec3 c = base + slope_normal * (r * 0.5f + lift_amt);

            // 切向小抖动 (x-z 平面内), 让同一 tier 内的块不规则排布
            c = c + vec3((rndf() - 0.5f) * r * 0.8f,
                         (rndf() - 0.5f) * r * 0.3f,
                         (rndf() - 0.5f) * r * 0.8f);

            emit_chunk(c, r, pick_shape(), pick_mat());
        }
    }

    // ==========================================
    // 刮板输送机上的散煤流 — 沿带面堆成一道, 随动画沿 +Z 整体流动.
    //   几何: 带面 y = conv_top_y (=0.20), x ∈ [conv_x ± trough_hx], 长度方向 z ∈ [-2·conv_len, 0]
    //   分布: x 高斯向中心聚拢 (煤块堆中间, 两侧稀疏), y 按中心高度抛物线堆高
    //         (刮板把煤刮成中间鼓起的长条堆)
    //   动画: 每块用 "基准 z_b + conveyor_offset 再 wrap" 得到实际 z,
    //         让煤整体沿 +Z 持续流动且循环无缝 (到近端就 wrap 回远端).
    // ==========================================
    const float belt_z_lo = -2.0f * conv_len;
    const float belt_z_hi = 0.0f;
    const float belt_len  = belt_z_hi - belt_z_lo;
    const float belt_y_base = conv_top_y + 0.005f;  // 微微浮起避免 z-fighting
    const float belt_offset = cfg.conveyor_offset;

    // Wrap z 到 [belt_z_lo, belt_z_hi): z + offset 越过 belt_z_hi 的块会回到 belt_z_lo,
    // 形成闭环流动.
    auto wrap_z = [=](float z) {
        float t = z - belt_z_lo;
        t = fmodf(t, belt_len);
        if (t < 0.0f) t += belt_len;
        return belt_z_lo + t;
    };

    // 采煤机身在带上的 Z 占位 (跟随动画). 机身底离带面只有 6cm, 煤堆高 10-12cm
    // 放进去一定和身体穿模. 直接跳过这段 Z, 让采煤机下方是光带 (视觉上身体
    // 本来就会完全遮住这段 belt, 肉眼看不出).
    const float sh_l_total      = 4.5f;                            // 跟 coal_mine.cu 里 sh_l 一致
    const float sh_z_anim_center = -4.5f + cfg.shearer_z_offset;
    const float sh_pad          = 0.25f;                            // 前后各留 25cm 过渡
    const float sh_skip_lo      = sh_z_anim_center - sh_l_total * 0.5f - sh_pad;
    const float sh_skip_hi      = sh_z_anim_center + sh_l_total * 0.5f + sh_pad;

    // 煤块数量按带面积粗估: 38m 长 × 0.9m 宽 ≈ 34 m², 每 m² 约 35 块 → ~1200 块
    //
    // 关键: 为了让跨帧时每个煤块能"保持身份"沿带平移 (而不是乱跳形状),
    // 我们必须每次迭代消耗相同数量的 rndf() 调用, 跳过发射不能跳过抽数.
    // 所以: 先一次把所有需要的 rndf 抽完, 再检查是否在机身遮挡区决定 emit.
    const int belt_chunks = 1200;
    for (int i = 0; i < belt_chunks; i++) {
        // ---- 位置与尺寸 (7 次 rndf) ----
        float u1      = fmaxf(rndf(), 1e-6f);
        float u2      = rndf();
        float z_u     = rndf();
        float y_u     = rndf();
        float r_u     = rndf();
        // ---- 形状与材质决策 (2 次) ----
        float shape_u = rndf();
        float mat_u   = rndf();
        // ---- 形状细节 (6 次: tetrahedron 用满; box 用前 3 个; sphere 不用) ----
        float d0 = rndf(), d1 = rndf(), d2 = rndf();
        float d3 = rndf(), d4 = rndf(), d5 = rndf();

        // x 位置: Box-Muller 高斯, 夹到 [±0.75*trough_hx]
        float gauss = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * PI_CHUNK * u2);
        float x_off = gauss * (trough_hx * 0.28f);
        x_off = fmaxf(-trough_hx * 0.75f, fminf(trough_hx * 0.75f, x_off));
        float bx = conv_x + x_off;

        // z: 基准均匀 + offset + wrap
        float z_base = belt_z_lo + z_u * belt_len;
        float bz = wrap_z(z_base + belt_offset);

        // 堆高: 中心 12cm, 边缘 0. 抛物线包络 (刮板堆型).
        float dist_norm = fabsf(x_off) / (trough_hx * 0.75f);
        float pile_envelope = fmaxf(0.0f, 1.0f - dist_norm * dist_norm);
        float pile_height = 0.120f * pile_envelope;
        float y_lift = y_u * pile_height;

        // 尺寸: 1.2-3.7cm, 平方分布偏小
        float r = 0.012f + r_u * r_u * 0.025f;
        float by = belt_y_base + y_lift + r * 0.4f;

        // 形状/材质映射 (和 rubble 一致: 45% 盒, 50% 四面体, 5% 球)
        int shape = (shape_u < 0.45f) ? 0 : (shape_u < 0.95f ? 1 : 2);
        int mat   = (mat_u < 0.55f) ? chunk_coal_mat
                   : (mat_u < 0.80f) ? chunk_coal2_mat
                   : (mat_u < 0.93f) ? chunk_shale_mat
                                     : chunk_rust_mat;

        // 机身遮挡区: 身体底离带面只有 6cm, 堆 12cm 会穿模; 身体本来也全挡住,
        // 所以直接跳过 (但前面所有 rndf 已抽完, RNG 漂移为 0).
        if (bz > sh_skip_lo && bz < sh_skip_hi) continue;

        vec3 c(bx, by, bz);
        if (shape == 0) {
            // 盒子: 三轴独立半尺寸
            s.add_box(c, vec3(r * (0.55f + d0 * 0.80f),
                              r * (0.40f + d1 * 0.55f),
                              r * (0.55f + d2 * 0.80f)), mat);
        } else if (shape == 1) {
            // 四面体: 底 3 顶, 顶 1 点, 方位随机
            float a0 = d0 * 2.0f * PI_CHUNK;
            float a1 = a0 + 2.0f * PI_CHUNK / 3.0f;
            float a2 = a0 + 4.0f * PI_CHUNK / 3.0f;
            float rb = r * (0.95f + d1 * 0.30f);
            float y_base_t = -r * (0.25f + d2 * 0.30f);
            float y_top_t  =  r * (0.70f + d3 * 0.50f);
            vec3 p0 = c + vec3(cosf(a0) * rb, y_base_t, sinf(a0) * rb);
            vec3 p1 = c + vec3(cosf(a1) * rb, y_base_t, sinf(a1) * rb);
            vec3 p2 = c + vec3(cosf(a2) * rb, y_base_t, sinf(a2) * rb);
            vec3 p3 = c + vec3((d4 - 0.5f) * r * 0.4f,
                                y_top_t,
                                (d5 - 0.5f) * r * 0.4f);
            s.add_triangle(p0, p2, p1, mat);
            s.add_triangle(p0, p1, p3, mat);
            s.add_triangle(p1, p2, p3, mat);
            s.add_triangle(p2, p0, p3, mat);
        } else {
            s.add_sphere(c, r * 0.85f, mat);
        }
    }

    // ==========================================
    // 采煤机 (Shearer) — 综采机
    //   机身骑在刮板输送机上 (高度 ≈ 巷道一半),
    //   摇臂从机身的"前端"沿 -Z 方向伸出, 末端是大滚筒,
    //   滚筒直径 ≈ 煤壁高度的 3/4, 居于煤壁的上 3/4 区段。
    // ==========================================
    // 方案 B: 机身 = 褪色 + 积尘的工业黄漆 (Lambertian, 不再反金色高光)
    //         滚筒/端罩 = 被煤尘包裹的深棕
    //         叶片/刮板 = 磨损钢 (Lambertian 中灰), 不反射暖光
    int shearer_body_mat = s.add_material(make_lambertian(vec3(0.28f, 0.20f, 0.08f)));
    int shearer_drum_mat = s.add_material(make_lambertian(vec3(0.10f, 0.08f, 0.07f)));
    int shearer_vane_mat = s.add_material(make_lambertian(vec3(0.22f, 0.20f, 0.18f)));

    const float PI = 3.14159265f;

    // ---- 机身: 加长, 高度 = 巷道一半 ----
    float sh_h = th * 0.50f;                  // 1.3m (= 巷道高度一半)
    float sh_w = 0.78f;                       // 宽度 (放在输送机槽内)
    float sh_l = 4.5f;                        // 长度 (沿Z轴, 比之前大幅加长)
    float sh_gap = 0.06f;                     // 与传送带之间的间隙
    float sh_y = conv_top_y + sh_gap + sh_h * 0.5f; // 机身中心y (≈0.91)
    float sh_x = conv_x;                      // 居中骑跨在输送机上
    // 动画平移: 所有采煤机组件 (机身/端罩/摇臂/滚筒/叶片) 的 Z 都从 sh_z 派生,
    // 所以给 sh_z 加偏移 = 整机沿巷道平移.
    float sh_z = -4.5f + cfg.shearer_z_offset;
    float sh_z_front = sh_z + sh_l * 0.5f;    // 机身"前端" (靠近相机/巷道口一侧)

    // 主机身
    s.add_box(vec3(sh_x, sh_y, sh_z),
              vec3(sh_w * 0.5f, sh_h * 0.5f, sh_l * 0.5f), shearer_body_mat);

    // 顶部设备舱 / 电缆托架 (略短于主机身, 偏向后端)
    s.add_box(vec3(sh_x, sh_y + sh_h * 0.55f, sh_z - 0.10f),
              vec3(sh_w * 0.45f, sh_h * 0.10f, sh_l * 0.40f), shearer_body_mat);

    // 机身两端的端罩 (前后端各一块, 略向内收, 视觉上断开方盒感)
    s.add_box(vec3(sh_x, sh_y, sh_z_front - 0.05f),
              vec3(sh_w * 0.52f, sh_h * 0.45f, 0.05f), shearer_drum_mat);
    s.add_box(vec3(sh_x, sh_y, sh_z - sh_l * 0.5f + 0.05f),
              vec3(sh_w * 0.52f, sh_h * 0.45f, 0.05f), shearer_drum_mat);

    // ---- 滚筒: 直径 = 煤壁高度 × 3/4, 居于煤壁的上 3/4 区段 ----
    float drum_r = th * (3.0f / 8.0f);        // = 0.975m  (直径 = 1.95m = 0.75*th)
    float drum_l = 1.10f;                     // 沿X轴的厚度 (圆盘状)
    float drum_cy = th * (5.0f / 8.0f);       // 1.625m → 滚筒覆盖 y ∈ [0.65, 2.6] = 上3/4
    // X 位置: 大部分露在巷道里, 外缘略嵌入煤壁
    float drum_cx = rubble_x_hi - drum_l * 0.30f;  // 2.625 - 0.33 = 2.295
    // Z 位置: 在机身前端的更前方 (沿 +Z 伸出 ~1.0m)
    float drum_cz = sh_z_front + 1.10f;       // ≈ -1.15

    // ---- 摇臂 (Ranging Arm): 从机身前端面伸出, 主要沿 -Z 方向, 略向上+略向煤壁 ----
    float arm_r = 0.30f;                      // 加粗的摇臂半径
    vec3 arm_start = vec3(sh_x + sh_w * 0.20f,    // 前端面、靠煤壁一侧
                          sh_y + sh_h * 0.30f,    // 偏上
                          sh_z_front);             // 机身前端 z
    vec3 arm_end   = vec3(drum_cx, drum_cy, drum_cz);
    vec3 arm_d = arm_end - arm_start;
    float arm_len = arm_d.length();
    vec3 arm_axis = arm_d / arm_len;
    vec3 arm_mid  = (arm_start + arm_end) * 0.5f;
    // 主摇臂
    s.add_cylinder(arm_mid, arm_axis, arm_r, arm_len * 0.5f, shearer_body_mat);
    // 摇臂根部铰接套 (机身侧, 略粗)
    s.add_cylinder(arm_start + arm_axis * 0.18f, arm_axis,
                   arm_r + 0.05f, 0.15f, shearer_drum_mat);
    // 摇臂头部减速箱 (滚筒侧, 更粗)
    s.add_cylinder(arm_end - arm_axis * 0.18f, arm_axis,
                   arm_r + 0.10f, 0.16f, shearer_drum_mat);

    // 螺旋滚筒 (Cutting Drum) — 轴线沿X轴(朝向煤壁, 贴壁切削)
    s.add_cylinder(vec3(drum_cx, drum_cy, drum_cz),
                   vec3(1.0f, 0.0f, 0.0f), drum_r, drum_l * 0.5f, shearer_drum_mat);

    // 螺旋叶片 (Helical Vanes) — 像螺丝一样的连续螺旋凸出结构
    // 2条螺旋叶片(双头螺纹), 每条2圈, 每圈24段 (滚筒变粗后用更密的段数让曲线平滑)
    int num_vanes = 2;
    int num_turns = 2;
    int segs_per_turn = 24;
    int total_segs = num_turns * segs_per_turn;
    float vane_protrusion = drum_r * 0.13f;       // 凸出高度按滚筒半径成比例 (~0.13)
    float vane_thickness  = drum_r * 0.055f;      // 叶片厚度(圆柱半径) ~0.055
    float seg_len = drum_l / (float)total_segs * 1.5f; // 每段长度 (略有重叠)

    // 动画旋转: 对所有叶片段加相同相位 = 整个滚筒绕 X 轴转动.
    //   主圆柱因旋转对称无视觉变化, 所以只在螺旋叶片的参数化里加 drum_rot.
    float drum_rot = cfg.drum_rotation;
    for (int v = 0; v < num_vanes; v++) {
        float phase = v * PI; // 双头螺纹: 相位差π
        for (int si = 0; si < total_segs; si++) {
            float t = (float)si / segs_per_turn * 2.0f * PI + phase + drum_rot;
            float x_rel = ((float)si / total_segs - 0.5f) * drum_l;

            // 叶片在滚筒表面外侧的位置
            float R = drum_r + vane_protrusion * 0.5f;
            float cy = cosf(t) * R;
            float cz = sinf(t) * R;
            vec3 seg_pos = vec3(drum_cx + x_rel, drum_cy + cy, drum_cz + cz);

            // 切线方向: 沿螺旋线的切线
            float dx = drum_l / total_segs;
            float dy = -sinf(t) * R * (2.0f * PI / segs_per_turn);
            float dz = cosf(t) * R * (2.0f * PI / segs_per_turn);
            float dl = sqrtf(dx*dx + dy*dy + dz*dz);
            vec3 tangent = vec3(dx/dl, dy/dl, dz/dl);

            s.add_cylinder(seg_pos, tangent, vane_thickness, seg_len * 0.5f, shearer_vane_mat);
        }
    }

    // Lights from config: 统一用冷白光与支架矿灯保持一致
    for (int i = 0; i < cfg.num_lights && i < 4; i++) {
        const LightParams& lp = cfg.lights[i];
        SpotLight lamp = make_mine_lamp(lp.pos, lp.target, lp.intensity);
        lamp.color = vec3(0.92f, 0.96f, 1.00f);
        lamp.inner_cos = cosf(lp.inner_deg * PI / 180.0f);
        lamp.outer_cos = cosf(lp.outer_deg * PI / 180.0f);
        s.lights.push_back(lamp);
    }
}

HostScene build_m6_scene(int width, int height, const SceneParams& cfg) {
    HostScene s;
    float aspect = (float)width / (float)height;
    s.camera.init(cfg.cam_pos, cfg.cam_lookat, vec3(0,1,0), cfg.cam_fov, aspect);
    build_mine_geometry(s, cfg);
    return s;
}

HostScene build_m7_scene(int width, int height, const SceneParams& cfg) {
    HostScene s = build_m6_scene(width, height, cfg);
    if (cfg.fog_enabled) {
        s.has_volume = true;
        s.volume.base_density = cfg.fog_density;
        s.volume.scatter_albedo = cfg.fog_scatter;
        s.volume.hg_g = cfg.fog_hg_g;
        s.volume.scatter_color = cfg.fog_color;
        s.volume.use_noise = 1;
        s.volume.noise_scale = cfg.fog_noise_scale;
        s.volume.noise_strength = cfg.fog_noise_strength;
    }
    return s;
}

HostScene build_m8_scene(int width, int height, const SceneParams& cfg) {
    return build_m7_scene(width, height, cfg);
}

HostScene build_m9_scene(int width, int height, const SceneParams& cfg) {
    return build_m8_scene(width, height, cfg);
}
