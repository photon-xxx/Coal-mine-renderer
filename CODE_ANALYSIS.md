# CoalMineRenderer — 代码解析与重构设计说明

> 本文档面向代码审查与学习用途，系统梳理项目各模块的实现原理、关键设计决策，以及针对工程质量的重构建议。

---

## 目录

1. [项目整体架构](#1-项目整体架构)
2. [构建系统](#2-构建系统-cmakeliststxt)
3. [核心数学层](#3-核心数学层-srccore)
4. [几何与加速结构](#4-几何与加速结构-srcgeometry)
5. [材质与纹理系统](#5-材质与纹理系统)
6. [光源模型](#6-光源模型-srclightspotlightcuh)
7. [体积介质](#7-体积介质-srcvolumemediumcuh)
8. [渲染主循环](#8-渲染主循环-srcrendererenderercuh--cu)
9. [后处理管线](#9-后处理管线-srcrendererpostprocesscuh)
10. [场景系统](#10-场景系统-srcscene)
11. [工具模块](#11-工具模块-srcutil)
12. [程序入口与运行模式](#12-程序入口与运行模式-srcmaincuh)
13. [重构设计建议](#13-重构设计建议)

---

## 1. 项目整体架构

### 1.1 技术定位

本项目是一个**基于 CUDA 的 GPU 路径追踪渲染器**，以煤矿综采工作面作为目标场景。其核心特性：

| 特性 | 实现方式 |
|------|---------|
| 并行计算 | CUDA，每个像素对应一个 GPU 线程 |
| 全局光照 | Monte Carlo 路径追踪 |
| 直接光 | Next Event Estimation (NEE) |
| 金属材质 | Cook-Torrance GGX BRDF |
| 体积雾 | Delta Tracking + 等角采样 |
| 煤层纹理 | Perlin 噪声程序化生成 + 图像纹理 |
| 加速结构 | BVH（SAH 构建，GPU 迭代遍历）|
| 后处理 | ACES Tone Mapping + Bloom + Vignette |

### 1.2 模块依赖关系

```
main.cu
 ├── scene/coal_mine.cu       ← 煤矿场景构建
 │    └── scene/scene_data.cuh ← HostScene / DeviceScene
 ├── scene/test_scenes.cu     ← M0-M5 测试场景
 ├── render/renderer.cu       ← GPU 渲染核心
 │    ├── render/postprocess.cuh
 │    ├── geometry/*.cuh       ← 图元求交
 │    ├── material/material.cuh
 │    ├── texture/*.cuh
 │    └── volume/medium.cuh
 └── util/                    ← IO / 配置 / OBJ 加载
      ├── image_io.cpp
      ├── texture_loader.cpp
      ├── obj_loader.cu
      └── scene_config.h
```

### 1.3 数据流概览

```
CPU 端构建                GPU 端渲染
──────────────────        ─────────────────────────────────────
SceneParams (cfg)         pathtrace_kernel<<<grid, block>>>()
     │                         每线程 → 一个像素
     ▼                         对每个 SPP 样本:
HostScene (vectors)            camera.get_ray(u, v)
     │                         ↓
  upload_scene()          hit_scene_bvh()  ← BVH 遍历
     │                         ↓
     ▼                    体积采样 / 表面着色 / NEE
DeviceScene (GPU ptrs)         ↓
     │                    throughput 累积
     └──────────────────► pixel = Σ sample / SPP
                               ↓
                          tonemap_kernel (ACES + γ)
                               ↓
                          d_framebuffer → cudaMemcpy → PNG
```

---

## 2. 构建系统 (`CMakeLists.txt`)

### 2.1 关键配置解读

```cmake
set(CMAKE_CUDA_ARCHITECTURES "80;89")
```

同时编译 SM 80（A100）和 SM 89（RTX 4090）两个 PTX 目标，确保跨代 GPU 可运行。

```cmake
set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH ... FORCE)
```

**在 `project()` 之前**显式绑定 CUDA host compiler 为同一份 MSVC `cl.exe`，解决 CLion 在非 VS Developer 环境下 nvcc 找不到 host compiler 的问题。

```cmake
$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
```

对 CUDA 文件将 `/utf-8` 通过 `-Xcompiler` 透传给 nvcc 的 host 编译步骤，避免直接写 `/utf-8` 时 nvcc 前端拒绝该 flag。

```cmake
set_target_properties(CoalMineRenderer PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)
```

`CUDA_SEPARABLE_COMPILATION ON` 允许多个 `.cu` 文件之间的 `__device__` 函数调用进行链接。产物直接输出至项目根目录，方便相对路径访问 `textures/` 和 `config/`。

---

## 3. 核心数学层 (`src/core/`)

### 3.1 `vec3.cuh` — 三维向量

`vec3` 是整个系统最基础的数学类型，同时标注了 `__host__ __device__`，可在 CPU 和 GPU 上使用。

**设计要点：**

- **结构体而非类**：POD 类型（Plain Old Data），可直接在 `cudaMemcpy` / `union` 中使用，无需序列化。
- **运算符重载**：覆盖了算术、比较、赋值操作，代码可读性与标量运算一致。
- **辅助函数族**：

| 函数 | 用途 |
|------|------|
| `normalize(v)` | 归一化，含零向量保护 |
| `reflect(v, n)` | 镜面反射方向 |
| `lerp(a, b, t)` | 线性插值 |
| `smoothstep(e0, e1, x)` | 平滑阶梯插值，用于体积密度阈值化 |
| `luminance(c)` | Rec.709 亮度计算，用于 Firefly Clamp |
| `vmin / vmax` | 逐分量 min/max，用于 AABB 构建 |

### 3.2 `ray.cuh` — 光线

```cpp
struct Ray {
    vec3 origin;
    vec3 direction;
    __device__ vec3 at(float t) const { return origin + t * direction; }
};
```

极简设计，`at(t)` 是光线参数方程 $R(t) = O + tD$，在求交、体积采样中频繁调用。

### 3.3 `camera.cuh` — 相机

**透视相机模型**（`init()` 在 CPU 端运行，`get_ray()` 在 GPU 端运行）：

```
theta = vfov * π/180
h = tan(theta/2)
viewport_height = 2h
viewport_width = aspect * viewport_height

w = normalize(lookfrom - lookat)   // 相机朝向（反向）
u = normalize(cross(vup, w))        // 相机右方向
v = cross(w, u)                     // 相机上方向

lower_left_corner = origin - horizontal/2 - vertical/2 - w
```

`get_ray(s, t)` 将归一化屏幕坐标映射为方向向量，其中 `s ∈ [0,1]` 为水平，`t ∈ [0,1]` 为垂直。每次采样加入亚像素随机扰动，实现抗锯齿。

---

## 4. 几何与加速结构 (`src/geometry/`)

### 4.1 物体表示 — `hittable.cuh`

采用**标记联合（tagged union）**存储所有几何类型：

```cpp
enum class GeomType : int { SPHERE = 0, PLANE, CYLINDER, BOX, TRIANGLE };

struct SceneObject {
    GeomType type;
    int material_id;
    union {
        SphereData   sphere;
        PlaneData    plane;
        CylinderData cylinder;
        BoxData      box;
        TriangleData triangle;
    };
};
```

**优点**：单一数组存储所有物体，GPU 上连续内存访问，无虚函数指针（CUDA 不支持设备端虚函数调用）。

**HitRecord** 存储碰撞信息：`t`（光线参数）、`point`、`normal`、`front_face`（是否正面）、`material_id`。`set_face_normal()` 确保法线始终指向光线入射侧。

### 4.2 AABB 包围盒

**Slab Method** 求交：

```
for axis in (X, Y, Z):
    t0 = (lo[axis] - origin[axis]) / dir[axis]
    t1 = (hi[axis] - origin[axis]) / dir[axis]
    if (inv_d < 0) swap(t0, t1)
    t_min = max(t_min, t0)
    t_max = min(t_max, t1)
if t_max <= t_min → miss
```

利用指针算术 `(&r.origin.x)[a]` 对 X/Y/Z 三轴进行统一循环处理，避免重复代码。

### 4.3 BVH 加速结构 — `bvh.cuh`

**CPU 端 SAH 建树**（Surface Area Heuristic）：

$$\text{cost}(L, R) = N_L \cdot SA_L + N_R \cdot SA_R$$

遍历三个轴上的所有可能分割点，选择使 cost 最小的方案。叶子节点阈值为 4 个物体（平衡建树速度与遍历效率）。

**GPU 端迭代遍历**：

```cpp
int stack[64];
int sp = 0;
stack[sp++] = 0;  // root
while (sp > 0) {
    int node_idx = stack[--sp];
    if (!node.bbox.hit(ray, t_min, closest)) continue;
    if (node.is_leaf) { /* 逐一求交 */ }
    else { stack[sp++] = left; stack[sp++] = right; }
}
```

使用固定大小的栈（64 级），避免动态内存分配。GPU 上无递归（不支持深度递归），故改用迭代方式。

### 4.4 各图元求交

| 图元 | 核心求交公式 |
|------|------------|
| **Sphere** | 解方程 $\|O + tD - C\|^2 = r^2$，即 $at^2 + bt + c = 0$，$a = D \cdot D$，$b = 2(O-C)\cdot D$，$c = (O-C)\cdot(O-C) - r^2$ |
| **Plane** | $t = \frac{(P_0 - O) \cdot N}{D \cdot N}$，仅当分母非零时有效 |
| **Cylinder** | 先对轴方向投影，转化为 2D 圆的求交；再检测端盖（两个圆形平面） |
| **Box** | Slab Method（三对平行平面求交区间的交集） |
| **Triangle** | Möller–Trumbore 算法，用重心坐标 $(u, v)$ 判断点是否在三角内 |

---

## 5. 材质与纹理系统

### 5.1 材质 — `material/material.cuh`

三种材质类型：

| 类型 | 描述 | 关键参数 |
|------|------|---------|
| `LAMBERTIAN` | 漫反射，完全哑光 | `albedo`，`texture_id` |
| `METAL` | Cook-Torrance GGX 金属 | `albedo`，`roughness` (0=镜面, 1=漫反射)，`metallic_f0`（基础反射率）|
| `EMISSIVE` | 自发光（光源几何） | `emission`，`emission_strength` |

工厂函数 `make_lambertian()`、`make_metal()`、`make_emissive()` 封装初始化，避免漏初始化字段。

### 5.2 纹理 — `texture/texture.cuh`

三种纹理类型：

| 类型 | 来源 | 用途 |
|------|------|------|
| `SOLID` | 常量颜色 | 金属、测试场景 |
| `COAL` | Perlin 噪声程序化 | 煤层表面（不依赖图片文件） |
| `IMAGE` | CUDA 纹理对象 | PBR 图像纹理（color + normal map）|

`Texture` 结构同时包含 `tiling`（UV 缩放）、`tint`（色调乘数，将灰色岩石压暗为煤黑色）、`normal_strength`（法线贴图强度）。

### 5.3 图像纹理管线

```
stb_image (CPU, jpg 解码)
     │
     ▼
RGBA float 数组 (线性空间)
     │
  create_cuda_texture()
     │
cudaMallocArray + cudaMemcpy2DToArray
     │
cudaCreateTextureObject (双线性过滤, Wrap 寻址)
     │
     ▼ (GPU 端)
tex2D<float4>(texObj, u, v)  ← 硬件加速采样
```

UV 坐标通过 `world_to_uv()` 从世界坐标平面投影得到：根据表面法线主方向选择投影平面（地面用 XZ、侧壁用 ZY、后壁用 XY），再乘 `tiling` 实现重复。

### 5.4 程序化煤纹理 — `coal_texture.cuh`

颜色通过三尺度 turbulence 叠加：

```
lum = 0.01 + 0.008 * turbulence(p * 0.8, 5)   // 粗尺度：大块煤炭变化
        + 0.004 * turbulence(p * 6.0, 3)        // 中尺度：表面纹理
        + 0.002 * turbulence(p * 25.0, 2)       // 微尺度：细粒感
```

法线扰动通过有限差分梯度估计（每个轴双侧采样 turbulence 取差值），三尺度加权叠加形成凹凸感。

---

## 6. 光源模型 (`src/light/spotlight.cuh`)

**聚光灯（SpotLight）**：

$$L_{spot}(P) = \frac{I \cdot C_{color}}{d^2} \cdot \text{cone\_atten}(\cos\alpha)$$

$$\text{cone\_atten} = \text{clamp}\left(\frac{\cos\alpha - \cos\theta_{outer}}{\cos\theta_{inner} - \cos\theta_{outer}}, 0, 1\right)$$

- **内锥角 15°**：全强度区域
- **外锥角 30°**：平滑过渡到零
- **矿灯色温**：`(1.0, 0.85, 0.6)` 约 4000K 暖黄色

`make_mine_lamp()` 工厂函数按煤矿矿灯参数预设，接受位置和照射目标点，自动计算方向向量。

煤矿场景（M6-M9）中约有 20 个液压支架，每个支架上方挂一盏矿灯指向传送带。为降低 NEE 每次弹射的光源评估开销，采用**随机单光源选择策略**：

```cpp
int li = (int)(random_float(&rng) * num_lights);
float light_weight = (float)num_lights;  // 无偏修正系数
```

---

## 7. 体积介质 (`src/volume/medium.cuh`)

### 7.1 非均匀密度场

```
d(p) = base_density × (0.25 + noise_strength × smoothstep(0.35, 0.70, turbulence(p)))
```

- **薄基底雾**（`0.25 × base_density`）：始终存在，提供均匀衰减
- **团状浓雾**（噪声超过阈值时急剧增大）：形成真实感的尘雾团
- `smoothstep(0.35, 0.70)` 产生清晰边界，避免密度变化过于平滑

### 7.2 Delta Tracking（Woodcock Tracking）

在非均匀介质中采样散射事件：

```
majorant = base × (0.25 + noise_strength)   // 密度上界
t = 0
循环（最多 256 次）:
    t -= log(rand()) / majorant              // 按均匀介质步进
    if t > surface_t: 未散射，返回 false
    local_density = get_density(ray.at(t))
    if rand() < local_density / majorant:    // 概率接受/拒绝
        散射在 t 处，返回 true
```

虚散射（null-collision）概率 = `1 - local_density / majorant`，保证无偏。

### 7.3 Ratio Tracking（透射率估计）

```
Tr = 1.0
循环:
    t -= log(rand()) / majorant
    if t > max_t: break
    Tr *= (1 - density(t) / majorant)
    if Tr < 1e-4: 俄罗斯轮盘赌终止
```

比 Beer-Lambert 的中点近似 `exp(-density * t)` 更精确，对非均匀密度无偏。

### 7.4 等角采样（Equi-Angular Sampling）

**目的**：对初级光线（depth=0）的单次散射贡献做低方差估计，产生矿灯丁达尔光柱效果。

**原理**：将散射点的采样 PDF 设计为正比于 $1/d^2(t)$（$d(t)$ 是光线上点与光源的距离），使采样集中在光源附近：

$$t = t_c + D_\perp \cdot \tan\!\left(\theta_a + \xi(\theta_b - \theta_a)\right)$$

$$\text{pdf}(t) = \frac{D_\perp}{(\theta_b - \theta_a)(D_\perp^2 + (t - t_c)^2)}$$

其中 $t_c$ 是光源在光线上的投影点，$D_\perp$ 是光源到光线的垂直距离。

结合**分层多抽头**（`N_TYNDALL_TAPS=4`），每次 primary ray 采样 4 个等角样本，显著降低丁达尔光柱的方差。

---

## 8. 渲染主循环 (`src/render/renderer.cuh` / `.cu`)

### 8.1 路径追踪核函数架构

```
pathtrace_kernel<<<(W+15)/16, (H+15)/16, 16×16>>>
    │
    ├── 像素索引 → curand_init(seed + pixel_idx)
    │
    └── for s in [0, SPP):
            u, v = 亚像素随机偏移 → 抗锯齿
            ray = camera.get_ray(u, v)
            throughput = (1,1,1), sample_color = (0,0,0)
            │
            └── for depth in [0, max_depth):
                    ├── hit_scene_bvh() → 最近交点
                    ├── [depth==0] 等角单散射估计 + ratio tracking 透射率衰减
                    ├── [depth>0]  delta tracking 多次散射
                    ├── 未命中 → 环境光 + break
                    ├── 读取材质 + 纹理采样 + 法线扰动
                    ├── EMISSIVE → 累加自发光 + break
                    ├── NEE (随机选一盏灯 → 阴影光线 → 直接光)
                    ├── 间接光弹射 (LAMBERTIAN: 余弦采样; METAL: GGX 采样)
                    └── 俄罗斯轮盘赌终止 (depth>3)
            │
            firefly clamp (lum > 10 → 截断)
            color += sample_color
        pixel = color / SPP
```

### 8.2 CUDA 并行配置

```cpp
dim3 block(16, 16);   // 256 threads/block
dim3 grid((w+15)/16, (h+15)/16);
```

`__launch_bounds__(256, 4)` 声明最多 256 线程/block，提示 nvcc 限制寄存器使用量以达到至少 4 个 block 常驻/SM，提升 warp 调度隐藏内存延迟的能力。

### 8.3 Cook-Torrance GGX BRDF

**直接光评估**（NEE）：

$$f_r = \frac{D(h) \cdot F(V \cdot h) \cdot G(N \cdot V, N \cdot L)}{4(N \cdot V)(N \cdot L)}$$

**间接光重要性采样权重**（GGX）：

$$w = \frac{F \cdot G \cdot (V \cdot h)}{(N \cdot h)(N \cdot V)}$$

三个组成函数：

| 函数 | 实现 | 作用 |
|------|------|------|
| $D_{GGX}$ | `ggx_D(NdotH, roughness)` | 微表面法线分布 |
| $F$ | `schlick_fresnel_v(VdotH, f0)` | Schlick Fresnel，掠射增强 |
| $G$ | `smith_G(NdotV, NdotL, roughness)` | 几何自遮挡 / 互遮挡 |

### 8.4 快速预览模式

`preview_kernel` 对每个像素发射单根光线，仅做法线着色 + 假深度雾，无路径追踪，延迟约 5–20ms，用于交互式查看器的流畅拖拽。

---

## 9. 后处理管线 (`src/render/postprocess.cuh`)

### 9.1 流程

```
d_hdr (vec3 per pixel, linear HDR)
       │
  apply_bloom_gpu()  [仅 M8/M9]
       │ bloom_extract_kernel  → 提取亮度 > threshold 的像素
       │ blur_h_kernel × 3     → 水平高斯模糊
       │ blur_v_kernel × 3     → 垂直高斯模糊
       │ bloom_combine_kernel  → 叠加回原图
       │
  tonemap_kernel
       │ c = HDR × exposure
       │ c = ACES(c)            ACES Filmic Tone Mapping
       │ c = c × vignette(u,v)  [仅 M8/M9] 暗角效果
       │ c = gamma_correct(c)   c^(1/2.2) 线性→sRGB
       │
  d_framebuffer (float[W×H×3], [0,1])
```

### 9.2 ACES Tone Mapping

$$\text{ACES}(x) = \frac{x(2.51x + 0.03)}{x(2.43x + 0.59) + 0.14}$$

逐通道独立计算，保持色相一致性，同时压缩高光溢出。

### 9.3 Bloom 高斯模糊

采用**可分离 Gaussian Blur**（先水平后垂直），3 遍迭代扩大有效 Bloom 半径。每个 Pass 的权重：

$$g(dx) = \exp\!\left(-\frac{dx^2}{2 \cdot \sigma^2}\right), \quad \sigma = \text{radius}/2$$

---

## 10. 场景系统 (`src/scene/`)

### 10.1 双层场景表示

**HostScene**（CPU 端，STL vector）→ `upload_scene()` → **DeviceScene**（GPU 端，裸指针）

| HostScene 字段 | 用途 |
|---------------|------|
| `objects` | 所有几何体 |
| `materials` | 材质数组 |
| `textures` | 纹理描述符 |
| `lights` | 聚光灯数组 |
| `image_textures` | RGBA float 图像数据（上传后即可释放）|
| `mesh_vertices / mesh_normals` | OBJ 三角网格顶点缓冲 |
| `has_volume / volume` | 体积介质配置 |

`upload_scene()` 负责：
1. 将所有向量数据 `cudaMemcpy` 到 GPU
2. 在 CPU 端用 SAH 算法构建 BVH，再上传节点数组
3. 将图像纹理转为 `cudaTextureObject_t`（利用硬件纹理单元）

### 10.2 煤矿场景构建 (`coal_mine.cu`)

场景几何分层构建：

1. **巷道骨架**：5 个 Plane（底、顶、左壁、右壁、后壁）
2. **液压支架**（约 20 组）：每组含底座（Box）、顶梁（Box）、4 根三节液压柱（12 个 Cylinder）、护盾（Box）、连杆（Cylinder × 2）、灯罩（Cylinder）
3. **采煤机**：机身（Box）、两个滚筒（Cylinder × 螺旋叶片 Cylinder × N）
4. **刮板输送机**：槽体（Box × 段）+ 散煤（小 Box/Sphere）
5. **管线电缆**：细 Cylinder 沿巷道铺设

动画状态通过 `SceneParams` 中的三个字段注入：
- `shearer_z_offset`：采煤机沿 Z 轴正弦摆动（$A\sin(2\pi t)$）
- `drum_rotation`：滚筒螺旋叶片相位角
- `conveyor_offset`：传送带上散煤 Z 坐标偏移（对带长取模，实现循环流动）

### 10.3 场景配置 (`util/scene_config.h`)

`SceneParams` 结构体包含所有场景参数，`load_scene_config()` 解析 INI 风格配置文件（`#` 注释，`key value` 格式，无节标签），支持热加载而无需重新编译。

### 10.4 测试场景序列 (`test_scenes.cu`)

| 场景 | 内容 | 新增特性 |
|------|------|---------|
| M0 | 渐变色 | 验证 CUDA 构建链 |
| M1 | 漫反射球 | Lambertian BRDF |
| M2 | 多几何体 | BVH、球/盒/柱 |
| M3 | 暗室聚光灯 | SpotLight + NEE |
| M4 | 煤壁特写 | 图像纹理 + 法线贴图 |
| M5 | 金属球对比 | Cook-Torrance GGX |
| M6 | 完整煤矿（无雾） | 完整场景几何 |
| M7 | 体积雾效果 | 体积介质 + 丁达尔光柱 |
| M8 | 后处理 | Bloom + Vignette |
| M9 | 最终高质量 | 综合所有特性 |

---

## 11. 工具模块 (`src/util/`)

### 11.1 图像 IO (`image_io.cpp`)

使用 `stb_image_write.h` 输出 PNG（8 位 sRGB），使用 `stb_image.h` 加载图像纹理。支持 `.ppm` 格式（ASCII P6）作为不依赖第三方库的备选。

### 11.2 纹理加载 (`texture_loader.cpp`)

调用 `stb_image` 将 JPG 解码为 `unsigned char RGBA`，转换为 `float RGBA`（除以 255）。内部缓存已加载的纹理路径，避免同一文件重复解码。

### 11.3 OBJ 加载 (`obj_loader.cu`)

使用 `tiny_obj_loader.h` 解析 `.obj` 文件，提取三角面片（`v0, v1, v2`）及法线索引（`n0, n1, n2`），封装为 `ObjMesh`。

### 11.4 随机数 (`util/random.cuh`)

```cpp
__device__ float random_float(curandState* rng) {
    return curand_uniform(rng);  // (0, 1]
}
```

每个像素线程独立初始化 `curandState`，种子 = `base_seed + pixel_idx`，保证跨帧可复现。

---

## 12. 程序入口与运行模式 (`src/main.cu`)

### 12.1 三种运行模式

**① 静态单帧渲染（默认）**

```
CoalMineRenderer --scene m7 --spp 512 --output out.png
```

完整路径：`parse_args → load_scene_config → build_host_scene → upload_scene → render_scene → write_image`

**② 动画批量渲染**

```
CoalMineRenderer --scene m7 --anim 90 --spp 64
```

循环 `run_animation()`，每帧调用 `apply_animation_state()` 更新 `SceneParams` 后独立重建场景渲染。90 帧 @ 30fps = 3 秒 MP4 动画。

**③ 交互式服务模式**

```
CoalMineRenderer --scene m7 --server
```

行协议（stdin/stdout）：
```
→ stdin:  render <w> <h> <px py pz> <lx ly lz> <fov> <output>
← stdout: OK <path> <ms>
```

场景只上传一次，每帧仅重建相机（`Camera::init()`），持久 CUDA 上下文节省初始化开销。`viewer.py` 通过子进程 + 管道通信驱动此模式。

### 12.2 动画状态计算

```cpp
t = frame / total_frames
shearer_z_offset = sweep * sin(2π t)         // 无缝正弦循环
drum_rotation    = 2π * drum_turns * t       // 匀速旋转
conveyor_offset  = belt_cycles * belt_length * t  // 线性推进（带内 wrap）
```

---

## 13. 重构设计建议

以下建议按优先级排列，分为**工程质量**、**性能**、**可扩展性**三个维度。

---

### 13.1 【高优先级】消除 CUDA 错误检查盲区

**现状**：大量 `cudaMalloc` / `cudaMemcpy` 调用均无返回值检查。

```cpp
// 现状（危险）
cudaMalloc(&dev.objects, dev.num_objects * sizeof(SceneObject));
cudaMemcpy(dev.objects, ...);
```

**建议**：引入统一的错误检查宏：

```cpp
#define CUDA_CHECK(call) do {                                          \
    cudaError_t err = (call);                                          \
    if (err != cudaSuccess) {                                          \
        fprintf(stderr, "CUDA error at %s:%d — %s\n",                 \
                __FILE__, __LINE__, cudaGetErrorString(err));          \
        std::exit(1);                                                  \
    }                                                                  \
} while(0)

// 使用
CUDA_CHECK(cudaMalloc(&dev.objects, dev.num_objects * sizeof(SceneObject)));
CUDA_CHECK(cudaMemcpy(dev.objects, ...));
```

**影响**：可在运行时立即定位显存不足、指针非法等问题，而非让渲染产生静默错误输出。

---

### 13.2 【高优先级】`DeviceScene` 改为 RAII 封装

**现状**：`SceneGPU` 结构体手动管理 GPU 内存，`free_scene_gpu()` 必须显式调用。若异常中断（如 `exit(1)` 或抛出异常），内存泄漏。

**建议**：将 `SceneGPU` 改造为支持 RAII 的管理类：

```cpp
struct SceneGPU {
    DeviceScene scene{};
    std::vector<cudaTextureObject_t> tex_objects_to_destroy;
    std::vector<cudaArray_t> cuda_arrays_to_free;

    SceneGPU() = default;
    SceneGPU(const SceneGPU&) = delete;
    SceneGPU& operator=(const SceneGPU&) = delete;
    SceneGPU(SceneGPU&&) noexcept = default;
    SceneGPU& operator=(SceneGPU&&) noexcept = default;

    ~SceneGPU() { free(); }

private:
    void free() {
        if (scene.objects) { cudaFree(scene.objects); scene.objects = nullptr; }
        // ... 其余字段
        for (auto& t : tex_objects_to_destroy) cudaDestroyTextureObject(t);
        for (auto& a : cuda_arrays_to_free) cudaFreeArray(a);
    }
};
```

---

### 13.3 【高优先级】拆分过大的 `coal_mine.cu`

**现状**：`coal_mine.cu` 超过 700 行，单文件包含液压支架几何、采煤机几何、传送带、矿灯布置、场景组装等所有逻辑，维护困难。

**建议**：按组件拆分：

```
src/scene/
  ├── coal_mine.cuh / .cu         ← 只保留 build_m6/m7/m8/m9 入口
  ├── components/
  │   ├── hydraulic_support.cuh   ← 液压支架
  │   ├── shearer.cuh             ← 采煤机（机身+滚筒）
  │   ├── conveyor.cuh            ← 刮板输送机
  │   └── tunnel.cuh              ← 巷道骨架（Plane × 5 + 顶灯布置）
```

每个组件文件提供单一 `build_xxx(HostScene&, ...)` 函数，`coal_mine.cu` 只负责协调调用。

---

### 13.4 【中优先级】渲染配置与场景参数解耦

**现状**：`AppConfig`（CLI 参数）、`SceneParams`（场景配置）、`RenderConfig`（渲染参数）三个结构体部分重叠，曝光、分辨率等字段在多处重复存储。

**建议**：明确职责边界：

```
AppConfig        ← 纯 CLI 层，所有命令行原始参数
    │ 转换
    ▼
SceneParams      ← 场景描述（几何、灯光、雾、相机）
RenderConfig     ← 渲染质量（SPP、depth、exposure、后处理开关）
```

`main()` 中构建完 `AppConfig` 后，通过专用转换函数 `to_render_config(AppConfig)` 生成 `RenderConfig`，消除手动字段同步。

---

### 13.5 【中优先级】BVH 构建算法优化

**现状**：SAH 分割枚举所有可能的 `mid` 位置（最坏 O(N²)），小场景可接受，但当 OBJ 网格三角数量较大时构建变慢。

**建议**：改用 **binned SAH**（将每个轴分为 K 个等宽 bin，只评估 K-1 个候选分割点，复杂度降为 O(N·K)）：

```cpp
constexpr int NUM_BINS = 16;
// 对每轴计算 bin 边界
// 对每个 bin 边界评估 SAH cost
// 选择最优 bin 边界作为分割点
```

这是生产级 BVH 实现（如 Embree）的标准方法，可将构建时间从 O(N²) 降至 O(N)。

---

### 13.6 【中优先级】纹理系统统一管理

**现状**：图像纹理数据在 `HostScene::image_textures` 中是 `vector<float>` 副本，`texture_loader.cpp` 内部有缓存但与场景层脱节，同一图片路径在重建场景时可能多次解码。

**建议**：引入 `TextureCache`：

```cpp
class TextureCache {
public:
    // 通过路径查询或加载（LRU 或简单 map）
    int get_or_load(HostScene& scene, const std::string& path);
private:
    std::unordered_map<std::string, int> path_to_id;
};
```

`coal_mine.cu` 等场景构建代码通过 `TextureCache` 统一请求纹理 ID，确保同一图片只上传一次。

---

### 13.7 【低优先级】服务模式协议版本化

**现状**：`--server` 模式的行协议是硬编码格式字符串，`viewer.py` 和 `main.cu` 双方隐式约定。协议扩展（如增加 SPP 字段）需要同步修改两侧。

**建议**：在 `READY` 握手后增加版本号协商：

```
← READY proto=2\n
→ render <w> <h> <px> <py> <pz> <lx> <ly> <lz> <fov> <spp> <output>\n
← OK <path> <ms>\n
```

服务端在 `READY` 中声明支持的协议版本，客户端检查版本兼容性。

---

### 13.8 【低优先级】动画系统参数化

**现状**：`apply_animation_state()` 中 `belt_length = tunnel_depth * 0.96` 是硬编码的近似值，与 `coal_mine.cu` 中的 `conv_len` 计算结果隐式耦合。

**建议**：`build_mine_scene()` 返回时附带计算好的 `belt_length`，存入 `SceneParams` 或单独的 `AnimationConstants` 结构体，`apply_animation_state()` 直接使用，消除神奇数字。

---

#