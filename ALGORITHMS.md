# 煤矿场景光线追踪渲染器 — 核心算法文档

## 目录

1. [蒙特卡洛路径追踪 (Monte Carlo Path Tracing)](#1-蒙特卡洛路径追踪)
2. [体积渲染 — 粉尘/烟雾模拟 (Volume Rendering)](#2-体积渲染--粉尘烟雾模拟)
3. [金属材质 — Cook-Torrance BRDF](#3-金属材质--cook-torrance-brdf)
4. [煤矿壁材质模拟 (Coal Texture)](#4-煤矿壁材质模拟)
5. [几何模型与加速结构 (Geometry & BVH)](#5-几何模型与加速结构)
6. [后处理 (Post-Processing)](#6-后处理)

---

## 1. 蒙特卡洛路径追踪

**代码位置**: `src/render/renderer.cu` → `pathtrace_kernel()`

### 1.1 基本原理

渲染方程（Rendering Equation）：

$$L_o(x, \omega_o) = L_e(x, \omega_o) + \int_{\Omega} f_r(x, \omega_i, \omega_o) \, L_i(x, \omega_i) \, |\cos\theta_i| \, d\omega_i$$

其中：
- $L_o$ — 出射辐射亮度
- $L_e$ — 自发光
- $f_r$ — BRDF（双向反射分布函数）
- $L_i$ — 入射辐射亮度
- $\theta_i$ — 入射光与法线夹角

蒙特卡洛方法通过随机采样来数值估算该积分：

$$L_o \approx \frac{1}{N} \sum_{k=1}^{N} \frac{f_r \cdot L_i \cdot |\cos\theta_i|}{p(\omega_i)}$$

其中 $p(\omega_i)$ 是采样方向的概率密度函数 (PDF)。

### 1.2 算法流程

```
对每个像素:
  对每个样本 s = 1..SPP:
    生成摄像机光线 ray = camera.get_ray(u, v)
    throughput = (1, 1, 1)   // 路径权重
    sample_color = (0, 0, 0) // 当前样本颜色
    
    对每次弹射 depth = 0..max_depth:
      1. BVH 求交 → 找到最近交点 (rec.t, rec.point, rec.normal)
      2. [如果有介质] 体积采样（见第2节）
      3. [如果未命中] 返回环境光
      4. 读取材质，计算纹理颜色
      5. 法线扰动（法线贴图或程序化凹凸）
      6. NEE 直接光采样（见1.3）
      7. 间接光弹射方向采样（重要性采样）
      8. 更新 throughput *= BRDF_weight
      9. 俄罗斯轮盘赌终止判断（见1.4）
    
    firefly_clamp(sample_color)  // 亮度截断
    pixel_color += sample_color / SPP
```

### 1.3 Next Event Estimation (NEE) — 直接光采样

NEE 是对光源的确定性采样，大幅降低方差：

```
对场景中每个光源 L:
  计算 light_dir = normalize(light_pos - hit_point)
  计算 light_dist
  发射阴影光线 → 检测遮挡
  如果未被遮挡:
    direct_light = eval_spotlight(L) * BRDF(wi, wo) * |cos θ|
    sample_color += throughput * direct_light
```

聚光灯的辐射度计算：

$$L_{spot} = \frac{I \cdot C_{color}}{d^2} \cdot \text{cone\_atten}(\cos\alpha)$$

其中锥形衰减 cone_atten 在内锥角和外锥角之间线性插值。

### 1.4 Russian Roulette — 路径终止

当弹射次数 > 3 时，以一定概率终止路径，同时补偿能量：

$$p = \min(\max(throughput_r, throughput_g, throughput_b), 0.95)$$

以概率 $(1 - p)$ 终止路径，否则 $throughput = throughput / p$。

这保证了结果无偏（期望值不变），同时避免无穷递归。

### 1.5 重要性采样

**漫反射材质 (Lambertian)**：使用余弦加权半球采样：

$$p(\omega) = \frac{\cos\theta}{\pi}, \quad \text{weight} = albedo$$

**金属材质**：使用 GGX 微表面法线分布采样（见第3节）。

### 1.6 Firefly Clamp

极端亮度样本（"萤火虫"噪点）来自低概率高能量路径。修复方法：

$$\text{if } \text{luminance}(sample) > T: \quad sample \mathrel{*}= T / \text{luminance}(sample)$$

本项目阈值 $T = 10$。这引入轻微偏差但显著改善视觉质量。

---

## 2. 体积渲染 — 粉尘/烟雾模拟

**代码位置**: `src/volume/medium.cuh`

### 2.1 参与介质理论

光线穿过参与介质时受到两种作用：
- **吸收 (Absorption)**：光被介质吸收转化为热能
- **散射 (Scattering)**：光被粒子偏转方向

Beer-Lambert 定律描述透射率：

$$T(d) = e^{-\sigma_t \cdot d}$$

其中 $\sigma_t = \sigma_a + \sigma_s$ 是消光系数，$d$ 是距离。

### 2.2 Delta Tracking (Woodcock Tracking)

Delta Tracking 是在非均匀密度介质中采样散射事件的方法。

核心思想：设定一个最大密度 $\sigma_{max}$，按均匀介质 $\sigma_{max}$ 的指数分布采样步长，然后以概率 $\sigma_t(x) / \sigma_{max}$ 接受该散射事件（真散射），否则继续前进（虚散射）。

```
算法：
  t = 0
  循环:
    t += -log(random()) / sigma_max    // 指数分布步长
    如果 t > surface_t: 未散射，到达表面
    density = get_density(position + t * direction)
    如果 random() < density / sigma_max:
      发生散射 → 返回散射点
```

### 2.3 非均匀密度

密度通过 3D Perlin 噪声调制：

$$\sigma_t(x) = \sigma_{base} \cdot (1 + A \cdot \text{noise}(x \cdot s))$$

其中 $\sigma_{base}$ 是基础密度，$A$ 是噪声强度，$s$ 是噪声缩放。

### 2.4 Henyey-Greenstein 相函数

散射方向由 HG 相函数决定，控制前向/后向散射偏好：

$$p_{HG}(\cos\theta) = \frac{1 - g^2}{4\pi (1 + g^2 - 2g\cos\theta)^{3/2}}$$

- $g = 0$：各向同性散射
- $g > 0$：前向散射（煤尘特性，$g \approx 0.6$）
- $g < 0$：后向散射

采样公式：

$$\cos\theta = \frac{1}{2g}\left(1 + g^2 - \left(\frac{1 - g^2}{1 - g + 2g\xi}\right)^2\right)$$

其中 $\xi \in [0, 1)$ 是均匀随机数。

### 2.5 体积直接光采样

在散射点处同样使用 NEE 对光源采样：

$$L_{scatter} = throughput \cdot \sigma_s \cdot albedo \cdot L_{direct} \cdot p_{HG}(\cos\theta)$$

---

## 3. 金属材质 — Cook-Torrance BRDF

**代码位置**: `src/render/renderer.cu` → BRDF 相关函数

### 3.1 微表面模型

Cook-Torrance 镜面反射 BRDF：

$$f_r(\omega_i, \omega_o) = \frac{D(h) \cdot F(\omega_o, h) \cdot G(\omega_i, \omega_o)}{4 \cdot (\mathbf{n} \cdot \omega_i)(\mathbf{n} \cdot \omega_o)}$$

其中 $h$ 是半程向量 $h = \text{normalize}(\omega_i + \omega_o)$。

### 3.2 GGX 法线分布函数 (NDF)

GGX (Trowbridge-Reitz) 分布：

$$D_{GGX}(\mathbf{n} \cdot h) = \frac{\alpha^2}{\pi \left((\mathbf{n} \cdot h)^2 (\alpha^2 - 1) + 1\right)^2}$$

其中 $\alpha = roughness^2$。

- $roughness \to 0$：趋近完美镜面
- $roughness \to 1$：趋近漫反射

### 3.3 Smith-GGX 几何遮挡函数

$$G(\omega_i, \omega_o) = G_1(\omega_i) \cdot G_1(\omega_o)$$

$$G_1(\mathbf{n} \cdot v) = \frac{2 (\mathbf{n} \cdot v)}{(\mathbf{n} \cdot v) + \sqrt{\alpha^2 + (1 - \alpha^2)(\mathbf{n} \cdot v)^2}}$$

描述微表面的自遮挡和互遮挡效果。

### 3.4 Schlick Fresnel 近似

$$F(\cos\theta) = F_0 + (1 - F_0)(1 - \cos\theta)^5$$

- $F_0$ — 垂直入射时的反射率（钢材 ≈ 0.56，铝 ≈ 0.91）
- 掠射角处反射率趋近 1.0（所有材质在掠射角都高反射）

### 3.5 GGX 重要性采样

按 GGX NDF 分布采样微表面法线 $h$：

$$\cos\theta_h = \sqrt{\frac{1 - \xi_2}{1 + (\alpha^2 - 1)\xi_2}}$$

$$\phi = 2\pi \xi_1$$

反射方向 $\omega_i = \text{reflect}(-\omega_o, h)$。

蒙特卡洛权重：

$$w = \frac{F \cdot G \cdot (V \cdot h)}{(N \cdot h)(N \cdot V)}$$

---

## 4. 煤矿壁材质模拟

**代码位置**: `src/texture/image_texture.cuh`, `src/texture/coal_texture.cuh`

### 4.1 图片纹理管线

使用 ambientCG 提供的 CC0 开源 PBR 岩石纹理 (Rock050)。管线流程：

1. **CPU 端**：`stb_image.h` 加载 JPG 图片为 RGBA float 数组
2. **GPU 上传**：创建 `cudaArray` → `cudaTextureObject_t`（硬件双线性过滤）
3. **UV 映射**：世界坐标平面投影 → 纹理坐标
4. **颜色采样**：`tex2D<float4>(texObj, u, v)` 硬件纹理采样
5. **色调调制**：`color *= tint`（将灰色岩石压暗为煤黑色）

### 4.2 平面 UV 映射

对无限平面，根据法线方向选择投影平面：

| 法线主方向 | U 轴 | V 轴 |
|-----------|------|------|
| Y (地面/天花板) | world.x | world.z |
| X (侧壁) | world.z | world.y |
| Z (后壁) | world.x | world.y |

UV 乘以 `tiling` 系数控制纹理重复频率。CUDA 纹理对象自动处理 Wrap 模式。

### 4.3 法线贴图 (Normal Mapping)

法线贴图存储切线空间法线 $n_{ts}$（NormalGL 格式）：

$$n_{ts} = 2 \cdot \text{rgb} - 1$$

应用强度缩放：$n_{ts}.xy \mathrel{*}= strength$，然后重新归一化。

构建 TBN（切线-副切线-法线）矩阵，变换到世界空间：

$$n_{world} = T \cdot n_{ts}.x + B \cdot n_{ts}.y + N \cdot n_{ts}.z$$

### 4.4 CUDA 纹理对象

CUDA 纹理对象提供硬件加速的纹理采样：

- **双线性过滤**：`cudaFilterModeLinear`，在四个最近纹素之间插值
- **Wrap 寻址**：`cudaAddressModeWrap`，自动处理纹理平铺
- **归一化坐标**：UV 范围 [0,1]，硬件自动映射到像素

创建流程：`cudaMallocArray` → `cudaMemcpy2DToArray` → `cudaCreateTextureObject`

### 4.5 程序化煤纹理（备用方案）

当图片纹理不可用时，使用多尺度 Perlin 噪声生成煤纹理：

- **粗尺度** (scale=0.8)：大块煤炭变化
- **中尺度** (scale=6.0)：表面纹理
- **微尺度** (scale=25.0)：细微颗粒

凹凸映射使用三尺度 turbulence 梯度扰动法线。

---

## 5. 几何模型与加速结构

### 5.1 基础图元

**代码位置**: `src/geometry/sphere.cuh`, `plane.cuh`, `cylinder.cuh`, `box.cuh`

| 图元 | 参数 | 求交方法 |
|-----|------|---------|
| 球 (Sphere) | center, radius | 解一元二次方程 $at^2 + bt + c = 0$ |
| 平面 (Plane) | point, normal | $t = \frac{(P - O) \cdot N}{D \cdot N}$ |
| 圆柱 (Cylinder) | center, axis, radius, half_height | 投影到垂直于轴的平面解方程 + 端盖检测 |
| 长方体 (Box) | center, half_size | Slab Method（三组平行平板求交区间交集） |

### 5.2 BVH 加速结构

**代码位置**: `src/geometry/bvh.cuh`

BVH（Bounding Volume Hierarchy）将场景物体组织为二叉树，每个节点包含一个 AABB 包围盒。

**CPU 端构建**（SAH — Surface Area Heuristic）：

$$\text{cost}(split) = \frac{SA_{left} \cdot N_{left} + SA_{right} \cdot N_{right}}{SA_{parent}}$$

遍历所有轴（X/Y/Z），找到使 cost 最小的分割位置。

**GPU 端遍历**（迭代栈式）：

```
stack[0] = root
while stack not empty:
  node = stack.pop()
  if not AABB_hit(node.bbox, ray): continue
  if node.is_leaf:
    对叶子中每个物体求交
  else:
    stack.push(node.left)
    stack.push(node.right)
```

栈大小固定为 64（足够处理大量物体的平衡二叉树）。

### 5.3 煤矿场景几何构成

| 部件 | 图元类型 | 数量 |
|-----|---------|------|
| 巷道壁/地面/顶棚 | Plane × 5 | 5 |
| 液压支架立柱 | Cylinder × 16 | 16 |
| 液压支架顶梁/底座 | Box × 8 | 8 |
| 支架横杆 | Cylinder × 4 | 4 |
| 刮板输送机 | Box × 3 | 3 |
| 输送机滚筒 | Cylinder × 6 | 6 |
| 管线/线缆 | Cylinder × 7 | 7 |

共约 50+ 个基础图元，BVH 加速后求交复杂度 O(log N)。

---

## 6. 后处理

**代码位置**: `src/render/postprocess.cuh`

### 6.1 ACES Filmic Tone Mapping

将 HDR 颜色映射到 [0, 1] 显示范围：

$$\text{ACES}(x) = \frac{x(ax + b)}{x(cx + d) + e}$$

其中 $a=2.51, b=0.03, c=2.43, d=0.59, e=0.14$。

先乘以曝光系数：$x = color \times exposure$。

### 6.2 Bloom 泛光

1. **高通滤波**：提取亮度超过阈值的像素 $bright = \max(color - threshold, 0)$
2. **高斯模糊**：对亮区做 7×7 可分离高斯模糊（水平+垂直两遍）
3. **合成**：$final = base + bloom\_strength \times blurred$

### 6.3 Vignette 暗角

根据到画面中心的距离衰减亮度：

$$v = 1 - 0.4 \cdot d^2$$

其中 $d = \sqrt{(u-0.5)^2 + (v-0.5)^2} \times 1.2$。

### 6.4 Gamma 校正

线性空间转 sRGB：$color_{sRGB} = color_{linear}^{1/2.2}$

---

## 配置文件说明

所有可调参数均可通过 `config/mine_scene.cfg` 修改，无需重新编译。

```bash
CoalMineRenderer.exe --scene m8 --config config/mine_scene.cfg --spp 512 --exposure 2.0
```

参数说明详见配置文件中的注释。
