# CoalMineRenderer

基于 CUDA 的 GPU 路径追踪渲染器，模拟煤矿综采工作面场景。支持离线高质量批渲染与鼠标交互式实时预览。

---

## 环境依赖

| 依赖 | 版本要求 |
|------|---------|
| CUDA Toolkit | 12.x |
| CMake | ≥ 3.18 |
| 编译器 | MSVC (Windows) / GCC (Linux) |
| GPU | SM 89 (RTX 4090)；其它架构修改 `CMakeLists.txt` 中 `CMAKE_CUDA_ARCHITECTURES` |
| Python | 3.8+（仅交互查看器需要，无需第三方库） |

---

## 构建

```bash
mkdir build && cd build
cmake ..
cmake --build . --config Release
cd ..
```

产物：`CoalMineRenderer.exe`（Windows）/ `CoalMineRenderer`（Linux）。

---

## 使用

### 离线渲染

```bash
./CoalMineRenderer --scene m0               # 渐变测试（验证构建链）
./CoalMineRenderer --scene m6 --spp 256     # 完整煤矿场景
./CoalMineRenderer --scene m7 --spp 512     # 体积雾
./CoalMineRenderer --scene m9 --width 1920 --height 1080 --spp 2048  # 最终高质量
```

场景 m6–m9 自动加载 `config/mine_scene.cfg`；临时覆盖相机无需改配置文件：

```bash
./CoalMineRenderer --scene m7 \
    --cam-pos 0.8 1.0 1.0 --cam-lookat -0.5 0.9 -4.0 --cam-fov 75 \
    --spp 256 --output output/custom.png
```

### 交互式查看器

```bash
python viewer.py                    # 默认 m7（体积雾场景）
python viewer.py --scene m6 --width 640 --height 480
```

| 操作 | 行为 |
|------|------|
| 左键拖动 | 轨道旋转（orbit） |
| 中键 / 右键拖动 | 平移目标点 |
| 滚轮 | 缩放 |
| `WASD / QE` | 飞行漫游（Shift 加速，Alt 减速） |
| `R` | 重置相机 |
| `+` / `-` | 调整 FOV |
| `Enter` | 打印当前相机参数到 stdout |
| `F2` | 自定义分辨率离线渲染并保存 |
| `F5/F6/F7` | 一键 HQ 1080p / 2K / 4K |
| `F3` / Ctrl+D | 将当前相机写回 `mine_scene.cfg` |

---

## 主要 CLI 参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--scene` | 场景编号（m0–m9） | `m0` |
| `--width / --height` | 输出分辨率 | 800×600 |
| `--spp` | 每像素采样数 | `64` |
| `--depth` | 最大弹射深度 | `8` |
| `--output` | 输出路径（.png/.ppm） | `output/<scene>.png` |
| `--config` | 场景配置文件 | m6–m9 自动加载 |
| `--preview` | 几何预览（跳过路径追踪） | off |
| `--server` | 服务模式（供 viewer.py 驱动） | off |

---

## 场景配置 `config/mine_scene.cfg`

```ini
cam_pos           0.8  1.0  1.0
cam_lookat       -0.5  0.9 -4.0
cam_fov           75.0

tunnel_height     2.6
tunnel_width      7.0
tunnel_depth      40.0

support_lamp_intensity  25.0   # 液压支架矿灯强度；0 = 关闭
num_lights        0            # 额外手动光源数量

fog_enabled       1
fog_density       0.035
fog_color         0.75  0.72  0.68
```

---

## 技术栈

- C++17 / CUDA（无引擎，全部手（claude）写）
- Monte Carlo 路径追踪 + Next Event Estimation
- Cook-Torrance GGX 金属 BRDF
- Perlin Noise 程序化煤层纹理 + 图像纹理
- Delta Tracking 体积渲染
- SAH-BVH 加速结构
- ACES Tone Mapping + Bloom + Vignette 后处理
- OBJ 三角网格加载

---

## 目录结构

```
CoalMineRenderer/
├── src/
│   ├── core/        # vec3 / ray / camera
│   ├── geometry/    # 图元求交 + BVH
│   ├── material/    # BRDF
│   ├── light/       # SpotLight
│   ├── volume/      # Delta Tracking 体积介质
│   ├── texture/     # 程序化 / 图像纹理
│   ├── render/      # 渲染核心 + 后处理
│   ├── scene/       # 场景构建（coal_mine.cu 等）
│   ├── util/        # PNG/PPM IO、OBJ、scene_config
│   └── main.cu      # 入口（含 --server 模式）
├── config/          # 场景配置
├── textures/        # 煤壁 / 法线贴图
├── models/          # OBJ 文件
├── output/          # 默认输出目录
├── viewer.py        # 交互式查看器
└── CMakeLists.txt
```

---

## 渲染效果预览

> 以下三张图均为 m7 场景（体积雾 + 丁达尔光柱），`--spp 1024`，1024×576。

**采煤机滚筒正面 — 液压支架全景**

![snap_m7_181553](output/snap_m7_20260423_181553.png)

**侧视角 — 液压支架近景**

![snap_m7_182222](output/snap_m7_20260423_182222.png)

**模型入口处的补光**

![snap_m7_183026](output/snap_m7_20260423_183026.png)
可以看到这里的灯光光照有问题

---

## 渲染算法不足分析

光照、体积雾、材质处理仍不满意