# 单目视觉障碍物智能预警系统

基于 **Depth Anything V2** (NeurIPS 2024) + **YOLOv8** 的单目视觉障碍物感知系统，支持室内/室外场景的实时深度估计与障碍物检测。

---

## 核心功能

| 功能 | 说明 |
|------|------|
| **单目深度估计** | 仅需单张图片即可输出稠密深度图（单位：米） |
| **障碍物检测** | YOLOv8 实时目标检测（支持 80+ 类别） |
| **风险分级** | 🔴 危险(<1m) / 🟡 注意(1~2.5m) / 🟢 安全(>2.5m) |
| **场景切换** | 室内(Hypersim) / 室外(VKITTI) 权重自动切换 |
| **交互 Demo** | Gradio Web 界面，支持图片/视频上传 |
| **多 Encoder** | 支持 vits / vitb / vitl 切换 |
| **目标跟踪** | 视频/摄像头中维持目标 ID |
| **YOLO 多尺寸** | 支持 nano / small / medium / large / xlarge |
| **BEV 鸟瞰图** | 深度图转鸟瞰视图，3D 目标可视化 |

---

## 系统架构

```
摄像头/视频输入
       │
       ▼
 ┌─────────────┐     ┌──────────────────┐
 │  YOLOv8     │     │ Depth Anything V2 │
 │ 目标检测     │     │  单目深度估计      │
 │ (类别+bbox) │     │  (H×W 深度图)     │
 └──────┬──────┘     └────────┬─────────┘
        │                     │
        └──────────┬──────────┘
                   ▼
          深度-检测融合模块
       (bbox中心点深度 → 距离估计)
                   │
                   ▼
          风险分级预警模块
       (近/中/远 三级 + 视觉标注)
```

---

## 技术栈

| 组件 | 版本 | 用途 |
|------|------|------|
| Depth Anything V2 | NeurIPS 2024 | 单目深度估计骨干网络 |
| YOLOv8 | ultralytics 最新版 | 目标检测 |
| PyTorch | 2.5.1+cu121 | 深度学习框架 |
| OpenCV | - | 图像处理与可视化 |
| Gradio | 4.29.0 | 交互式 Demo |
| NYUv2 | HDF5 | 室内评测数据集 |

---

## 快速开始

### 环境安装

```bash
conda create -n DA-V2 python=3.10
conda activate DA-V2
pip install -r requirements.txt
```

### 模型权重

| 权重文件 | 用途 | 路径 |
|---------|------|------|
| `depth_anything_v2_metric_hypersim_vitb.pth` | 室内深度估计 (ViT-B) | `checkpoints/` |
| `depth_anything_v2_metric_hypersim_vitl.pth` | 室内深度估计 (ViT-L) | `checkpoints/` |
| `depth_anything_v2_metric_vkitti_vitb.pth` | 室外深度估计 (ViT-B) | `checkpoints/` |
| `yolov8n.pt` | 目标检测 | 项目根目录 |

#### 权重下载方式


```bash
# 室内 ViT-B
wget https://huggingface.co/spaces/LiheYoung/Depth-Anything-V2/resolve/main/checkpoints/depth_anything_v2_metric_hypersim_vitb.pth

# 室内 ViT-L
wget https://huggingface.co/spaces/LiheYoung/Depth-Anything-V2/resolve/main/checkpoints/depth_anything_v2_metric_hypersim_vitl.pth

# 室外 ViT-B
wget https://huggingface.co/spaces/LiheYoung/Depth-Anything-V2/resolve/main/checkpoints/depth_anything_v2_metric_vkitti_vitb.pth

# YOLOv8n
wget https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt
```


### Gradio 交互 Demo

```bash
python obstacle_demo.py
# 访问 http://localhost:7861
```

### 命令行图片测试

```bash
# 室外场景（默认 ViT-B）
python obstacle_detection.py --source assets/examples/demo01.jpg \
  --weights checkpoints/depth_anything_v2_metric_vkitti_vitb.pth --save

# 室内场景
python obstacle_detection.py --source <室内图片> \
  --weights checkpoints/depth_anything_v2_metric_hypersim_vitb.pth --save

# 指定 Depth Encoder（vits/vitb/vitl）
python obstacle_detection.py --source 0 --encoder vitl \
  --weights checkpoints/depth_anything_v2_metric_hypersim_vitl.pth

# 指定 YOLO 模型大小（n/s/m/l/x）
python obstacle_detection.py --source 0 --yolo-size s
```

### 实时摄像头

```bash
# 默认配置
python obstacle_detection.py --source 0

# YOLO-S + 目标跟踪 + 显示 FPS
python obstacle_detection.py --source 0 --yolo-size s --track --show-fps
```

### 手机摄像头实时推理

手机安装 **IP Webcam** 应用，通过 WiFi 网络传输视频流到电脑：

**手机端**：
1. 安装 IP Webcam 应用
2. 启动服务器，记录显示的 IP 地址（如 `http://192.168.1.100:8080`）

**电脑端**：
```bash
# 基础模式
python obstacle_detection.py --source http://192.168.1.100:8080/video --yolo-size n --skip-frames 5 --track --show-fps

# 推荐配置（平衡速度与精度）
python obstacle_detection.py --source http://192.168.1.100:8080/video --weights checkpoints/depth_anything_v2_metric_vkitti_vitb.pth --yolo-size n --size 384 --skip-frames 5 --track --show-fps

# 深度校准（画面中心对准已知距离的物体）
python obstacle_detection.py --source http://192.168.1.100:8080/video --weights checkpoints/depth_anything_v2_metric_vkitti_vitb.pth --yolo-size n --size 384 --skip-frames 5 --track --show-fps --calibrate 2.0
```

**IP Webcam 设置建议**：分辨率 640x480，帧率 20fps，编码 H264

### 视频处理

```bash
python obstacle_detection.py --source video.mp4 --save
```

### BEV 鸟瞰图测试

```bash
# 三联视图：检测 / 深度图 / BEV
python test_bev.py --source assets/examples/demo01.jpg \
  --weights checkpoints/depth_anything_v2_metric_vkitti_vitb.pth --save
```

---

## NYUv2 定量评测

```bash
# ViT-B (快速)
python evaluate_nyu.py --data D:\datasets\nyu_depth_v2_labeled.mat

# ViT-L (高精度)
python evaluate_nyu.py --data D:\datasets\nyu_depth_v2_labeled.mat --weights checkpoints/depth_anything_v2_metric_hypersim_vitl.pth

# ViT-L + 降分辨率优化 (FPS↑ 推荐)
python evaluate_nyu.py --data D:\datasets\nyu_depth_v2_labeled.mat --weights checkpoints/depth_anything_v2_metric_hypersim_vitl.pth --size 384
```

### 评测结果 (NYUv2 Eigen Split)

| 指标 | ViT-B | ViT-L | ViT-L@384 | 论文官方 |
|------|-------|-------|-----------|---------|
| AbsRel ↓ | 0.087 ✅ | **0.075** ✅ | **0.080** ✅ | 0.058 |
| δ<1.25 ↑ | 0.914 | **0.936** | 0.930 | 0.974 |
| RMSE ↓ | 0.379 | **0.351** | 0.367 | 0.300 |
| FPS ↑ | 7.7 | 2.8 | **8.1** | 23+ |

> 注：降分辨率优化使 FPS 提升 **~3x**（2.8→8.1），AbsRel 仍达标(<0.08)。

---

## 文件说明

| 文件 | 说明 |
|------|------|
| `obstacle_detection.py` | 命令行版障碍物检测（支持图片/视频/摄像头/网络流、跳帧、深度校准、目标跟踪） |
| `obstacle_demo.py` | Gradio 交互 Demo |
| `evaluate_nyu.py` | NYUv2 定量评测脚本 |
| `bev_utils.py` | BEV 鸟瞰图生成工具（坐标转换、3D 框绘制） |
| `test_bev.py` | BEV 可视化测试脚本（三联视图：检测/深度/BEV） |
| `app.py` | Depth Anything V2 官方 Demo（仅深度估计） |

---

## 风险分级策略

| 距离范围 | 风险等级 | 颜色 | 说明 |
|---------|---------|------|------|
| < 1.0m | 🔴 危险 | 红色 | 需要立即避让 |
| 1.0 ~ 2.5m | 🟡 注意 | 橙色 | 需要关注 |
| > 2.5m | 🟢 安全 | 绿色 | 正常通行 |

---

## 模型配置

### Depth Anything V2 Encoder

| Encoder | 参数量 | Features | Out Channels | 推荐场景 |
|---------|--------|----------|--------------|----------|
| vits | ~24M | 64 | [48, 96, 192, 384] | 边缘/实时 |
| vitb | ~97M | 128 | [96, 192, 384, 768] | 平衡 |
| vitl | ~335M | 256 | [256, 512, 1024, 1024] | 高精度 |

### YOLOv8 模型大小

| 型号 | 参数量 | 速度 | 精度 | 推荐场景 |
|------|--------|------|------|----------|
| n (nano) | 3.2M | 最快 | 较低 | 实时/边缘 |
| s (small) | 11.2M | 快 | 中等 | 平衡 |
| m (medium) | 25.9M | 中 | 较高 | 高精度 |
| l (large) | 43.7M | 慢 | 高 | 最高精度 |
| x (xlarge) | 68.2M | 最慢 | 最高 | 离线分析 |

---

## 项目结构

```
Depth-Anything-V2/
├── checkpoints/                    # 模型权重
│   ├── depth_anything_v2_metric_hypersim_vitb.pth
│   ├── depth_anything_v2_metric_hypersim_vitl.pth
│   └── depth_anything_v2_metric_vkitti_vitb.pth
├── metric_depth/                   # Metric Depth 估计模块
│   └── depth_anything_v2/
├── assets/examples/                # 示例图片
├── obstacle_detection.py           # 核心融合模块
├── obstacle_demo.py                # Gradio Demo
├── evaluate_nyu.py                  # 评测脚本
└── yolov8n.pt                      # YOLO 权重
```

---

## 参考链接

- [Depth Anything V2 官方论文](https://arxiv.org/abs/2406.09414)
- [GitHub 仓库](https://github.com/DepthAnything/Depth-Anything-V2)
- [NYUv2 数据集](http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/)

---

## 相关项目推荐

以下是与本项目类似的优秀开源项目，可作为进一步学习和参考：

### 1. Depth and Distance Measure

**GitHub**: [zubi9/depth_and_distance_measure](https://github.com/zubi9/depth_and_distance_measure)

**项目概要**：结合 YOLOv8 与 Depth Anything V2 的实时深度估计与距离测量项目。支持摄像头实时推理、图像批量处理、视频分析。采用与本项目相同的架构方案（YOLO 检测 + 单目深度估计融合），功能高度相似，适合作为对比参考。

---

### 2. Scene Distance Estimation Using Monocular Depth Estimation

**GitHub**: [LanzDeGuzman/Scene-Distance-Estimation-Using-Monocular-Depth-Estimation](https://github.com/LanzDeGuzman/Scene-Distance-Estimation-Using-Monocular-Depth-Estimation)

**项目概要**：基于 MiDaS 单目深度估计与 YOLO 目标检测的距离估算研究项目。相比本项目，该工作额外引入了**物理光学模型**（薄透镜方程）来将归一化深度值转换为实际物理距离，适用于自动驾驶场景的障碍物检测与避让。

---

### 3. YOLOx3D

**GitHub**: [baptdes/YOLOx3D](https://github.com/baptdes/YOLOx3D)

**项目概要**：将 YOLOv11 与 Depth Anything V2 融合，实现**3D 目标检测**的实验性项目。通过深度图与 2D 检测框融合，估计物体的 3D 位置、方向和尺寸。进阶版方案，适合希望进一步深入 3D 感知的开发者。

---

### 4. Real-Time Object Detection with Depth Estimation on Mobile Devices

**GitHub**: [Morris88826/yolo-depth-estimation](https://github.com/Morris88826/yolo-depth-estimation)

**项目概要**：在移动设备（iOS）上部署的实时目标检测与深度估计项目。使用 YOLOv3-Tiny + CoreML 实现移动端推理，适合研究边缘端部署优化。

---

### 5. Depth Anything 官方仓库

**GitHub**: [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2)

**项目概要**：NeurIPS 2024 官方源码仓库，包含完整的 Depth Anything V1/V2 论文、预训练模型、评测基准 DA-2K。是本项目的核心依赖和理论来源。

---

### 6. 负障碍物检测（YOLOv8 + 深度融合）

**论文**: [Springer - Negative obstacle detection and avoidance using YOLOv8 and depth profile analysis](https://link.springer.com/article/10.1007/s42452-026-08326-5)

**项目概要**：利用 YOLOv8 结合深度传感器进行负障碍物（凹坑、沟渠等）检测与避让的研究工作。与本项目思路相近但侧重于地面负障碍检测，适合农业/矿区等特殊场景应用。

---

## 项目对比

| 项目 | 深度估计 | 目标检测 | 距离估算 | 目标跟踪 | 实时性 | 特色 |
|------|---------|---------|---------|---------|--------|------|
| **本项目** | Depth Anything V2 | YOLOv8 | bbox中心点深度 | ✅ | ✅ | 室内/室外切换、Gradio Demo、目标跟踪 |
| Depth_and_Distance | Depth Anything V2 | YOLOv8 | bbox中心点深度 | ❌ | ✅ | 摄像头实时推理 |
| Scene_Distance | MiDaS | YOLO | 物理光学模型 | ❌ | ⚠️ | 实际物理距离转换 |
| YOLOx3D | Depth Anything V2 | YOLOv11 | 3D边界框 | ❌ | ⚠️ | 3D位姿估计 |
| Mobile_YOLO | YOLOv3-Tiny | 自定义 | 单目深度 | ❌ | ✅ | iOS移动端部署 |
| 负障碍检测 | 深度相机+LiDAR | YOLOv8 | 深度融合 | ❌ | ✅ | 负障碍物特殊场景 |
