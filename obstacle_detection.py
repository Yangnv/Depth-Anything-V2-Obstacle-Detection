"""
obstacle_detection.py
基于 Depth Anything V2 (Metric Indoor) + YOLOv8 的单目视觉障碍物预警系统

用法：
  # 单张图片测试
  python obstacle_detection.py --source assets/examples/demo.jpg

  # 目录批量测试
  python obstacle_detection.py --source assets/examples/

  # 摄像头实时
  python obstacle_detection.py --source 0

  # 视频文件
  python obstacle_detection.py --source demo.mp4 --save

可选参数：
  --weights   Metric Depth 权重路径（默认见下方 DEFAULT_CKPT）
  --encoder   Encoder 类型：vits / vitb / vitl（自动从权重名检测，可不填）
  --yolo      YOLOv8 权重（默认 yolov8n.pt）
  --size      推理分辨率输入边长（默认 518，官方推荐值）
  --save      保存结果图/视频到 output/ 目录
  --no-depth  不显示深度热力图（仅显示检测结果）
  --conf      YOLO 置信度阈值（默认 0.35）
  --yolo-size YOLO 模型大小：n/s/m/l/x（默认 n，即 yolov8n.pt）
  --track     启用目标跟踪（维持 ID）
  --show-fps 显示实时 FPS
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

# ─────────────────────────────────────────────────────────────────────────────
# 默认配置
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_CKPT  = os.path.join(os.path.dirname(__file__), "checkpoints/depth_anything_v2_metric_hypersim_vitb.pth")
DEFAULT_YOLO  = "yolov8n.pt"
DEFAULT_SIZE  = 518          # Depth Anything V2 官方推荐输入边长
CONF_THRESH   = 0.35

# 风险分级阈值（单位：米，Metric Indoor 模型输出）
RISK_NEAR = 1.0              # 危险：< 1.0m
RISK_MID  = 2.5              # 注意：1.0 ~ 2.5m
                             # 安全：> 2.5m

# 风险颜色 (BGR)
COLOR_DANGER = (0,   0,   255)   # 红
COLOR_WARN   = (0,   165, 255)   # 橙
COLOR_SAFE   = (0,   220,  60)   # 绿

MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64,  "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}

def get_encoder_from_weights(weights_path: str) -> str:
    """从权重文件名自动检测 encoder 类型"""
    path_lower = weights_path.lower()
    if "vitl" in path_lower:
        return "vitl"
    elif "vitb" in path_lower:
        return "vitb"
    elif "vits" in path_lower:
        return "vits"
    else:
        return "vitb"

# ─────────────────────────────────────────────────────────────────────────────
# 模型加载
# ─────────────────────────────────────────────────────────────────────────────

def load_depth_model(ckpt_path: str, device: torch.device, encoder: str = None):
    try:
        from metric_depth.depth_anything_v2.dpt import DepthAnythingV2
    except ImportError:
        sys.exit("[ERROR] 找不到 metric_depth 模块，请在项目根目录下运行脚本。")

    if not os.path.exists(ckpt_path):
        sys.exit(f"[ERROR] 权重文件不存在：{ckpt_path}")

    is_outdoor = "vkitti" in ckpt_path.lower()
    max_depth  = 80 if is_outdoor else 20

    if encoder is None:
        encoder = get_encoder_from_weights(ckpt_path)

    if encoder not in MODEL_CONFIGS:
        sys.exit(f"[ERROR] 不支持的 encoder：{encoder}，可选：{list(MODEL_CONFIGS.keys())}")

    model_cfg = MODEL_CONFIGS[encoder].copy()
    model_cfg["use_bn"] = False
    model_cfg["use_clstoken"] = False
    model_cfg["max_depth"] = max_depth

    model = DepthAnythingV2(**model_cfg)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model = model.to(device).eval()
    print(f"[INFO] Depth Anything V2 ({encoder}, {'outdoor' if is_outdoor else 'indoor'}) 已加载：{ckpt_path}")
    return model


YOLO_SIZES = ["n", "s", "m", "l", "x"]

def load_yolo_model(yolo_path: str, conf: float, model_size: str = "n"):
    """加载 YOLOv8 模型，支持指定大小"""
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("[ERROR] 未安装 ultralytics，请执行：pip install ultralytics")

    if model_size not in YOLO_SIZES:
        model_size = "n"

    if yolo_path == "yolov8n.pt" and model_size != "n":
        yolo_path = f"yolov8{model_size}.pt"

    model = YOLO(yolo_path)
    model.overrides['conf'] = conf
    print(f"[INFO] YOLOv8-{model_size} 已加载：{yolo_path}  (conf≥{conf})")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 核心推理
# ─────────────────────────────────────────────────────────────────────────────

def infer_depth(depth_model, frame_rgb: np.ndarray, input_size: int,
                scale_factor: float = 1.0) -> np.ndarray:
    """
    输入：RGB uint8 HxWx3
    输出：depth_map，float32 HxW，单位米
    scale_factor: 深度尺度校准系数（预测距离 × scale_factor = 实际距离）
    """
    depth = depth_model.infer_image(frame_rgb, input_size)
    if scale_factor != 1.0:
        depth = depth * scale_factor
    return depth


def calibrate_depth(depth_map: np.ndarray, measured_distance: float,
                    bbox: tuple = None) -> float:
    """
    校准深度尺度

    Args:
        depth_map: 深度图（米）
        measured_distance: 实际测量的距离（米）
        bbox: 可选，指定区域 (x1,y1,x2,y2)，否则使用中心区域

    Returns:
        scale_factor: 校准系数
    """
    h, w = depth_map.shape

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        roi = depth_map[y1:y2, x1:x2]
    else:
        cx, cy = w // 2, h // 2
        r = min(w, h) // 8
        x1, y1 = max(0, cx - r), max(0, cy - r)
        x2, y2 = min(w, cx + r), min(h, cy + r)
        roi = depth_map[y1:y2, x1:x2]

    predicted = float(np.median(roi))
    if predicted <= 0:
        print("[WARN] 校准失败：预测距离无效，使用 scale=1.0")
        return 1.0

    scale = measured_distance / predicted
    print(f"[CALIB] 预测距离={predicted:.2f}m, 实际距离={measured_distance:.2f}m, 校准系数={scale:.3f}")
    return scale


def classify_risk(distance: float):
    """返回 (颜色BGR, 风险标签)"""
    if distance < RISK_NEAR:
        return COLOR_DANGER, f"危险 {distance:.1f}m"
    elif distance < RISK_MID:
        return COLOR_WARN,   f"注意 {distance:.1f}m"
    else:
        return COLOR_SAFE,   f"安全 {distance:.1f}m"


def compute_depth_with_confidence(depth_map: np.ndarray, mask: np.ndarray):
    """
    计算深度值的加权平均值，结合深度置信度
    - 中心区域权重高
    - 深度值一致性高的区域权重高
    """
    if mask.sum() < 10:
        return 0.0, 0.0

    roi = depth_map[mask]

    if roi.size == 0:
        return 0.0, 0.0

    median_depth = float(np.median(roi))
    std_depth = float(np.std(roi))

    confidence = 1.0 / (1.0 + std_depth)

    weighted_depth = median_depth * confidence

    return weighted_depth, confidence


def estimate_distance_multiscale(depth_map: np.ndarray,
                                 bbox: tuple,
                                 scales: list = None) -> float:
    """
    多尺度区域融合估计距离

    Args:
        depth_map: HxW 深度图（米）
        bbox: (x1, y1, x2, y2) 检测框
        scales: 使用的尺度比例列表，默认 [0.15, 0.25, 0.5]

    Returns:
        估计的距离（米）
    """
    if scales is None:
        scales = [0.15, 0.25, 0.5]

    x1, y1, x2, y2 = bbox
    h, w = y2 - y1, x2 - x1
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

    distances = []
    confidences = []

    for scale in scales:
        r_h = int(h * scale)
        r_w = int(w * scale)
        r = max(r_h, r_w)

        x1_crop = max(0, cx - r)
        x2_crop = min(depth_map.shape[1], cx + r)
        y1_crop = max(0, cy - r)
        y2_crop = min(depth_map.shape[0], cy + r)

        roi = depth_map[y1_crop:y2_crop, x1_crop:x2_crop]

        if roi.size < 10:
            continue

        median_d = float(np.median(roi))
        std_d = float(np.std(roi))

        confidence = 1.0 / (1.0 + std_d)

        distances.append(median_d)
        confidences.append(confidence)

    if not distances:
        return 0.0

    distances = np.array(distances)
    confidences = np.array(confidences)
    confidences = confidences / confidences.sum()

    fused_distance = float(np.sum(distances * confidences))

    return fused_distance


def fuse_and_annotate(frame_bgr: np.ndarray,
                      depth_map: np.ndarray,
                      yolo_model,
                      show_depth: bool = True,
                      enable_track: bool = False):
    """
    融合深度图与 YOLO 检测结果，返回：
      - annotated_frame : 带标注的 BGR 图像
      - depth_vis        : 深度热力图（BGR），若 show_depth=False 则为 None
      - detections       : list of dict，供后续评测使用

    改进：多尺度区域融合 + 置信度加权 + 目标跟踪
    """
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    if enable_track:
        results = yolo_model.track(frame_rgb, persist=True, verbose=False)[0]
    else:
        results = yolo_model(frame_rgb, verbose=False)[0]

    annotated = frame_bgr.copy()
    detections = []

    depth_vis = None
    if show_depth:
        d_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
        d_uint8 = d_norm.astype(np.uint8)
        depth_vis = cv2.applyColorMap(d_uint8, cv2.COLORMAP_INFERNO)

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id   = int(box.cls[0])
        cls_name = yolo_model.names[cls_id]
        conf_val = float(box.conf[0])

        track_id = None
        if enable_track and box.id is not None:
            track_id = int(box.id[0].item())

        distance = estimate_distance_multiscale(depth_map, (x1, y1, x2, y2))

        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        color, risk_label = classify_risk(distance)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        if track_id is not None:
            label = f"ID{track_id} {cls_name} {risk_label} {conf_val:.2f}"
        else:
            label = f"{cls_name} {risk_label} {conf_val:.2f}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(annotated,
                      (x1, max(0, y1 - th - 8)),
                      (x1 + tw + 4, y1),
                      color, -1)
        cv2.putText(annotated, label,
                    (x1 + 2, max(th, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)

        # 在深度热力图上同步标注中心点
        if depth_vis is not None:
            cv2.circle(depth_vis, (cx, cy), 4, color, -1)
            cv2.putText(depth_vis, f"{distance:.1f}m",
                        (cx + 6, cy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        color, 1, cv2.LINE_AA)

        detections.append({
            "class":    cls_name,
            "conf":     conf_val,
            "bbox":     (x1, y1, x2, y2),
            "distance": distance,
            "risk":     risk_label,
        })

    return annotated, depth_vis, detections


def make_composite(annotated: np.ndarray, depth_vis: np.ndarray) -> np.ndarray:
    """将检测结果与深度热力图左右拼接，统一高度"""
    h1, w1 = annotated.shape[:2]
    h2, w2 = depth_vis.shape[:2]

    if h1 != h2:
        depth_vis = cv2.resize(depth_vis, (int(w2 * h1 / h2), h1))

    # 添加分隔线
    separator = np.full((h1, 4, 3), 200, dtype=np.uint8)

    # 添加标题
    def add_title(img, text):
        out = img.copy()
        cv2.rectangle(out, (0, 0), (img.shape[1], 24), (40, 40, 40), -1)
        cv2.putText(out, text, (6, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        return out

    left  = add_title(annotated,  "Detection + Risk")
    right = add_title(depth_vis,  "Depth Heatmap (Metric Indoor)")

    return np.hstack([left, separator, right])


# ─────────────────────────────────────────────────────────────────────────────
# 图片 / 目录 / 视频 / 摄像头 处理入口
# ─────────────────────────────────────────────────────────────────────────────

IMG_EXTS   = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def process_image(path: str, depth_model, yolo_model,
                  input_size: int, show_depth: bool,
                  save_dir: str | None, scale_factor: float = 1.0):
    frame_bgr = cv2.imread(path)
    if frame_bgr is None:
        print(f"[WARN] 无法读取图片：{path}")
        return

    frame_rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    t0         = time.time()
    depth_map  = infer_depth(depth_model, frame_rgb, input_size, scale_factor)
    annotated, depth_vis, dets = fuse_and_annotate(
        frame_bgr, depth_map, yolo_model, show_depth, enable_track=False)
    elapsed = (time.time() - t0) * 1000

    # 打印检测结果
    print(f"\n[RESULT] {Path(path).name}  推理耗时 {elapsed:.0f}ms")
    if not dets:
        print("  未检测到目标")
    for d in dets:
        print(f"  {d['class']:12s}  dist={d['distance']:.2f}m  "
              f"risk={d['risk']:10s}  conf={d['conf']:.2f}")

    # 拼合展示
    if show_depth and depth_vis is not None:
        composite = make_composite(annotated, depth_vis)
        display   = composite
    else:
        display = annotated

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        out_path = os.path.join(save_dir, "det_" + Path(path).name)
        cv2.imwrite(out_path, display)
        print(f"  已保存：{out_path}")
    else:
        cv2.namedWindow("Obstacle Detection", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Obstacle Detection", 1280, 480)
        cv2.imshow("Obstacle Detection", display)
        print("  按任意键继续…")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def process_video_or_camera(source, depth_model, yolo_model,
                             input_size: int, show_depth: bool,
                             save_dir: str | None,
                             enable_track: bool = False,
                             show_fps: bool = True,
                             skip_frames: int = 5,
                             scale_factor: float = 1.0):
    is_url = str(source).startswith("http://") or str(source).startswith("https://")

    if is_url:
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)

    if not cap.isOpened():
        sys.exit(f"[ERROR] 无法打开视频源：{source}")

    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30
    w       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        name     = Path(str(source)).stem if not str(source).isdigit() else "camera"
        out_path = os.path.join(save_dir, f"det_{name}.mp4")
        fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
        out_w = w * 2 + 4 if show_depth else w
        writer = cv2.VideoWriter(out_path, fourcc, fps_src, (out_w, h))
        print(f"[INFO] 视频将保存至：{out_path}")

    cv2.namedWindow("Obstacle Detection", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Obstacle Detection", 1280, 480)

    frame_count = 0
    fps_display = 0.0
    t_fps       = time.time()
    depth_map   = None

    print(f"[INFO] 按 q 退出实时预览（跳帧={skip_frames}）")

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        # frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_90_CLOCKWISE)

        frame_count += 1

        if frame_count % skip_frames == 1:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            depth_map = infer_depth(depth_model, frame_rgb, input_size, scale_factor)

        annotated, depth_vis, _ = fuse_and_annotate(
            frame_bgr, depth_map, yolo_model, show_depth, enable_track)

        if frame_count % 10 == 0:
            fps_display = 10 / (time.time() - t_fps)
            t_fps = time.time()

        if show_fps:
            cv2.putText(annotated, f"FPS: {fps_display:.1f}",
                        (20, 55), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 0), 2)

        display = (make_composite(annotated, depth_vis)
                   if show_depth and depth_vis is not None
                   else annotated)

        if writer:
            writer.write(display)

        cv2.imshow("Obstacle Detection", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("[INFO] 处理完成。")


# ─────────────────────────────────────────────────────────────────────────────
# CLI 入口
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Depth Anything V2 + YOLOv8 障碍物预警系统"
    )
    parser.add_argument("--source",    type=str, default="0",
                        help="输入源：图片路径 / 图片目录 / 视频路径 / 摄像头编号（默认 0）")
    parser.add_argument("--weights",   type=str, default=DEFAULT_CKPT,
                        help=f"Metric Depth 权重路径（默认 {DEFAULT_CKPT}）")
    parser.add_argument("--encoder",   type=str, default=None,
                        help="Encoder 类型：vits / vitb / vitl（默认从权重名自动检测）")
    parser.add_argument("--yolo",      type=str, default=DEFAULT_YOLO,
                        help=f"YOLOv8 权重（默认 {DEFAULT_YOLO}）")
    parser.add_argument("--size",      type=int, default=DEFAULT_SIZE,
                        help=f"推理输入边长（默认 {DEFAULT_SIZE}）")
    parser.add_argument("--conf",      type=float, default=CONF_THRESH,
                        help=f"YOLO 置信度阈值（默认 {CONF_THRESH}）")
    parser.add_argument("--yolo-size", type=str, default="n",
                        help="YOLO 模型大小：n/s/m/l/x（默认 n）")
    parser.add_argument("--track",     action="store_true",
                        help="启用目标跟踪（为每个目标分配固定 ID）")
    parser.add_argument("--show-fps",  action="store_true",
                        help="在画面上显示实时 FPS")
    parser.add_argument("--skip-frames", type=int, default=5,
                        help="跳帧数，每隔 N 帧做一次深度估计（默认 5）")
    parser.add_argument("--calibrate", type=float, default=None,
                        help="深度尺度校准：输入已知距离（米），自动计算校准系数")
    parser.add_argument("--calibrate-bbox", type=str, default=None,
                        help="校准区域：x1,y1,x2,y2（可选，默认使用中心区域）")
    parser.add_argument("--save",     action="store_true",
                        help="将结果保存到 output/ 目录")
    parser.add_argument("--no-depth",  action="store_true",
                        help="不显示/保存深度热力图")
    return parser.parse_args()


def main():
    args      = parse_args()
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    show_depth = not args.no_depth
    save_dir   = "output" if args.save else None

    print(f"[INFO] 使用设备：{device}")

    depth_model = load_depth_model(args.weights, device, args.encoder)
    yolo_model  = load_yolo_model(args.yolo, args.conf, args.yolo_size)

    source = args.source
    src_path = Path(source)

    scale_factor = 1.0

    if args.calibrate is not None:
        if src_path.is_file() and src_path.suffix.lower() in VIDEO_EXTS:
            cap = cv2.VideoCapture(source)
        elif source.isdigit():
            cap = cv2.VideoCapture(int(source))
        elif source.startswith("http://") or source.startswith("https://"):
            cap = cv2.VideoCapture(source)
        else:
            sys.exit("[ERROR] 校准功能仅支持视频/摄像头/网络流")

        ret, frame = cap.read()
        cap.release()
        if not ret:
            sys.exit("[ERROR] 无法读取校准帧")
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        calib_depth = infer_depth(depth_model, frame_rgb, args.size)

        bbox = None
        if args.calibrate_bbox:
            bbox = tuple(map(int, args.calibrate_bbox.split(",")))

        scale_factor = calibrate_depth(calib_depth, args.calibrate, bbox)
        print(f"[INFO] 校准完成，使用 scale_factor={scale_factor:.3f}")

    if src_path.is_dir():
        imgs = [p for p in src_path.iterdir()
                if p.suffix.lower() in IMG_EXTS]
        if not imgs:
            sys.exit(f"[ERROR] 目录 {source} 中未找到图片文件。")
        print(f"[INFO] 共找到 {len(imgs)} 张图片，开始处理…")
        for p in sorted(imgs):
            process_image(str(p), depth_model, yolo_model,
                          args.size, show_depth, save_dir, scale_factor)

    elif src_path.is_file() and src_path.suffix.lower() in IMG_EXTS:
        process_image(source, depth_model, yolo_model,
                      args.size, show_depth, save_dir, scale_factor)

    elif src_path.is_file() and src_path.suffix.lower() in VIDEO_EXTS:
        process_video_or_camera(source, depth_model, yolo_model,
                                 args.size, show_depth, save_dir,
                                 args.track, args.show_fps, args.skip_frames, scale_factor)

    elif source.isdigit():
        process_video_or_camera(source, depth_model, yolo_model,
                                 args.size, show_depth, save_dir,
                                 args.track, args.show_fps, args.skip_frames, scale_factor)

    elif source.startswith("http://") or source.startswith("https://"):
        print(f"[INFO] 检测到网络流：{source}")
        process_video_or_camera(source, depth_model, yolo_model,
                                 args.size, show_depth, save_dir,
                                 args.track, args.show_fps, args.skip_frames, scale_factor)

    else:
        sys.exit(
            f"[ERROR] 无法识别输入源：{source}\n"
            "支持：图片路径 / 图片目录 / 视频路径 / 摄像头编号 / 网络流URL"
        )


if __name__ == "__main__":
    main()