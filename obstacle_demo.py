import gradio as gr
import matplotlib
import numpy as np
import torch
import cv2
import tempfile
import os
from pathlib import Path

from ultralytics import YOLO
from metric_depth.depth_anything_v2.dpt import DepthAnythingV2

matplotlib.use('Agg')
import matplotlib.cm as cm
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

CKPT_INDOOR = "checkpoints/depth_anything_v2_metric_hypersim_vitb.pth"
CKPT_OUTDOOR = "checkpoints/depth_anything_v2_metric_vkitti_vitb.pth"

RISK_NEAR = 1.0
RISK_MID = 2.5

COLOR_DANGER = (0, 0, 255)
COLOR_WARN = (0, 165, 255)
COLOR_SAFE = (0, 220, 60)

def load_models(weight_type):
    ckpt_path = CKPT_INDOOR if weight_type == "indoor" else CKPT_OUTDOOR
    is_outdoor = weight_type == "outdoor"
    max_depth = 20 if not is_outdoor else 80

    model_cfg = {
        "encoder": "vitb",
        "features": 128,
        "out_channels": [96, 192, 384, 768],
        "use_bn": False,
        "use_clstoken": False,
        "max_depth": max_depth,
    }
    depth_model = DepthAnythingV2(**model_cfg)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    depth_model.load_state_dict(state)
    depth_model = depth_model.to(DEVICE).eval()

    yolo_model = YOLO("yolov8n.pt")

    return depth_model, yolo_model, weight_type


depth_model_cache = {}
yolo_model_cache = None

def get_models(weight_type):
    global depth_model_cache, yolo_model_cache
    if weight_type not in depth_model_cache:
        depth_model_cache[weight_type], yolo_model_cache, _ = load_models(weight_type)
    return depth_model_cache[weight_type], yolo_model_cache


def infer_depth(depth_model, frame_rgb, input_size=518):
    return depth_model.infer_image(frame_rgb, input_size)


def classify_risk(distance):
    if distance < RISK_NEAR:
        return COLOR_DANGER, f"危险 {distance:.1f}m", "danger"
    elif distance < RISK_MID:
        return COLOR_WARN, f"注意 {distance:.1f}m", "warning"
    else:
        return COLOR_SAFE, f"安全 {distance:.1f}m", "safe"


def process_frame(frame_bgr, depth_model, yolo_model, show_depth=True):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    depth_map = infer_depth(depth_model, frame_rgb)

    cmap = cm.get_cmap('Spectral_r')
    d_norm = np.clip(depth_map, 0, 20)
    d_norm = (d_norm / d_norm.max() * 255).astype(np.uint8) if d_norm.max() > 0 else d_norm.astype(np.uint8)
    depth_colored = (cmap(d_norm)[:, :, :3] * 255).astype(np.uint8)
    depth_colored = cv2.cvtColor(depth_colored, cv2.COLOR_RGB2BGR)

    results = yolo_model(frame_rgb, verbose=False)[0]

    annotated = frame_bgr.copy()
    detections_info = []

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0])
        cls_name = yolo_model.names[cls_id]
        conf_val = float(box.conf[0])

        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        r = 5
        roi = depth_map[
            max(0, cy - r): min(depth_map.shape[0], cy + r),
            max(0, cx - r): min(depth_map.shape[1], cx + r),
        ]
        distance = float(np.median(roi)) if roi.size > 0 else 0.0

        color, risk_label, risk_level = classify_risk(distance)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name} {risk_label} {conf_val:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(annotated, label, (x1 + 2, max(th, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.circle(depth_colored, (cx, cy), 5, color, -1)
        cv2.putText(depth_colored, f"{distance:.1f}m", (cx + 8, cy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        detections_info.append({
            "class": cls_name,
            "distance": f"{distance:.2f}m",
            "risk": risk_level,
            "confidence": f"{conf_val:.2f}"
        })

    h = annotated.shape[0]
    if show_depth:
        depth_resized = cv2.resize(depth_colored, (annotated.shape[1], h))
        sep = np.full((h, 4, 3), 200, dtype=np.uint8)
        composite = np.hstack([annotated, sep, depth_resized])
    else:
        composite = annotated

    return annotated, depth_colored, composite, detections_info


def predict(image, weight_type, show_depth):
    if image is None:
        return None, None, None, "请上传图片"

    frame_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    depth_model, yolo_model = get_models(weight_type)

    annotated, depth_colored, composite, dets_info = process_frame(
        frame_bgr, depth_model, yolo_model, show_depth
    )

    if not dets_info:
        info_text = "未检测到目标"
    else:
        lines = ["**检测结果：**", "", "| 类别 | 距离 | 风险 | 置信度 |",
                 "|------|------|------|--------|"]
        for d in dets_info:
            risk_icon = "🔴" if d["risk"] == "danger" else "🟡" if d["risk"] == "warning" else "🟢"
            lines.append(f"| {d['class']} | {d['distance']} | {risk_icon} {d['risk']} | {d['confidence']} |")
        info_text = "\n".join(lines)

    return annotated, depth_colored, composite, info_text


css = """
.output-box {border: 1px solid #444; border-radius: 8px; padding: 8px;}
.risk-danger {color: #ff4444; font-weight: bold;}
.risk-warning {color: #ffaa00; font-weight: bold;}
.risk-safe {color: #44bb44; font-weight: bold;}
"""

title = """
# 🚧 单目视觉障碍物智能预警系统
**Depth Anything V2 + YOLOv8 | 支持室内/室外场景**
"""

description = """
### 功能说明
- **上传图片**：自动进行深度估计 + 障碍物检测 + 风险分级
- **室内/室外切换**：选择对应权重模型
- **风险分级**：🔴 危险(<1m) | 🟡 注意(1~2.5m) | 🟢 安全(>2.5m)

### 技术架构
- **深度估计**：Depth Anything V2 (Metric Indoor/Outdoor)
- **目标检测**：YOLOv8n (轻量级)
- **融合策略**：bbox 中心点中值深度 → 距离估计
"""

with gr.Blocks(css=css) as demo:
    gr.Markdown(title)
    gr.Markdown(description)

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(label="上传图片", type="numpy", height=300)
            with gr.Row():
                weight_type = gr.Radio(
                    ["indoor", "outdoor"],
                    value="indoor",
                    label="场景类型",
                    info="室内用 Hypersim 权重，室外用 VKITTI 权重"
                )
                show_depth = gr.Checkbox(label="显示深度热力图", value=True)
            submit_btn = gr.Button("🚀 开始分析", variant="primary")

    with gr.Row():
        with gr.Column(scale=1):
            detection_output = gr.Image(label="检测结果 + 风险标注", elem_classes="output-box")
        with gr.Column(scale=1):
            depth_output = gr.Image(label="深度热力图", elem_classes="output-box")

    with gr.Row():
        composite_output = gr.Image(label="全景对比 (检测 + 深度)", elem_classes="output-box")

    with gr.Row():
        info_output = gr.Markdown("")

    examples = gr.Examples(
        examples=[
            ["assets/examples/demo01.jpg", "outdoor", True],
        ],
        inputs=[input_image, weight_type, show_depth],
    )

    submit_btn.click(
        predict,
        inputs=[input_image, weight_type, show_depth],
        outputs=[detection_output, depth_output, composite_output, info_output]
    )

    gr.Markdown("""
    ---
    ### 📋 使用说明
    1. 上传图片（或使用下方示例）
    2. 选择场景类型（室内/室外）
    3. 点击「开始分析」
    4. 查看检测框、距离、风险等级
    """)

if __name__ == "__main__":
    print(f"[INFO] 使用设备：{DEVICE}")
    demo.launch(server_name="127.0.0.1", server_port=7861, share=False)