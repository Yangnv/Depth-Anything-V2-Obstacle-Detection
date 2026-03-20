"""
BEV 可视化测试脚本
用法：
  python test_bev.py --source <图片路径> --weights <权重>
  python test_bev.py --source demo01.jpg --weights checkpoints/depth_anything_v2_metric_vkitti_vitb.pth
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from bev_utils import (
    depth_to_bev_fast, colorize_bev, BirdEyeView,
    CameraParams, DEFAULT_DIMS
)
from obstacle_detection import load_depth_model, load_yolo_model, fuse_and_annotate


def parse_args():
    parser = argparse.ArgumentParser(description="BEV 可视化测试")
    parser.add_argument("--source",  type=str, required=True,
                       help="测试图片路径")
    parser.add_argument("--weights", type=str, default="checkpoints/depth_anything_v2_metric_vkitti_vitb.pth",
                       help="Depth 权重路径")
    parser.add_argument("--encoder", type=str, default=None,
                       help="Encoder 类型")
    parser.add_argument("--size",   type=int, default=518,
                       help="推理分辨率")
    parser.add_argument("--save",    action="store_true",
                       help="保存结果")
    parser.add_argument("--bev-scale", type=int, default=60,
                       help="BEV scale (pixels per meter)")
    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] 使用设备：{device}")

    depth_model = load_depth_model(args.weights, device, args.encoder)
    yolo_model  = load_yolo_model("yolov8n.pt", 0.35, "n")

    frame_bgr = cv2.imread(args.source)
    if frame_bgr is None:
        sys.exit(f"[ERROR] 无法读取图片：{args.source}")

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    t0 = time.time()
    depth_map = depth_model.infer_image(frame_rgb, args.size)
    print(f"[INFO] 深度估计耗时：{(time.time()-t0)*1000:.0f}ms")

    annotated, depth_vis, detections = fuse_and_annotate(
        frame_bgr, depth_map, yolo_model, show_depth=True, enable_track=False)

    print(f"[INFO] 检测到 {len(detections)} 个目标")

    params = CameraParams.KITTITYPE
    bev_h, bev_w = 300, 300
    bev_range = (-20, 20, 0, 50)

    t1 = time.time()
    bev_gray = depth_to_bev_fast(depth_map, params=params, grid_size=0.2, bev_range=bev_range)
    bev_colored = colorize_bev(bev_gray, cv2.COLORMAP_JET)
    bev_colored = cv2.resize(bev_colored, (bev_w, bev_h))
    print(f"[INFO] BEV 生成耗时：{(time.time()-t1)*1000:.0f}ms")

    bev_generator = BirdEyeView(scale=60, size=(bev_w, bev_h), bev_range=bev_range)

    fx = params.get("fx", 518.0)
    fy = params.get("fy", 518.0)
    cx = params.get("cx", 320.0)
    cy = params.get("cy", 240.0)

    for det in detections:
        cls_name = det.get("class", "unknown").lower()
        dist = det.get("distance", 0)
        risk = det.get("risk", "safe")

        if dist <= 0 or dist > 100:
            continue

        x1, y1, x2, y2 = det.get("bbox", [0, 0, 0, 0])
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        x_cam = (center_x - cx) * dist / fx
        z_cam = dist

        dim = DEFAULT_DIMS.get(cls_name, np.array([1.0, 1.0, 1.0]))

        box_3d = {
            'location': [x_cam, 0, z_cam],
            'dimensions': dim.tolist(),
            'orientation': 0,
            'class_name': cls_name,
            'object_id': None,
            'risk': risk
        }

        bev_generator.draw_box(box_3d)

    bev_overlay = bev_generator.get_image()

    if bev_overlay.shape[2] == 3 and bev_colored.shape[2] == 3:
        beta = 0.7
        bev_combined = cv2.addWeighted(bev_colored, 1.0, bev_overlay, beta, 0)
    else:
        bev_combined = bev_colored

    bev_image_final = cv2.resize(bev_combined, (bev_w, bev_h))
    depth_colored = cv2.resize(depth_vis, (bev_w, bev_h)) if depth_vis is not None else np.zeros((bev_h, bev_w, 3), dtype=np.uint8)

    annotated_resized = cv2.resize(annotated, (bev_w, bev_h))

    result_h = bev_h + 60
    result_w = bev_w * 3 + 20

    result = np.ones((result_h, result_w, 3), dtype=np.uint8) * 30

    margin = 10
    result[margin:margin+bev_h, margin:margin+bev_w] = annotated_resized
    result[margin:margin+bev_h, margin+bev_w+5:margin+bev_w*2+5] = depth_colored
    result[margin:margin+bev_h, margin+bev_w*2+10:margin+bev_w*3+10] = bev_image_final

    titles = ["Detection", "Depth Map", "Bird's Eye View"]
    for i, title in enumerate(titles):
        x_offset = margin + i * (bev_w + 5 if i == 0 else bev_w + 10)
        cv2.putText(result, title, (x_offset, margin - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    if args.save:
        os.makedirs("output", exist_ok=True)
        out_path = f"output/bev_{Path(args.source).name}"
        cv2.imwrite(out_path, result)
        print(f"[INFO] 结果已保存：{out_path}")

    display_w = 1280
    display_h = int(display_w * result_h / result_w)
    result_display = cv2.resize(result, (display_w, display_h))

    cv2.imshow("Detection | Depth Map | BEV", result_display)
    print("[INFO] 按任意键退出")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
