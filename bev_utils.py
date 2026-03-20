import numpy as np
import cv2


class CameraParams:
    """相机参数配置"""

    DEFAULT = {
        "fx": 518.0,
        "fy": 518.0,
        "cx": 320.0,
        "cy": 240.0,
        "height": 1.5,
        "pitch": 0.0,
    }

    KITTITYPE = {
        "fx": 718.856,
        "fy": 718.856,
        "cx": 607.1928,
        "cy": 185.2157,
        "height": 1.65,
        "pitch": 0.0,
    }

    DEFAULT_K = np.array([
        [518.0, 0.0, 320.0],
        [0.0, 518.0, 240.0],
        [0.0, 0.0, 1.0]
    ])

    KITTITYPE_K = np.array([
        [718.856, 0.0, 607.1928],
        [0.0, 718.856, 185.2157],
        [0.0, 0.0, 1.0]
    ])


DEFAULT_DIMS = {
    "car":       np.array([1.52, 1.64, 3.85]),
    "truck":     np.array([3.07, 2.63, 11.17]),
    "bus":       np.array([3.07, 2.63, 11.17]),
    "motorcycle":np.array([1.50, 0.90, 2.20]),
    "bicycle":   np.array([1.40, 0.70, 1.80]),
    "person":    np.array([1.75, 0.60, 0.60]),
    "dog":       np.array([0.80, 0.50, 1.10]),
    "cat":       np.array([0.40, 0.30, 0.70]),
    "chair":     np.array([0.80, 0.60, 0.60]),
    "sofa":      np.array([0.80, 0.85, 2.00]),
    "table":     np.array([0.75, 1.20, 1.20]),
    "plant":     np.array([0.80, 0.40, 0.40]),
    "bottle":    np.array([0.25, 0.10, 0.10]),
    "cup":       np.array([0.10, 0.08, 0.08]),
}


def pixel_to_world(u, v, depth, params: dict):
    """将像素坐标 + 深度转换为相机坐标系下的 3D 点"""
    fx = params.get("fx", 518.0)
    fy = params.get("fy", 518.0)
    cx = params.get("cx", 320.0)
    cy = params.get("cy", 240.0)

    x = (u - cx) * depth / fx
    y = (v - cy) * depth / fy
    z = depth

    return x, y, z


def world_to_bev(x, z, bev_range, grid_size):
    """将世界坐标转换为 BEV 像素坐标"""
    x_min, x_max, z_min, z_max = bev_range
    bev_x = int((x - x_min) / grid_size)
    bev_z = int((z - z_min) / grid_size)
    return bev_x, bev_z


def depth_to_bev_fast(depth_map: np.ndarray,
                     params: dict = None,
                     bev_range: tuple = None,
                     grid_size: float = 0.1) -> np.ndarray:
    """
    快速向量化 BEV 转换
    """
    if params is None:
        params = CameraParams.DEFAULT

    h, w = depth_map.shape

    if bev_range is None:
        bev_range = (-20, 20, 0, 50)

    x_min, x_max, z_min, z_max = bev_range
    bev_w = max(1, int((x_max - x_min) / grid_size))
    bev_h = max(1, int((z_max - z_min) / grid_size))

    u_coords, v_coords = np.meshgrid(np.arange(w), np.arange(h))
    depths = depth_map.astype(np.float32)

    valid_mask = (depths > 0) & (depths < 100)

    fx = params.get("fx", 518.0)
    fy = params.get("fy", 518.0)
    cx = params.get("cx", 320.0)
    cy = params.get("cy", 240.0)

    x_cam = ((u_coords - cx) * depths / fx)[valid_mask]
    z_cam = depths[valid_mask]

    bev_x = ((x_cam - x_min) / grid_size).astype(np.int32)
    bev_z = ((z_cam - z_min) / grid_size).astype(np.int32)

    valid_px = (bev_x >= 0) & (bev_x < bev_w) & (bev_z >= 0) & (bev_z < bev_h)

    bev_map = np.zeros((bev_h, bev_w), dtype=np.float32)
    depth_weights = 1.0 / (1.0 + z_cam[valid_px] * 0.1)

    np.add.at(bev_map, (bev_z[valid_px], bev_x[valid_px]), depth_weights)

    if bev_map.max() > 0:
        bev_map = bev_map / bev_map.max()

    return (bev_map * 255).astype(np.uint8)


def colorize_bev(bev_gray: np.ndarray, colormap=cv2.COLORMAP_JET) -> np.ndarray:
    """将 BEV 灰度图着色"""
    return cv2.applyColorMap(bev_gray, colormap)


def draw_bev_grid(bev_colored: np.ndarray,
                 bev_range: tuple,
                 grid_size: float,
                 color=(50, 50, 50),
                 thickness=1) -> np.ndarray:
    """在 BEV 上绘制网格"""
    x_min, x_max, z_min, z_max = bev_range
    h, w = bev_colored.shape[:2]

    for x in np.arange(x_min, x_max, grid_size * 5):
        bx, _ = world_to_bev(x, 0, bev_range, grid_size)
        if 0 <= bx < w:
            cv2.line(bev_colored, (bx, 0), (bx, h), color, thickness)

    for z in np.arange(z_min, z_max, grid_size * 5):
        _, bz = world_to_bev(0, z, bev_range, grid_size)
        if 0 <= bz < h:
            cv2.line(bev_colored, (0, bz), (w, bz), color, thickness)

    return bev_colored


def get_box_3d_corners(location, dimensions, orientation):
    """
    获取 3D 边界框的 8 个角点（已变换到世界坐标系）

    Args:
        location: (x, y, z) 位置
        dimensions: (h, w, l) 尺寸
        orientation: 偏航角

    Returns:
        corners: 8x3 角点坐标
    """
    h, w, l = dimensions
    x, y, z = location

    corners = np.array([
        [-l/2, -h/2, -w/2], [l/2, -h/2, -w/2],
        [l/2, -h/2, w/2],   [-l/2, -h/2, w/2],
        [-l/2, h/2, -w/2],  [l/2, h/2, -w/2],
        [l/2, h/2, w/2],    [-l/2, h/2, w/2],
    ])

    R = np.array([
        [np.cos(orientation), 0, np.sin(orientation)],
        [0, 1, 0],
        [-np.sin(orientation), 0, np.cos(orientation)]
    ])

    rotated = corners @ R.T
    rotated += np.array([x, y, z])

    return rotated


def draw_3d_box_on_bev(bev_canvas: np.ndarray,
                       location,
                       dimensions,
                       orientation,
                       risk: str = "safe",
                       bev_range: tuple = None,
                       grid_size: float = 0.1) -> np.ndarray:
    """
    在 BEV 上绘制 3D 边界框

    Args:
        bev_canvas: BEV 画布
        location: (x, y, z) 位置
        dimensions: (h, w, l) 尺寸
        orientation: 偏航角
        risk: 风险等级
        bev_range: (x_min, x_max, z_min, z_max)
        grid_size: 网格大小

    Returns:
        绘制了 3D 框的 BEV 画布
    """
    if risk == "danger":
        color = (0, 0, 255)
    elif risk == "warning":
        color = (0, 165, 255)
    else:
        color = (0, 255, 0)

    x, y, z = location

    bev_x, bev_z = world_to_bev(x, z, bev_range, grid_size)

    corners_3d = get_box_3d_corners((0, 0, z), dimensions, orientation)

    projected = []
    for corner in corners_3d:
        px, pz = world_to_bev(corner[0], corner[2], bev_range, grid_size)
        projected.append((px, pz))

    projected = np.array(projected, dtype=np.int32)

    h, w = bev_canvas.shape[:2]

    for i, pt in enumerate(projected):
        if 0 <= pt[0] < w and 0 <= pt[1] < h:
            projected[i] = pt
        else:
            projected[i] = (0, 0)

    cv2.rectangle(bev_canvas,
                  (projected[0][0], projected[0][1]),
                  (projected[6][0], projected[6][1]),
                  color, 2)

    return bev_canvas


def draw_point_on_bev(bev_canvas: np.ndarray,
                     x, z,
                     label: str = "",
                     risk: str = "safe",
                     bev_range: tuple = None,
                     grid_size: float = 0.1) -> np.ndarray:
    """
    在 BEV 上绘制一个点（用于表示物体位置）
    """
    if risk == "danger":
        color = (0, 0, 255)
    elif risk == "warning":
        color = (0, 165, 255)
    else:
        color = (0, 255, 0)

    bev_x, bev_z = world_to_bev(x, z, bev_range, grid_size)

    h, w = bev_canvas.shape[:2]

    if 0 <= bev_x < w and 0 <= bev_z < h:
        cv2.circle(bev_canvas, (bev_x, bev_z), 10, color, -1)
        if label:
            cv2.putText(bev_canvas, label, (bev_x + 12, bev_z + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    return bev_canvas


def draw_bev_with_detections(bev_map: np.ndarray,
                            detections: list,
                            params: dict = None,
                            grid_size: float = 0.1,
                            bev_range: tuple = None,
                            show_grid: bool = True,
                            class_dims: dict = None) -> np.ndarray:
    """
    在 BEV 上绘制所有检测结果

    Args:
        bev_map: BEV 占用图（灰度）
        detections: 检测结果列表
        params: 相机参数
        grid_size: 网格大小
        bev_range: (x_min, x_max, z_min, z_max)
        show_grid: 是否绘制网格
        class_dims: 物体尺寸字典

    Returns:
        bev_annotated: 带标注的 BEV 图
    """
    if params is None:
        params = CameraParams.DEFAULT

    if bev_range is None:
        bev_range = (-20, 20, 0, 50)

    if class_dims is None:
        class_dims = DEFAULT_DIMS

    bev_colored = colorize_bev(bev_map, cv2.COLORMAP_JET)
    bev_h, bev_w = bev_colored.shape[:2]

    if show_grid:
        bev_colored = draw_bev_grid(bev_colored, bev_range, grid_size)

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

        x_cam = (center_x - cx) * dist / fx
        z_cam = dist

        dim = class_dims.get(cls_name, np.array([1.0, 1.0, 1.0]))

        bev_colored = draw_point_on_bev(
            bev_colored, x_cam, z_cam,
            label=f"{cls_name} {dist:.1f}m",
            risk=risk,
            bev_range=bev_range,
            grid_size=grid_size
        )

    bev_flipped = cv2.flip(bev_colored, 0)

    canvas = np.zeros((bev_h + 40, bev_w, 3), dtype=np.uint8)
    canvas[20:, :] = bev_flipped

    cv2.putText(canvas, f"BEV Range: X[{bev_range[0]}, {bev_range[1]}] Z[{bev_range[2]}, {bev_range[3]}]m",
                (10, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    return canvas


class BirdEyeView:
    """
    鸟瞰图生成器（参考 YOLO-3D）
    """

    def __init__(self, scale=60, size=(300, 300), ground_plane=True, bev_range=(-20, 20, 0, 50)):
        """
        Args:
            scale: 分辨率 scale pixels per meter
            size: (width, height) BEV 图尺寸
            ground_plane: 是否假设地面平面
            bev_range: (x_min, x_max, z_min, z_max) 世界坐标范围
        """
        self.scale = scale
        self.width, self.height = size
        self.ground_plane = ground_plane
        self.bev_range = bev_range
        self.reset()

    def reset(self):
        """重置 BEV 画布"""
        self.canvas = np.ones((self.height, self.width, 3), dtype=np.uint8) * 255

        x_min, x_max, z_min, z_max = self.bev_range

        cv2.line(self.canvas, (self.width // 2, 0), (self.width // 2, self.height), (150, 150, 150), 1)
        cv2.line(self.canvas, (0, self.height // 2), (self.width, self.height // 2), (150, 150, 150), 1)

        for i in range(0, self.width, self.scale // 2):
            cv2.circle(self.canvas, (i, self.height // 2), 3, (180, 180, 180), -1)

        for i in range(0, self.height, self.scale // 2):
            cv2.circle(self.canvas, (self.width // 2, i), 3, (180, 180, 180), -1)

        for x in np.arange(x_min, x_max + 1, 5):
            u, _ = self.world_to_image(x, 0)
            if 0 <= u < self.width:
                cv2.line(self.canvas, (u, 0), (u, self.height), (200, 200, 200), 1)

        for z in np.arange(z_min, z_max + 1, 5):
            _, v = self.world_to_image(0, z)
            if 0 <= v < self.height:
                cv2.line(self.canvas, (0, v), (self.width, v), (200, 200, 200), 1)

    def world_to_image(self, x, z):
        """将世界坐标转换为 BEV 图像坐标"""
        x_min, x_max, z_min, z_max = self.bev_range
        u = int((x - x_min) / (x_max - x_min) * self.width)
        v = int((z_max - z) / (z_max - z_min) * self.height)
        return u, v

    def draw_box(self, box_3d):
        """
        在 BEV 上绘制 3D 边界框

        Args:
            box_3d: dict with keys 'location', 'dimensions', 'orientation', 'class_name', 'object_id'
        """
        location = box_3d.get('location', [0, 0, 0])
        dimensions = box_3d.get('dimensions', [1.0, 1.0, 1.0])
        orientation = box_3d.get('orientation', 0)
        class_name = box_3d.get('class_name', 'unknown')

        x, y, z = location
        h, w, l = dimensions

        if class_name.lower() in ['car', 'truck', 'bus']:
            color = (0, 0, 255)
        elif class_name.lower() == 'person':
            color = (0, 255, 0)
        else:
            color = (255, 255, 255)

        u, v = self.world_to_image(x, z)

        box_half_w = int(w / 2 * self.scale)
        box_half_l = int(l / 2 * self.scale)

        if box_half_w < 2:
            box_half_w = 5
        if box_half_l < 2:
            box_half_l = 5

        x1 = max(0, u - box_half_w)
        y1 = max(0, v - box_half_l)
        x2 = min(self.width, u + box_half_w)
        y2 = min(self.height, v + box_half_l)

        cv2.rectangle(self.canvas, (x1, y1), (x2, y2), color, 2)

        front_x = int(u + box_half_l * np.cos(orientation))
        front_y = int(v - box_half_l * np.sin(orientation))
        cv2.arrowedLine(self.canvas, (u, v), (front_x, front_y), color, 2, tipLength=0.3)

    def draw_point(self, x, z, label="", color=(0, 255, 0)):
        """在 BEV 上绘制一个点"""
        u, v = self.world_to_image(x, z)
        if 0 <= u < self.width and 0 <= v < self.height:
            cv2.circle(self.canvas, (u, v), 5, color, -1)
            if label:
                cv2.putText(self.canvas, label, (u + 8, v - 8),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)

    def get_image(self):
        """获取 BEV 图像"""
        return self.canvas.copy()
