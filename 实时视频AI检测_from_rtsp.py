from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import time

import cv2

from point_data_parser import DEFAULT_FRONT_VIEW_ANCHOR_POINTS, parse_readdata
from rd_latest_frame_capture import LatestFrameCapture
from ultralytics import YOLO
from ultralytics.utils import TQDM


# =========================
# Config (edit as needed)
# =========================
MODEL_PATH = "weights/det_smog_fire_261214_s1280.pt"
RTSP_URL = "rtsp://admin:sshw1234@10.42.0.30:554/cam/realmonitor?channel=1&subtype=0"
RTSP_TRANSPORT = "tcp"  # RTSP 传输协议，可选 "tcp" 或 "udp"
CONF = 0.25
IOU = 0.45
IMGSZ = [768, 1280]  # 推理输入图像尺寸，建议与训练时一致
DEVICE = None
WINDOW_NAME = "YOLO Real-time Detection"
QUIT_KEY = "q"  # 按 q 退出
DISPLAY_SCALE = 1.0  # 显示窗口相对原图的缩放比例
MAX_DISPLAY_FPS = 10.0  # 显示帧率上限，避免播放过快

# 画面帧保存控制（True 开启，False 关闭）
SAVE_TARGET_FRAMES = True  # 保存检测到目标对象的画面帧
SAVE_EMPTY_FRAMES = False  # 保存未检测到目标对象的画面帧
SAVE_FRAMES_DIR = "saved_frames"  # 保存目录


POSE_MODE_PATH = "weights/pose_instrument_m_260825.pt"
pose_cls_names = ["instrument"]
READING_KPT_CONF = 0.2


@dataclass
class PosePoint:
    x: int
    y: int
    conf: float = 1.0


@dataclass
class PoseDetection:
    cls_name: str
    box: tuple[int, int, int, int]
    points: list[PosePoint]
    reading: float | None = None


class SecondaryPoseDetector:
    """Run pose estimation on cropped regions and map keypoints back to full frame."""

    def __init__(self, model_path: str | Path, target_names: list[str]) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"关键点模型文件不存在: {self.model_path}")
        self.model = YOLO(str(self.model_path))
        self.target_names = set(target_names)

    @staticmethod
    def _clip_box(box: list[float], width: int, height: int) -> tuple[int, int, int, int] | None:
        x1, y1, x2, y2 = box
        x1_i = max(0, min(int(x1), width - 1))
        y1_i = max(0, min(int(y1), height - 1))
        x2_i = max(0, min(int(x2), width))
        y2_i = max(0, min(int(y2), height))
        if x2_i <= x1_i or y2_i <= y1_i:
            return None
        return x1_i, y1_i, x2_i, y2_i

    @staticmethod
    def _resolve_name(names: dict[int, str] | list[str], cls_id: int) -> str:
        if isinstance(names, dict):
            return str(names.get(cls_id, cls_id))
        if 0 <= cls_id < len(names):
            return str(names[cls_id])
        return str(cls_id)

    def run_on_frame(
        self,
        frame,
        det_result,
        conf: float = 0.25,
        iou: float = 0.45,
    ) -> list[PoseDetection]:
        if det_result.boxes is None or len(det_result.boxes) == 0:
            return []

        h, w = frame.shape[:2]
        mapped_results: list[PoseDetection] = []

        boxes_xyxy = det_result.boxes.xyxy.tolist()
        cls_ids = det_result.boxes.cls.tolist()

        for box_xyxy, cls_id in zip(boxes_xyxy, cls_ids):
            cls_name = self._resolve_name(det_result.names, int(cls_id))
            if cls_name not in self.target_names:
                continue

            clipped = self._clip_box(box_xyxy, w, h)
            if clipped is None:
                continue
            x1, y1, x2, y2 = clipped

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            pose_results = self.model.predict(
                source=crop,
                conf=conf,
                iou=iou,
                verbose=False,
            )
            if not pose_results:
                continue
            pose_result = pose_results[0]
            if pose_result.keypoints is None or pose_result.keypoints.xy is None:
                continue
            if len(pose_result.keypoints.xy) == 0:
                continue

            # 取第一条姿态结果并映射回原图坐标
            pose_xy = pose_result.keypoints.xy[0].tolist()

            points: list[PosePoint] = []
            point_confs = None
            if pose_result.keypoints.conf is not None and len(pose_result.keypoints.conf) > 0:
                point_confs = pose_result.keypoints.conf[0].tolist()

            for idx, (px, py) in enumerate(pose_xy):
                conf_v = 1.0
                if point_confs is not None and idx < len(point_confs):
                    conf_v = float(point_confs[idx])
                points.append(PosePoint(x=int(px + x1), y=int(py + y1), conf=conf_v))

            reading = self._compute_reading(points)
            mapped_results.append(
                PoseDetection(
                    cls_name=cls_name,
                    box=(x1, y1, x2, y2),
                    points=points,
                    reading=reading,
                )
            )

        return mapped_results

    @staticmethod
    def _compute_reading(points: list[PosePoint]) -> float | None:
        expected_points = len(DEFAULT_FRONT_VIEW_ANCHOR_POINTS) + 1
        if len(points) < expected_points:
            return None

        kpt_slice = points[:expected_points]
        if any(point.conf < READING_KPT_CONF for point in kpt_slice):
            return None

        src_points = [(point.x, point.y, point.conf) for point in kpt_slice]
        try:
            reading, _, _, _ = parse_readdata(src_points)
            return float(reading)
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def draw_keypoints(frame, pose_detections: list[PoseDetection], conf_thr: float = 0.2) -> None:
        for det in pose_detections:
            for p in det.points:
                if p.conf < conf_thr:
                    continue
                cv2.circle(frame, (p.x, p.y), 3, (0, 255, 255), -1)

            if det.reading is not None:
                x1, y1, _, _ = det.box
                text = f"reading: {det.reading:.2f}"
                cv2.putText(
                    frame,
                    text,
                    (x1, max(30, y1 - 50)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    (0, 255, 255),
                    4,
                    cv2.LINE_AA,
                )


@dataclass
class InferenceStats:
    total_frames: int = 0
    success_frames: int = 0
    failed_frames: int = 0
    total_boxes: int = 0
    saved_frames: int = 0


class RealTimeVideoDetector:
    """Run inference on a video stream and display annotated frames in real time."""

    def __init__(self, model_path: str | Path = "det_person_helmet_250821.pt") -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        self.model = YOLO(str(self.model_path))
        self.pose_detector = SecondaryPoseDetector(
            model_path=POSE_MODE_PATH,
            target_names=pose_cls_names,
        )

    def infer_stream(
        self,
        stream_url: str,
        rtsp_transport: str = "tcp",
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: list[int] = [768, 1280],
        device: str | None = None,
        window_name: str = "YOLO Real-time Detection",
        quit_key: str = "q",
        display_scale: float = 1.0,
        max_display_fps: float = 15.0,
        save_target_frames: bool = False,
        save_empty_frames: bool = False,
        save_frames_dir: str | Path = "saved_frames",
    ) -> InferenceStats:
        if rtsp_transport:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{rtsp_transport}"

        save_dir = Path(save_frames_dir)
        if save_target_frames or save_empty_frames:
            save_dir.mkdir(parents=True, exist_ok=True)

        capture = LatestFrameCapture(stream_url, rtsp_transport).start()
        if not capture.cap.isOpened():
            raise RuntimeError(f"无法打开 RTSP 流: {stream_url}")

        stats = InferenceStats(total_frames=0)

        progress = TQDM(
            desc="RTSP 推理中",
            unit="帧",
        )

        frame_index = 0
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        key_code = ord(quit_key)
        window_size_inited = False
        min_frame_interval = 0.0 if max_display_fps <= 0 else 1.0 / max_display_fps
        last_show_time = 0.0

        try:
            last_frame_id = None
            while True:
                ret, frame, last_frame_id = capture.read(last_frame_id=last_frame_id, timeout=2.0)
                if not ret:
                    print("无法读取帧，流可能已断开")
                    break

                frame_index += 1

                try:
                    results = self.model.predict(
                        source=frame,
                        conf=conf,
                        iou=iou,
                        imgsz=imgsz,
                        device=device,
                        verbose=False,
                    )
                    result = results[0]
                    box_cnt = 0 if result.boxes is None else len(result.boxes)
                    stats.total_boxes += box_cnt

                    # 在原图上绘制检测框并显示，不写入任何 label 或图片文件
                    annotated_frame = result.plot(img=frame.copy())

                    # 二级关键点检测：仅对指定类别进行扣图并回填关键点到原图
                    pose_detections = self.pose_detector.run_on_frame(
                        frame=frame,
                        det_result=result,
                        conf=conf,
                        iou=iou,
                    )
                    self.pose_detector.draw_keypoints(annotated_frame, pose_detections)

                    if (box_cnt > 0 and save_target_frames) or (box_cnt == 0 and save_empty_frames):
                        tag = "target" if box_cnt > 0 else "empty"
                        timestamp = time.strftime("%Y%m%d_%H%M%S")
                        save_path = save_dir / f"{timestamp}_frame{frame_index:06d}_{tag}.jpg"
                        if cv2.imwrite(str(save_path), frame):
                            stats.saved_frames += 1

                    if not window_size_inited:
                        show_w = max(1, int(frame.shape[1] * max(display_scale, 0.1)))
                        show_h = max(1, int(frame.shape[0] * max(display_scale, 0.1)))
                        cv2.resizeWindow(window_name, show_w, show_h)
                        window_size_inited = True

                    cv2.imshow(window_name, annotated_frame)

                    stats.success_frames += 1
                except Exception as exc:  # noqa: BLE001
                    stats.failed_frames += 1
                    print(f"[失败] 第 {frame_index} 帧: {exc}")
                finally:
                    progress.update(1)

                elapsed = time.perf_counter() - last_show_time
                remain = max(0.0, min_frame_interval - elapsed)
                delay_ms = max(1, int(remain * 1000)) if remain > 0 else 1

                if cv2.waitKey(delay_ms) & 0xFF == key_code:
                    print(f"检测到退出按键: {quit_key}")
                    break
                last_show_time = time.perf_counter()
        finally:
            progress.close()
            capture.release()
            cv2.destroyAllWindows()

        return stats


def main() -> None:
    detector = RealTimeVideoDetector(model_path=MODEL_PATH)

    stats = detector.infer_stream(
        stream_url=RTSP_URL,
        rtsp_transport=RTSP_TRANSPORT,
        conf=CONF,
        iou=IOU,
        imgsz=IMGSZ,
        device=DEVICE,
        window_name=WINDOW_NAME,
        quit_key=QUIT_KEY,
        display_scale=DISPLAY_SCALE,
        max_display_fps=MAX_DISPLAY_FPS,
        save_target_frames=SAVE_TARGET_FRAMES,
        save_empty_frames=SAVE_EMPTY_FRAMES,
        save_frames_dir=SAVE_FRAMES_DIR,
    )

    # 结果打印
    print("="*50)
    print(f"有效推理成功帧: {stats.success_frames}")
    print(f"推理失败帧: {stats.failed_frames}")
    print(f"检测目标总框数: {stats.total_boxes}")
    print(f"保存画面帧数: {stats.saved_frames}")
    print(f"RTSP 流地址: {RTSP_URL}")
    print("="*50)


if __name__ == "__main__":
    main()