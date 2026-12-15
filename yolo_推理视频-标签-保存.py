from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ultralytics import YOLO
from ultralytics.utils import TQDM

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".ts", ".m4v", ".webm"}


# =========================
# Config (edit as needed)
# =========================
MODEL_PATH = "weights/det_smog_fire_250811.pt"
# 支持传入单个视频文件 或 视频文件夹（自动扫描文件夹下所有视频）
INPUT_VIDEO_PATH = "/data/采集数据/烟火/20261214_烟雾发生器/videos"
OUTPUT_ROOT_DIR = "/data/采集数据/烟火/20261214_烟雾发生器/videos_pred"
# None means auto: save to OUTPUT_ROOT_DIR/classes.txt
CLASSES_TXT_PATH = None
CONF = 0.2
IOU = 0.5
IMGSZ = [384, 640]  # [height, width]
DEVICE = None
SAVE_EMPTY_LABEL = True

# 原有保存模式开关
# 1: 只有检测到目标才保存
# 2: 只有未检测到目标才保存
# 3: 全部帧都保存（原始逻辑）
SAVE_MODE = 3

# 新增画面相似度配置
FRAME_SIMILARITY_THRESHOLD = 0.96  # 相似度阈值，大于该值判定为画面重复跳过推理
HIST_COMPARE_METHOD = cv2.HISTCMP_CORREL  # 直方图对比算法
RESIZE_SIMILARITY_W = 1280
RESIZE_SIMILARITY_H = 768  # 缩小图做相似度计算，降低算力消耗


@dataclass
class InferenceStats:
    total_frames: int = 0
    skip_similar_frames: int = 0  # 新增：因画面相似跳过的帧数
    success_frames: int = 0
    failed_frames: int = 0
    total_boxes: int = 0


class VideoFrameLabelExporter:
    """Run inference on each video frame and save images plus YOLO-format labels."""

    def __init__(self, model_path: str | Path = "det_person_helmet_250821.pt") -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        self.model = YOLO(str(self.model_path))
        self.ref_frame_hist = None

    def export_classes_txt(self, output_path: str | Path) -> Path:
        """Export model class names to classes.txt, one class name per line."""
        names = self.model.names
        if isinstance(names, dict):
            class_names = [str(name) for _, name in sorted(names.items(), key=lambda x: x[0])]
        elif isinstance(names, (list, tuple)):
            class_names = [str(name) for name in names]
        else:
            raise TypeError(f"无法解析模型类别名称，names 类型: {type(names)}")

        classes_path = Path(output_path)
        classes_path.parent.mkdir(parents=True, exist_ok=True)
        classes_path.write_text("\n".join(class_names) + "\n", encoding="utf-8")
        return classes_path

    def _get_file_prefix(self, video_stem: str, frame_index: int) -> str:
        """生成文件名前缀：视频名_000001"""
        return f"{video_stem}_{frame_index:06d}"

    @staticmethod
    def _write_yolo_label(label_file: Path, result, save_empty_label: bool = True) -> int:
        """Write one frame detection result to YOLO txt format and return box count."""
        label_file.parent.mkdir(parents=True, exist_ok=True)

        if result.boxes is None or len(result.boxes) == 0:
            if save_empty_label:
                label_file.write_text("", encoding="utf-8")
            return 0

        cls_list = result.boxes.cls.tolist()
        xywhn_list = result.boxes.xywhn.tolist()

        lines = []
        for cls_id, (x, y, w, h) in zip(cls_list, xywhn_list):
            lines.append(f"{int(cls_id)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

        label_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return len(lines)

    @staticmethod
    def calc_frame_hist(frame: np.ndarray, resize_w: int, resize_h: int) -> np.ndarray:
        """计算帧灰度直方图，用于相似度对比"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (resize_w, resize_h))
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist

    def infer_video(
        self,
        video_path: str | Path,
        output_frame_dir: str | Path,
        output_pred_dir: str | Path,
        output_label_dir: str | Path,
        video_stem: str = "",
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: list[int] = [768, 1280],
        device: str | None = None,
        save_empty_label: bool = True,
        save_mode: int = 3,
        sim_threshold: float = 0.85,
        sim_resize_w: int = 320,
        sim_resize_h: int = 180,
        hist_method=cv2.HISTCMP_CORREL,
    ) -> InferenceStats:
        video_file = Path(video_path)
        if not video_file.exists() or not video_file.is_file():
            raise FileNotFoundError(f"输入视频不存在: {video_file}")

        frame_dir = Path(output_frame_dir)
        pred_dir = Path(output_pred_dir)
        label_dir = Path(output_label_dir)
        for output_dir in (frame_dir, pred_dir, label_dir):
            output_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_file))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频: {video_file}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stats = InferenceStats(total_frames=max(total_frames, 0))

        progress = TQDM(
            total=total_frames if total_frames > 0 else None,
            desc="视频推理进度",
            unit="帧",
        )

        frame_index = 0
        self.ref_frame_hist = None  # 重置参考帧直方图
        try:
            while True:
                success, frame = cap.read()
                if not success:
                    break

                frame_index += 1
                file_prefix = self._get_file_prefix(video_stem, frame_index)
                frame_path = frame_dir / f"{file_prefix}.jpg"
                pred_path = pred_dir / f"{file_prefix}.jpg"
                label_path = label_dir / f"{file_prefix}.txt"

                # 1. 画面相似度判断逻辑
                curr_hist = self.calc_frame_hist(frame, sim_resize_w, sim_resize_h)
                skip_by_similar = False
                if self.ref_frame_hist is not None:
                    # 计算直方图相似度
                    similarity = cv2.compareHist(self.ref_frame_hist, curr_hist, hist_method)
                    if similarity >= sim_threshold:
                        skip_by_similar = True
                        stats.skip_similar_frames += 1
                        progress.update(1)
                        continue
                # 画面变化明显，更新参考帧为当前帧
                self.ref_frame_hist = curr_hist

                # 2. 画面有变化，执行推理+保存逻辑
                try:
                    results = self.model.predict(
                        source=frame,
                        conf=conf,
                        iou=iou,
                        imgsz=imgsz,
                        device=device,
                        agnostic_nms=True,  # 跨类别做NMS，避免不同类别的高IoU框同时保留
                        verbose=False,
                    )
                    result = results[0]
                    has_object = result.boxes is not None and len(result.boxes) > 0

                    # 根据保存模式判断是否跳过文件保存
                    skip_save = False
                    if save_mode == 1 and not has_object:
                        skip_save = True
                    elif save_mode == 2 and has_object:
                        skip_save = True

                    if not skip_save:
                        # 保存原图
                        if not cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 100]):
                            raise RuntimeError(f"原始帧保存失败: {frame_path}")
                        # 写入YOLO标签
                        box_cnt = self._write_yolo_label(label_path, result, save_empty_label=save_empty_label)
                        stats.total_boxes += box_cnt
                        # 保存绘制效果图
                        annotated_frame = result.plot()
                        if not cv2.imwrite(str(pred_path), annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 100]):
                            raise RuntimeError(f"推理结果图保存失败: {pred_path}")

                    stats.success_frames += 1
                except Exception as exc:  # noqa: BLE001
                    if save_empty_label:
                        label_path.write_text("", encoding="utf-8")
                    stats.failed_frames += 1
                    print(f"[失败] 第 {frame_index} 帧: {exc}")
                finally:
                    progress.update(1)

            if stats.total_frames == 0:
                stats.total_frames = frame_index
        finally:
            progress.close()
            cap.release()

        return stats


def collect_video_files(input_path: str | Path) -> list[Path]:
    """扫描输入路径，返回所有视频文件列表（已排序）。"""
    input_path = Path(input_path)
    if input_path.is_file():
        if input_path.suffix.lower() in VIDEO_EXTENSIONS:
            return [input_path]
        raise FileNotFoundError(f"文件不是支持的视频格式: {input_path}")
    if input_path.is_dir():
        videos = [f for f in sorted(input_path.iterdir()) if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS]
        if not videos:
            raise FileNotFoundError(f"文件夹内未找到视频文件: {input_path}")
        return videos
    raise FileNotFoundError(f"输入路径不存在: {input_path}")


def main() -> None:
    video_files = collect_video_files(INPUT_VIDEO_PATH)
    print(f"共发现 {len(video_files)} 个视频文件待处理")

    exporter = VideoFrameLabelExporter(model_path=MODEL_PATH)

    classes_txt_path = Path(CLASSES_TXT_PATH) if CLASSES_TXT_PATH else Path(OUTPUT_ROOT_DIR) / "classes.txt"
    exporter.export_classes_txt(classes_txt_path)
    print(f"类别文件已保存: {classes_txt_path}")

    mode_desc = {1: "仅保存有目标帧", 2: "仅保存空帧", 3: "保存全部帧"}

    for idx, video_file in enumerate(video_files, 1):
        video_stem = video_file.stem
        print(f"\n{'='*60}")
        print(f"[{idx}/{len(video_files)}] 正在处理: {video_file.name}")
        print(f"{'='*60}")

        # 每个视频在 OUTPUT_ROOT_DIR 下创建以视频名命名的子文件夹
        video_output_dir = Path(OUTPUT_ROOT_DIR) / video_stem
        frame_dir = video_output_dir / "frames"
        pred_dir = video_output_dir / "pred_frames"
        label_dir = video_output_dir / "labels"

        stats = exporter.infer_video(
            video_path=video_file,
            output_frame_dir=frame_dir,
            output_pred_dir=pred_dir,
            output_label_dir=label_dir,
            video_stem=video_stem,
            conf=CONF,
            iou=IOU,
            imgsz=IMGSZ,
            device=DEVICE,
            save_empty_label=SAVE_EMPTY_LABEL,
            save_mode=SAVE_MODE,
            sim_threshold=FRAME_SIMILARITY_THRESHOLD,
            sim_resize_w=RESIZE_SIMILARITY_W,
            sim_resize_h=RESIZE_SIMILARITY_H,
            hist_method=HIST_COMPARE_METHOD,
        )

        print(f"总帧数: {stats.total_frames}")
        print(f"画面相似跳过帧数: {stats.skip_similar_frames}")
        print(f"有效推理成功帧: {stats.success_frames}")
        print(f"推理失败帧: {stats.failed_frames}")
        print(f"检测目标总框数: {stats.total_boxes}")
        print(f"保存模式: {SAVE_MODE} - {mode_desc[SAVE_MODE]}")
        print(f"输出目录: {video_output_dir}")

    print(f"\n{'='*60}")
    print(f"全部完成！共处理 {len(video_files)} 个视频")
    print(f"输出根目录: {Path(OUTPUT_ROOT_DIR)}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()