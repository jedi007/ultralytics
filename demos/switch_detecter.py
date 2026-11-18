#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""开关 / 指示灯状态检测示例。

该检测器在开关柜图片上运行 ``weights/det_switch_light_261118.pt``，并按
从左到右、从上到下的阅读顺序输出每个开关 / 指示灯。检测框按左上角 ``y``
值分行，行高容差为 1080p 下的 50 像素，并按输入图像高度缩放。

开关（``switch1`` ... ``switch6``）会关联中心点落在其检测框内的
``switch_handle_head`` 和 ``switch_handle_tail`` 检测框。两者都存在时，
以图像坐标系（``y`` 轴向下）计算 head 到 tail 中心点连线与 x 轴正方向的
夹角，角度范围为 ``0`` 到 ``360`` 度。``values`` 按阅读顺序为每个输出
目标保存一个值：

* 开关 - 手柄角度（度）；缺少 head/tail 时为 ``-1``
* 指示灯 - ``-on``/``_on`` 为 ``1``，``-off``/``_off`` 为 ``0``，其他为 ``-1``

head/tail 检测框仅用于计算开关角度，不作为独立目标输出。检测结果的
``objs`` 与 ``values`` 使用相同的阅读顺序，因此 ``objs[i]`` 对应
``values[i]``。

示例：
    python demos/switch_detecter.py
    python demos/switch_detecter.py --source path/to/cabinet.jpg
    python demos/switch_detecter.py --source path/to/cabinet.jpg --show
    python demos/switch_detecter.py --source path/to/video.mp4 --conf 0.4
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import cv2

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO

DEFAULT_WEIGHTS = ROOT / "weights" / "det_switch_light_261118.pt"
DEFAULT_IMGSZ = (768, 1280)  # 推理和导出的 (高, 宽)
DEFAULT_CONF = 0.5
ROW_Y_THRESHOLD_PER_1080P = 50
STATE_ON = 1
STATE_OFF = 0
STATE_UNKNOWN = -1
SWITCH_LABELS = {f"switch{index}" for index in range(1, 7)}
HANDLE_HEAD_LABEL = "switch_handle_head"
HANDLE_TAIL_LABEL = "switch_handle_tail"
HANDLE_INSIDE_MARGIN = 0.05  # 查找手柄中心点时，将开关框向外扩展 5%
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_SUFFIXES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".ts", ".wmv"}


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_int_bbox(values: Iterable[Any]) -> list[int]:
    return [round(float(value)) for value in values]


def _format_confidence_3dp(confidence: Any) -> float:
    try:
        return round(float(confidence), 3)
    except (TypeError, ValueError):
        return 0.0


def _normalize_names_map(names_map: Any) -> dict[int, str]:
    if isinstance(names_map, dict):
        normalized: dict[int, str] = {}
        for key, value in names_map.items():
            cls_id = _as_int(key, -1)
            if cls_id >= 0:
                normalized[cls_id] = str(value)
        return normalized
    if isinstance(names_map, (list, tuple)):
        return {index: str(value) for index, value in enumerate(names_map)}
    return {}


def _state_from_label(label: str) -> tuple[int, str]:
    """解析 YOLO 类别名中编码的指示灯状态。"""
    label_key = label.strip().lower()
    if label_key.endswith(("-on", "_on")):
        return STATE_ON, "on"
    if label_key.endswith(("-off", "_off")):
        return STATE_OFF, "off"
    return STATE_UNKNOWN, "unknown"


def _center_point(xyxy: Iterable[Any]) -> tuple[float, float]:
    """返回 ``[x1, y1, x2, y2]`` 检测框的中心点。"""
    x1, y1, x2, y2 = [float(value) for value in xyxy]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _point_in_box(point: tuple[float, float], xyxy: Iterable[Any], margin: float = 0.0) -> bool:
    """判断点是否位于检测框内，可通过相对边长的外边距扩展检测框。"""
    x1, y1, x2, y2 = [float(value) for value in xyxy]
    pad_x = (x2 - x1) * margin
    pad_y = (y2 - y1) * margin
    return x1 - pad_x <= point[0] <= x2 + pad_x and y1 - pad_y <= point[1] <= y2 + pad_y


def _handle_angle(head_xyxy: Iterable[Any], tail_xyxy: Iterable[Any]) -> float:
    """返回 head 到 tail 中心点连线与 x 轴正方向的夹角（度）。"""
    head_x, head_y = _center_point(head_xyxy)
    tail_x, tail_y = _center_point(tail_xyxy)
    angle = round(math.degrees(math.atan2(tail_y - head_y, tail_x - head_x)), 1) % 360.0
    return 0.0 if angle == 0 else angle


def _sort_reading_order(
    detections: list[dict[str, Any]], row_y_threshold: float
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """按检测框左上角坐标从左到右、从上到下排序。

    先按左上角 ``y`` 值排序。每开始一行时，以剩余检测框中最小的 ``y`` 值
    作为该行的锚点，所有左上角 ``y`` 与锚点差值小于 ``row_y_threshold``
    的检测框都属于该行。对剩余检测框重复该过程，再按左上角 ``x`` 值对
    每一行排序。返回排序后的检测列表，以及输出顺序中每个检测框所在行的
    左上角 ``y`` 值。
    """
    if not detections:
        return [], []
    if len(detections) == 1:
        return list(detections), [[detections[0]["xyxy"][1]]]

    rows: list[dict[str, Any]] = []
    for detection in sorted(detections, key=lambda item: (item["xyxy"][1], item["xyxy"][0])):
        y = detection["xyxy"][1]
        if not rows or y - rows[-1]["anchor_y"] >= row_y_threshold:
            rows.append({"anchor_y": y, "detections": [detection]})
        else:
            rows[-1]["detections"].append(detection)

    ordered_rows = [sorted(row["detections"], key=lambda item: (item["xyxy"][0], item["xyxy"][1])) for row in rows]
    ordered = [detection for row in ordered_rows for detection in row]
    row_y_values = [[detection["xyxy"][1] for detection in row] for row in ordered_rows]
    return ordered, row_y_values


class SwitchDetecter:
    """基于 YOLO 的开关 / 指示灯检测器。

    公开结果与巡检流水线检测器约定保持一致，包含 ``cls_id``、``xywh``、
    ``xyxy``、``objs``、``values``、``inspection_type``、``error_msg``
    和 ``instrument_readdata``。``values`` 与 ``objs`` 均按阅读顺序排序。
    """

    def __init__(
        self,
        det_switch_config: dict[str, Any] | None = None,
        *,
        env_var: str = "RD_AI_DET_SWITCH_WEIGHTS",
        role: str = "Switch detection YOLO weight",
    ) -> None:
        config = det_switch_config or {}
        raw_labels = config.get("labels", [])
        self.labels = [str(label) for label in raw_labels] if isinstance(raw_labels, (list, tuple)) else []
        self.confidence_threshold = _as_float(config.get("confidence_threshold"), DEFAULT_CONF)
        raw_imgsz = config.get("imgsz", DEFAULT_IMGSZ)
        if raw_imgsz is None:
            self.imgsz = list(DEFAULT_IMGSZ)
        elif isinstance(raw_imgsz, (int, float)):
            self.imgsz = _as_int(raw_imgsz, DEFAULT_IMGSZ[0])
        else:
            self.imgsz = list(raw_imgsz)
        self.min_obj_size = max(0, _as_int(config.get("min_obj_size"), 0))
        self.model = None
        self._load_error = ""

        weight_file_name = str(config.get("weight_file_name") or os.environ.get(env_var, "") or DEFAULT_WEIGHTS).strip()
        try:
            weight_path = self._resolve_weights(weight_file_name)
            self.model = YOLO(str(weight_path))
        except Exception as exc:  # noqa: BLE001 - 将模型/路径加载失败记录为加载错误
            self._load_error = f"{role} could not be loaded: {exc}"
            self.model = None

    @staticmethod
    def _resolve_weights(weight_file_name: str) -> Path:
        path = Path(weight_file_name).expanduser()
        if path.is_absolute():
            if path.is_file():
                return path
            raise FileNotFoundError(f"weight file not found: {path}")

        candidates = [Path.cwd() / path, ROOT / path, FILE.parent / path]
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        tried = ", ".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(f"weight file not found: {weight_file_name} (tried: {tried})")

    @staticmethod
    def _empty_result(item: dict[str, Any], item_type: str | None, error_msg: str) -> dict[str, Any]:
        return {
            "cls_id": -1,
            "xywh": [0, 0, 0, 0],
            "xyxy": [0, 0, 0, 0],
            "objs": [{"confidence": 0.0, "bbox": [0, 0, 0, 0], "label": item_type}],
            "inspection_type": item.get("inspection_type", None),
            "error_msg": error_msg,
            "values": [],
            "row_y_values": [],
            "instrument_readdata": None,
            "is_capture_only": False,
        }

    def _label_name(self, names_map: dict[int, str], cls_id: int, item_type: str | None) -> str:
        label = names_map.get(cls_id)
        if label:
            return label
        if 0 <= cls_id < len(self.labels):
            return self.labels[cls_id]
        return item_type or "switch"

    @staticmethod
    def _image_height(det_result: Any, image: Any) -> float:
        shape = getattr(getattr(det_result, "orig_img", None), "shape", None)
        if shape is None:
            shape = getattr(image, "shape", None)
        return float(shape[0]) if shape is not None and len(shape) >= 1 else 1080.0

    @staticmethod
    def _find_handle(switch: dict[str, Any], handles: list[dict[str, Any]]) -> dict[str, Any] | None:
        """返回中心点位于开关框内、置信度最高的手柄检测框。"""
        candidates = [
            handle
            for handle in handles
            if _point_in_box(handle["center"], switch["xyxy"], HANDLE_INSIDE_MARGIN)
        ]
        return max(candidates, key=lambda handle: handle["confidence"], default=None)

    def detect(self, image: Any, item: dict[str, Any] | None = None, item_type: str | None = None) -> dict[str, Any]:
        """检测开关 / 指示灯，并按阅读顺序返回状态和开关角度。"""
        item = item if isinstance(item, dict) else {}
        item_result = self._empty_result(item, item_type, "")
        if self.model is None:
            item_result.update(
                {
                    "is_capture_only": True,
                    "error_msg": f"Switch detection model not loaded: {self._load_error}",
                }
            )
            return item_result

        try:
            results = self.model.predict(
                source=image,
                conf=self.confidence_threshold,
                imgsz=self.imgsz,
                verbose=False,
            )
        except Exception as exc:  # noqa: BLE001 - 在结果中返回推理失败信息
            item_result.update(
                {
                    "is_capture_only": True,
                    "error_msg": f"Switch detection failed: {exc}",
                }
            )
            return item_result

        if not results:
            return self._empty_result(item, item_type, "No switch detected.")

        det_result = results[0]
        boxes = getattr(det_result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return self._empty_result(item, item_type, "No switch detected.")

        names_map = _normalize_names_map(getattr(self.model, "names", None) or getattr(det_result, "names", None))

        detections: list[dict[str, Any]] = []
        for index in range(len(boxes)):
            box = boxes[index]
            try:
                cls_id = int(box.cls.item())
                confidence = _format_confidence_3dp(box.conf.item())
                # Ultralytics 的 xywh 为 (中心 x, 中心 y, 宽, 高)。结果约定使用
                # (左上角 x, 左上角 y, 宽, 高)，因此根据 xyxy 计算 xywh。
                xyxy = _as_int_bbox(box.xyxy.tolist()[0])
                xywh = [xyxy[0], xyxy[1], xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]]
            except (AttributeError, IndexError, TypeError, ValueError):
                continue

            label_name = self._label_name(names_map, cls_id, item_type)
            state, state_name = _state_from_label(label_name)
            detections.append(
                {
                    "cls_id": cls_id,
                    "confidence": confidence,
                    "xywh": xywh,
                    "xyxy": xyxy,
                    "center": _center_point(xyxy),
                    "label": label_name,
                    "state": state,
                    "state_name": state_name,
                }
            )

        handle_heads = [detection for detection in detections if detection["label"] == HANDLE_HEAD_LABEL]
        handle_tails = [detection for detection in detections if detection["label"] == HANDLE_TAIL_LABEL]
        skipped_by_size = 0
        reportable: list[dict[str, Any]] = []
        for detection in detections:
            # head/tail 检测框会被其所属开关使用，不会单独输出，
            # 因此 min_obj_size 不能将它们过滤掉。
            if detection["label"] in (HANDLE_HEAD_LABEL, HANDLE_TAIL_LABEL):
                continue
            if self.min_obj_size > 0 and (
                detection["xywh"][2] < self.min_obj_size or detection["xywh"][3] < self.min_obj_size
            ):
                skipped_by_size += 1
                continue
            reportable.append(detection)

        for detection in reportable:
            if detection["label"] not in SWITCH_LABELS:
                continue
            head = self._find_handle(detection, handle_heads)
            tail = self._find_handle(detection, handle_tails)
            angle = _handle_angle(head["xyxy"], tail["xyxy"]) if head is not None and tail is not None else None
            detection.update(
                {
                    "angle": angle,
                    "state": angle if angle is not None else STATE_UNKNOWN,
                    "state_name": f"{angle:.1f}deg" if angle is not None else "unknown",
                    "head_center": list(head["center"]) if head is not None else None,
                    "tail_center": list(tail["center"]) if tail is not None else None,
                }
            )

        if not reportable:
            if skipped_by_size > 0:
                error_msg = f"No switch detected: all candidates below min_obj_size={self.min_obj_size}px."
            else:
                error_msg = "No switch detected."
            return self._empty_result(item, item_type, error_msg)

        # 将 1080p 下 50 像素的行高阈值按当前图像高度缩放。
        row_y_threshold = self._image_height(det_result, image) * ROW_Y_THRESHOLD_PER_1080P / 1080.0
        detections, row_y_values = _sort_reading_order(reportable, row_y_threshold)
        # values 和 objs 都基于同一个已排序的检测列表构建，
        # 因此 values[i] 与 objs[i] 始终对应同一个检测框。
        values = [detection["state"] for detection in detections]
        objs = []
        for detection in detections:
            obj = {
                "confidence": detection["confidence"],
                "bbox": detection["xywh"],
                "label": detection["label"],
                "state": detection["state_name"],
            }
            if detection["label"] in SWITCH_LABELS:
                obj.update(
                    {
                        "angle": detection["angle"],
                        "head_center": detection["head_center"],
                        "tail_center": detection["tail_center"],
                    }
                )
            objs.append(obj)

        # 结果描述整个输出区域的包围框，因此 bbox 是所有输出目标的并集，
        # 而 objs 保留每个目标各自的检测框。
        xyxy = [
            min(detection["xyxy"][0] for detection in detections),
            min(detection["xyxy"][1] for detection in detections),
            max(detection["xyxy"][2] for detection in detections),
            max(detection["xyxy"][3] for detection in detections),
        ]
        xywh = [xyxy[0], xyxy[1], xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]]

        return {
            "cls_id": -1,
            "xywh": xywh,
            "xyxy": xyxy,
            "instrument_readdata": None,
            "values": values,
            "row_y_values": row_y_values,
            "objs": objs,
            "inspection_type": item.get("inspection_type", None),
            "error_msg": "",
        }

    def det_switch(
        self, image: Any, item: dict[str, Any] | None = None, item_type: str | None = None
    ) -> dict[str, Any]:
        """与 ``SmokingDetecter`` 命名习惯保持一致的别名方法。"""
        return self.detect(image, item, item_type)


def _print_result(source: str, result: dict[str, Any]) -> None:
    print(f"{source}: values={result['values']}")
    if result.get("error_msg"):
        print(f"  error: {result['error_msg']}")
    for index, obj in enumerate(result.get("objs", []), start=1):
        bbox = obj.get("bbox", [0, 0, 0, 0])
        if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
            continue
        print(
            f"  {index:>2}. {obj.get('label', ''):<16} "
            f"state={obj.get('state', 'unknown'):<7} "
            f"bbox={bbox} conf={obj.get('confidence', 0.0):.3f}"
        )


def _print_row_y_values(result: dict[str, Any]) -> None:
    for index, y_values in enumerate(result.get("row_y_values", []), start=1):
        print(f"  row {index} box y values (x order): {y_values}")


def _state_color(state: int) -> tuple[int, int, int]:
    if state == STATE_ON:
        return 0, 200, 0
    if state == STATE_OFF:
        return 0, 0, 255
    return 0, 215, 255


def _object_color(obj: dict[str, Any], state: Any) -> tuple[int, int, int]:
    if obj.get("label") in SWITCH_LABELS:
        return (0, 165, 255) if state != STATE_UNKNOWN else (0, 215, 255)
    return _state_color(state)


def _draw_result(image: Any, result: dict[str, Any]) -> Any:
    vis_image = image.copy()
    values = result.get("values", [])
    objs = result.get("objs", [])
    height, width = vis_image.shape[:2]
    scale = max(0.4, min(1.0, min(height, width) / 1500.0))
    thickness = max(1, round(scale * 2))

    for index, obj in enumerate(objs):
        bbox = obj.get("bbox", [0, 0, 0, 0])
        if len(bbox) != 4:
            continue
        x, y, box_width, box_height = [int(value) for value in bbox]
        if box_width <= 0 or box_height <= 0:
            continue

        state = values[index] if index < len(values) else STATE_UNKNOWN
        color = _object_color(obj, state)
        cv2.rectangle(vis_image, (x, y), (x + box_width, y + box_height), color, thickness)

        # 绘制用于定义开关角度的 head 到 tail 连线。
        head_center = obj.get("head_center")
        tail_center = obj.get("tail_center")
        if head_center and tail_center:
            head_point = tuple(int(round(value)) for value in head_center)
            tail_point = tuple(int(round(value)) for value in tail_center)
            cv2.line(vis_image, head_point, tail_point, color, thickness)
            radius = max(3, thickness * 2)
            cv2.circle(vis_image, head_point, radius, (0, 255, 0), -1)
            cv2.circle(vis_image, tail_point, radius, (0, 0, 255), -1)

        # 图像上只绘制阅读顺序编号；完整类别和状态打印到控制台，
        # 避免密集的开关区域显示过于杂乱。
        tag = str(index + 1)
        (tag_width, tag_height), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        tag_y = max(y, tag_height + baseline + 2)
        cv2.rectangle(
            vis_image,
            (x, tag_y - tag_height - baseline - 2),
            (x + tag_width + 6, tag_y + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            vis_image,
            tag,
            (x + 3, tag_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    # 将 values 列表作为横幅显示，并按图像宽度换行。
    if values:
        chunk_size = 12
        chunks = [values[index : index + chunk_size] for index in range(0, len(values), chunk_size)]
        line_height = round(scale * 32)
        banner_height = line_height * len(chunks) + 10
        cv2.rectangle(vis_image, (0, 0), (width, banner_height), (0, 0, 0), -1)
        for row, chunk in enumerate(chunks):
            prefix = "values=" if row == 0 else "       "
            cv2.putText(
                vis_image,
                f"{prefix}{chunk}",
                (10, 8 + line_height * (row + 1)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (0, 255, 255),
                thickness,
                cv2.LINE_AA,
            )
    return vis_image


def _collect_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_SUFFIXES else []
    return sorted(file for file in path.rglob("*") if file.is_file() and file.suffix.lower() in IMAGE_SUFFIXES)


def _process_image(path: Path, detector: SwitchDetecter, save_dir: Path, show: bool) -> dict[str, Any] | None:
    image = cv2.imread(str(path))
    if image is None:
        print(f"failed to read image: {path}", file=sys.stderr)
        return None

    result = detector.detect(image, {"inspection_type": "switch_state"}, "switch")
    _print_result(str(path), result)

    vis_image = _draw_result(image, result)
    output_path = save_dir / f"{path.stem}_switch{path.suffix.lower()}"
    if not cv2.imwrite(str(output_path), vis_image):
        print(f"failed to save result: {output_path}", file=sys.stderr)
    else:
        print(f"  saved: {output_path}")

    if show:
        cv2.imshow("SwitchDetecter", vis_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return result


def _process_stream(source: str, detector: SwitchDetecter, save_dir: Path, show: bool) -> None:
    capture_source: Any = int(source) if source.isdigit() else source
    capture = cv2.VideoCapture(capture_source)
    if not capture.isOpened():
        print(f"failed to open source: {source}", file=sys.stderr)
        if str(source).isdigit():
            print(
                "No camera was found at that index. Use --source /path/to/image_or_video instead.",
                file=sys.stderr,
            )
        return

    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 25.0
    output_name = "webcam_switch.mp4" if source.isdigit() else f"{Path(source).stem}_switch.mp4"
    output_path = save_dir / output_name
    writer: cv2.VideoWriter | None = None
    last_values: list[Any] | None = None

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            result = detector.detect(frame, {"inspection_type": "switch_state"}, "switch")
            if result["values"] != last_values:
                last_values = result["values"]
                _print_result(source, result)
                _print_row_y_values(result)

            vis_image = _draw_result(frame, result)
            if writer is None:
                height, width = vis_image.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
                if not writer.isOpened():
                    print(f"failed to create video: {output_path}", file=sys.stderr)
                    writer = None
            if writer is not None:
                writer.write(vis_image)

            if show:
                cv2.imshow("SwitchDetecter", vis_image)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
            print(f"  saved: {output_path}")
        if show:
            cv2.destroyAllWindows()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Switch / indicator-light state detector demo.")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="path to the switch detection weights")
    parser.add_argument(
        "--source",
        default=None,
        help="image, directory, video, stream URL, or camera index; defaults to DEFAULT_SOURCE in main()",
    )
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="confidence threshold")
    parser.add_argument(
        "--imgsz",
        type=int,
        nargs=2,
        default=list(DEFAULT_IMGSZ),
        metavar=("H", "W"),
        help="inference size as height width (default: 768 1280)",
    )
    parser.add_argument("--min-obj-size", type=int, default=0, help="drop boxes smaller than this size in pixels")
    parser.add_argument("--save-dir", default=str(ROOT / "runs" / "switch_demo"), help="output directory")
    parser.add_argument("--show", action="store_true", help="display results in a window")
    return parser.parse_args()


def main() -> int:
    # 未传入 --source 时使用的默认测试图片，按需修改此路径。
    DEFAULT_SOURCE = "test_images/switch_test1.jpg"

    args = _parse_args()
    detector = SwitchDetecter(
        {
            "weight_file_name": args.weights,
            "confidence_threshold": args.conf,
            "imgsz": args.imgsz,
            "min_obj_size": args.min_obj_size,
        }
    )
    if detector.model is None:
        print(detector._load_error, file=sys.stderr)
        return 1

    save_dir = Path(args.save_dir).expanduser()
    save_dir.mkdir(parents=True, exist_ok=True)
    source = str(args.source if args.source is not None else DEFAULT_SOURCE)

    if source.isdigit():
        _process_stream(source, detector, save_dir, args.show)
        return 0

    source_path = Path(source).expanduser()
    if source_path.is_file() and source_path.suffix.lower() in IMAGE_SUFFIXES:
        result = _process_image(source_path, detector, save_dir, args.show)
        if result is not None:
            _print_row_y_values(result)
    elif source_path.is_file() and source_path.suffix.lower() in VIDEO_SUFFIXES:
        _process_stream(source, detector, save_dir, args.show)
    elif source_path.is_dir():
        images = _collect_images(source_path)
        if not images:
            print(f"no images found in: {source_path}", file=sys.stderr)
            return 1
        for image_path in images:
            result = _process_image(image_path, detector, save_dir, args.show)
            if result is not None:
                _print_row_y_values(result)
    else:
        # 交由 OpenCV 处理 RTSP/RTMP/HTTP 流以及其他视频源。
        _process_stream(source, detector, save_dir, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
