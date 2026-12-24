from __future__ import annotations

from pathlib import Path

import cv2
from ultralytics import YOLO


# =========================
# Config (edit as needed)
# =========================
MODEL_PATH = "weights/det_instrument_20261013.pt"
IMAGE_PATH = "/data/清洗cache/cache/2026-12-24/upload_frames/2026_12_24_16_36_30_debug_upload_frame.jpg"
# None means auto: save next to IMAGE_PATH as <name>_pred.jpg
OUTPUT_IMAGE_PATH = None
CONF = 0.2
IOU = 0.5
IMGSZ = [384, 640]  # [height, width]
DEVICE = None
SHOW = True


class YoloImagePredictor:
	"""Single-image inference utility that draws and saves detection boxes."""

	def __init__(self, model_path: str | Path = "det_switch_light_261208.pt") -> None:
		self.model_path = Path(model_path)
		if not self.model_path.exists():
			raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
		self.model = YOLO(str(self.model_path))

	def predict_image(
		self,
		image_path: str | Path,
		output_path: str | Path | None = None,
		conf: float = 0.25,
		iou: float = 0.45,
		imgsz: list[int] = [768, 1280],
		device: str | None = None,
		show: bool = True,
	) -> Path:
		image_file = Path(image_path)
		if not image_file.exists() or not image_file.is_file():
			raise FileNotFoundError(f"图片文件不存在: {image_file}")

		results = self.model.predict(
			source=str(image_file),
			conf=conf,
			iou=iou,
			imgsz=imgsz,
			device=device,
			verbose=False,
		)
		result = results[0]
		annotated_image = result.plot(conf=True, labels=True, boxes=True)

		save_path = Path(output_path) if output_path else image_file.with_name(f"{image_file.stem}_pred.jpg")
		save_path.parent.mkdir(parents=True, exist_ok=True)
		cv2.imwrite(str(save_path), annotated_image)

		boxes = 0 if result.boxes is None else len(result.boxes)
		print(f"检测框数量: {boxes}")
		if boxes:
			names = self.model.names
			for cls_id, score, box in zip(
				result.boxes.cls.tolist(),
				result.boxes.conf.tolist(),
				result.boxes.xyxy.tolist(),
			):
				name = names.get(int(cls_id), str(int(cls_id))) if isinstance(names, dict) else names[int(cls_id)]
				x1, y1, x2, y2 = box
				print(f"  {name} conf={score:.4f} box=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")
		print(f"结果图片已保存: {save_path}")

		if show:
			try:
				cv2.imshow("YOLO Inference", annotated_image)
				print("按任意键关闭窗口...")
				cv2.waitKey(0)
				cv2.destroyAllWindows()
			except cv2.error:
				print("当前环境无法显示窗口，请直接查看保存的结果图片。")

		return save_path


def main() -> None:
	predictor = YoloImagePredictor(model_path=MODEL_PATH)
	predictor.predict_image(
		image_path=IMAGE_PATH,
		output_path=OUTPUT_IMAGE_PATH,
		conf=CONF,
		iou=IOU,
		imgsz=IMGSZ,
		device=DEVICE,
		show=SHOW,
	)


if __name__ == "__main__":
	main()
