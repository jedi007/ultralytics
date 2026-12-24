# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent  # 脚本所在目录（train_job/）


if __name__ == '__main__':
    # 加载已训练的烟火权重，在其基础上微调
    model = YOLO(str(ROOT.parent / "weights/det_smog_fire_261214_s1280.pt"))

    model.train(
        data=str(ROOT / "yaml_confs/data_det_smoke_fire_finetune_20261224.yaml"),
        epochs=30,
        batch=8,
        imgsz=1280,
        lr0=0.00001,            # 微调使用较小学习率，避免破坏原有权重
        warmup_epochs=0,        # 微调关闭 warmup，避免 bias 被过大学习率更新
        warmup_bias_lr=0.00001,
        cfg=str(ROOT / "yaml_confs/hyp_det_smoke_fire.yaml"),
        workers=4,
        device=0,
        project=str(ROOT / "runs"),
        name="smoke_fire_finetune_20261224_aug",
        exist_ok=False,
    )

    metrics = model.val(  # 在验证集上评估微调后的模型
        data=str(ROOT / "yaml_confs/data_det_smoke_fire_finetune_20261224.yaml"),
        project=str(ROOT / "runs"),
        name="smoke_fire_finetune_20261224_val",
        exist_ok=True,
    )

    model.export(format="onnx", device=0, imgsz=(768, 1280), dynamic=True, simplify=True)
