import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO


if __name__ == "__main__":
    model = YOLO("runs/detect/trainG1p2p3/weights/best.pt")
    # model = YOLO('runs/detect/traindaynight-rgb/weights/best.pt')

    # macOS/Apple Silicon 下优先使用 mps，其次 CUDA，再次 CPU
    try:
        import torch

        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "0"
        else:
            device = "cpu"
    except Exception:
        device = "cpu"

    model.val(
        data="data_VTUAV.yaml",
        imgsz=512,
        batch=8,
        split="val",
        workers=8,
        device=device,
    )


# import warnings
# warnings.filterwarnings('ignore')
# from ultralytics import YOLO
#
# if __name__ == '__main__':
#     model = YOLO(r'runs/detect/train_iou/weights/best.pt')
#     model.val(
#         data='data_night.yaml',
#         imgsz=512,
#         batch=8,
#         split='val',
#         workers=8,
#         device='0',
#
#         conf=0.001,      # 建议低一点，吐出更多框，便于后续分析
#         iou=0.6,
#         plots=True,
#
#         save_txt=True,   # 导出预测到 txt
#         save_conf=True,  # txt 里带置信度
#         save_json=True, # 同时导出 COCO json，后面做分析更方便
#     )

