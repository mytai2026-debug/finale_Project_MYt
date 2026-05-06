from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')


model = YOLO(r"runs/detect/train/weights/best.pt")
model.predict(source=r"datasets/images/val2", # 测试图像，指定可见光图像，会自动读取红外图像
              save=True,
              hide_labels=True,   # 不显示类别
              hide_conf=True      # 不显示置信度
              )


#
# import cv2
# import os
# import glob
# import torch
# import numpy as np
# from ultralytics import YOLO
# from ultralytics.utils.metrics import box_iou
#
# # --- 1. 路径配置 ---
# MODEL_PATH = r"runs/detect/train_G1_p3/weights/best.pt"
# VIS_DIR = r"datasets/images/val2"  # 可见光文件夹
# IR_DIR = r"datasets/image/val2"  # 红外文件夹
# LABEL_DIR = r"datasets/labels/val2"  # 标签文件夹
# SAVE_DIR = r"runs/detect/predict4"
#
# # --- 2. 样式配置 ---
# LINE_THICKNESS = 1  # <--- 已修改：设置为1，适合小目标检测
# IOU_THRESHOLD = 0.45
#
# os.makedirs(SAVE_DIR, exist_ok=True)
#
# # 颜色 (BGR格式)
# COLOR_TP = (0, 255, 0)  # 绿色：正确 (True Positive)
# COLOR_FN = (0, 0, 255)  # 红色：漏检 (False Negative)
# COLOR_FP = (255, 0, 0)  # 蓝色：错检 (False Positive)
#
# # 加载模型
# model = YOLO(MODEL_PATH)
#
# # 获取所有图像
# img_files = glob.glob(os.path.join(VIS_DIR, "*.jpg"))
#
# for vis_path in img_files:
#     img_name = os.path.basename(vis_path)
#     ir_path = os.path.join(IR_DIR, img_name)
#
#     # 3. 模型预测
#     results = model.predict(source=vis_path, conf=0.25, save=False)[0]
#     pred_boxes = results.boxes.xyxy
#
#     # 4. 读取底图
#     img_vis = cv2.imread(vis_path)
#     img_ir = cv2.imread(ir_path)
#     if img_ir is None:
#         print(f"跳过：找不到红外图 {ir_path}")
#         continue
#
#     # 5. 加载标签并处理设备冲突
#     label_path = os.path.join(LABEL_DIR, img_name.replace(".jpg", ".txt"))
#     img_h, img_w = results.orig_shape
#     gt_list = []
#     if os.path.exists(label_path):
#         with open(label_path, 'r') as f:
#             for line in f.readlines():
#                 parts = line.split()
#                 if len(parts) < 5: continue
#                 cls, x, y, w, h = map(float, parts)
#                 x1, y1 = (x - w / 2) * img_w, (y - h / 2) * img_h
#                 x2, y2 = (x + w / 2) * img_w, (y + h / 2) * img_h
#                 gt_list.append([x1, y1, x2, y2])
#
#     gt_tensor = torch.tensor(gt_list).to(pred_boxes.device) if gt_list else torch.empty((0, 4)).to(pred_boxes.device)
#
#     # 6. 计算 TP/FP/FN 逻辑
#     tp_idx, fp_idx, fn_idx = [], [], []
#     matched_gt = set()
#     if len(pred_boxes) > 0 and len(gt_tensor) > 0:
#         iou_matrix = box_iou(pred_boxes, gt_tensor)
#         for i in range(len(pred_boxes)):
#             max_iou, max_gt_idx = torch.max(iou_matrix[i], dim=0)
#             if max_iou >= IOU_THRESHOLD:
#                 tp_idx.append(i)
#                 matched_gt.add(int(max_gt_idx))
#             else:
#                 fp_idx.append(i)
#         fn_idx = [i for i in range(len(gt_tensor)) if i not in matched_gt]
#     elif len(pred_boxes) > 0:
#         fp_idx = list(range(len(pred_boxes)))
#     else:
#         fn_idx = list(range(len(gt_tensor)))
#
#
#     # 7. 绘图函数
#     def draw_on_image(img):
#         for i in tp_idx:
#             b = pred_boxes[i].cpu().numpy().astype(int)
#             cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), COLOR_TP, LINE_THICKNESS)
#         for i in fp_idx:
#             b = pred_boxes[i].cpu().numpy().astype(int)
#             cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), COLOR_FP, LINE_THICKNESS)
#         for i in fn_idx:
#             b = gt_tensor[i].cpu().numpy().astype(int)
#             cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), COLOR_FN, LINE_THICKNESS)
#
#
#     draw_on_image(img_vis)
#     draw_on_image(img_ir)
#
#     # 8. 自动拼接 (左边可见光，右边红外)
#     combined = np.hstack((img_vis, img_ir))
#
#     # 可以在图上加个简单的标题标识模态
#     cv2.putText(combined, "Visible", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
#     cv2.putText(combined, "Infrared", (img_vis.shape[1] + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
#
#     # 9. 保存最终结果
#     save_path = os.path.join(SAVE_DIR, "combined_" + img_name)
#     cv2.imwrite(save_path, combined)
#     print(f"已生成精简线条拼接图: {save_path}")

import cv2
import os
import glob
import torch
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou
#
# # --- 1. 路径配置 ---
# MODEL_PATH = r"runs/detect/train_GateCAT(v1)/weights/best.pt"
# VIS_DIR = r"datasets/images/val2"  # 可见光原图目录
# IR_DIR = r"datasets/image/val2"  # 红外原图目录
# LABEL_DIR = r"datasets/labels/val2"  # YOLO格式标签目录 (.txt)
# SAVE_DIR = r"runs/detect/predict7"
#
# # --- 2. 样式与阈值配置 ---
# LINE_THICKNESS = 1  # 极细线条，适合论文展示小目标
# IOU_THRESHOLD = 0.45
#
# os.makedirs(SAVE_DIR, exist_ok=True)
#
# # 颜色定义 (BGR格式)
# COLOR_TP = (0, 255, 0)  # 绿色：正确检测 (True Positive)
# COLOR_FN = (0, 0, 255)  # 红色：漏检 (False Negative)
# COLOR_FP = (255, 0, 0)  # 蓝色：错检 (False Positive)
#
# # 加载模型
# model = YOLO(MODEL_PATH)
#
# # 获取所有可见光图像
# img_files = glob.glob(os.path.join(VIS_DIR, "*.jpg"))
#
# for vis_path in img_files:
#     img_name = os.path.basename(vis_path)
#     ir_path = os.path.join(IR_DIR, img_name)
#
#     # 3. 模型预测 (仅基于输入模态获取结果)
#     results = model.predict(source=vis_path, conf=0.25, save=False)[0]
#     pred_boxes = results.boxes.xyxy  # Tensor
#
#     # 4. 加载两张原底图
#     img_vis = cv2.imread(vis_path)
#     img_ir = cv2.imread(ir_path)
#
#     if img_ir is None:
#         print(f"跳过：在 {IR_DIR} 中找不到对应的红外图 {img_name}")
#         continue
#
#     # 5. 加载 Ground Truth 标签
#     label_path = os.path.join(LABEL_DIR, img_name.replace(".jpg", ".txt"))
#     img_h, img_w = results.orig_shape
#     gt_list = []
#     if os.path.exists(label_path):
#         with open(label_path, 'r') as f:
#             for line in f.readlines():
#                 parts = line.split()
#                 if len(parts) < 5: continue
#                 cls, x, y, w, h = map(float, parts)
#                 # 归一化坐标转像素坐标
#                 x1, y1 = (x - w / 2) * img_w, (y - h / 2) * img_h
#                 x2, y2 = (x + w / 2) * img_w, (y + h / 2) * img_h
#                 gt_list.append([x1, y1, x2, y2])
#
#     # 对齐设备 (CUDA/CPU)
#     gt_tensor = torch.tensor(gt_list).to(pred_boxes.device) if gt_list else torch.empty((0, 4)).to(pred_boxes.device)
#
#     # 6. 计算判定逻辑 (TP/FP/FN)
#     tp_idx, fp_idx, fn_idx = [], [], []
#     matched_gt = set()
#
#     if len(pred_boxes) > 0 and len(gt_tensor) > 0:
#         iou_matrix = box_iou(pred_boxes, gt_tensor)
#         for i in range(len(pred_boxes)):
#             max_iou, max_gt_idx = torch.max(iou_matrix[i], dim=0)
#             if max_iou >= IOU_THRESHOLD:
#                 tp_idx.append(i)
#                 matched_gt.add(int(max_gt_idx))
#             else:
#                 fp_idx.append(i)
#         fn_idx = [i for i in range(len(gt_tensor)) if i not in matched_gt]
#     elif len(pred_boxes) > 0:
#         fp_idx = list(range(len(pred_boxes)))
#     else:
#         fn_idx = list(range(len(gt_tensor)))
#
#
#     # 7. 定义同步绘图逻辑 (不带文字)
#     def draw_pure_boxes(img):
#         # 正确(绿)
#         for i in tp_idx:
#             b = pred_boxes[i].cpu().numpy().astype(int)
#             cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), COLOR_TP, LINE_THICKNESS)
#         # 错检(蓝)
#         for i in fp_idx:
#             b = pred_boxes[i].cpu().numpy().astype(int)
#             cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), COLOR_FP, LINE_THICKNESS)
#         # 漏检(红)
#         for i in fn_idx:
#             b = gt_tensor[i].cpu().numpy().astype(int)
#             cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), COLOR_FN, LINE_THICKNESS)
#
#
#     draw_pure_boxes(img_vis)
#     draw_pure_boxes(img_ir)
#
#     # 8. 分开保存
#     cv2.imwrite(os.path.join(SAVE_DIR, "vis_" + img_name), img_vis)
#     cv2.imwrite(os.path.join(SAVE_DIR, "ir_" + img_name), img_ir)
#
#     print(f"已保存无文字彩色框结果: {img_name}")