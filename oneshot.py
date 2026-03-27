import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from nets.hrnet import HRnet
from utils.dataloader import SegmentationDataset, seg_dataset_collate
from utils.utils import get_lr_scheduler, set_optimizer_lr
from utils.utils_fit import fit_one_epoch
from torch import optim


# ----------------------------------------------------
# 计算分割指标
# ----------------------------------------------------
def compute_segmentation_metrics(y_pred, y_true, num_classes):
    """输入为 numpy 格式的预测与标签"""
    y_pred = y_pred.flatten()
    y_true = y_true.flatten()

    acc = np.mean(y_pred == y_true)

    metrics = {}
    metrics["Acc"] = acc

    precisions, recalls, f1s, ious = [], [], [], []

    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        tn = np.sum((y_pred != c) & (y_true != c))

        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        iou = tp / (tp + fp + fn + 1e-6)

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        ious.append(iou)

    metrics["Precision"] = np.mean(precisions)
    metrics["Recall"] = np.mean(recalls)
    metrics["F1-score"] = np.mean(f1s)
    metrics["IoU"] = np.mean(ious)

    return metrics


# ----------------------------------------------------
# One-shot Fine-tuning 主程序
# ----------------------------------------------------
if __name__ == "__main__":
    oneshot_mode = True
    pretrained_path = r'/root/project/HRNet-Contrast/logs/huapo_weitiao1/contrast/set1/best_epoch_weights.pth'
    oneshot_data_path = r'/root/project/HRNet-Contrast/one_shot_set'
    save_dir = r'/root/project/HRNet-Contrast/logs/huapo_oneshot_metrics/'

    num_classes = 2      # ⚠️ 修改为你自己的类别数
    backbone = 'hrnetv2_w48'
    batch_size = 1
    Init_lr = 1e-4
    Min_lr = 1e-5
    UnFreeze_Epoch = 15

    os.makedirs(save_dir, exist_ok=True)

    # -------------------------------
    # 1. 加载模型与权重
    # -------------------------------
    model = HRnet(num_classes=num_classes, backbone=backbone, pretrained=False)
    model.load_state_dict(torch.load(pretrained_path, map_location='cpu'))
    print(f"✅ 已加载预训练模型权重：{pretrained_path}")

    # -------------------------------
    # 2. 冻结 backbone，仅训练 head
    # -------------------------------
    print("🔒 冻结 HRNet 主干，仅微调输出头部分参数")
    for name, param in model.named_parameters():
        if "last_layer" not in name and "ocr" not in name:
            param.requires_grad = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # -------------------------------
    # 3. 加载 One-shot 数据
    # -------------------------------
    with open(os.path.join(oneshot_data_path, "ImageSets/Segmentation/train.txt"), "r") as f:
        train_lines = f.readlines()
    with open(os.path.join(oneshot_data_path, "ImageSets/Segmentation/val.txt"), "r") as f:
        val_lines = f.readlines()

    train_dataset = SegmentationDataset(train_lines, (512, 512), num_classes, True, VOCdevkit_path=oneshot_data_path)
    val_dataset = SegmentationDataset(val_lines, (512, 512), num_classes, False, VOCdevkit_path=oneshot_data_path)

    gen = DataLoader(train_dataset, batch_size=batch_size, num_workers=0, pin_memory=True,
                     drop_last=True, collate_fn=seg_dataset_collate)
    gen_val = DataLoader(val_dataset, batch_size=batch_size, num_workers=0, pin_memory=True,
                         drop_last=True, collate_fn=seg_dataset_collate)

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=Init_lr)
    lr_scheduler_func = get_lr_scheduler("cos", Init_lr, Min_lr, UnFreeze_Epoch)

    # -------------------------------
    # 4. One-shot 微调训练
    # -------------------------------
    print("🚀 开始 One-shot Fine-tuning ...")
    for epoch in range(UnFreeze_Epoch):
        set_optimizer_lr(optimizer, lr_scheduler_func, epoch)
        fit_one_epoch(model, model, optimizer, epoch, gen, gen_val, UnFreeze_Epoch, num_classes, device, save_dir)

        # -------------------------------
        # 🔍 每个 Epoch 后计算指标
        # -------------------------------
        model.eval()
        preds_all, labels_all = [], []

        with torch.no_grad():
            for imgs, pngs, _ in tqdm(gen_val, desc=f"[Eval Epoch {epoch+1}]"):
                imgs = imgs.to(device)
                pngs = pngs.cpu().numpy()
                preds = model(imgs)
                preds = torch.argmax(preds, dim=1).cpu().numpy()

                preds_all.append(preds)
                labels_all.append(pngs)

        preds_all = np.concatenate(preds_all, axis=0)
        labels_all = np.concatenate(labels_all, axis=0)

        metrics = compute_segmentation_metrics(preds_all, labels_all, num_classes)
        print(f"\n📊 [Epoch {epoch+1}/{UnFreeze_Epoch}] Metrics:")
        print(f"    Acc      : {metrics['Acc']:.4f}")
        print(f"    Precision: {metrics['Precision']:.4f}")
        print(f"    Recall   : {metrics['Recall']:.4f}")
        print(f"    F1-score : {metrics['F1-score']:.4f}")
        print(f"    IoU      : {metrics['IoU']:.4f}\n")

    print("🎯 One-shot Fine-tuning 完成！")
