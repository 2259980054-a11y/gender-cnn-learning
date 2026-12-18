import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers import AutoModel


# ============================================================
# 1. 定义微调模型：SigLIP2 视觉编码器 + 二分类头
# ============================================================
class SigLIP2GenderClassifier(nn.Module):
    def __init__(self, model_dir=r"./model", num_classes=2):
        super().__init__()
        # 从本地加载完整的 SigLIP2，只拆出它的“看图大脑” (vision_model)
        full_model = AutoModel.from_pretrained(model_dir)
        self.vision_encoder = full_model.vision_model
        hidden_size = self.vision_encoder.config.hidden_size  # 768 维

        # 接上我们自己的二分类头：768 -> 2（female / male）
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, pixel_values):
        # 送入 ViT 视觉编码器，取池化后的整图特征向量 pooler_output，形状 [B, 768]
        outputs = self.vision_encoder(pixel_values=pixel_values)
        features = outputs.pooler_output
        return self.head(features)  # 输出 [B, 2]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = r"E:\机器学习\extra_data\gender-dataset"

    # 2. 数据预处理（SigLIP2 官方标准：224x224，均值方差都是 0.5，把像素映射到 [-1, 1]）
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])

    train_set = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_tf)
    test_set = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=test_tf)

    # ViT 比 CNN 吃显存，8GB 显存用 batch_size=32 最稳妥
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    # 3. 构建模型 + 优化器（微调黄金组合：AdamW + 极小学习率 2e-5）
    model = SigLIP2GenderClassifier(model_dir=r"./model", num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    epochs = 5
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_acc = 0.0
    os.makedirs("checkpoints", exist_ok=True)
    save_path = r"checkpoints\gender_siglip2_finetuned.pth"

    print(f"开始微调 SigLIP2-base | 设备：{device} | epochs={epochs} | lr=2e-5\n")

    # 4. 熟悉的 PyTorch 训练循环！
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_acc = 100.0 * correct / total
        scheduler.step()

        # 测试集评估
        model.eval()
        t_correct, t_total = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(images)
                t_correct += (logits.argmax(dim=1) == labels).sum().item()
                t_total += labels.size(0)

        test_acc = 100.0 * t_correct / t_total
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), save_path)

        print(
            f"第 {epoch:02d}/{epochs:02d} 轮 ({time.time() - t0:.1f}s) | "
            f"误差: {total_loss / total:.4f} | 训练: {train_acc:6.2f}% | "
            f"测试: {test_acc:6.2f}% | 最高: {best_acc:6.2f}%"
        )

    print(f"\n微调完成！最高测试准确率：{best_acc:.2f}% | 权重：{save_path}")


if __name__ == "__main__":
    main()