import csv
import os
import time
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoModel, AutoProcessor
from ultralytics import YOLO

from finetune_siglip2 import SigLIP2GenderClassifier
from model import build_model, count_parameter


class SubsetImageDataset(Dataset):
    """固定 1000 张测试图（500 female + 500 male），确保所有模型考同一套卷子"""

    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def load_1000_samples(test_dir=r"E:\机器学习\extra_data\gender-dataset\test", per_class=500):
    samples = []
    for label_idx, cls_name in enumerate(["female", "male"]):
        cls_dir = os.path.join(test_dir, cls_name)
        for fname in sorted(os.listdir(cls_dir))[:per_class]:
            samples.append((os.path.join(cls_dir, fname), label_idx))
    return samples


def bench_pytorch_model(model, loader, device, is_siglip_zeroshot=False, text_inputs=None):
    """通用 GPU 纯推理测速 + 准确率评估（不含读盘 IO 时间）"""
    model.eval()
    use_amp = device.type == "cuda"

    # 预热 2 批
    first_x, _ = next(iter(loader))
    first_x = first_x.to(device)
    with torch.no_grad():
        for _ in range(2):
            with torch.amp.autocast("cuda", enabled=use_amp):
                if is_siglip_zeroshot:
                    model(pixel_values=first_x, **text_inputs)
                else:
                    model(first_x)
    if use_amp:
        torch.cuda.synchronize()

    correct, total = 0, 0
    infer_sec = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if use_amp:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.amp.autocast("cuda", enabled=use_amp):
                if is_siglip_zeroshot:
                    outputs = model(pixel_values=images, **text_inputs)
                    logits = outputs.logits_per_image  # [B, 2]
                else:
                    logits = model(images)

            if use_amp:
                torch.cuda.synchronize()
            infer_sec += time.perf_counter() - t0

            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = 100.0 * correct / total
    avg_ms = (infer_sec / total) * 1000.0
    fps = total / max(infer_sec, 1e-6)
    return acc, infer_sec, avg_ms, fps


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = load_1000_samples(per_class=500)
    print(f"设备：{device} | 测试集：{len(samples)} 张（500 女 + 500 男）| batch_size=32\n")

    # 3 套对应预处理
    tf_cnn_64 = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    tf_yolo_224 = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    tf_siglip_224 = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    loader_64 = DataLoader(SubsetImageDataset(samples, tf_cnn_64), batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    loader_yolo = DataLoader(SubsetImageDataset(samples, tf_yolo_224), batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    loader_siglip = DataLoader(SubsetImageDataset(samples, tf_siglip_224), batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    results = []

    # ===== 1. 手写 CNN 7 项全能 =====
    cnn_stages = [
        ("v1_mini", "mini", r"checkpoints\gender_v1_mini.pth"),
        ("v2_deep", "deep", r"checkpoints\gender_v2_deep.pth"),
        ("v3_bn", "bn", r"checkpoints\gender_v3_bn.pth"),
        ("v4_dropout", "dropout", r"checkpoints\gender_v4_dropout.pth"),
        ("v5_aug", "dropout", r"checkpoints\gender_v5_aug.pth"),
        ("v6_scheduler", "dropout", r"checkpoints\gender_v6_scheduler.pth"),
        ("v7_resnet", "resnet", r"checkpoints\gender_v7_resnet.pth"),
    ]
    for stage_name, model_key, ckpt in cnn_stages:
        print(f"正在评测：{stage_name} ...")
        m = build_model(model_key, device=device, num_classes=2)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        params = count_parameter(m)
        acc, sec, ms, fps = bench_pytorch_model(m, loader_64, device)
        results.append((stage_name, "CNN 64x64", params, acc, sec, ms, fps))
        del m
        torch.cuda.empty_cache()

    # ===== 2. YOLO 冠军 yolo11n-cls =====
    print("正在评测：yolo11n-cls (YOLO冠军) ...")
    yolo_wrapper = YOLO(r"runs\classify\runs_yolo_bench\yolo11n-cls\weights\best.pt")
    yolo_net = yolo_wrapper.model.to(device).eval()
    yolo_params = sum(p.numel() for p in yolo_net.parameters())

    # 注意：YOLO 底层 forward 在 eval 时返回 (probs, logits) 元组或张量
    class YoloEvalAdapter(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            out = self.net(x)
            return out[0] if isinstance(out, (tuple, list)) else out

    acc, sec, ms, fps = bench_pytorch_model(YoloEvalAdapter(yolo_net), loader_yolo, device)
    results.append(("yolo11n-cls", "YOLO 224x224", yolo_params, acc, sec, ms, fps))
    del yolo_wrapper, yolo_net
    torch.cuda.empty_cache()

    # ===== 3. Google SigLIP2 零样本默认版 =====
    print("正在评测：SigLIP2-base (零样本裸考) ...")
    siglip_full = AutoModel.from_pretrained(r"./model").to(device).eval()
    processor = AutoProcessor.from_pretrained(r"./model")
    text_inputs = processor(
        text=["a photo of a female", "a photo of a male"],
        padding="max_length",
        return_tensors="pt",
    ).to(device)
    siglip_full_params = sum(p.numel() for p in siglip_full.parameters())
    acc, sec, ms, fps = bench_pytorch_model(
        siglip_full, loader_siglip, device, is_siglip_zeroshot=True, text_inputs=text_inputs
    )
    results.append(("siglip2_zeroshot", "ViT+Text 224", siglip_full_params, acc, sec, ms, fps))
    del siglip_full
    torch.cuda.empty_cache()

    # ===== 4. Google SigLIP2 5 轮微调版 =====
    print("正在评测：SigLIP2-base (5轮微调版) ...")
    siglip_ft = SigLIP2GenderClassifier(model_dir=r"./model", num_classes=2).to(device)
    siglip_ft.load_state_dict(
        torch.load(r"checkpoints\gender_siglip2_finetuned.pth", map_location=device, weights_only=True)
    )
    siglip_ft_params = sum(p.numel() for p in siglip_ft.parameters())
    acc, sec, ms, fps = bench_pytorch_model(siglip_ft, loader_siglip, device)
    results.append(("siglip2_finetuned", "ViT 224x224", siglip_ft_params, acc, sec, ms, fps))
    del siglip_ft
    torch.cuda.empty_cache()

    # 保存 CSV 并打印终极榜单
    with open("benchmark_1000_results.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "type", "params", "acc_1000", "total_infer_sec", "avg_ms", "fps"])
        for row in results:
            writer.writerow([
                row[0], row[1], row[2], f"{row[3]:.2f}", f"{row[4]:.3f}", f"{row[5]:.3f}", f"{row[6]:.1f}"
            ])

    print("\n" + "=" * 96)
    print("                     10 款模型终极速度 & 准确率横评榜（1000 张测试图）")
    print("=" * 96)
    print(
        f"{'模型名称':<18} | {'架构/尺寸':<13} | {'参数量':>12} | "
        f"{'准确率':>8} | {'1000张耗时':>10} | {'单张耗时':>9} | {'FPS':>8}"
    )
    print("-" * 96)
    for name, typ, params, acc, sec, ms, fps in results:
        print(
            f"{name:<18} | {typ:<13} | {params:>12,} | "
            f"{acc:7.2f}% | {sec:8.3f}s | {ms:7.3f}ms | {fps:8.1f}"
        )
    print("=" * 96)
    print("结果已保存至：benchmark_1000_results.csv")


if __name__ == "__main__":
    main()
