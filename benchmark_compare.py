import os
import time
import torch
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO
from transformers import pipeline

from model import ResNetGender


def load_test_samples(test_dir=r"E:\机器学习\extra_data\gender-dataset\test", per_class=100):
    """
    从测试集中均匀抽取样本（默认 female 100 张 + male 100 张 = 200 张），
    先把图片路径和真实标签整理好（0=female, 1=male）。
    如果想跑全部 2000 张，把 per_class 改成 2000 即可。
    """
    samples = []
    for label_idx, cls_name in enumerate(["female", "male"]):
        cls_dir = os.path.join(test_dir, cls_name)
        files = sorted(os.listdir(cls_dir))[:per_class]
        for f in files:
            samples.append((os.path.join(cls_dir, f), label_idx))
    return samples


def bench_resnet(samples, weights_path=r"checkpoints\gender_v7_resnet.pth", device="cuda"):
    """测试 1：你亲手写的 ResNetGender（64x64）"""
    model = ResNetGender(num_classes=2).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    # 预热 5 次，消除 GPU 首次启动开销
    dummy = torch.randn(1, 3, 64, 64, device=device)
    with torch.no_grad():
        for _ in range(5):
            model(dummy)
    if device == "cuda":
        torch.cuda.synchronize()

    correct = 0
    total_infer_sec = 0.0
    with torch.no_grad():
        for img_path, label in samples:
            img = Image.open(img_path).convert("RGB")
            x = tf(img).unsqueeze(0).to(device)

            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            total_infer_sec += time.perf_counter() - t0

            pred = int(torch.argmax(logits, dim=1).item())
            correct += int(pred == label)

    acc = 100.0 * correct / len(samples)
    avg_ms = (total_infer_sec / len(samples)) * 1000.0
    return acc, avg_ms


def bench_yolo(samples, weights_path=r"runs\classify\runs_yolo_bench\yolo11n-cls\weights\best.pt"):
    """测试 2：YOLO 冠军 yolo11n-cls（224x224）"""
    model = YOLO(weights_path)

    # 预热 3 次
    first_img = Image.open(samples[0][0]).convert("RGB")
    for _ in range(3):
        model.predict(first_img, imgsz=224, verbose=False)

    correct = 0
    total_infer_sec = 0.0
    for img_path, label in samples:
        img = Image.open(img_path).convert("RGB")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model.predict(img, imgsz=224, verbose=False)[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_infer_sec += time.perf_counter() - t0

        pred = int(res.probs.top1)  # 0=female, 1=male
        correct += int(pred == label)

    acc = 100.0 * correct / len(samples)
    avg_ms = (total_infer_sec / len(samples)) * 1000.0
    return acc, avg_ms


def bench_siglip2(samples):
    """测试 3：Google SigLIP2 零样本大模型（4 行核心代码，零训练直接测！）"""
    device_id = 0 if torch.cuda.is_available() else -1
    classifier = pipeline(
        task="zero-shot-image-classification",
        model="google/siglip2-base-patch16-224",
        device=device_id,
    )
    candidate_labels = ["a photo of a female", "a photo of a male"]

    # 预热 2 次
    first_img = Image.open(samples[0][0]).convert("RGB")
    for _ in range(2):
        classifier(first_img, candidate_labels=candidate_labels)

    correct = 0
    total_infer_sec = 0.0
    for img_path, label in samples:
        img = Image.open(img_path).convert("RGB")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = classifier(img, candidate_labels=candidate_labels)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_infer_sec += time.perf_counter() - t0

        # results 按分数从高到低排序，取第 0 个即为预测结果
        top_label = results[0]["label"]
        pred = 0 if top_label == "a photo of a female" else 1
        correct += int(pred == label)

    acc = 100.0 * correct / len(samples)
    avg_ms = (total_infer_sec / len(samples)) * 1000.0
    return acc, avg_ms


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    samples = load_test_samples(per_class=100)  # 200 张均衡测试图（可改成 2000 跑全量）
    print(f"设备：{device} | 测试样本数：{len(samples)} 张（男女各半）\n")

    print("[1/3] 正在测试自研 ResNetGender (64x64)...")
    r_acc, r_ms = bench_resnet(samples, device=device)

    print("[2/3] 正在测试冠军 YOLO11n-cls (224x224)...")
    y_acc, y_ms = bench_yolo(samples)

    print("[3/3] 正在测试 Google SigLIP2 零样本大模型 (首次运行需下载权重)...")
    s_acc, s_ms = bench_siglip2(samples)

    print("\n" + "=" * 72)
    print("               三代架构：准确率 & 单张推理耗时终极对比榜")
    print("=" * 72)
    print(f"{'模型':<26} | {'测试准确率':>10} | {'单张耗时':>10} | {'吞吐量 (FPS)':>12}")
    print("-" * 72)
    for name, acc, ms in [
        ("ResNetGender (手写 CNN)", r_acc, r_ms),
        ("YOLO11n-cls (迁移 CNN)", y_acc, y_ms),
        ("SigLIP2-base (零样本 ViT)", s_acc, s_ms),
    ]:
        fps = 1000.0 / max(ms, 1e-6)
        print(f"{name:<26} | {acc:9.2f}% | {ms:8.2f}ms | {fps:10.1f}/s")
    print("=" * 72)


if __name__ == "__main__":
    main()
