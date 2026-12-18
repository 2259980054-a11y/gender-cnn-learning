import os
import shutil
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from finetune_siglip2 import SigLIP2GenderClassifier


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = r"E:\机器学习\extra_data\gender-dataset"
    weights_path = r"checkpoints\gender_siglip2_finetuned.pth"

    # 1. 加载测试集（与微调时完全一致的预处理）
    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])
    test_set = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=test_tf)
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False, num_workers=0)
    classes = test_set.classes  # ['female', 'male']

    # 2. 加载微调好的 96.90% SigLIP2 模型
    model = SigLIP2GenderClassifier(model_dir=r"./model", num_classes=2).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()

    # 3. 扫一遍测试集，收集所有预测错误的样本
    errors = []
    idx_offset = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                probs = torch.softmax(logits, dim=1)

            preds = probs.argmax(dim=1).cpu()
            confs = probs.max(dim=1).values.cpu()

            for i in range(len(labels)):
                true_lbl = int(labels[i].item())
                pred_lbl = int(preds[i].item())
                if pred_lbl != true_lbl:
                    img_path, _ = test_set.samples[idx_offset + i]
                    errors.append({
                        "path": img_path,
                        "true": classes[true_lbl],
                        "pred": classes[pred_lbl],
                        "conf": float(confs[i].item()) * 100.0,
                    })
            idx_offset += len(labels)

    # 按模型置信度从高到低排序（模型越自信却越错 -> 极可能是数据集标错了！）
    errors.sort(key=lambda x: x["conf"], reverse=True)
    print(f"扫描完成！共 2000 张测试图，猜错 {len(errors)} 张（准确率 {100 * (2000 - len(errors)) / 2000:.2f}%）")

    # 4. 复制错题原图到 error_cases/ 文件夹
    out_dir = "error_cases"
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    for rank, err in enumerate(errors, start=1):
        base = os.path.basename(err["path"])
        dst_name = f"{rank:02d}_true-{err['true']}_pred-{err['pred']}_{err['conf']:.1f}%_{base}"
        shutil.copy(err["path"], os.path.join(out_dir, dst_name))

    # 5. 把前 25 张最离谱的错题拼成 5x5 大图方便一眼查看
    top_n = min(25, len(errors))
    cols, rows = 5, 5
    cell_w, cell_h = 224, 260
    grid = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 24, 28))
    draw = ImageDraw.Draw(grid)

    for i in range(top_n):
        err = errors[i]
        r, c = divmod(i, cols)
        x0, y0 = c * cell_w, r * cell_h

        img = Image.open(err["path"]).convert("RGB").resize((cell_w, cell_w))
        grid.paste(img, (x0, y0))

        # 底部写上 T(真实) / P(预测) / 置信度
        text = f"#{i+1} T:{err['true']} P:{err['pred']} ({err['conf']:.1f}%)"
        draw.text((x0 + 6, y0 + cell_w + 10), text, fill=(255, 110, 110))

    grid_path = "error_grid_top25.jpg"
    grid.save(grid_path, quality=92)
    print(f"所有错题已保存到：{out_dir}/")
    print(f"前 25 张最离谱错题拼图已生成：{grid_path}")


if __name__ == "__main__":
    main()
