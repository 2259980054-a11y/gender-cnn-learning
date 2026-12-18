import os
import time
import torch
from PIL import Image
from transformers import pipeline


def main():
    # step 1.加载Google SigLIP2零样本图像分类管道(首次运行会自动下载370M权重)
    # device=0,表示用自己的4070显卡,没有显卡写-1 用Gpu
    classifier = pipeline(
        task='zero-shot-image-classification',
        model=r'./model',
        device=0 if torch.cuda.is_available() else 1,
    )
    # step 2.自定义候选英文标签,零样本的特点,直接用自然语言描述类别
    candidate_labels = ['a photo of a female', 'a photo of a male']

    # step 3.从测试集抽取男女各100张(共200张)来测准确率和单张耗时
    test_dir = r"E:\机器学习\extra_data\gender-dataset\test"
    samples = []

    for label_idx, cls_name in enumerate(['female', 'male']):
        cls_dir = os.path.join(test_dir, cls_name)
        for fname in sorted(os.listdir(cls_dir))[:100]:
            samples.append((os.path.join(cls_dir, fname), label_idx))

    # 训练统计准确率和平均耗时
    correct = 0
    total_sec = 0.0
    for img_path, true_label in samples:
        image = Image.open(img_path).convert('RGB')

        torch.cuda.synchronize()  # 等待显卡吧之前的活干完,保证计时准确
        t0 = time.perf_counter()

        # 返回按分数从高到低排好序的列表
        result = classifier(image, candidate_labels=candidate_labels)

        torch.cuda.synchronize()
        total_sec += time.perf_counter() - t0

        # 取排名第1的标签作为预测结果
        top_label = result[0]['label']
        pred = 0 if top_label == 'a photo of a female' else 1
        correct += int(pred == true_label)

    acc = 100.0 * correct / len(samples)
    avg_ms = (total_sec / len(samples)) * 1000

    print(f'\nSigLIP2 零样本测试完成(共{len(samples)}张)')
    print(f'测试准确率:{acc:.2f}% | 单张平均耗时:{avg_ms:.2f}ms | 吞吐量:{1000.0 / avg_ms:.1f}张/妙')

if __name__ == '__main__':
    main()