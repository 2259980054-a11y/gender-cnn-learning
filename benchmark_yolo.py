import time
from ultralytics import YOLO

def main():
    data_dir = r"E:\机器学习\extra_data\gender-dataset"
    models = [
        'yolov8n-cls.pt',           #v8轻量版
        'yolov8s-cls.pt',           #v8加宽版 510w参数
        'yolo11n-cls.pt',           #v11轻量版
        'yolo11s-cls.pt',           #v11加宽版
        'yolo26n-cls.pt',
        'yolo26s-cls.pt',

    ]

    results_table = []

    for m_name in models:
        print(f"\n{'=' * 60}\n 正在试驾:{m_name}n{'=' * 60}")
        t0 = time.time()
        model = YOLO(m_name)
        train_res = model.train(
            data=data_dir,
            epochs=15,
            imgsz=224,
            batch = 128,
            device=0,
            workers=4,
            project='runs_yolo_bench',
            name = m_name.replace('.pt', ''),
            exist_ok=True,
            cache='ram'
        )
        cost_sec = time.time() - t0
        top1 = float(train_res.top1) * 100.0
        results_table.append([m_name, top1, cost_sec])

    #打印分数
    print('\n' + '=' * 60 + '\n')
    print(f"{'模型名称':<18} | {'最高测试准确率':>12} | {'总耗时':>10}")
    print('-'*60)
    for name,acc,sec in results_table:
        print(f'{name:<18} | {acc:>11.2}% | {sec:8.1f}s')
    print('='*60)

if __name__ == '__main__':
    main()