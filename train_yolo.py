
from ultralytics import YOLO

def main():
    #step 1.加载官方在ImageNet上预训练好的，YOLOv8n-cls
    model = YOLO('yolov8n-cls.pt')

    # step 2.在性别数据集上微调（迁移学习）
    #image_size = 224:直接使用原图224*224分辨率，保留完整五官细节
    #epochs=15：和之前保持一致，方便对比
    #workers=0  windows下防止报错
    model.train(
        data=r'E:\机器学习\extra_data\gender-dataset',
        epochs=15,
        imgsz=224,
        batch=64,
        device=0,           #rtx4070ti
        workers=0,
        project = 'runs_yolo',
        name='gender_yolov8n_cls'

    )
    # step 3.加载训练出的最佳权重，一键导出为浏览器可用的ONNX文件
    best_model = YOLO('runs_yolo/gender_yolov8n_cls/weights/best.pt')
    onnx_path = best_model.export(format = 'onnx',imgsz=224,simplify=False)
    print(f'导出完成，ONNX路径：{onnx_path}')

if __name__ == '__main__':
    main()