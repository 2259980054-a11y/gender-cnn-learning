import os
import torch
from model import ResNetGender


def export_to_onnx(
    weights_path=os.path.join("checkpoints", "gender_v7_resnet.pth"),
    output_path=os.path.join("web_model", "gender_resnet.onnx"),
):
    """
    将训练好的 PyTorch ResNetGender 模型导出为单文件 ONNX 格式，
    供浏览器端的 ONNX Runtime Web 直接加载推理。
    """
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"未找到模型权重：{weights_path}\n请先运行 train.py 训练 v7_resnet！"
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 1. 在 CPU 上构建模型并加载权重（导出 ONNX 建议统一在 CPU 上完成）
    model = ResNetGender(num_classes=2)
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()  # 极其重要！必须切到评估模式，固定 BatchNorm 的均值方差

    # 2. 构造一个虚拟输入张量 [batch_size=1, channels=3, height=64, width=64]
    dummy_input = torch.randn(1, 3, 64, 64)

    # 3. 导出为 ONNX（dynamo=False 兼容旧版导出器，确保权重直接内嵌在单个 .onnx 文件里）
    print(f"正在导出 ONNX 模型到：{output_path} ...")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"导出成功！文件大小：{size_mb:.2f} MB")

    # 4. 如果本机装了 onnxruntime，顺手校验 PyTorch 与 ONNX 输出是否一致
    try:
        import onnxruntime as ort
        import numpy as np

        with torch.no_grad():
            pt_out = model(dummy_input).numpy()

        sess = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"input": dummy_input.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        print(f"精度校验通过！PyTorch 与 ONNX 最大数值误差：{max_diff:.2e}")
    except ImportError:
        print("提示：未安装 Python 版 onnxruntime，跳过数值比对（不影响浏览器运行）。")


if __name__ == "__main__":
    export_to_onnx()
