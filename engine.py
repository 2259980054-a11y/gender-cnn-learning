import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# step 固定随机种子
def set_seed(seed=42):
    '''
    固定所有随机数种子。
    作用：确保每次训练时，权重初始化，数据打乱顺序都完全一致。
    这样后续对比‘加了BN涨了几个点’时，才能确定是BN的功劳，而不是运气好
    '''
    random.seed(seed)                   #固定Python内置随机模块
    np.random.seed(seed)                #固定Numpy随机模块
    torch.manual_seed(seed)             #固定PyTorch CPU随机种子
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)    #固定所有GPU种子

# step 加载数据集
def get_dataloaders(
        data_dir = r"E:\机器学习\extra_data\gender-dataset",
        img_size = 64,
        batch_size = 128,
        use_augmentation = True,
):
    '''
    加载ImageFolder格式的数据集，并打包成按批次吐数据的DataLoader。
    目录结构要求：
    data_dir/train/female/*.jpg
    data_dir/train/male/*.jpg
    data_dir/test/female/*.jpg
    data_dir/test/male/*.jpg
    ImageNet数据集统计出的RGB三通道均值和标准差（图像领域最常用的标准值）
    作用：把像素从[0,1]标准化到均值为0附近，让梯度下降更稳定
    '''
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    if use_augmentation:
        #[stage 5才会开启]：训练集数据增强：人为制造多样化图片，防止模型死记硬背
        train_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),        #统一放缩到64*64
            transforms.RandomHorizontalFlip(p=0.5),         #50%概率左右镜像翻转（人脸左右翻转后是同一性别）
            transforms.RandomCrop(img_size,padding=4),      #四周补4像素黑边，在随机剪裁会64*64，模拟轻微位移。
            #轻微扰动 亮度/对比度/ 饱和度
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),                          #PIL图片（H，W，C）[0~255]-->Tensor（C，H，W）[0.0~1.0]
            transforms.Normalize(mean=mean, std=std),       #减掉均值，除以标准差
        ])
    else:
        #[stage 1-4使用] 纯基线：不做任何随机增强，只做最基本的尺寸统一和标准化
        train_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),        #原图 224*224 --> 64*64
            transforms.ToTensor(),                          #转成[3*64*64]浮点型张量
            transforms.Normalize(mean=mean, std=std),       #标准化
        ])

    #测试集不做随机增强。考试题要稳定可复现
    test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    #ImageFolder 会按照子文件夹名名称的字母顺序自动打标签
    #'female'-->0，'male'-->1
    test_dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, 'test'),
        transform=test_transform
    )
    train_dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, 'train'),
        transform=train_transform
    )

    '''
    DataLoader负责把图片拼成一个batch，如[128,3,64,64]
    shuffle=True:训练集每轮打乱顺序，避免模型记住出题顺序。
    num_workers=0： Windows下多进程加载容易报错，保持0
    pin_memory=True：锁页内存，加速内存（RAM）-->显存（VRAM）的数据搬运
    '''
    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    #测试集不要打乱顺序。还是稳定可复现
    test_loader = torch.utils.data.DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    return train_loader, test_loader,test_dataset.classes

# step 单轮训练（兼容 Windows CUDA / Mac MPS / CPU）
def train_one_epoch(model, train_loader, criterion, optimizer, scaler, device):
    model.train()  # 切换到训练模式，开启 Dropout 和 BatchNorm 的训练统计
    total_loss, correct, total = 0.0, 0, 0
    use_amp = (device.type == "cuda")  # 只有 NVIDIA 显卡才开启 CUDA AMP 混合精度

    for images, labels in train_loader:
        # 把这一批图片和标签搬运到当前设备（cuda / mps / cpu）
        images = images.to(device, non_blocking=use_amp)
        labels = labels.to(device, non_blocking=use_amp)

        # 清空上一批残留的梯度
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            # 【N卡路径】：开启 AMP 自动混合精度提速省显存
            with torch.amp.autocast("cuda"):
                scores = model(images)
                loss = criterion(scores, labels)

            scaler.scale(loss).backward()  # 放大 loss 防梯度下溢，再反向传播
            scaler.step(optimizer)         # 还原梯度比例并更新参数
            scaler.update()                # 动态调整下一批的缩放系数
        else:
            # 【Mac (mps) / CPU 路径】：走最标准的 FP32 前向 + 反向传播，避免 CUDA 报错
            scores = model(images)
            loss = criterion(scores, labels)
            loss.backward()                # 计算梯度
            optimizer.step()               # 更新参数

        # 统计本批的误差和正确数（不区分设备，通用）
        total_loss += loss.item() * images.size(0)
        _, pred_idx = torch.max(scores, dim=1)
        total += labels.size(0)
        correct += (pred_idx == labels).sum().item()

    return total_loss / total, 100.0 * correct / total

# step 在测试集上评估整体准确率
def evaluate_accuracy(model,test_loader,device):
    model.eval()            #切换到评估模式（关闭Dropout，固定BatchNorm的均值方差）
    correct,total = 0,0

    #测试阶段不需要计算梯度。关掉grad可以大幅省显存，提速。
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device,non_blocking=True)
            labels = labels.to(device,non_blocking=True)

            scores = model(images)
            _,pred_idx = torch.max(scores,dim=1)
            total += labels.size(0)
            correct += (pred_idx == labels).sum().item()

    return 100.0 * correct / total

# step 分别统计female和male各自的准确率，看看模型有没有偏科
def evaluate_per_class(model,test_loader,classes,device):
    model.eval()
    class_correct = [0] * len(classes)
    class_total = [0] * len(classes)

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device,non_blocking=True)
            labels = labels.to(device,non_blocking=True)

            scores = model(images)
            _,pred_idx = torch.max(scores,dim=1)
            matches = pred_idx == labels  #布尔张量，猜对为True，猜错为False

            for i in range(labels.size(0)):
                lbl = labels[i].item()
                class_correct[lbl] += matches[i].item()
                class_total[lbl] += 1

    print('\n=========各类别独立准确率体检报告===========')
    for i in range(len(classes)):
        accuracy = 100.0 * class_correct[i] / max(class_total[i],1)
        print(
            f'类别：{classes[i]} | 准确率：{accuracy:6.2f}%'
            f'({class_correct[i]} / {class_total[i]})'
        )