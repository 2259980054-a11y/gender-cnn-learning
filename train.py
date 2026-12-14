import csv
import os
import time
import torch
from torch import nn

from engine import (
    evaluate_accuracy,
    evaluate_per_class,
    get_dataloaders,
    set_seed,
    train_one_epoch
)

from model import build_model,count_parameter

#阶段实验配置字典：控制变量法核心
STAGE_CONFIGS = {
    'v1_mini': {
        'desc':'单层CNN基线（无BN/无Dropout/无增强/固定LR）',
        'model_name':'mini',
        'use_augmentation':False,       #关闭数据增强
        'use_scheduler':False,          #关闭学习率调度（固定学习率）
    },
    'v2_deep': {
        'desc': '三层CNN（+多层卷积堆叠，仍无BN/无Dropout/无增强）',
        'model_name': 'deep',
        'use_augmentation': False,
        'use_scheduler': False,
    },
    'v3_bn': {
        'desc': '三层CNN + BatchNorm（稳定特征分布，加速收敛）',
        'model_name': 'bn',
        'use_augmentation': False,
        'use_scheduler': False,
    },
    'v4_dropout': {
        'desc': '三层CNN + BN + Dropout（随机丢弃抑制过拟合）',
        'model_name': 'dropout',
        'use_augmentation': False,
        'use_scheduler': False,
    },
    'v5_aug': {
        'desc': '三层CNN + BN + Dropout + 数据增强（扩充样本多样性）',
        'model_name': 'dropout',  # 模型完全不变，严格控制变量
        'use_augmentation': True,  # <--- 本阶段唯一打开的开关！
        'use_scheduler': False,
    },
    'v6_scheduler': {
        'desc': '三层CNN + BN + Dropout + 增强 + 余弦学习率调度',
        'model_name': 'dropout',
        'use_augmentation': True,
        'use_scheduler': True,  # <--- 本阶段唯一打开的开关！
    },
    'v7_resnet': {
        'desc': '残差网络 ResNet（跳跃连接 + 全局平均池化 + 增强 + 余弦LR）',
        'model_name': 'resnet',
        'use_augmentation': True,
        'use_scheduler': True,
    },
}
#史官
def save_and_print_leaderboard(csv_path,record):
    '''
    把本次实验结果写入experiments.csv 并在终端打印历史对比榜
    作用：一眼看出每增加一个技巧，测试准确率涨了多少，过拟合缩小了多少。
    '''
    fieldnames = [
        'stage','desc','params','epochs',
        'best_test_acc','final_train_acc','overfit_gap','time_sec',
    ]

    rows = []
    if os.path.exists(csv_path):
        #utf-8-sig 带BOM头，这样用Windows Excel 直接打开CSV也不会中文乱码
        with open(csv_path,'r',encoding='utf-8-sig',newline='') as f:
            #如果同一个阶段重跑了，先把旧记录虑掉，用最新一次替换
            rows = [r for r in csv.DictReader(f) if r['stage'] != record['stage']]

    rows.append(record)
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 84)
    print("                    性别分类 CNN 渐进式实验对比榜")
    print("=" * 84)
    print(
        f"{'阶段':<12} | {'最高测试准确率':>12} | {'相对上步':>8} | "
        f"{'训练准确率':>10} | {'过拟合差值':>10} | {'参数量':>10}"
    )
    print("-" * 84)
    prev_acc = None
    for r in rows:
        acc = float(r["best_test_acc"])
        delta = "  基线" if prev_acc is None else f"{acc - prev_acc:+6.2f}%"
        prev_acc = acc
        print(
            f"{r['stage']:<12} | {acc:11.2f}% | {delta:>8} | "
            f"{float(r['final_train_acc']):9.2f}% | {float(r['overfit_gap']):9.2f}% | "
            f"{int(r['params']):>10,}"
        )
    print("=" * 84)


def run_stage(stage = 'v1_mini',
              epochs = 15,
              batch_size = 128,
              lr=0.001,
              seed=42
    ):
    cfg = STAGE_CONFIGS[stage]
    set_seed(seed)          #每次实验前重置随机种子

    #自动选择GPU（cuda），没有则回退CPU
    if torch.cuda.is_available():
        device = torch.device('cuda')   #Windows/Linux
    elif torch.backends.mps.is_available():
        device = torch.device('mps')    #苹果M系列芯片
    else:
        device = torch.device('cpu')

    print(f"启动实验 | 阶段：{stage} | 说明：{cfg['desc']}")
    print(f'设备：{device} | epochs={epochs} | batch_size={batch_size} | lr={lr}')

    # step 1.准备数据
    train_loader , test_loader , classes = get_dataloaders(
        img_size=64,
        batch_size=batch_size,
        use_augmentation=cfg['use_augmentation']
    )

    # step 2.构建模型
    model = build_model(cfg['model_name'],device=device,num_classes=len(classes))
    params = count_parameter(model)
    print(f'类别：{classes} | 训练集：{len(train_loader.dataset)} | 测试集：：{len(test_loader.dataset)} | 参数量：{params:,}\n')

    # step 3.定义交叉熵损失函数，梯度下降优化器，学习率调度器，混合精度缩放器
    criterion = nn.CrossEntropyLoss()       #多分类、二分类
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        if cfg['use_scheduler']
        else None
    )
    scaler = torch.amp.GradScaler('cuda',enabled=(device.type == 'cuda'))

    #创建存放模型权重的文件夹
    os.makedirs('checkpoints', exist_ok=True)
    save_path = os.path.join('checkpoints',f'gender_{stage}.pth')

    best_acc = 0
    final_train_acc = 0
    start_time= time.time()

    # step 4.开始逐轮训练
    for epoch in range(1,epochs+1):
        epoch_start_time = time.time()
        loss,train_acc= train_one_epoch(
            model,train_loader,criterion,optimizer,scaler,device
        )
        test_acc = evaluate_accuracy(model,test_loader,device)

        #如果本阶段启用了学习率调度器，每轮结束后更新一次学习率
        if scheduler is not None:
            scheduler.step()

        #只保存测试集准确率创新高的权重
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(),save_path)

        final_train_acc = train_acc
        print(
            f"第 {epoch:02d}/{epochs:02d} 轮 ({time.time() - epoch_start_time:.1f}s) | "
            f"误差: {loss:.4f} | 训练: {train_acc:6.2f}% | "
            f"测试: {test_acc:6.2f}% | 最高: {best_acc:6.2f}%"
        )

    total_sec = time.time() - start_time
    print(f'\n训练完成，总耗时：{total_sec:.1f}s | 权重：{save_path}')

    # step 5.加载历史最高分权重，做分性别体检
    model.load_state_dict(torch.load(save_path,weights_only=True))
    evaluate_per_class(model,test_loader,classes,device)

    # step 6. 记录并打印对比榜（过拟合差值 = 最终训练准确率 - 最高测试准确率）
    save_and_print_leaderboard("experiments.csv", {
        "stage": stage,
        "desc": cfg["desc"],
        "params": params,
        "epochs": epochs,
        "best_test_acc": f"{best_acc:.2f}",
        "final_train_acc": f"{final_train_acc:.2f}",
        "overfit_gap": f"{final_train_acc - best_acc:.2f}",
        "time_sec": f"{total_sec:.1f}",
    })

if __name__ == '__main__':
    run_stage(stage='v7_resnet',epochs=30,batch_size=128,lr=0.001)