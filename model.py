import torch.nn as nn

#单层神经网络
class MiniCNN(nn.Module):
    def __init__(self,num_classes=2):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=3,
            out_channels=16,
            kernel_size=3,
            padding=1
        )
        '''
        flatten展平层，从第1维开始把[B,16,32,32]压平成[B,16*32*32]
        fc:全连接分类头：16*32*32=16384个特征 --> 映射到2个类别的打分
        '''
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(16*32*32,num_classes)

    #前向传播
    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

#多层神经网络
class DeepCNN(nn.Module):
    def __init__(self,num_classes=2):
        super().__init__()
        #特征提取器
        self.features = nn.Sequential(
            #第一层卷积块
            nn.Conv2d(3,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2),

            #第二层卷积块
            nn.Conv2d(32,64,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2),

            #第三层卷积块
            nn.Conv2d(64,128,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2),
        )
        #分类器，把提取到的高级特征汇总，做出二分类判断
        self.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128*8*8,256),
        nn.ReLU(),
        nn.Linear(256, num_classes),
        )

    def forward(self,x):
        x = self.features(x)
        x = self.classifier(x)
        return x

#归一化
class BNCNN(nn.Module):
    def __init__(self,num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            #第一层卷积块：
            nn.Conv2d(3,32,3,padding=1,bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2,2),

            #第二层卷积
            nn.Conv2d(32,64,3,padding=1,bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2,2),

            #第三层卷积
            nn.Conv2d(64,128,3,padding=1,bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2,2),

        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*8*8,256,bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

#随机丢弃
class DropoutCNN(nn.Module):
    def __init__(self,num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            # --- 第 1 层卷积块：3 -> 32，64x64 -> 32x32 ---
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # --- 第 2 层卷积块：32 -> 64，32x32 -> 16x16 ---
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # --- 第 3 层卷积块：64 -> 128，16x16 -> 8x8 ---
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        #分类器，在全连接层加入Dropout，防止210万参数死记硬背。
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.5),
            nn.Linear(128*8*8,256,bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

#残差神经网络
class ResidualBlock(nn.Module):
    def __init__(self,in_channels,out_channels,stride=1):
        super().__init__()
        #主路：两层3*3卷积+BN
        #注意：如果stride=2，第一层卷积会把高宽缩小一半，底层永远stride=1，保持尺寸不变
        self.main_path = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            #注意：这里不加ReLU,等一会加上旁路之后再统一过ReLU
        )

        #旁路（跳跃连接）：默认是空壳，原封不动把输入x传过去
        self.shortcut = nn.Sequential()

        #只有当尺寸缩小了（stride！=1）或者通道数变了的时候，
        #用1*1的卷积核把原始x调整成和主路输出一样的形状，方便后面相加
        if in_channels != out_channels or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU()

    def forward(self, x):
        #核心残差相加：主路学：增量细节，旁路保底传原始特征
        out = self.main_path(x) + self.shortcut(x)
        out = self.relu(out)
        return out

'''
Stage 7 完整网络：适用于64*64 人脸性别分类的ResNet
数据流向（输入[B,3,64,64]）:
stem:  Conv(3-->64,stride=1)          -->[B,64,64,64]
layer1:2个残差块（64->64,stride=1）       ->[B,64,64,64]
layer2:2个残差块（64->128,stride=2）       ->[B,128,32,32]
layer3:2个残差块（128->256,stride=2）       ->[B,256,16,16]
avgpool:全局池化   -> [B,256,1,1]
flatten:展平      ->[B,256]
fc:Linear(256->2)->[B,2]
'''
class ResNetGender(nn.Module):
    def __init__(self,num_classes=2):
        super().__init__()
        # step 1.入口层stem，先把RGB3通道扩成64通道，尺寸保持64*64
        self.stem = nn.Sequential(
            nn.Conv2d(3,64,3,padding=1,bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        # step 2.三个大车间（Stage） 每个车间串联2个残差块
        self.layer1 = self._make_stage(in_channels=64,out_channels=64,num_blocks=2,stride=1)
        self.layer2 = self._make_stage(in_channels=64,out_channels=128,num_blocks=2,stride=2)
        self.layer3 = self._make_stage(in_channels=128,out_channels=256,num_blocks=2,stride=2)

        # step 3.轻量化分类头：全局平均池化 +1层全连接
        self.ave_pool = nn.AdaptiveAvgPool2d((1,1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(256,num_classes)


    def _make_stage(self,in_channels,out_channels,num_blocks,stride):
        #组装一个车间：第一个块负责缩图/变通道，后面的块全部原尺寸深加工
        #第一个残差块：用传入的 in_channels -> out_channels,stride(可能是2)
        layers = [ResidualBlock(in_channels,out_channels,stride=stride)]

        #第2 - num_blocks个残差块：通道已经是out_c了，stride固定为1
        for i in range(1,num_blocks):
            layers.append(ResidualBlock(out_channels,out_channels,stride=1))

        #*layers是Python的解包语法，把列表拆成一个个参数传给nn.Sequential
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.ave_pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x




def count_parameter(model):
    #统计模型中所有可训练参数的总数（用来观察模型变深后体积的变化）
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

#模型工厂函数，挑选具体模型
def build_model(model_name,device,num_classes=2):
    registry = {
        'mini':MiniCNN,
        'deep':DeepCNN,
        'bn':BNCNN,
        'dropout':DropoutCNN,
        'resnet':ResNetGender
    }
    if model_name not in registry:
        raise ValueError(f'未知模型名称：{model_name}')
    return registry[model_name](num_classes=num_classes).to(device)