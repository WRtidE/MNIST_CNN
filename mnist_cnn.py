import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.datasets as dsets
import torchvision.transforms as transforms

# -------------------------- 1. 超参数设置 --------------------------
BATCH_SIZE = 64  # 批处理大小
LR = 0.001       # 学习率
EPOCH = 5        # 训练轮数
# 设备选择：优先GPU，无GPU则用CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {DEVICE}")

# -------------------------- 2. 加载MNIST数据集 --------------------------
# 数据预处理：转换为Tensor并归一化（MNIST像素值0-255，归一化到0-1）
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST均值和标准差，提升训练效果
])

# 下载/加载训练集和测试集
train_data = dsets.MNIST(
    root='./data/',  # 数据保存路径
    train=True,      # 训练集
    transform=transform,  # 数据预处理
    download=True    # 本地无数据则自动下载
)
test_data = dsets.MNIST(
    root='./data/',
    train=False,
    transform=transform,
    download=True
)

# 数据加载器：批处理、打乱、多线程加载
train_loader = DataLoader(
    dataset=train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0  # Windows系统设为0，Linux/Mac可设为2/4
)
test_loader = DataLoader(
    dataset=test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# -------------------------- 3. 构建CNN模型 --------------------------
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        # 第一个卷积层：Conv2d -> ReLU -> MaxPool2d
        self.conv1 = nn.Sequential(
            nn.Conv2d(
                in_channels=1,    # 输入通道：灰度图1个通道
                out_channels=16,  # 卷积核数量：输出16个特征图
                kernel_size=5,    # 卷积核大小：5x5
                stride=1,         # 步长
                padding=2         # 填充：保证输入输出尺寸相同 (5-1)/2=2
            ),  # 输出：(16,28,28)
            nn.ReLU(),          # 激活函数
            nn.MaxPool2d(kernel_size=2)  # 最大池化：2x2，步长默认2
        )  # 池化后输出：(16,14,14)
        
        # 第二个卷积层：Conv2d -> ReLU -> MaxPool2d
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, 5, 1, 2),  # 简化写法：in,out,kernel,stride,padding
            nn.ReLU(),
            nn.MaxPool2d(2)
        )  # 池化后输出：(32,7,7)
        
        # 全连接层：将特征图展平为一维，输出10类（0-9）
        self.out = nn.Linear(32 * 7 * 7, 10)

    # 前向传播
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        # 展平：[batch_size, 32,7,7] -> [batch_size, 32*7*7]
        x = x.view(x.size(0), -1)
        output = self.out(x)
        return output

# 实例化模型并移至指定设备
cnn = CNN().to(DEVICE)
print(cnn)  # 打印模型结构

# -------------------------- 4. 定义优化器和损失函数 --------------------------
optimizer = torch.optim.Adam(cnn.parameters(), lr=LR)  # Adam优化器
loss_func = nn.CrossEntropyLoss()  # 交叉熵损失：适用于分类任务，内置softmax

# -------------------------- 5. 模型训练 --------------------------
print("\n开始训练...")
for epoch in range(EPOCH):
    train_loss = 0.0  # 记录每轮训练损失
    cnn.train()  # 模型设为训练模式（启用Dropout/BatchNorm等）
    for step, (b_x, b_y) in enumerate(train_loader):
        # 数据移至指定设备
        b_x = b_x.to(DEVICE)
        b_y = b_y.to(DEVICE)
        
        output = cnn(b_x)  # 前向传播：计算预测值
        loss = loss_func(output, b_y)  # 计算损失
        
        optimizer.zero_grad()  # 清空梯度
        loss.backward()        # 反向传播：计算梯度
        optimizer.step()       # 更新参数
        
        train_loss += loss.item()  # 累计损失
        
        # 每50步打印一次训练状态
        if step % 50 == 0:
            print(f"Epoch: {epoch+1}/{EPOCH} | Step: {step} | Train Loss: {loss.item():.4f}")
    
    # 每轮训练结束后计算平均损失
    avg_train_loss = train_loss / len(train_loader)
    print(f"Epoch {epoch+1} 训练完成 | 平均训练损失: {avg_train_loss:.4f}")

# -------------------------- 6. 模型测试与评估 --------------------------
print("\n开始测试...")
cnn.eval()  # 模型设为评估模式（关闭Dropout/BatchNorm等）
total = 0
correct = 0
with torch.no_grad():  # 关闭梯度计算，节省内存和计算资源
    for b_x, b_y in test_loader:
        b_x = b_x.to(DEVICE)
        b_y = b_y.to(DEVICE)
        output = cnn(b_x)
        # 取预测值中概率最大的类别
        pred_y = torch.max(output, 1)[1]
        total += b_y.size(0)  # 累计测试样本数
        correct += (pred_y == b_y).sum().item()  # 累计正确预测数

# 计算测试集准确率
test_accuracy = correct / total
print(f"测试集总样本数: {total}")
print(f"正确预测数: {correct}")
print(f"测试集准确率: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# -------------------------- 7. 模型保存（自动带准确率） --------------------------
acc_str = f"{test_accuracy*100:.2f}"  # 提取准确率字符串
model_name = f"cnn_mnist_{acc_str}%.pth"  # 文件名包含准确率
torch.save(cnn.state_dict(), model_name)
print(f"\n模型已保存为: {model_name}")

# -------------------------- 8. 模型加载（可选） --------------------------
# new_cnn = CNN().to(DEVICE)
# new_cnn.load_state_dict(torch.load("cnn_mnist_98.76%.pth"))
# new_cnn.eval()  # 加载后需设为评估模式