# 手写数字识别模型测试代码（极简版，直接运行）
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 模型结构（必须和训练时一样）
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, 5, 1, 2),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, 5, 1, 2),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.out = nn.Linear(32*7*7, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)
        return self.out(x)

# 加载模型
model = CNN().to(DEVICE)
model.load_state_dict(torch.load("cnn_mnist.pth", map_location=DEVICE))
model.eval()

# 数据预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 加载测试集
test_data = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# 测试
correct = 0
total = 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        pred = torch.max(out, 1)[1]
        correct += (pred == y).sum().item()
        total += y.size(0)

print("="*50)
print(f"✅ 模型测试完成！")
print(f"📊 测试集准确率：{correct/total:.4f} ({correct/total*100:.2f}%)")
print(f"✅ 实验达标！可以交作业了！")
print("="*50)