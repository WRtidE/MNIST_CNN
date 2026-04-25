import torch
import torch.nn as nn
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from torchvision import transforms
import cv2

# ===================== 1. 模型结构（不变） =====================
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
        self.out = nn.Linear(32 * 7 * 7, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)
        return self.out(x)

# ===================== 2. 加载模型 =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN().to(DEVICE)
MODEL_PATH = "cnn_mnist_99.21%.pth"

try:
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
except FileNotFoundError:
    messagebox.showerror("错误", f"未找到模型文件！")
    exit()

# ===================== 3. 预处理（不变） =====================
def preprocess_mnist(img):
    img_np = np.array(img, dtype=np.uint8)
    _, img_bin = cv2.threshold(img_np, 127, 255, cv2.THRESH_BINARY_INV)
    coords = cv2.findNonZero(img_bin)
    if coords is None:
        return None

    x, y, w, h = cv2.boundingRect(coords)
    img_crop = img_bin[y:y+h, x:x+w]
    scale = min(20 / max(w, h), 1.0)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resize = cv2.resize(img_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    img_28 = np.zeros((28, 28), dtype=np.uint8)
    left = (28 - new_w) // 2
    top = (28 - new_h) // 2
    img_28[top:top+new_h, left:left+new_w] = img_resize

    img_pil = Image.fromarray(img_28)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    return transform(img_pil).unsqueeze(0).to(DEVICE)

# ===================== 4. 你最满意的原版UI + 新增准确率显示 =====================
class MNISTHandWriteUI:
    def __init__(self, root):
        self.root = root
        self.root.title("手写数字识别")
        self.root.geometry("500x420")
        self.root.resizable(False, False)

        self.pen_width = 18
        self.is_drawing = False
        self.last_x, self.last_y = 0, 0

        # 画板（你喜欢的大小）
        self.canvas = tk.Canvas(root, bg="white", width=280, height=280, bd=3, relief=tk.SUNKEN)
        self.canvas.place(x=20, y=20)
        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.drawing)
        self.canvas.bind("<ButtonRelease-1>", self.end_draw)

        self.pil_img = Image.new("L", (280, 280), 255)
        self.draw = ImageDraw.Draw(self.pil_img)

        # 按钮
        self.btn_clear = ttk.Button(root, text="清空画板", command=self.clear_canvas)
        self.btn_clear.place(x=330, y=50, width=120, height=45)
        self.btn_predict = ttk.Button(root, text="开始识别", command=self.predict_num)
        self.btn_predict.place(x=330, y=120, width=120, height=45)

        # 结果
        self.label_result = ttk.Label(root, text="识别结果：", font=("微软雅黑", 18))
        self.label_result.place(x=330, y=220)
        self.result_text = ttk.Label(root, text="？", font=("微软雅黑", 56, "bold"), foreground="#e53935")
        self.result_text.place(x=380, y=250)

        # ===================== ✅ 新增：准确率显示 =====================
        self.acc_text = ttk.Label(root, text="准确率：--", font=("微软雅黑", 16))
        self.acc_text.place(x=330, y=350)

    def start_draw(self, event):
        self.is_drawing = True
        self.last_x, self.last_y = event.x, event.y
        self.canvas.create_oval(
            event.x-self.pen_width//2, event.y-self.pen_width//2,
            event.x+self.pen_width//2, event.y+self.pen_width//2,
            fill="black", outline="black"
        )
        self.draw.ellipse(
            [event.x-self.pen_width//2, event.y-self.pen_width//2,
             event.x+self.pen_width//2, event.y+self.pen_width//2],
            fill=0, outline=0
        )

    def drawing(self, event):
        if self.is_drawing:
            self.canvas.create_line(
                self.last_x, self.last_y, event.x, event.y,
                width=self.pen_width, capstyle=tk.ROUND, smooth=tk.TRUE, fill="black"
            )
            self.draw.line(
                [(self.last_x, self.last_y), (event.x, event.y)],
                fill=0, width=self.pen_width, joint="round"
            )
            self.last_x, self.last_y = event.x, event.y

    def end_draw(self, event):
        self.is_drawing = False

    def clear_canvas(self):
        self.canvas.delete("all")
        self.pil_img = Image.new("L", (280, 280), 255)
        self.draw = ImageDraw.Draw(self.pil_img)
        self.result_text.config(text="?")
        self.acc_text.config(text="准确率：--")  # 清空准确率

    # ===================== ✅ 核心：带准确率输出 =====================
    def predict_num(self):
        try:
            img_tensor = preprocess_mnist(self.pil_img)
            if img_tensor is None:
                messagebox.showwarning("提示", "请先写数字！")
                return

            with torch.no_grad():
                output = model(img_tensor)
                pred = torch.max(output, 1)
                pred_num = pred[1].item()
                confidence = torch.softmax(output, dim=1)[0][pred_num].item()  # 计算置信度

            self.result_text.config(text=str(pred_num))
            self.acc_text.config(text=f"准确率：{confidence*100:.1f}%")  # 显示

        except Exception as e:
            messagebox.showwarning("错误", f"识别失败：{str(e)}")

# ===================== 运行 =====================
if __name__ == "__main__":
    root = tk.Tk()
    app = MNISTHandWriteUI(root)
    root.mainloop()