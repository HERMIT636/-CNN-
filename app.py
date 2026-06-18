import gradio as gr
from pathlib import Path
from cat_dog_classifier import CNN
import torch
from torchvision import transforms
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
model_dir = BASE_DIR / "model.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"

model = CNN().to(device)
model.load_state_dict(torch.load(model_dir, weights_only=True))
model.eval()

class_names = ['猫', '狗']

data_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict(picture: Image.Image):
    with torch.no_grad():
        data = data_transform(picture).unsqueeze(0).to(device)
        outputs = model(data)
        prediction = torch.argmax(outputs, dim=1).item()
        prob = torch.softmax(outputs, dim=1)[0, prediction].item()
    return f"这是{class_names[prediction]}(置信度{prob*100:.2f})"

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="请输入图像(仅能分类猫和狗)"),
    outputs=gr.Textbox(label="分析结果"),
    title="猫狗分类",
    description="基于CNN模型进行猫狗分类"
)

demo.launch()