from pathlib import Path
from cat_dog_classifier import CNN
import torch
from torchvision import transforms
from PIL import Image
import sys


BASE_DIR = Path(__file__).resolve().parent
device = "cuda" if torch.cuda.is_available() else "cpu"

model = CNN().to(device)
model.load_state_dict(torch.load(BASE_DIR / "model.pth", weights_only=True))
model.eval()

data_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

picture_path = sys.argv[1]
picture = Image.open(picture_path)

data = data_transform(picture)

with torch.no_grad():
    outputs = model(data.unsqueeze(0).to(device))
    predict = torch.argmax(outputs, dim=1).item()
    prob = torch.softmax(outputs, dim=1)

class_names = ['猫', '狗']

picture.show()
print(f"这是{class_names[predict]}，置信度为{prob[0, predict].item()}")
