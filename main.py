from fastapi import FastAPI, UploadFile, File
import io
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import uvicorn

class CheckImage(nn.Module):
  def __init__(self):
    super().__init__()
    self.conv = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )
    self.fc = nn.Sequential(
        nn.Flatten(),
        nn.Linear(8 * 16 * 16, 32),
        nn.ReLU(),
        nn.Linear(32, 10)
    )
  def forward(self, x):
    x = self.conv(x)
    x = self.fc(x)
    return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckImage()
model.load_state_dict(torch.load('cifar10_model.pth', map_location=device))
model.to(device)
model.eval()

app = FastAPI()

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])

classes = [
    'airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck'
]


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        img = Image.open(io.BytesIO(image_data)).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            predicted_index = torch.argmax(y_pred, dim=1).item()
            predicted_class = classes[predicted_index]

        return {"predicted_class": predicted_class}

    except Exception as e:
        return {"Error": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=9000)