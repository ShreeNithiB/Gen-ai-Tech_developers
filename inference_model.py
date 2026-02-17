# inference_model.py
import torch
from torchvision import transforms, models
from utils import load_image, build_input_from_rgb_and_fft
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_trained_model(path="checkpoints/best.pt"):
    ck = torch.load(path, map_location=DEVICE)
    mode = ck.get("args", {}).get("mode", "rgb")

    model = models.resnet50(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(ck["model_state"])
    model.to(DEVICE).eval()

    return model, mode

model, MODE = load_trained_model()

tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

def predict_image(image_path):
    img_np = load_image(image_path)

    if MODE == "rgb":
        img = Image.fromarray(img_np)
    else:
        fused = build_input_from_rgb_and_fft(img_np)
        img = Image.fromarray(fused)

    x = tf(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out = model(x)
        probs = torch.softmax(out, dim=1)[0]

    # 🔥 FIXED LABEL ORDER
    labels = ["FAKE IMAGE", "REAL IMAGE"]

    pred_index = int(probs.argmax())
    pred = labels[pred_index]

    # Probability of AI = class 0
    ai_prob = float(probs[0])

    return pred, ai_prob
