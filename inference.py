# inference.py
import argparse
import torch
from utils import load_image, build_input_from_rgb_and_fft, sha256_of_file
from torchvision import transforms, models
import numpy as np
from PIL import Image

def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    args = ck.get("args", {})
    mode = args.get("mode", "rgb")
    model = models.resnet50(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(ck["model_state"])
    model.to(device).eval()
    return model, mode

def prepare_image_for_model(img_np, mode, tf):
    if mode == "rgb":
        pil = Image.fromarray(img_np)
    else:
        fused = build_input_from_rgb_and_fft(img_np)
        pil = Image.fromarray(fused)
    return tf(pil).unsqueeze(0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    model, mode = load_model(args.checkpoint, device=args.device)
    img_np = load_image(args.image, target_size=(224,224))
    input_tensor = prepare_image_for_model(img_np, mode, tf)
    input_tensor = input_tensor.to(args.device)
    with torch.no_grad():
        out = model(input_tensor)
        probs = torch.softmax(out, dim=1).cpu().numpy()[0]
        pred = int(probs.argmax())
    labels = ["real", "ai_generated"]
    print("Prediction:", labels[pred], f" (prob_real={probs[0]:.3f}, prob_ai={probs[1]:.3f})")
    print("Model SHA256:", sha256_of_file(args.checkpoint))

if __name__ == "__main__":
    main()
