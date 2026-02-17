# utils.py
import numpy as np
from PIL import Image
import hashlib
import cv2

def load_image(path, target_size=(224,224)):
    img = Image.open(path).convert("RGB")
    img = img.resize(target_size, Image.LANCZOS)
    return np.array(img)

def compute_fft_channel(rgb_np):
    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = np.log1p(np.abs(fshift))
    mag = magnitude_spectrum
    mag = (mag - mag.min()) / (mag.max() - mag.min() + 1e-9)
    mag = (mag * 255.0).astype(np.uint8)
    return mag

def build_input_from_rgb_and_fft(rgb_np):
    fft_ch = compute_fft_channel(rgb_np)
    R = rgb_np[:,:,0]
    G = rgb_np[:,:,1]
    combined = np.stack([R, G, fft_ch], axis=2)
    return combined

def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()
