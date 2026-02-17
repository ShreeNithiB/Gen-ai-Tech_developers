# detector.py
import os
from inference_model import predict_image
from utils import sha256_of_file

print("\n🧠 AI vs Real Image Detector")
print("-" * 35)

while True:
    img_path = input("\nEnter image path (jpg/png) or 'q' to quit: ").strip()

    if img_path.lower() == 'q':
        print("Exiting...")
        break

    if not os.path.exists(img_path):
        print("❌ File not found. Try again.")
        continue

    try:
        result, ai_prob = predict_image(img_path)
        img_hash = sha256_of_file(img_path)

        print("\n📌 Detection Result:", result)
        print(f"🤖 AI Probability: {ai_prob*100:.2f}%")
        print("🔐 Image SHA256:", img_hash)

    except Exception as e:
        print("⚠ Error processing image:", e)
