import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

def _remove_background_and_stretch(gray_np, kernel_size=31, p_low=2, p_high=98):
    """
    - Estimate background with morphological opening (large kernel)
    - Subtract background to remove uneven illumination
    - Contrast-stretch using percentiles p_low/p_high (avoid clipping to 0/255 harshly)
    """
    # Ensure uint8
    gray = gray_np.astype(np.uint8)

    # Morphological opening to estimate background
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    background = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)

    # Subtract background (use cv2.subtract to avoid negative wrap)
    sub = cv2.subtract(gray, background)

    # Percentile contrast stretching
    lo = np.percentile(sub, p_low)
    hi = np.percentile(sub, p_high)
    if hi - lo < 1:
        lo, hi = sub.min(), sub.max()

    stretched = (sub.astype(np.float32) - float(lo)) * (255.0 / float(hi - lo))
    stretched = np.clip(stretched, 0, 255).astype(np.uint8)

    return stretched

def preprocess_fingerprint(image_bytes, img_size=224, enhance=False, save_debug=True):
    """
    Robust preprocessing for captured fingerprint images:
      1) load grayscale
      2) background remove (morphological opening)
      3) percentile contrast stretch (p2-p98)
      4) light denoise
      5) convert to 3-channel, resize
      6) ImageNet normalization -> tensor (1,3,H,W)
    """

    try:
        img = Image.open(image_bytes).convert("L")   # load as grayscale
    except Exception as e:
        print("Image load failed:", e)
        return None

    gray = np.array(img)

    # Step 1: remove background + stretch (reduces big 255 spike)
    processed = _remove_background_and_stretch(gray, kernel_size=31, p_low=2, p_high=98)

    # Step 2: light denoising (safe)
    processed = cv2.fastNlMeansDenoising(processed, h=6)

    # Optional enhancement toggle (kept False by default). If you set enhance=True, a very mild CLAHE:
    if enhance:
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8,8))
        processed = clahe.apply(processed)

    # Debug saving to visually inspect the effect
    if save_debug:
        try:
            Image.fromarray(processed).save("debug_after_contrast.png")
        except Exception:
            pass

    # Convert to 3-channel (model expects RGB input)
    rgb = cv2.merge([processed, processed, processed])
    pil_rgb = Image.fromarray(rgb)

    # Same normalization used in training
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225]
        )
    ])

    tensor = transform(pil_rgb).unsqueeze(0)  # (1,3,H,W)
    return tensor

# Keep a validate_image helper so app.py can import it
def validate_image(img_bytes):
    try:
        im = Image.open(img_bytes)
        im.verify()
        return True
    except:
        return False
