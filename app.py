# backend/app.py
import os
import io
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory, abort
from flask_cors import CORS
from werkzeug.utils import secure_filename
from PIL import Image

# Local imports (adjust if your layout differs)
from model_loader import ModelLoader
from predict import BloodGroupPredictor
from utils import preprocess_fingerprint, validate_image

# Config
BASE_DIR = Path(__file__).resolve().parent.parent  # project root
BACKEND_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
UPLOADS_DIR = BACKEND_DIR / "uploads"
VIS_DIR = BASE_DIR / "visualizations"  # must match viz.create_all_visualizations default
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}

# Create folders
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

# Flask app
app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB

# Load models
print("Initializing models...")
model_loader = ModelLoader(models_dir=str(MODELS_DIR))
model_loader.load_all_models()
predictor = BloodGroupPredictor(model_loader)
print("Server ready!")

# ----------------------
# Helpers
# ----------------------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def make_visual_urls(vis_result: dict):
    """
    Convert file system paths returned by viz into safe HTTP URLs using '/visualizations/<ts>/<file>'.
    The viz.create_all_visualizations() creates files under VIS_DIR/<ts>/..., so map accordingly.
    """
    urls = {}
    for k, v in vis_result.items():
        if isinstance(v, dict):
            urls[k] = {}
            for kk, vv in v.items():
                if isinstance(vv, str) and vv:
                    try:
                        p = Path(vv).resolve()
                        # make sure file is under VIS_DIR
                        try:
                            rel = p.relative_to(VIS_DIR.resolve())
                            urls[k][kk] = f"/visualizations/{rel.as_posix()}"
                        except Exception:
                            # not under VIS_DIR — return the basename as info (not served)
                            urls[k][kk] = {"note": "file_not_served", "path": str(vv)}
                    except Exception:
                        urls[k][kk] = {"error": "invalid_path", "raw": str(vv)}
                else:
                    urls[k][kk] = v[k]
        else:
            if isinstance(v, str):
                try:
                    p = Path(v).resolve()
                    try:
                        rel = p.relative_to(VIS_DIR.resolve())
                        urls[k] = f"/visualizations/{rel.as_posix()}"
                    except Exception:
                        urls[k] = {"note": "file_not_served", "path": v}
                except Exception:
                    urls[k] = v
            else:
                urls[k] = v
    return urls

# ----------------------
# Routes
# ----------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "running",
        "message": "Blood Group Detection API with Visualizations",
        "endpoints": ["/health", "/predict", "/models", "/visualizations/<ts>/<file>"]
    })

@app.route("/health", methods=["GET"])
def health_check():
    available_models = model_loader.get_available_models()
    return jsonify({
        "status": "healthy",
        "models_loaded": available_models,
        "total_models": len(available_models)
    })

@app.route("/models", methods=["GET"])
def get_models_info():
    available = model_loader.get_available_models()
    return jsonify({
        "available_models": available,
        "total": len(available),
        "blood_groups": model_loader.blood_groups
    })

@app.route("/predict", methods=["POST"])
def predict():
    """
    POST multipart/form-data with 'image' file
    Returns JSON with prediction and visualization URLs (if created).
    """
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image file provided", "message": "Please upload an image file"}), 400

        file = request.files["image"]

        if file.filename == "":
            return jsonify({"error": "No file selected", "message": "Please select an image file"}), 400

        if not allowed_file(file.filename):
            return jsonify({"error": "Invalid file type", "message": f"Allowed types: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

        # Read bytes
        raw_bytes = file.read()
        if not raw_bytes:
            return jsonify({"error": "Empty file", "message": "Uploaded file is empty"}), 400

        # Validate image
        if not validate_image(io.BytesIO(raw_bytes)):
            return jsonify({"error": "Invalid image", "message": "File is not a valid image"}), 400

        # Save uploaded file (for debug/audit)
        filename = secure_filename(file.filename)
        saved_path = UPLOADS_DIR / filename
        with open(saved_path, "wb") as f:
            f.write(raw_bytes)

        # Keep a log copy (as log.bmp)
        try:
            with open(BACKEND_DIR / "log.bmp", "wb") as lf:
                lf.write(raw_bytes)
        except Exception as e:
            app.logger.debug("Failed writing log.bmp: %s", e)

        # Create PIL image for visuals
        try:
            raw_pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        except Exception as e:
            raw_pil = None
            app.logger.debug("Failed to create PIL image for visuals: %s", e)

        # Preprocess for model input
        file_bytes = io.BytesIO(raw_bytes)
        img_tensor = preprocess_fingerprint(file_bytes)
        if img_tensor is None:
            return jsonify({"error": "Preprocessing failed", "message": "Could not process the image"}), 500

        # Run prediction with visualizations
        result = predictor.predict(img_tensor, raw_pil_image=raw_pil, save_visuals=True)

        if result.get("final_prediction") is None:
            return jsonify({
                "error": "Prediction failed",
                "message": "No models available for prediction",
                "models": result.get("models", {})
            }), 500

        # Convert visual filesystem paths to served URLs if possible
        visuals = result.get("visualizations")
        visual_urls = None
        if visuals:
            visual_urls = make_visual_urls(visuals)

        response = {
            "success": True,
            "blood_group": result["final_prediction"],
            "confidence": result["confidence"],
            "models_used": result["num_models_used"],
            "individual_predictions": {
                "mobilenet": result["models"].get("mobilenet"),
                "resnet18": result["models"].get("resnet18"),
                "resnet50_svm": result["models"].get("resnet50_svm")
            },
        }

        if visual_urls:
            response["visualizations"] = visual_urls

        return jsonify(response), 200

    except Exception as e:
        app.logger.exception("Server error in /predict")
        return jsonify({"error": "Server error", "message": str(e)}), 500

# Serve visualization files under /visualizations/<path:relpath>
@app.route("/visualizations/<path:relpath>", methods=["GET"])
def serve_visualization(relpath):
    """
    Serve files saved under VIS_DIR.
    relpath must be relative to VIS_DIR (e.g. "<ts>/gradcam_mobilenet.png")
    """
    # Normalize and secure
    safe_rel = Path(relpath)
    # Prevent path traversal
    abs_path = (VIS_DIR / safe_rel).resolve()
    try:
        VIS_DIR_resolved = VIS_DIR.resolve()
    except Exception:
        return abort(404)
    # Ensure file is under VIS_DIR
    if not str(abs_path).startswith(str(VIS_DIR_resolved)):
        return abort(403)
    if not abs_path.exists():
        return abort(404)
    # send file from directory
    directory = str(abs_path.parent)
    filename = abs_path.name
    return send_from_directory(directory, filename, as_attachment=False)

# Handle file too large
@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "File too large", "message": "Maximum file size is 16MB"}), 413

# Run app
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("Blood Group Detection Server (with Visualizations)")
    print("=" * 50)
    print(f"Server running at: http://localhost:5000")
    print(f"Models loaded: {model_loader.get_available_models()}")
    print("=" * 50 + "\n")

    app.run(host="0.0.0.0", port=5000, debug=True)
