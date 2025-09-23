# app.py
import os
import json
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template, send_from_directory, url_for
from PIL import Image
import time
import uuid

import ultralytics



# Optional heavy deps for model2 features
try:
    from skimage.measure import label, regionprops
    from sklearn.cluster import DBSCAN
    ADVANCED_FEATURES = True
except ImportError:
    print("Warning: Advanced features disabled. Install scikit-image and scikit-learn for full functionality.")
    ADVANCED_FEATURES = False

# YOLO import
try:
    from ultralytics import YOLO  # 
    YOLO_AVAILABLE = True
    print("YOLO (ultralytics) successfully imported")
except ImportError:
    YOLO_AVAILABLE = False
    print("Warning: YOLO not available. Install ultralytics for crime scene detection functionality.")

app = Flask(__name__)

# ---------------- Config ----------------
# Windows absolute paths as provided
MODEL1_PATH = r"models/bloodstain_model.keras"
MODEL2_PATH = r"models/bloodstain_classifier1.keras"
MODEL2_JSON_PATH = r"models/bloodstain_details.json"


# YOLO model path - UPDATE THIS PATH TO YOUR YOLO MODEL
YOLO_MODEL_PATH = r"models/best.pt"  # Update this path

UPLOAD_FOLDER = os.environ.get("UPLOAD_FOLDER", "static/uploads")
RESULTS_FOLDER = "static/results"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp"}

# Create necessary folders
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)
os.makedirs("static", exist_ok=True)

# ---------------- Utilities ----------------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def save_upload(file_storage) -> str:
    """Save uploaded file to UPLOAD_FOLDER, deduplicate name if needed."""
    filename = os.path.basename(file_storage.filename)
    base, ext = os.path.splitext(filename)
    dest = os.path.join(UPLOAD_FOLDER, filename)
    i = 1
    while os.path.exists(dest):
        dest = os.path.join(UPLOAD_FOLDER, f"{base}_{i}{ext}")
        i += 1
    file_storage.save(dest)
    return dest

def preprocess_image_224_rgb(path: str) -> np.ndarray:
    """Read, convert to RGB, resize to 224x224, scale [0,1], add batch dim."""
    img = cv2.imread(path)
    if img is None:
        raise ValueError("Failed to read image")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)

# ---------------- Load models once ----------------
try:
    # Model 1 (ResNet-style)
    print(f"Loading Model 1 from: {MODEL1_PATH}")
    model1 = tf.keras.models.load_model(MODEL1_PATH)
    print("Model 1 loaded successfully")
    
    # Model 2 (CNN + JSON)
    print(f"Loading Model 2 from: {MODEL2_PATH}")
    model2 = tf.keras.models.load_model(MODEL2_PATH)
    print("Model 2 loaded successfully")
    
    # Load JSON metadata
    print(f"Loading JSON metadata from: {MODEL2_JSON_PATH}")
    with open(MODEL2_JSON_PATH, "r", encoding="utf-8") as jf:
        model2_meta = json.load(jf)
    print("JSON metadata loaded successfully")
    
except Exception as e:
    print(f"Error loading models: {e}")
    print("Make sure the model files exist at the specified paths")
    # Create dummy models for testing
    model1 = None
    model2 = None
    model2_meta = {}

# Load YOLO model
yolo_model = None
if YOLO_AVAILABLE:
    try:
        print(f"Loading YOLO model from: {YOLO_MODEL_PATH}")
        yolo_model = YOLO(YOLO_MODEL_PATH)
        print("YOLO model loaded successfully")
    except Exception as e:
        print(f"Error loading YOLO model: {e}")
        print("Make sure the YOLO model file exists at the specified path")

# Class label orders
MODEL1_CLASSES = [
    "Drop", "Flow", "Swipe", "Pool",
    "Pattern", "HighSpatter", "LowSpatter", "MediumSpatter",
]
MODEL2_CLASSES = list(model2_meta.keys()) if model2_meta else ["Unknown"]

# Static mapping from your model1 code
MODEL1_MAP = {
    "Drop": {"Weapon": "Sharp object/stabbing", "Impact": "Ground", "Movement": "Likely stationary"},
    "Flow": {"Weapon": "Blunt force", "Impact": "Torso/Head", "Movement": "Victim moved after injury"},
    "Swipe": {"Weapon": "Blunt force", "Impact": "Wall/Surface", "Movement": "Movement after impact"},
    "Pool": {"Weapon": "Heavy trauma", "Impact": "Ground", "Movement": "Stationary after impact"},
    "Pattern": {"Weapon": "Gunshot", "Impact": "Torso/Head", "Movement": "Likely stationary"},
    "HighSpatter": {"Weapon": "Gunshot", "Impact": "Wall/Surface", "Movement": "Minimal"},
    "LowSpatter": {"Weapon": "Blunt force", "Impact": "Ground", "Movement": "Limited movement"},
    "MediumSpatter": {"Weapon": "Blunt force", "Impact": "Torso/Head", "Movement": "Likely moved"},
}

# ---------------- Model2 helpers ----------------
def detect_bloodstain_features(image_path: str) -> np.ndarray:
    """Extract simple features for clustering-based movement analysis."""
    if not ADVANCED_FEATURES:
        return np.empty((0, 3))
        
    try:
        gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return np.empty((0, 3))
        _, binary = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)
        labeled = label(binary)
        feats = []
        for region in regionprops(labeled):
            feats.append([region.centroid[0], region.centroid[1], region.area])
        return np.array(feats)
    except Exception as e:
        print(f"Feature detection error: {e}")
        return np.empty((0, 3))

def analyze_movement(features: np.ndarray) -> str:
    """DBSCAN clusters on centroids; >1 non-noise cluster implies movement."""
    if not ADVANCED_FEATURES or features is None or len(features) < 2:
        return "Analysis unavailable"
        
    try:
        clustering = DBSCAN(eps=10, min_samples=2).fit(features[:, :2])
        labels = set(clustering.labels_)
        num_clusters = len([l for l in labels if l != -1])
        return "Movement detected" if num_clusters > 1 else "Likely stationary"
    except Exception as e:
        print(f"Movement analysis error: {e}")
        return "Analysis failed"

# ---------------- YOLO Detection Functions ----------------
def perform_yolo_detection(image_path: str, confidence_threshold: float = 0.5, mode: str = "standard"):
    """Perform YOLO detection on crime scene image."""
    if not YOLO_AVAILABLE or yolo_model is None:
        raise ValueError("YOLO model not available")
    
    try:
        # Perform inference
        results = yolo_model.predict(image_path, conf=confidence_threshold, verbose=False)
        
        detections = []
        total_confidence = 0
        
        for r in results:
            # Get the plot with bounding boxes
            im_array = r.plot()  # BGR numpy array
            im_rgb = cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB)  # Convert to RGB
            
            # Save the result image
            result_filename = f"detection_{uuid.uuid4().hex}.jpg"
            result_path = os.path.join(RESULTS_FOLDER, result_filename)
            
            # Convert RGB back to BGR for saving with cv2
            im_bgr = cv2.cvtColor(im_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(result_path, im_bgr)
            
            # Extract detection information
            if r.boxes is not None:
                for box in r.boxes:
                    conf = float(box.conf[0]) if hasattr(box.conf, '__getitem__') else float(box.conf)
                    cls = int(box.cls[0]) if hasattr(box.cls, '__getitem__') else int(box.cls)
                    
                    # Get class name (you may need to adjust this based on your model's classes)
                    class_name = yolo_model.names.get(cls, f"Class_{cls}") if hasattr(yolo_model, 'names') else f"Class_{cls}"
                    
                    detections.append({
                        "class": class_name,
                        "confidence": conf,
                        "bbox": box.xyxy[0].tolist() if hasattr(box.xyxy, '__getitem__') else box.xyxy.tolist()
                    })
                    total_confidence += conf
        
        avg_confidence = total_confidence / len(detections) if detections else 0
        
        return {
            "detections": detections,
            "total_detections": len(detections),
            "average_confidence": avg_confidence,
            "result_image_path": result_path,
            "result_image_url": url_for('serve_static', filename=f'results/{result_filename}')
        }
        
    except Exception as e:
        print(f"YOLO detection error: {e}")
        raise ValueError(f"Detection failed: {str(e)}")

# ---------------- Static file serving ----------------
@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files"""
    return send_from_directory('static', filename)

# ---------------- Page routes ----------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/blood-analysis")
def blood_analysis():
    return render_template("blood-analysis.html")

@app.route("/crime-scene-detection")
def crime_scene_detection():
    return render_template("crime-scene-detection.html")

@app.route("/favicon.ico")
def favicon():
    return "", 204

# ---------------- Unified prediction ----------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Debug: log incoming form keys for troubleshooting
        print("Form keys:", list(request.form.keys()))
        print("Files keys:", list(request.files.keys()))
        
        # Check for file in request
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded. Please select an image file."}), 400
            
        f = request.files["file"]
        if f.filename == "":
            return jsonify({"error": "No file selected. Please select an image file."}), 400
            
        if not allowed_file(f.filename):
            return jsonify({"error": "Invalid file type. Allowed: png, jpg, jpeg, gif, webp."}), 400

        # Check for model selection
        selected = (request.form.get("model") or "").strip()
        if selected not in {"1", "2"}:
            return jsonify({"error": "Invalid or missing model selector. Use model=1 or model=2."}), 400

        # Check if models are loaded
        if selected == "1" and model1 is None:
            return jsonify({"error": "Model 1 not available. Check server configuration."}), 500
        if selected == "2" and model2 is None:
            return jsonify({"error": "Model 2 not available. Check server configuration."}), 500

        # Save and preprocess image
        path = save_upload(f)
        try:
            img = preprocess_image_224_rgb(path)
        except Exception as e:
            try:
                os.remove(path)
            except Exception:
                pass
            return jsonify({"error": f"Preprocessing failed: {str(e)}"}), 400

        if selected == "1":
            # ----- Model 1 -----
            try:
                preds = model1.predict(img, verbose=0)
                idx = int(np.argmax(preds))
                conf = float(np.max(preds))
                label = MODEL1_CLASSES[idx] if idx < len(MODEL1_CLASSES) else str(idx)
                details = MODEL1_MAP.get(label, {})
                
                result = {
                    "model": "model1",
                    "Bloodstain Type": label,
                    "Confidence": conf,
                    "Confidence Label": None,
                    "Weapon Type": details.get("Weapon"),
                    "Impact": details.get("Impact"),
                    "Movement": details.get("Movement"),
                    "Extended": None,
                }
            except Exception as e:
                print(f"Model 1 prediction error: {e}")
                return jsonify({"error": f"Model 1 prediction failed: {str(e)}"}), 500

        else:
            # ----- Model 2 -----
            try:
                preds = model2.predict(img, verbose=0)
                idx = int(np.argmax(preds))
                conf = float(preds[0][idx])
                label = MODEL2_CLASSES[idx] if idx < len(MODEL2_CLASSES) else str(idx)
                extended = model2_meta.get(label, {})

                feats = detect_bloodstain_features(path)
                movement = analyze_movement(feats)

                confidence_level = None
                if isinstance(extended.get("Prediction"), dict):
                    confidence_level = extended["Prediction"].get("Confidence_Level")

                result = {
                    "model": "model2",
                    "Bloodstain Type": label,
                    "Confidence": conf,
                    "Confidence Label": confidence_level,
                    "Weapon Type": extended.get("Weapon_Details", {}),
                    "Impact": extended.get("Impact_Details", {}),
                    "Movement": movement,
                    "Extended": extended,
                }
            except Exception as e:
                print(f"Model 2 prediction error: {e}")
                return jsonify({"error": f"Model 2 prediction failed: {str(e)}"}), 500

        # Clean up uploaded file
        try:
            os.remove(path)
        except Exception as e:
            print(f"Warning: Could not remove uploaded file: {e}")

        return jsonify(result)

    except Exception as e:
        # Print error for debugging
        print("Exception in /predict:", str(e))
        return jsonify({"error": f"Server error: {str(e)}"}), 500

# ---------------- YOLO Crime Scene Detection ----------------
@app.route("/detect-boundaries", methods=["POST"])
def detect_boundaries():
    try:
        print("Crime scene detection request received")
        print("Form keys:", list(request.form.keys()))
        print("Files keys:", list(request.files.keys()))
        
        # Check if YOLO is available
        if not YOLO_AVAILABLE or yolo_model is None:
            return jsonify({"error": "YOLO detection not available. Check server configuration."}), 500
        
        # Check for file in request
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded. Please select an image file."}), 400
            
        f = request.files["file"]
        if f.filename == "":
            return jsonify({"error": "No file selected. Please select an image file."}), 400
            
        if not allowed_file(f.filename):
            return jsonify({"error": "Invalid file type. Allowed: png, jpg, jpeg, gif, webp."}), 400

        # Get detection parameters
        confidence_threshold = float(request.form.get("confidence", 0.5))
        detection_mode = request.form.get("mode", "standard")
        
        print(f"Detection parameters - Confidence: {confidence_threshold}, Mode: {detection_mode}")

        # Save uploaded image
        image_path = save_upload(f)
        
        try:
            # Copy original image to results folder for comparison
            original_filename = f"original_{uuid.uuid4().hex}.jpg"
            original_result_path = os.path.join(RESULTS_FOLDER, original_filename)
            
            # Read and save original image
            img = cv2.imread(image_path)
            cv2.imwrite(original_result_path, img)
            
            # Perform YOLO detection
            detection_results = perform_yolo_detection(
                image_path, 
                confidence_threshold=confidence_threshold, 
                mode=detection_mode
            )
            
            # Prepare response
            result = {
                "success": True,
                "original_image": url_for('serve_static', filename=f'results/{original_filename}'),
                "detected_image": detection_results["result_image_url"],
                "detections": detection_results["detections"],
                "total_detections": detection_results["total_detections"],
                "average_confidence": detection_results["average_confidence"],
                "parameters": {
                    "confidence_threshold": confidence_threshold,
                    "detection_mode": detection_mode
                }
            }
            
            print(f"Detection completed: {len(detection_results['detections'])} objects found")
            
            return jsonify(result)
            
        except Exception as e:
            print(f"Detection processing error: {e}")
            return jsonify({"error": f"Detection failed: {str(e)}"}), 500
            
        finally:
            # Clean up uploaded file
            try:
                os.remove(image_path)
            except Exception as e:
                print(f"Warning: Could not remove uploaded file: {e}")

    except Exception as e:
        print("Exception in /detect-boundaries:", str(e))
        return jsonify({"error": f"Server error: {str(e)}"}), 500

# ---------------- Error handlers ----------------
@app.errorhandler(404)
def not_found_error(error):
    return jsonify({"error": "Page not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

# ---------------- Main ----------------
if __name__ == "__main__":
    print("Starting Forensic Blood Pattern Analysis Tool...")
    print(f"Model 1 available: {model1 is not None}")
    print(f"Model 2 available: {model2 is not None}")
    print(f"YOLO model available: {yolo_model is not None}")
    print(f"Advanced features: {ADVANCED_FEATURES}")
    
    # Dev server; for production, run behind a WSGI server
    app.run(debug=True, host="0.0.0.0", port=5000)