# app.py
# --- FINAL BACKEND - Loads modern, self-contained .keras models ---

import io
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from PIL import Image
from ultralytics import YOLO

# --- 1. LOAD THE MODELS FROM THE NEW .keras FILES ---
# This is a much more reliable method than loading from .h5 files.
try:
    yolo_model = YOLO('yolov8_orange_model.pt')
    print("--- YOLOv8 model loaded successfully! ---")

    orange_classifier_model = tf.keras.models.load_model('orange_classifier.keras')
    health_classifier_model = tf.keras.models.load_model('health_classifier.keras')
    severity_classifier_model = tf.keras.models.load_model('severity_classifier_balanced.keras')
    
    print("--- All TensorFlow .keras models loaded successfully! ---")

except Exception as e:
    print(f"!!! Error loading models: {e} !!!")
    yolo_model, orange_classifier_model, health_classifier_model, severity_classifier_model = None, None, None, None

# --- (The rest of the file is the same as before) ---
ORANGE_CLASSES = ['Not Orange', 'Orange']
HEALTH_CLASSES = ['Diseased', 'Healthy']
SEVERITY_CLASSES = ['Critical', 'Greening', 'Healthy', 'Mild', 'Moderate', 'Severe']

REMEDY_DATABASE = {
    'Healthy': "The orange appears healthy. Continue with regular monitoring and proper care.",
    'Mild': "Apply a copper-based fungicide. Prune affected branches and ensure good air circulation.",
    'Moderate': "Increase frequency of copper fungicide. Remove and destroy fallen leaves/fruit.",
    'Severe': "Aggressive treatment with systemic fungicide required. Consult a local agricultural agent.",
    'Critical': "Prune and burn infected twigs during dry weather. Apply a liquid copper fungicide spray.",
    'Greening': "There is no cure for greening (HLB). Remove the infected tree immediately to prevent spread. Strict, year-round psyllid population control is critical."
}

def analyze_image_pipeline(image_data):
    print("--- Image received, starting full analysis pipeline... ---")
    if not all([yolo_model, orange_classifier_model, health_classifier_model, severity_classifier_model]):
        return {"error": "One or more models are not loaded. Check server logs."}
    try:
        image_np = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
        results = yolo_model(img)
        if len(results[0].boxes) == 0:
            return {"status": "validation_failed", "message": "No fruit was detected in the image."}
        box = results[0].boxes[0].xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = box
        cropped_orange = img[y1:y2, x1:x2]
        pil_image = Image.fromarray(cv2.cvtColor(cropped_orange, cv2.COLOR_BGR2RGB))
        resized_image = pil_image.resize((224, 224))
        image_array = np.array(resized_image) / 255.0
        image_batch = np.expand_dims(image_array, axis=0)
        
        orange_pred = orange_classifier_model.predict(image_batch)[0][0]
        health_pred = health_classifier_model.predict(image_batch)[0][0]
        severity_pred = severity_classifier_model.predict(image_batch)
        
        orange_result = ORANGE_CLASSES[1] if orange_pred > 0.5 else ORANGE_CLASSES[0]
        if orange_result == 'Not Orange':
            return {"status": "validation_failed", "message": "The object detected is not an orange."}
            
        health_result = HEALTH_CLASSES[1] if health_pred > 0.5 else HEALTH_CLASSES[0]
        severity_result = SEVERITY_CLASSES[np.argmax(severity_pred[0])]
        
        if health_result == 'Healthy':
            severity_result = 'Healthy'
        
        remedy = REMEDY_DATABASE.get(severity_result, "No specific remedy found.")
        final_result = {
            "status": "success", "fruit_validation": orange_result,
            "health_status": health_result, "severity": severity_result, "remedy": remedy
        }
    except Exception as e:
        print(f"!!! Error during analysis pipeline: {e} !!!")
        return {"error": "An error occurred during image processing."}
    print(f"--- Analysis complete. Result: {final_result} ---")
    return final_result

app = Flask(__name__)
@app.route('/analyze', methods=['POST'])
def handle_analysis():
    if 'image' not in request.files: return jsonify({"error": "No image file provided"}), 400
    image_file = request.files['image']
    image_data = image_file.read()
    result = analyze_image_pipeline(image_data)
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0')
