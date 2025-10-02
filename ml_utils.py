# ml_utils.py
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import cv2
import json
import os # Recommended import

# --- GLOBAL VARIABLES ---
VALIDATOR_MODEL = None
CLASSIFIER_MODEL = None
CLASS_NAMES = None

# Get the directory where this file (ml_utils.py) is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Build the path to the 'models' subfolder
MODELS_DIR = os.path.join(BASE_DIR, 'models')


# --- MODEL LOADING ---
def load_models_and_class_names():
    """Loads models and class names from the 'models' subfolder."""
    global VALIDATOR_MODEL, CLASSIFIER_MODEL, CLASS_NAMES
    try:
        if VALIDATOR_MODEL is None:
            model_path = os.path.join(MODELS_DIR, "validator_model.h5")
            VALIDATOR_MODEL = tf.keras.models.load_model(model_path)
        if CLASSIFIER_MODEL is None:
            model_path = os.path.join(MODELS_DIR, "classifier_model_best.h5")
            custom_objects = {"AdamW": tf.keras.optimizers.AdamW}
            CLASSIFIER_MODEL = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
        if CLASS_NAMES is None:
            json_path = os.path.join(MODELS_DIR, "class_names.json")
            with open(json_path, "r") as f:
                CLASS_NAMES = json.load(f)
        print("✅ Models and class names loaded successfully from 'models' folder.")
    except Exception as e:
        print(f"🚨 Error loading models or class names: {e}")
        raise e

# --- IMAGE PREPROCESSING ---
def preprocess_image(image, target_size):
    """Prepares an image for model prediction."""
    img = ImageOps.fit(image, target_size, Image.Resampling.LANCZOS)
    img_array = np.array(img)
    if img_array.shape[-1] == 4:
        img_array = img_array[..., :3]
    img_array = np.expand_dims(img_array, 0)
    return img_array / 255.0

# --- PREDICTION PIPELINE ---
def perform_prediction(image):
    """
    Validates and classifies a skin lesion image.
    Returns a dictionary with prediction results or an error message.
    """
    val_img_array = preprocess_image(image.copy(), (128, 128))
    val_pred = VALIDATOR_MODEL.predict(val_img_array, verbose=0)[0][0]

    if val_pred < 0.5:
        return {"error": "Validation Failed: This does not appear to be a clear skin lesion image."}

    cls_img_array = preprocess_image(image.copy(), (224, 224))
    preds = CLASSIFIER_MODEL.predict(cls_img_array, verbose=0)[0]
    
    predicted_class_index = np.argmax(preds)
    predicted_class_name = CLASS_NAMES[predicted_class_index]
    confidence = float(np.max(preds))
    heatmap = generate_gradcam_heatmap(CLASSIFIER_MODEL, cls_img_array, predicted_class_index)
    
    return {
        "success": True,
        "predicted_class": predicted_class_name,
        "confidence": confidence,
        "probabilities": preds.tolist(),
        "heatmap": heatmap,
        "class_names": CLASS_NAMES
    }

# --- *** NEW PRIZE-WINNING FEATURE: DERMOSCOPIC ANALYSIS *** ---
def analyze_dermoscopic_features(pil_image):
    """
    Analyzes an image for Asymmetry, Border Irregularity, and Color Variation.
    """
    # 1. Convert PIL image to OpenCV format and preprocess
    open_cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    
    # 2. Segment the lesion from the skin (using color thresholding in LAB space)
    lab_image = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab_image)
    _, threshold = cv2.threshold(a_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"error": "Could not segment lesion."}
    
    lesion_contour = max(contours, key=cv2.contourArea)
    
    # 3. Calculate Features
    # B: Border Irregularity (Polsby-Popper score)
    area = cv2.contourArea(lesion_contour)
    perimeter = cv2.arcLength(lesion_contour, True)
    if area == 0 or perimeter == 0:
        return {"error": "Invalid lesion contour for analysis."}
        
    border_irregularity_score = (perimeter ** 2) / (4 * np.pi * area)
    
    # C: Color Variation
    mask = np.zeros(open_cv_image.shape[:2], dtype="uint8")
    cv2.drawContours(mask, [lesion_contour], -1, 255, -1)
    mean_color, std_dev_color = cv2.meanStdDev(open_cv_image, mask=mask)
    color_variation_score = np.mean(std_dev_color)

    # A: Asymmetry
    x, y, w, h = cv2.boundingRect(lesion_contour)
    lesion_roi = mask[y:y+h, x:x+w]
    
    # Horizontal flip
    flipped_h = cv2.flip(lesion_roi, 1)
    diff_h = cv2.absdiff(lesion_roi, flipped_h)
    asymmetry_h = np.sum(diff_h) / (w * h * 255)
    
    # Vertical flip
    flipped_v = cv2.flip(lesion_roi, 0)
    diff_v = cv2.absdiff(lesion_roi, flipped_v)
    asymmetry_v = np.sum(diff_v) / (w * h * 255)
    
    asymmetry_score = (asymmetry_h + asymmetry_v) / 2.0

    # 4. Return qualitative assessment
    return {
        "asymmetry": {"score": f"{asymmetry_score:.3f}", "assessment": "High" if asymmetry_score > 0.1 else "Moderate" if asymmetry_score > 0.05 else "Low"},
        "border": {"score": f"{border_irregularity_score:.3f}", "assessment": "High" if border_irregularity_score > 1.5 else "Moderate" if border_irregularity_score > 1.2 else "Low"},
        "color": {"score": f"{color_variation_score:.3f}", "assessment": "High" if color_variation_score > 25 else "Moderate" if color_variation_score > 18 else "Low"}
    }
# --- END OF NEW FEATURE ---


# --- GRAD-CAM HEATMAP GENERATION ---
def generate_gradcam_heatmap(model, img_array, class_index):
    """Generates a Grad-CAM heatmap for model interpretability."""
    last_conv_layer_name = next((layer.name for layer in reversed(model.layers) if 'conv' in layer.name), None)
    if not last_conv_layer_name:
        return np.uint8(img_array[0] * 255)

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        inputs = tf.cast(img_array, tf.float32)
        (conv_outputs, predictions) = grad_model(inputs)
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None: return np.uint8(img_array[0] * 255)
        
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()

    original_img_cv = np.uint8(img_array[0] * 255)
    heatmap_resized = cv2.resize(heatmap, (original_img_cv.shape[1], original_img_cv.shape[0]))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    superimposed_img = cv2.addWeighted(original_img_cv, 0.6, heatmap_colored, 0.4, 0)
    
    return cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB)