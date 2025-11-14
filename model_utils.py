import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import base64
from io import BytesIO
from PIL import Image

# Load model once at startup
MODEL_PATH = 'models/retinal_model.h5'
model = None

def load_trained_model():
    """Load the trained model"""
    global model
    try:
        model = load_model(MODEL_PATH)
        print("✅ Model loaded successfully")
        return True
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

def preprocess_image(image_file):
    """
    Preprocess uploaded image for model input
    
    Args:
        image_file: FileStorage object from Flask
    
    Returns:
        Preprocessed numpy array ready for model
    """
    # Read image file
    image_bytes = image_file.read()
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Convert BGR to RGB (OpenCV loads as BGR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize to model input size
    img_resized = cv2.resize(img, (224, 224))
    
    # Normalize pixel values to [0, 1]
    img_normalized = img_resized.astype(np.float32) / 255.0
    
    # Add batch dimension
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    return img_batch, img

def predict_disease(preprocessed_image):
    """
    Run model prediction
    
    Args:
        preprocessed_image: Preprocessed image array
    
    Returns:
        prediction label, confidence score
    """
    global model
    
    if model is None:
        load_trained_model()
    
    # Get prediction
    predictions = model.predict(preprocessed_image, verbose=0)
    
    # Get class probabilities
    healthy_prob = predictions[0][0]
    diseased_prob = predictions[0][1]
    
    # Determine label
    if healthy_prob > diseased_prob:
        label = "Healthy"
        confidence = healthy_prob * 100
    else:
        label = "Diseased"
        confidence = diseased_prob * 100
    
    return label, confidence

def generate_gradcam_heatmap(img_array, model, last_conv_layer_name='conv5_block3_out'):
    """
    Generate Grad-CAM heatmap for explainability
    
    Args:
        img_array: Preprocessed image
        model: Trained model
        last_conv_layer_name: Name of last conv layer
    
    Returns:
        Heatmap as numpy array
    """
    try:
        # Create a model that maps the input to the activations of the last conv layer
        grad_model = tf.keras.models.Model(
            [model.inputs],
            [model.get_layer(last_conv_layer_name).output, model.output]
        )
        
        # Compute gradient of top predicted class
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            loss = predictions[:, tf.argmax(predictions[0])]
        
        # Extract gradients
        grads = tape.gradient(loss, conv_outputs)
        
        # Pool gradients across spatial dimensions
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight the conv outputs by gradient importance
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Normalize heatmap
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        heatmap = heatmap.numpy()
        
        return heatmap
    
    except Exception as e:
        print(f"Grad-CAM generation failed: {e}")
        # Return empty heatmap if fails
        return np.zeros((7, 7))

def overlay_heatmap(original_img, heatmap, alpha=0.4):
    """
    Overlay Grad-CAM heatmap on original image
    
    Args:
        original_img: Original image (numpy array)
        heatmap: Grad-CAM heatmap
        alpha: Transparency factor
    
    Returns:
        Base64 encoded image string
    """
    # Resize heatmap to match image dimensions
    heatmap_resized = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
    
    # Convert heatmap to RGB colormap
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Ensure original image is uint8
    if original_img.dtype != np.uint8:
        original_img = (original_img * 255).astype(np.uint8)
    
    # Overlay heatmap on original image
    overlay = cv2.addWeighted(original_img, 1 - alpha, heatmap_colored, alpha, 0)
    
    # Convert to base64 for web display
    pil_img = Image.fromarray(overlay)
    buffered = BytesIO()
    pil_img.save(buffered, format="PNG")
    img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
    
    return f"data:image/png;base64,{img_base64}"

def process_retinal_scan(image_file):
    """
    Complete pipeline: preprocess, predict, generate heatmap
    
    Args:
        image_file: Uploaded file
    
    Returns:
        Dictionary with results
    """
    # Preprocess
    preprocessed_img, original_img = preprocess_image(image_file)
    
    # Predict
    label, confidence = predict_disease(preprocessed_img)
    
    # Generate Grad-CAM heatmap
    heatmap = generate_gradcam_heatmap(preprocessed_img, model)
    heatmap_overlay = overlay_heatmap(original_img, heatmap)
    
    return {
        'result': label,
        'confidence': round(confidence, 2),
        'heatmap': heatmap_overlay,
        'status': 'success'
    }