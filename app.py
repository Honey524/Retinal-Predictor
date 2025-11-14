from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import os
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter
from model_utils import load_trained_model, process_retinal_scan

app = Flask(__name__)

# Configuration
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# Ensure upload directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static/results', exist_ok=True)

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint for retinal scan prediction
    
    Expects: multipart/form-data with 'file' field
    Returns: JSON with prediction results
    """
    try:
        if 'file' not in request.files:
            return jsonify({'status': 'error','message': 'No file uploaded'}), 400

        file = request.files['file']

        if file.filename == '':
            return jsonify({'status': 'error','message': 'No file selected'}), 400

        if not allowed_file(file.filename):
            return jsonify({'status': 'error','message': 'Invalid file type. Please upload PNG, JPG, or JPEG'}), 400

        results = process_retinal_scan(file)

        # --- Generate severity ---
        confidence = results.get('confidence', 0)
        label = results.get('prediction', '').lower()

        # Rule 1: Confidence-based
        if confidence < 0.4:
            conf_severity = "Low"
        elif confidence < 0.7:
            conf_severity = "Moderate"
        else:
            conf_severity = "Severe"

        # Rule 2: Label-based
        if label == 'healthy':
            label_severity = "None"
        elif label == 'mild':
            label_severity = "Mild"
        elif label == 'moderate':
            label_severity = "Moderate"
        else:
            label_severity = "Severe"

        # Final severity decision
        final_severity = label_severity if label != 'healthy' else 'None'

        results['severity'] = final_severity
        results['confidence_based_severity'] = conf_severity

        # --- Generate PDF report ---
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.pagesizes import letter
        from datetime import datetime

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_path = f'static/results/report_{timestamp}.pdf'

        styles = getSampleStyleSheet()
        story = []

        story.append(Paragraph("AI Retinal Scan Report", styles['Title']))
        story.append(Spacer(1, 12))
        story.append(Paragraph(f"Prediction: {results['prediction']}", styles['Normal']))
        story.append(Paragraph(f"Confidence: {confidence:.2f}", styles['Normal']))
        story.append(Paragraph(f"Severity (label-based): {label_severity}", styles['Normal']))
        story.append(Paragraph(f"Severity (confidence-based): {conf_severity}", styles['Normal']))
        story.append(Paragraph(f"Final Severity: {final_severity}", styles['Normal']))
        story.append(Paragraph(f"Generated At: {timestamp}", styles['Normal']))

        doc = SimpleDocTemplate(report_path, pagesize=letter)
        doc.build(story)

        results['report_path'] = report_path

        return jsonify(results)(results), 200
        return jsonify(results), 200

    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({'status': 'error','message': f'Server error: {str(e)}'}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy','message': 'AI Retinal Predictor is running'}), 200

if __name__ == '__main__':
    print("=" * 50)
    print("🚀 Starting AI Retinal Scan Health Predictor")
    print("=" * 50)
    
    print("\n📦 Loading AI model...")
    if load_trained_model():
        print("✅ Model loaded successfully\n")
    else:
        print("⚠️  Warning: Model not loaded. Please check model file.\n")
    
    print("🌐 Server starting at http://localhost:5000")
    print("=" * 50 + "\n")

    app.run(debug=True, host='0.0.0.0', port=5000)
