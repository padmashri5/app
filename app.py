from flask import Flask, request, render_template, send_from_directory, jsonify
import os
import json
from pdf_to_images import crop_and_save_signatures_from_pdf
from verify import verify_signature, load_model, get_lookup_data

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['SIGNATURE_FOLDER'] = 'static/signatures'
app.config['REFERENCE_FOLDER'] = 'static/references'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['SIGNATURE_FOLDER'], exist_ok=True)
os.makedirs(app.config['REFERENCE_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload-pdf', methods=['POST'])
def upload_pdf():
    try:
        if 'pdf' not in request.files:
            return jsonify({"success": False, "error": "No file uploaded"}), 400
        
        file = request.files['pdf']
        if file.filename == '':
            return jsonify({"success": False, "error": "No file selected"}), 400
        
        if not file.filename.endswith('.pdf'):
            return jsonify({"success": False, "error": "Please upload a PDF file"}), 400

        # Save uploaded PDF
        pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(pdf_path)

        # Process the PDF to extract signatures
        model_path = "best.pt"
        output_folder = app.config['SIGNATURE_FOLDER']
        confidence_threshold = 0.25
        dpi = 300

        detected_signatures = crop_and_save_signatures_from_pdf(
            model_path, pdf_path, output_folder, confidence_threshold, dpi
        )

        return jsonify({
            "success": True,
            "message": f"PDF processed successfully. Found {len(detected_signatures)} signature(s).",
            "signatures": detected_signatures
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/verify-signature', methods=['POST'])
def verify_signature_route():
    try:
        data = request.get_json()
        signature_path = data.get('signature_path')
        claimed_name = data.get('claimed_name')
        threshold = float(data.get('threshold', 0.6))

        if not signature_path or not claimed_name:
            return jsonify({"success": False, "error": "Missing signature path or claimed name"}), 400

        # Verify the signature
        is_verified, distance, message = verify_signature(signature_path, claimed_name, threshold)

        return jsonify({
            "success": True,
            "verified": is_verified,
            "distance": distance,
            "message": message,
            "threshold": threshold
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/get-available-names', methods=['GET'])
def get_available_names():
    try:
        lookup_data = get_lookup_data()
        if lookup_data:
            names = list(lookup_data.keys())
            return jsonify({"success": True, "names": names})
        else:
            return jsonify({"success": True, "names": []})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/upload-reference', methods=['POST'])
def upload_reference():
    try:
        if 'reference' not in request.files or 'name' not in request.form:
            return jsonify({"success": False, "error": "Missing file or name"}), 400
        
        file = request.files['reference']
        name = request.form['name'].strip()
        
        if file.filename == '' or not name:
            return jsonify({"success": False, "error": "Please provide both file and name"}), 400

        # Save reference signature
        filename = f"{name}_reference.jpg"
        ref_path = os.path.join(app.config['REFERENCE_FOLDER'], filename)
        file.save(ref_path)

        # Add to lookup (this would normally update your database/pickle file)
        # For now, we'll just confirm the upload
        
        return jsonify({
            "success": True,
            "message": f"Reference signature for {name} uploaded successfully",
            "path": ref_path
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/signatures/<path:filename>')
def get_signature(filename):
    return send_from_directory(app.config['SIGNATURE_FOLDER'], filename)

@app.route('/references/<path:filename>')
def get_reference(filename):
    return send_from_directory(app.config['REFERENCE_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True)