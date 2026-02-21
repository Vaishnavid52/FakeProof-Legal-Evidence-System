from flask import Flask, request, render_template, jsonify, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
from datetime import datetime
import json

# Import all detectors
from detectors.document_detector import DocumentForgerDetector
from detectors.deepfake_detector import DeepfakeDetector
from detectors.audio_detector import AudioManipulationDetector
from detectors.contract_detector import AIContractDetector

app = Flask(__name__)
CORS(app)

# Configuration
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['REPORTS_FOLDER'] = 'reports'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size

# Allowed file extensions
ALLOWED_DOCUMENTS = {'png', 'jpg', 'jpeg', 'pdf', 'tiff', 'bmp', 'gif'}
ALLOWED_VIDEOS = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}
ALLOWED_AUDIO = {'mp3', 'wav', 'ogg', 'm4a', 'flac', 'aac'}

# Create necessary folders
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['REPORTS_FOLDER'], exist_ok=True)

def allowed_file(filename, file_type):
    """Check if file extension is allowed"""
    if '.' not in filename:
        return False
    
    ext = filename.rsplit('.', 1)[1].lower()
    
    if file_type == 'document':
        return ext in ALLOWED_DOCUMENTS
    elif file_type == 'video':
        return ext in ALLOWED_VIDEOS
    elif file_type == 'audio':
        return ext in ALLOWED_AUDIO
    
    return False

@app.route('/')
def index():
    """Main dashboard"""
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze_evidence():
    """
    Main endpoint for evidence analysis
    Accepts: document, video, audio, or contract files
    """
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        evidence_type = request.form.get('evidence_type', 'auto')
        
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400
        
        # Secure the filename
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        # Save file
        file.save(filepath)
        
        print(f"\n{'='*70}")
        print(f"📥 FILE UPLOADED: {filename}")
        print(f"📊 Evidence Type: {evidence_type}")
        print(f"{'='*70}")
        
        # Detect evidence type if auto
        if evidence_type == 'auto':
            evidence_type = detect_evidence_type(filename)
            print(f"🔍 Auto-detected type: {evidence_type}")
        
        # Route to appropriate detector
        results = None
        
        if evidence_type == 'document':
            if not allowed_file(filename, 'document'):
                return jsonify({'error': 'Invalid document format. Allowed: png, jpg, jpeg, pdf, tiff'}), 400
            detector = DocumentForgerDetector()
            results = detector.analyze_document(filepath)
        
        elif evidence_type == 'video':
            if not allowed_file(filename, 'video'):
                return jsonify({'error': 'Invalid video format. Allowed: mp4, avi, mov, mkv'}), 400
            detector = DeepfakeDetector()
            results = detector.analyze_video(filepath)
        
        elif evidence_type == 'audio':
            if not allowed_file(filename, 'audio'):
                return jsonify({'error': 'Invalid audio format. Allowed: mp3, wav, ogg, m4a, flac'}), 400
            detector = AudioManipulationDetector()
            results = detector.analyze_audio(filepath)
        
        elif evidence_type == 'contract':
            if not allowed_file(filename, 'document'):
                return jsonify({'error': 'Invalid contract format. Allowed: png, jpg, jpeg, pdf'}), 400
            detector = AIContractDetector()
            results = detector.analyze_contract(filepath)
        
        else:
            return jsonify({'error': f'Unknown evidence type: {evidence_type}'}), 400
        
        # Check if analysis returned an error
        if 'error' in results:
            return jsonify(results), 500
        
        # Add metadata
        results['evidence_type'] = evidence_type
        results['upload_time'] = datetime.now().isoformat()
        results['file_size'] = os.path.getsize(filepath)
        
        # Save results to JSON
        results_filename = f"analysis_{timestamp}.json"
        results_path = os.path.join(app.config['REPORTS_FOLDER'], results_filename)
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        results['report_path'] = results_path
        
        print(f"\n✅ ANALYSIS COMPLETED SUCCESSFULLY")
        print(f"📄 Report saved: {results_filename}")
        print(f"{'='*70}\n")
        
        return app.response_class(
            response=json.dumps(results, default=str),
            status=200,
             mimetype='application/json')
    
    except Exception as e:
        print(f"\n❌ CRITICAL ERROR in analyze_evidence:")
        print(f"   Error: {str(e)}")
        print(f"   Type: {type(e).__name__}")
        print(f"{'='*70}\n")
        
        import traceback
        traceback.print_exc()
        
        return jsonify({
            'error': f'Analysis failed: {str(e)}',
            'error_type': type(e).__name__
        }), 500

def detect_evidence_type(filename):
    """Auto-detect evidence type from filename"""
    ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
    
    if ext in ALLOWED_DOCUMENTS:
        return 'document'
    elif ext in ALLOWED_VIDEOS:
        return 'video'
    elif ext in ALLOWED_AUDIO:
        return 'audio'
    else:
        return 'document'  # Default

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'online',
        'service': 'FakeProof - Legal Evidence Verification',
        'version': '1.0.0',
        'timestamp': datetime.now().isoformat(),
        'supported_types': ['document', 'video', 'audio', 'contract']
    })

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get analysis statistics"""
    try:
        reports = os.listdir(app.config['REPORTS_FOLDER'])
        total_analyses = len([f for f in reports if f.endswith('.json')])
        
        return jsonify({
            'total_analyses': total_analyses,
            'supported_evidence_types': 5,
            'system_status': 'operational'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n" + "="*70)
    print("⚖️  FAKEPROOF - LEGAL EVIDENCE VERIFICATION SYSTEM")
    print("="*70)
    print("🏛️  Serving Indian Courts & Legal System")
    print("="*70)
    print(f"📡 Web Dashboard:  http://localhost:5000")
    print(f"📡 API Endpoint:   http://localhost:5000/api/analyze")
    print(f"📡 Health Check:   http://localhost:5000/api/health")
    print("="*70)
    print("✅ Server ready! Press Ctrl+C to stop.")
    print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
