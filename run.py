import os
from flask import Flask, jsonify, request, send_file
from app.database import init_db
from app.services.attendance_service import AttendanceService, PipelineUnavailableError
from app.utils.media_processor import base64_to_cv2, extract_frames_from_video
from werkzeug.utils import secure_filename
import cv2
import numpy as np

app = Flask(__name__, static_folder='frontend', static_url_path='/')
TMP_UPLOADS = os.path.join(os.path.dirname(__file__), 'tmp_uploads')
os.makedirs(TMP_UPLOADS, exist_ok=True)

@app.route('/')
def index():
    return app.send_static_file('index.html')

@app.route('/api/enroll', methods=['POST'])
def enroll_student():
    data = request.form
    frames = []
    
    # 1. Check for uploaded files (Debug Mode)
    if 'images' in request.files:
        files = request.files.getlist('images')
        for file in files:
            if file.filename:
                # Convert file stream to cv2 image
                file_bytes = np.frombuffer(file.read(), np.uint8)
                img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                if img is not None:
                    frames.append(img)
    
    # 2. Check for base64 frames (Webcam)
    for key, val in data.items():
        if key.startswith('frame_'):
            frames.append(base64_to_cv2(val))
            
    if not frames:
        return jsonify({"status": "error", "message": "No frames provided"}), 400

    try:
        success = AttendanceService.enroll_student(data, frames)
    except PipelineUnavailableError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 503

    if success:
        return jsonify({"status": "success", "message": "Enrolled successfully"})
    else:
        return jsonify({"status": "error", "message": "Failed to enroll"}), 400

@app.route('/api/attendance', methods=['POST'])
def process_attendance():
    media_files = request.files.getlist('media')
    if not media_files:
        return jsonify({"status": "error", "message": "No media files provided"}), 400
        
    branch = request.form.get('branch')
    academic_year = request.form.get('academic_year')
    
    frames = []
    
    for file in media_files:
        if not file.filename: continue
        
        filename = secure_filename(file.filename)
        filepath = os.path.join(TMP_UPLOADS, filename)
        file.save(filepath)
        
        # Preprocess file based on extension
        if filepath.lower().endswith(('.mp4', '.avi', '.mov')):
            frames.extend(extract_frames_from_video(filepath))
        else:
            img = cv2.imread(filepath)
            if img is not None:
                frames.append(img)
                
        # Remove original media strictly for privacy
        try:
            os.remove(filepath)
        except Exception as e:
            app.logger.warning(f"Failed to delete {filepath}: {e}")
        
    if not frames:
        return jsonify({"status": "error", "message": "Could not read media"}), 400

    try:
        data = AttendanceService.analyze_attendance_media(frames, branch, academic_year)
    except PipelineUnavailableError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 503

    return jsonify({
        "status": "success", 
        "results": data['results'],
        "annotated_image": data['annotated_image']
    })

@app.route('/api/attendance/confirm', methods=['POST'])
def confirm_attendance():
    data = request.json
    if not data or 'attendance_list' not in data:
        return jsonify({"status": "error", "message": "Invalid payload"}), 400
        
    job_id = AttendanceService.commit_attendance(data['attendance_list'])
    return jsonify({"status": "success", "job_id": job_id})

@app.route('/api/reports/<job_id>', methods=['GET'])
def get_report(job_id):
    report_path = os.path.join(TMP_UPLOADS, f"{job_id}.csv")
    if os.path.exists(report_path):
        return send_file(report_path, as_attachment=True, download_name=f"attendance_{job_id}.csv")
    return jsonify({"status": "error", "message": "Report not found"}), 404

if __name__ == '__main__':
    # Initialize the database on startup
    init_db()
    app.run(debug=True, host='0.0.0.0', port=5000)
