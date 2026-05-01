import os
import cv2
import base64
import uuid
import datetime
import numpy as np
from scipy.optimize import linear_sum_assignment
from werkzeug.utils import secure_filename
from app.database import get_db_connection
from app.utils.math_utils import cosine_similarity
from app.models.ai_pipeline import AIPipeline
import logging

logging.basicConfig(level=logging.INFO)
_pipeline = None
_pipeline_init_error = None


class PipelineUnavailableError(RuntimeError):
    """Raised when the AI pipeline cannot be initialized."""


def _get_pipeline():
    global _pipeline, _pipeline_init_error
    if _pipeline is None:
        if _pipeline_init_error is not None:
            raise PipelineUnavailableError(str(_pipeline_init_error))
        try:
            _pipeline = AIPipeline()
        except Exception as exc:
            _pipeline_init_error = exc
            raise PipelineUnavailableError(str(exc)) from exc
    return _pipeline


def _normalize_embedding(embedding: np.ndarray | None) -> np.ndarray | None:
    if embedding is None:
        return None

    embedding = embedding.astype(np.float32)
    norm = np.linalg.norm(embedding)
    if norm == 0:
        return embedding
    return embedding / norm


def _bbox_area(bbox: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def _bbox_center_score(bbox: tuple[int, int, int, int], frame_shape: tuple[int, ...]) -> float:
    frame_h, frame_w = frame_shape[:2]
    if frame_h <= 0 or frame_w <= 0:
        return 0.0

    x1, y1, x2, y2 = bbox
    box_cx = (x1 + x2) / 2.0
    box_cy = (y1 + y2) / 2.0
    frame_cx = frame_w / 2.0
    frame_cy = frame_h / 2.0

    distance = np.hypot(box_cx - frame_cx, box_cy - frame_cy)
    max_distance = np.hypot(frame_cx, frame_cy)
    if max_distance == 0:
        return 0.0

    return max(0.0, 1.0 - (distance / max_distance))


def _select_primary_face(detected_items: list, frame_shape: tuple[int, ...], reference_embedding: np.ndarray | None = None):
    if not detected_items:
        return None

    max_area = max(_bbox_area(item["bbox"]) for item in detected_items) or 1
    ranked = []
    for item in detected_items:
        area_score = _bbox_area(item["bbox"]) / max_area
        center_score = _bbox_center_score(item["bbox"], frame_shape)
        if reference_embedding is None:
            combined_score = (0.7 * area_score) + (0.3 * center_score)
        else:
            similarity_score = max(0.0, cosine_similarity(item["embedding"], reference_embedding))
            combined_score = (0.45 * area_score) + (0.2 * center_score) + (0.35 * similarity_score)

        ranked.append((combined_score, item))

    ranked.sort(key=lambda entry: entry[0], reverse=True)
    best_score, best_item = ranked[0]

    if reference_embedding is None and len(ranked) > 1:
        second_score = ranked[1][0]
        if best_score - second_score < 0.08:
            logging.info("Skipping ambiguous enrollment frame with multiple similar faces.")
            return None

    return best_item



EMBEDDINGS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'embeddings')
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

class AttendanceService:
    @staticmethod
    def enroll_student(student_data: dict, cv2_frames: list) -> bool:
        roll_num = student_data.get('roll_number')
        if not roll_num or not cv2_frames:
            return False
            
        all_embeddings = []
        pipeline = _get_pipeline()
        reference_embedding = None
        for frame in cv2_frames:
            detected_items = pipeline.process_frame(frame)
            selected_face = _select_primary_face(detected_items, frame.shape, reference_embedding)
            if selected_face is None:
                continue

            selected_embedding = _normalize_embedding(selected_face["embedding"])
            if selected_embedding is None:
                continue

            all_embeddings.append(selected_embedding)
            reference_embedding = _normalize_embedding(np.mean(all_embeddings, axis=0))
                
        if not all_embeddings:
            logging.error("No faces detected in enrollment frames.")
            return False
            
        # Average the embeddings
        avg_embedding = np.mean(all_embeddings, axis=0).astype(np.float32)
        avg_norm = np.linalg.norm(avg_embedding)
        if avg_norm > 0:
            avg_embedding = avg_embedding / avg_norm
        embedding_backend = pipeline.embedding_backend
        
        # Save to disk
        file_path = os.path.join(EMBEDDINGS_DIR, f"{roll_num}.npy")
        np.save(file_path, avg_embedding)
        
        # Save metadata to DB
        conn = get_db_connection()
        cursor = conn.cursor()
        try:
            cursor.execute('''
                INSERT INTO students (name, roll_number, branch, academic_year, embedding_path, embedding_backend)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                student_data['name'],
                roll_num,
                student_data['branch'],
                student_data['academic_year'],
                file_path,
                embedding_backend,
            ))
            conn.commit()
        except Exception as e:
            logging.error(f"DB Error: {e}")
            return False
        finally:
            conn.close()
            
        return True

    @staticmethod
    def analyze_attendance_media(cv2_frames: list, branch: str = None, academic_year: str = None):
        """
        Process frames to find matches and return list of attendance statuses plus annotated image.
        """
        conn = get_db_connection()
        cursor = conn.cursor()
        pipeline = _get_pipeline()
        active_backend = pipeline.embedding_backend
        threshold = pipeline.match_threshold
        match_margin = float(os.getenv("AAS_ARCFACE_MATCH_MARGIN", "0.05"))
        soft_threshold = float(os.getenv("AAS_ARCFACE_SOFT_MATCH_THRESHOLD", str(max(threshold - 0.06, 0.36))))
        soft_margin = float(os.getenv("AAS_ARCFACE_SOFT_MATCH_MARGIN", "0.03"))
        soft_min_frames = max(1, int(os.getenv("AAS_ARCFACE_SOFT_MIN_FRAMES", "2")))
        soft_avg_threshold = float(os.getenv("AAS_ARCFACE_SOFT_AVG_THRESHOLD", str(max(threshold - 0.03, 0.39))))
        global_threshold = max(threshold + 0.03, 0.46)
        
        # Load enrolled students with optional filtering
        query = "SELECT id, name, roll_number, embedding_path, COALESCE(embedding_backend, 'arcface') AS embedding_backend FROM students"
        params = []
        
        filters = []
        if branch:
            filters.append("branch = ?")
            params.append(branch)
        if academic_year:
            filters.append("academic_year = ?")
            params.append(academic_year)
            
        if filters:
            query += " WHERE " + " AND ".join(filters)
            
        cursor.execute(query, params)
        students = cursor.fetchall()
        
        enrolled_data = []
        for s in students:
            student_backend = s["embedding_backend"] or "adaface"
            if student_backend != active_backend:
                continue
            if os.path.exists(s['embedding_path']):
                vec = np.load(s['embedding_path'])
                enrolled_data.append((s, vec))

        enrolled_lookup = {student["id"]: (student, embedding) for student, embedding in enrolled_data}

        total_students = len(students)
        if total_students > 0 and not enrolled_data:
            logging.warning(
                "No enrolled embeddings are compatible with the active recognition backend '%s'. "
                "Existing students may need to be re-enrolled.",
                active_backend,
            )
        
        present_students_conf = {} # Map student ID to their best confidence score
        
        # 1. Multi-Pass Processing to Build Global Identity
        # Collect results from all frames
        session_results = []
        global_identity_map = {} # student_id -> {student_info, best_sim, emb}
        soft_identity_evidence = {}

        for frame_idx, frame in enumerate(cv2_frames):
            detected_items = pipeline.process_frame(frame)
            
            # Build full similarity matrix once: rows=detected faces, cols=enrolled students
            frame_assignments = {}
            n_faces = len(detected_items)
            n_enrolled = len(enrolled_data)

            if n_faces > 0 and n_enrolled > 0:
                sim_matrix = np.array([
                    [cosine_similarity(item['embedding'], emb) for _, emb in enrolled_data]
                    for item in detected_items
                ], dtype=np.float32)

                # Soft evidence: per-face best match (no conflict resolution needed here)
                for i, item in enumerate(detected_items):
                    best_j = int(np.argmax(sim_matrix[i]))
                    best_sim = float(sim_matrix[i, best_j])
                    other_sims = np.delete(sim_matrix[i], best_j)
                    second_best = float(np.max(other_sims)) if len(other_sims) > 0 else -1.0
                    margin = best_sim - second_best if second_best >= 0 else best_sim

                    if best_sim >= soft_threshold and margin >= soft_margin:
                        student = enrolled_data[best_j][0]
                        s_id = student['id']
                        evidence = soft_identity_evidence.setdefault(s_id, {
                            'student': student,
                            'best_sim': -1.0,
                            'best_emb': None,
                            'total_sim': 0.0,
                            'frames': set(),
                        })
                        if frame_idx not in evidence['frames']:
                            evidence['frames'].add(frame_idx)
                            evidence['total_sim'] += best_sim
                        if best_sim > evidence['best_sim']:
                            evidence['best_sim'] = best_sim
                            evidence['best_emb'] = item['embedding']

                # Hungarian algorithm: globally optimal face→student assignment
                row_ind, col_ind = linear_sum_assignment(-sim_matrix)

                for i, j in zip(row_ind, col_ind):
                    sim = float(sim_matrix[i, j])
                    row_sims = sim_matrix[i].copy()
                    row_sims[j] = -np.inf
                    second_best = float(np.max(row_sims)) if n_enrolled > 1 else -1.0
                    margin = sim - second_best if second_best >= 0 else sim

                    if sim < threshold or margin < match_margin:
                        continue

                    student = enrolled_data[j][0]
                    s_id = student['id']
                    frame_assignments[i] = {
                        'bbox_idx': i,
                        'student': student,
                        'sim': sim,
                        'emb': detected_items[i]['embedding'],
                    }

                    if s_id not in global_identity_map or sim > global_identity_map[s_id]['best_sim']:
                        global_identity_map[s_id] = {
                            'student': student,
                            'best_sim': sim,
                            'emb': detected_items[i]['embedding'],
                        }
            
            session_results.append({
                'frame': frame,
                'detected_items': detected_items,
                'frame_assignments': frame_assignments
            })

        for s_id, evidence in soft_identity_evidence.items():
            avg_sim = evidence['total_sim'] / max(1, len(evidence['frames']))
            if s_id in global_identity_map:
                continue
            if len(evidence['frames']) < soft_min_frames:
                continue
            if evidence['best_sim'] < soft_threshold or avg_sim < soft_avg_threshold:
                continue

            global_identity_map[s_id] = {
                'student': evidence['student'],
                'best_sim': evidence['best_sim'],
                'emb': evidence['best_emb'],
            }
            
        # 2. Select the Best Reference Frame (most identified people)
        best_idx = 0
        max_matches = -1
        for i, res in enumerate(session_results):
            if len(res['frame_assignments']) > max_matches:
                max_matches = len(res['frame_assignments'])
                best_idx = i
        
        # Use a copy of the best frame for annotation
        reference_res = session_results[best_idx]
        anno_frame = reference_res['frame'].copy()
        final_frame_students = set()
        
        # 3. Annotate with Global Persistence
        for i, item in enumerate(reference_res['detected_items']):
            bbox = item['bbox']
            label = "Unknown"
            color = (0, 0, 255) # Red
            
            if i in reference_res['frame_assignments']:
                # Confidence match in this specific frame
                match = reference_res['frame_assignments'][i]
                s_info = match['student']
                sim = match['sim']
                label = f"{s_info['name']} ({int(sim*100)}%)"
                color = (0, 255, 0) # Green
                final_frame_students.add(s_info['id'])
                
                # Update summary statistics
                s_id = s_info['id']
                if s_id not in present_students_conf or sim > present_students_conf[s_id]:
                    present_students_conf[s_id] = float(sim)
            else:
                # GLOBAL PERSISTENCE: Check if this "Unknown" box matches anyone recognized in other frames
                d_emb = item['embedding']
                best_global_sim = -1
                best_global_student = None
                
                for s_id, g_info in global_identity_map.items():
                    if s_id in final_frame_students:
                        continue

                    enrolled_match = enrolled_lookup.get(s_id)
                    if enrolled_match is None:
                        continue

                    _, enrolled_embedding = enrolled_match
                    g_sim = cosine_similarity(d_emb, enrolled_embedding)
                    if g_sim > global_threshold and g_sim > best_global_sim:
                        best_global_sim = g_sim
                        best_global_student = g_info['student']
                
                if best_global_student:
                    label = f"{best_global_student['name']} (Global)"
                    color = (0, 255, 0) # Green
                    final_frame_students.add(best_global_student['id'])
                    
                    # Update summary statistics
                    gs_id = best_global_student['id']
                    if gs_id not in present_students_conf or best_global_sim > present_students_conf[gs_id]:
                        present_students_conf[gs_id] = float(best_global_sim)
                
            # Draw box
            cv2.rectangle(anno_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            
            # Draw label background
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(anno_frame, (bbox[0], bbox[1] - 20), (bbox[0] + label_w, bbox[1]), color, -1)
            
            # Draw label text
            cv2.putText(anno_frame, label, (bbox[0], bbox[1]-5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        # 4. Add "Also Present" Sidebar Overlay
        # Find students who were marked present globally but are NOT in this specific frame
        missing_elsewhere = []
        for s_id, g_info in global_identity_map.items():
            if s_id not in final_frame_students:
                missing_elsewhere.append(g_info['student']['name'])
                # Ensure they are in the final report list too
                if s_id not in present_students_conf:
                    present_students_conf[s_id] = float(g_info['best_sim'])

        if missing_elsewhere:
            h, w = anno_frame.shape[:2]
            overlay_w = 200
            # Draw darkened overlay on the right
            overlay_rect = np.zeros_like(anno_frame[0:h, w-overlay_w:w])
            anno_frame[0:h, w-overlay_w:w] = cv2.addWeighted(anno_frame[0:h, w-overlay_w:w], 0.4, overlay_rect, 0.6, 0)
            
            cv2.putText(anno_frame, "ALSO DETECTED:", (w-overlay_w+10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            for idx, m_name in enumerate(missing_elsewhere):
                y_pos = 60 + (idx * 25)
                if y_pos > h - 20: break # Avoid overflow
                cv2.putText(anno_frame, f"- {m_name}", (w-overlay_w+15, y_pos), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Final B64 encoding
        _, buffer = cv2.imencode('.jpg', anno_frame)
        annotated_image_b64 = base64.b64encode(buffer).decode('utf-8')
                        
        conn.close()
        
        results = []
        all_confidences = []
        for student, _ in enrolled_data:
            s_id = student['id']
            is_present = s_id in present_students_conf
            confidence = present_students_conf[s_id] if is_present else 0.0
            
            if is_present:
                all_confidences.append(confidence)
                
            results.append({
                "id": s_id,
                "roll_number": student['roll_number'],
                "name": student['name'],
                "status": "Present" if is_present else "Absent",
                "confidence": round(confidence * 100, 2)
            })
            
        overall_accuracy = np.mean(all_confidences) if all_confidences else 0.0
            
        return {
            "results": results,
            "annotated_image": annotated_image_b64,
            "overall_accuracy": round(float(overall_accuracy) * 100, 2)
        }

    @staticmethod
    def commit_attendance(attendance_list: list):
        """
        Commit the manual verification list to DB and generate CSV report.
        """
        conn = get_db_connection()
        cursor = conn.cursor()
        
        job_id = str(uuid.uuid4())
        report_path = os.path.join(os.path.dirname(__file__), '..', '..', 'tmp_uploads', f"{job_id}.csv")
        
        # Generate CSV and write logs
        with open(report_path, 'w') as f:
            f.write("Roll Number,Name,Date,Time,Status\n")
            now = datetime.datetime.now()
            date_str = now.strftime('%Y-%m-%d')
            time_str = now.strftime('%H:%M:%S')
            
            for student in attendance_list:
                status = student.get('status', 'Absent')
                f.write(f"{student['roll_number']},{student['name']},{date_str},{time_str},{status}\n")
                
                # Log to DB
                cursor.execute('''
                    INSERT INTO attendance_logs (student_id, roll_number, status)
                    VALUES (?, ?, ?)
                ''', (student['id'], student['roll_number'], status))
                
        conn.commit()
        conn.close()
        
        return job_id
