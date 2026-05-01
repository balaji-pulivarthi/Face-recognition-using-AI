import cv2
import numpy as np
import logging
import os
import shutil
import zipfile
from ultralytics import YOLO
from ultralytics.models.sam import Predictor as SAMPredictor

class YOLOv11FaceWrapper:
    def __init__(self, weights_path=None, conf=None):
        self.weights_path = self._resolve_weights_path(weights_path)
        self.model = YOLO(self.weights_path)
        self.conf = float(os.getenv("AAS_FACE_DET_CONF", "0.18")) if conf is None else conf
        self.imgsz = int(os.getenv("AAS_FACE_DET_IMGSZ", "1280"))
        self.upscale_factor = float(os.getenv("AAS_FACE_DET_UPSCALE", "1.5"))
        self.face_class_ids = self._detect_face_class_ids()
        logging.info(f"Initialized YOLOv11 face detector from {self.weights_path}")

    def _resolve_weights_path(self, weights_path):
        if weights_path:
            return weights_path

        env_path = os.getenv("AAS_FACE_MODEL_PATH")
        if env_path:
            if os.path.exists(env_path):
                return env_path
            logging.warning(
                "AAS_FACE_MODEL_PATH is set but the file was not found: %s. Falling back to local weight search.",
                env_path,
            )

        candidates = [
            "weights/yolov11-face.pt",
            "weights/yolov11-face-model.pt",
            "weights/yolo11n-face.pt",
            "weights/yolov11n-face.pt",
            "weights/yolo11s-face.pt",
            "weights/yolov11s-face.pt",
            "yolov11-face.pt",
            "yolov11-face-model.pt",
            "yolo11n-face.pt",
            "yolo11s-face.pt",
        ]

        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate

        raise FileNotFoundError(
            "YOLOv11 face weights were not found. Place a YOLOv11 face checkpoint at "
            "'weights/yolov11-face-model.pt' or 'weights/yolo11n-face.pt', or set "
            "AAS_FACE_MODEL_PATH to a valid checkpoint path."
        )

    def _detect_face_class_ids(self):
        names = getattr(self.model, "names", {}) or {}
        if isinstance(names, list):
            names = {idx: name for idx, name in enumerate(names)}

        face_ids = []
        for idx, name in names.items():
            label = str(name).strip().lower()
            if "face" in label or "head" in label:
                face_ids.append(int(idx))

        return set(face_ids)

    def _collect_bboxes(self, results) -> list:
        bboxes = []
        names = getattr(self.model, "names", {}) or {}
        is_single_class_model = len(names) == 1

        for r in results:
            for i, box in enumerate(r.boxes.xyxy):
                cls = int(r.boxes.cls[i])
                if self.face_class_ids and cls not in self.face_class_ids:
                    continue
                if not self.face_class_ids and not is_single_class_model:
                    continue

                b = box.cpu().numpy()
                bboxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3])))

        if not bboxes and not self.face_class_ids and not is_single_class_model:
            logging.warning(
                "YOLOv11 model did not expose a face class. Add a YOLOv11 face checkpoint "
                "such as 'weights/yolo11n-face.pt' or set AAS_FACE_MODEL_PATH."
            )
        return bboxes

    def _iou(self, box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        if inter_area == 0:
            return 0.0

        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter_area
        if union <= 0:
            return 0.0
        return inter_area / union

    def _merge_bboxes(self, primary: list, secondary: list, iou_threshold: float = 0.45) -> list:
        merged = list(primary)
        for candidate in secondary:
            if all(self._iou(candidate, existing) < iou_threshold for existing in merged):
                merged.append(candidate)
        return merged

    def detect_faces(self, image: np.ndarray) -> list:
        """
        Returns a list of face bounding boxes in `(x1, y1, x2, y2)` format.
        """
        results = self.model(image, conf=self.conf, imgsz=self.imgsz, verbose=False)
        bboxes = self._collect_bboxes(results)

        if self.upscale_factor > 1.0:
            height, width = image.shape[:2]
            scaled_w = max(1, int(width * self.upscale_factor))
            scaled_h = max(1, int(height * self.upscale_factor))
            upscaled = cv2.resize(image, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
            upscaled_results = self.model(upscaled, conf=self.conf, imgsz=self.imgsz, verbose=False)
            upscaled_bboxes = []
            for bbox in self._collect_bboxes(upscaled_results):
                x1, y1, x2, y2 = bbox
                upscaled_bboxes.append((
                    int(x1 / self.upscale_factor),
                    int(y1 / self.upscale_factor),
                    int(x2 / self.upscale_factor),
                    int(y2 / self.upscale_factor),
                ))
            bboxes = self._merge_bboxes(bboxes, upscaled_bboxes)

        bboxes.sort(key=lambda bbox: (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), reverse=True)
        return bboxes

class SAMWrapper:
    def __init__(self, weights_path=None):
        self.weights_path = self._resolve_weights_path(weights_path)
        overrides = dict(
            conf=0.25,
            task="segment",
            mode="predict",
            imgsz=1024,
            model=self.weights_path,
        )
        self.predictor = SAMPredictor(overrides=overrides)
        logging.info(f"Initialized MobileSAM segmenter from {self.weights_path}")

    def _resolve_weights_path(self, weights_path):
        if weights_path:
            return weights_path

        env_path = os.getenv("AAS_SEGMENT_MODEL_PATH")
        if env_path:
            if os.path.exists(env_path):
                return env_path
            logging.warning(
                "AAS_SEGMENT_MODEL_PATH is set but the file was not found: %s. Falling back to local weight search.",
                env_path,
            )

        candidates = [
            "weights/mobile_sam.pt",
            "weights/mobilesam.pt",
            "mobile_sam.pt",
            "mobilesam.pt",
        ]

        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate

        raise FileNotFoundError(
            "MobileSAM weights were not found. Place the checkpoint at "
            "'weights/mobile_sam.pt' or set AAS_SEGMENT_MODEL_PATH to a valid path."
        )

    def isolate_face(self, image: np.ndarray, bbox: tuple, margin: float = None) -> dict:
        """
        Takes a face bounding box and returns:
        - a background-removed face crop for visualization
        - a slightly expanded raw face crop for recognition
        """
        if margin is None:
            margin = float(os.getenv("AAS_FACE_CROP_MARGIN", "0.22"))

        self.predictor.set_image(image)
        results = self.predictor(bboxes=[list(bbox)])
        mask = None

        if results:
            masks = getattr(results[0], "masks", None)
            data = getattr(masks, "data", None) if masks is not None else None
            if data is not None and len(data) > 0:
                mask = data[0].cpu().numpy().astype(bool)

        if mask is None:
            mask = np.zeros(image.shape[:2], dtype=bool)
            x1, y1, x2, y2 = bbox
            h, w = image.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            mask[y1:y2, x1:x2] = True
        
        # 1. Isolated version (masked face)
        isolated = image.copy()
        isolated[~mask] = 0
        
        h, w = image.shape[:2]
        ix1, iy1, ix2, iy2 = bbox
        ix1, iy1 = max(0, ix1), max(0, iy1)
        ix2, iy2 = min(w, ix2), min(h, iy2)
        face_isolated = isolated[iy1:iy2, ix1:ix2]

        # 2. Raw face version for recognition with a small margin.
        bw = ix2 - ix1
        bh = iy2 - iy1
        mx = int(bw * margin)
        my = int(bh * margin)

        rx1, ry1 = max(0, ix1 - mx), max(0, iy1 - my)
        rx2, ry2 = min(w, ix2 + mx), min(h, iy2 + my)
        
        face_raw = image[ry1:ry2, rx1:rx2]
        
        return {
            "isolated": face_isolated,
            "raw": face_raw
        }

class ArcFaceRecognitionWrapper:
    def __init__(self, pack_name=None):
        from insightface.model_zoo import model_zoo

        self.backend_name = "arcface"
        self.pack_name = pack_name or os.getenv("AAS_ARCFACE_PACK_NAME", "buffalo_l")
        self.model_root = self._resolve_model_root()
        self.pack_dir = self._prepare_model_pack(self.model_root, self.pack_name)
        self.det_model_path = self._resolve_detection_model_path()
        self.rec_model_path = self._resolve_recognition_model_path()
        self.det_size = self._parse_size(os.getenv("AAS_ARCFACE_DET_SIZE"), default=(640, 640))
        self.det_threshold = float(os.getenv("AAS_ARCFACE_DET_THRESHOLD", "0.15"))
        self.match_threshold = float(os.getenv("AAS_ARCFACE_MATCH_THRESHOLD", "0.42"))

        self.det_model = model_zoo.get_model(self.det_model_path)
        self.det_model.prepare(ctx_id=-1, input_size=self.det_size, det_thresh=self.det_threshold)

        self.rec_model = model_zoo.get_model(self.rec_model_path)
        self.rec_model.prepare(ctx_id=-1)
        self.input_size = self.rec_model.input_size

        logging.info(
            "Initialized ArcFace RecognitionWrapper from %s (detector=%s, recognizer=%s)",
            self.pack_dir,
            self.det_model_path,
            self.rec_model_path,
        )

    def _resolve_model_root(self):
        env_path = os.getenv("AAS_INSIGHTFACE_ROOT")
        candidates = [env_path] if env_path else []
        candidates.extend([
            "weights/insightface",
            "insightface",
        ])

        for candidate in candidates:
            if candidate and os.path.exists(candidate):
                return candidate

        return "weights/insightface"

    def _prepare_model_pack(self, model_root, pack_name):
        os.makedirs(model_root, exist_ok=True)
        pack_dir = os.path.join(model_root, pack_name)
        os.makedirs(pack_dir, exist_ok=True)

        # Some buffalo_l archives unpack flat into the root. Normalize them into <root>/<pack_name>/.
        flat_onnx_files = [
            os.path.join(model_root, name)
            for name in os.listdir(model_root)
            if name.lower().endswith(".onnx")
        ]
        for source_path in flat_onnx_files:
            destination_path = os.path.join(pack_dir, os.path.basename(source_path))
            if not os.path.exists(destination_path):
                shutil.move(source_path, destination_path)

        if self._pack_has_onnx_files(pack_dir):
            return pack_dir

        archive_candidates = [
            os.path.join(model_root, f"{pack_name}.zip"),
            os.path.join("weights", f"{pack_name}.zip"),
            f"{pack_name}.zip",
        ]

        for archive_path in archive_candidates:
            if not os.path.exists(archive_path):
                continue
            if not zipfile.is_zipfile(archive_path):
                logging.warning("ArcFace model archive exists but is not a valid zip: %s", archive_path)
                continue

            with zipfile.ZipFile(archive_path) as archive:
                archive.extractall(model_root)

            extracted_files = [
                os.path.join(model_root, name)
                for name in os.listdir(model_root)
                if name.lower().endswith(".onnx")
            ]
            for source_path in extracted_files:
                destination_path = os.path.join(pack_dir, os.path.basename(source_path))
                if not os.path.exists(destination_path):
                    shutil.move(source_path, destination_path)

            if self._pack_has_onnx_files(pack_dir):
                return pack_dir

        raise FileNotFoundError(
            "ArcFace model files were not found. Place the InsightFace buffalo_l pack under "
            f"'{pack_dir}' (for example det_10g.onnx and w600k_r50.onnx), or set "
            "AAS_INSIGHTFACE_ROOT to a directory containing that pack."
        )

    def _pack_has_onnx_files(self, pack_dir):
        return any(name.lower().endswith(".onnx") for name in os.listdir(pack_dir))

    def _resolve_detection_model_path(self):
        candidates = [
            "det_10g.onnx",
            "scrfd_10g_bnkps.onnx",
            "scrfd_2.5g_bnkps.onnx",
        ]
        for name in candidates:
            path = os.path.join(self.pack_dir, name)
            if os.path.exists(path):
                return path

        raise FileNotFoundError(
            f"ArcFace detector ONNX file was not found in '{self.pack_dir}'."
        )

    def _resolve_recognition_model_path(self):
        env_path = os.getenv("AAS_ARCFACE_MODEL_PATH") or os.getenv("AAS_RECOGNITION_MODEL_PATH")
        if env_path:
            if os.path.exists(env_path):
                return env_path
            logging.warning(
                "ArcFace model path is set but the file was not found: %s. Falling back to local pack search.",
                env_path,
            )

        candidates = [
            "w600k_r50.onnx",
            "glintr100.onnx",
            "arcface.onnx",
        ]
        for name in candidates:
            path = os.path.join(self.pack_dir, name)
            if os.path.exists(path):
                return path

        raise FileNotFoundError(
            f"ArcFace recognition ONNX file was not found in '{self.pack_dir}'."
        )

    def _parse_size(self, value, default):
        if not value:
            return default

        cleaned = value.lower().replace("x", ",")
        parts = [part.strip() for part in cleaned.split(",") if part.strip()]
        if len(parts) != 2:
            logging.warning("Invalid AAS_ARCFACE_DET_SIZE value '%s'. Using default %s.", value, default)
            return default

        try:
            return (int(parts[0]), int(parts[1]))
        except ValueError:
            logging.warning("Invalid AAS_ARCFACE_DET_SIZE value '%s'. Using default %s.", value, default)
            return default

    def _normalize_embedding(self, embedding):
        embedding = embedding.astype(np.float32)
        norm = np.linalg.norm(embedding)
        if norm == 0:
            return embedding
        return embedding / norm

    def generate_embedding(self, face_image: np.ndarray) -> np.ndarray:
        """
        Returns a 1D ArcFace embedding vector.
        """
        import cv2
        from insightface.utils import face_align

        if face_image is None or face_image.size == 0:
            return None

        bboxes, kpss = self.det_model.detect(
            face_image,
            input_size=self.det_size,
            max_num=1,
        )

        aligned_face = None
        if kpss is not None and len(kpss) > 0:
            areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
            best_idx = int(np.argmax(areas))
            aligned_face = face_align.norm_crop(
                face_image,
                landmark=kpss[best_idx],
                image_size=self.input_size[0],
            )
        else:
            aligned_face = cv2.resize(face_image, self.input_size)

        embedding = self.rec_model.get_feat(aligned_face).flatten()
        return self._normalize_embedding(embedding)

class RecognitionWrapper:
    def __init__(self):
        self.impl = ArcFaceRecognitionWrapper()
        self.backend_name = self.impl.backend_name
        self.match_threshold = self.impl.match_threshold
        logging.info("Active face recognition backend: %s", self.backend_name)

    def __getattr__(self, name):
        return getattr(self.impl, name)

class AIPipeline:
    """
    Coordinates detection, segmentation, and embedding into a single call.
    """
    def __init__(self):
        self.detector = YOLOv11FaceWrapper()
        self.segmenter = SAMWrapper()
        self.embedder = RecognitionWrapper()
        self.embedding_backend = self.embedder.backend_name
        self.match_threshold = self.embedder.match_threshold

    def process_frame(self, frame: np.ndarray) -> list:
        """
        Process a single image frame, extracting all face embeddings and their locations.
        Returns a list of dictionaries: [{"bbox": (x1,y1,x2,y2), "embedding": array, "visual": array}, ...]
        """
        results = []
        bboxes = self.detector.detect_faces(frame)
        
        for bbox in bboxes:
            crops = self.segmenter.isolate_face(frame, bbox)
            face_isolated = crops['isolated']
            face_raw = crops['raw']
            
            if face_raw.size == 0:
                continue
                
            # Use RAW crop for embedding (Better accuracy as it matches training distribution)
            emb = self.embedder.generate_embedding(face_raw)
            if emb is not None:
                results.append({
                    "bbox": bbox,
                    "embedding": emb,
                    "visual": face_isolated # Still provide isolated face for UI if needed
                })
            
        return results
