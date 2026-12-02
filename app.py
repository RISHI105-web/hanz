from flask import Flask, render_template, Response, jsonify, request, abort
import cv2
import json
import pyttsx3
from cvzone.HandTrackingModule import HandDetector
from collections import Counter
import csv
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import speech_recognition as sr
import threading
import time
import mediapipe as mp
from motion_recognition import MotionRecognizer
from automatic_entry import AutomaticEntry, PRETRAINED_HOLD_SECONDS, REST_LABEL
from hand_features import (
    STATIC_FEATURE_SCHEMA, isl_features, isl_motion_features,
    normalize_static_features,
)
from training_data import delete_label_samples, fit_model, load_model_state, save_model_state
from tensorflow_motion import (
    MAX_RECORDING_FRAMES, MIN_RECORDINGS, NO_MOTION, TensorFlowMotionRecognizer,
    fit_motion, frame_features, has_motion, load_motion_state, prepare_sequence,
    save_motion_state,
)
from pretrained_data import load_motion_dataset, motion_dataset_inventory

APP_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(APP_DIR)

app = Flask(__name__)
MODEL_PATH = "models/sign_language_model.pkl"
DATA_PATH = "sign_data.csv"
MOTION_PATH = "models/motion_data.pkl"
DATASETS_PATH = "datasets"
MODE_PATHS = {
    "asl": ("models/sign_language_model.pkl", "sign_data.csv",
            "models/motion_data.pkl", "signpictures_asl"),
    "isl": ("models/isl_sign_language_model.pkl", "isl_sign_data.csv",
            "models/isl_motion_data.pkl", "signpictures_isl"),
    "pretrained_asl": ("models/pretrained_asl_model.pkl", None,
                       "models/pretrained_asl_motion.pkl", "signpictures_pretrained_asl"),
    "pretrained_isl": ("models/pretrained_isl_model.pkl", None,
                       "models/pretrained_isl_motion.pkl", "signpictures_pretrained_isl"),
}
PRETRAINED_LABEL_PATHS = {
    "pretrained_asl": "models/pretrained_asl_labels.json",
    "pretrained_isl": "models/pretrained_isl_labels.json",
}
SUPPLEMENTAL_STATIC_MODEL_PATHS = {
    "asl": "models/pretrained_asl_model.pkl",
    "isl": "models/pretrained_isl_model.pkl",
    # In pre-trained pages, also consult any locally trained model for the
    # same sign language. In normal pages these entries point the other way:
    # they supplement the local model with the dataset-trained model.
    "pretrained_asl": "models/sign_language_model.pkl",
    "pretrained_isl": "models/isl_sign_language_model.pkl",
}
active_language = "asl"
mode_generation = 0
model, disabled_motion = load_model_state(MODEL_PATH)
dataset_static_model, _ = (
    load_model_state(SUPPLEMENTAL_STATIC_MODEL_PATHS[active_language])
    if os.path.exists(SUPPLEMENTAL_STATIC_MODEL_PATHS[active_language]) else (None, set())
)
motion_state = load_motion_state(MOTION_PATH)
tensorflow_motion = TensorFlowMotionRecognizer(motion_state)
state_lock = threading.RLock()
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=2)
FACE_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "face_landmarker.task")
face_landmarker = None
face_timestamp_ms = 0
show_face_skeleton = True
if os.path.exists(FACE_MODEL_PATH):
    try:
        face_options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=FACE_MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.55,
            min_face_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )
        face_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(face_options)
    except Exception as error:
        app.logger.warning("Face landmark overlay is unavailable: %s", error)

current_prediction = ""
sentence = ""
# Temporary landmark-only timeline for the word currently being signed. It is
# kept in RAM so the motion recognizers can retain word context without saving
# or previewing camera video.
WORD_CONTEXT_MAX_FRAMES = 1800
word_context_frames = []
closed_word_context_frames = []
predictions = []
STABLE_FRAMES = 10
motion_recognizer = MotionRecognizer()
dynamic_prediction_frames = 0
automatic_entry = AutomaticEntry()

# Training variables
is_training = False
training_label = ""
training_count = 0
training_motion = False
training_motion_frames = []

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def draw_neon_hands(frame, hands):
    palettes = (
        ((0, 55, 0), (0, 225, 35), (175, 255, 190),
         (65, 0, 65), (255, 35, 205), (255, 185, 245)),
        ((55, 0, 55), (255, 35, 205), (255, 185, 245),
         (0, 55, 0), (0, 225, 35), (175, 255, 190)),
    )
    for hand_index, hand in enumerate(hands):
        points = hand.get("lmList", [])
        if len(points) < 21:
            continue
        line_glow, line_color, line_highlight, joint_glow, joint_color, joint_highlight = (
            palettes[hand_index % len(palettes)]
        )
        coords = [(int(point[0]), int(point[1])) for point in points[:21]]
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, coords[start], coords[end], line_glow, 11, cv2.LINE_AA)
            cv2.line(frame, coords[start], coords[end], line_color, 5, cv2.LINE_AA)
            cv2.line(frame, coords[start], coords[end], line_highlight, 1, cv2.LINE_AA)
        for index, point in enumerate(coords):
            cv2.circle(frame, point, 9, joint_glow, -1, cv2.LINE_AA)
            cv2.circle(frame, point, 5, joint_color, -1, cv2.LINE_AA)
            center_radius = 3 if index in (4, 8, 12, 16, 20) else 2
            cv2.circle(frame, point, center_radius, joint_highlight, -1, cv2.LINE_AA)


def draw_face_skeleton(frame):
    """Draw face contours for display only; face landmarks never enter sign features."""
    global face_landmarker, face_timestamp_ms
    if face_landmarker is None:
        return
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        face_timestamp_ms = max(time.monotonic_ns() // 1_000_000, face_timestamp_ms + 1)
        result = face_landmarker.detect_for_video(mp_image, face_timestamp_ms)
        if not result.face_landmarks:
            return

        height, width = frame.shape[:2]
        connections = mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS
        landmarks = result.face_landmarks[0]
        points = [
            (max(0, min(width - 1, int(point.x * width))),
             max(0, min(height - 1, int(point.y * height))))
            for point in landmarks
        ]
        green = (0, 245, 75)
        pink = (255, 55, 210)
        for index, connection in enumerate(connections):
            start, end = points[connection.start], points[connection.end]
            color = green if index % 2 == 0 else pink
            glow = (0, 65, 20) if index % 2 == 0 else (70, 10, 55)
            cv2.line(frame, start, end, glow, 7, cv2.LINE_AA)
            cv2.line(frame, start, end, color, 2, cv2.LINE_AA)
    except Exception as error:
        app.logger.warning("Disabling face landmark overlay after an error: %s", error)
        face_landmarker = None

# Speech recognition
recognized_text = ""
is_listening = False
speech_listener_stop = None
speech_error = ""
speech_state_lock = threading.RLock()

def speak_text(text):
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        engine.setProperty('volume', 1.0)
        print(f"Speaking: {text}")
        engine.say(text)
        engine.runAndWait()
        print("Speech complete")
    except Exception as e:
        print(f"Text-to-speech error: {e}")

def _recognize_microphone_phrase(recognizer, audio):
    global recognized_text, speech_error
    try:
        phrase = recognizer.recognize_google(audio, language='en-US').strip()
        if phrase:
            with speech_state_lock:
                recognized_text = f"{recognized_text} {phrase}".strip()
                speech_error = ""
            print(f"Recognized: {phrase}")
    except sr.UnknownValueError:
        with speech_state_lock:
            speech_error = "I could not understand that phrase. Please try again."
    except sr.RequestError:
        with speech_state_lock:
            speech_error = "Speech service unavailable. Check the internet connection."
    except Exception as error:
        with speech_state_lock:
            speech_error = f"Speech recognition error: {type(error).__name__}: {error}"

def extract_hand_features(landmarks):
    """Extract normalized hand landmarks"""
    if not landmarks:
        return None
    
    row = []
    x0 = landmarks[0][0]
    y0 = landmarks[0][1]
    
    for lm in landmarks:
        row.append(lm[0] - x0)
        row.append(lm[1] - y0)
    
    return row

def get_sign_image_path(letter):
    """Get path to sign language image"""
    letter = letter.upper()
    signpics_dir = "signpictures"
    
    for ext in ['.jpg', '.png', '.jpeg', '.gif']:
        path = os.path.join(signpics_dir, f"{letter}{ext}")
        if os.path.exists(path):
            return f"/sign_image/{letter}"
    
    return None


def expected_feature_count(language):
    return 85 if language in ("isl", "pretrained_isl") else 42


def static_model_is_compatible():
    if model is None:
        return False
    feature_count = getattr(model, "n_features_in_", None)
    if feature_count is None:
        return not active_language.startswith("pretrained_")
    return feature_count == expected_feature_count(active_language)


def predict_static_sign(features):
    """Combine the selected language's dataset model and local training model."""
    local_model = model if static_model_is_compatible() else None
    supplemental_model = None
    if active_language in SUPPLEMENTAL_STATIC_MODEL_PATHS:
        candidate = dataset_static_model
        feature_count = getattr(candidate, "n_features_in_", None)
        if feature_count == expected_feature_count(active_language):
            supplemental_model = candidate

    combined_scores = Counter()
    local_class_scores = {}
    supplemental_class_scores = {}
    # The page's main model is user-trained in normal mode and dataset-trained
    # in pre-trained mode. Keep the broader dataset model dominant where it is
    # supplemental, while still letting local training refine its labels.
    local_weight = 0.75 if active_language.startswith("pretrained_") else 0.35
    supplemental_weight = 1.0 - local_weight
    if local_model is not None:
        local_features = features
        if getattr(local_model, "handsigns_feature_schema", None) == STATIC_FEATURE_SCHEMA:
            local_features = normalize_static_features(features, active_language)
        local_scores = local_model.predict_proba([local_features])[0]
        for label, score in zip(local_model.classes_, local_scores):
            label = str(label)
            local_class_scores[label] = float(score)
            combined_scores[label] += local_weight * float(score)
    if supplemental_model is not None:
        supplemental_features = features
        if getattr(supplemental_model, "handsigns_feature_schema", None) == STATIC_FEATURE_SCHEMA:
            supplemental_features = normalize_static_features(features, active_language)
        supplemental_scores = supplemental_model.predict_proba([supplemental_features])[0]
        for label, score in zip(supplemental_model.classes_, supplemental_scores):
            label = str(label)
            supplemental_class_scores[label] = float(score)
            combined_scores[label] += supplemental_weight * float(score)
    if not combined_scores:
        return None
    if active_language == "asl":
        user_model_scores = local_class_scores
        dataset_model_scores = supplemental_class_scores
    elif active_language == "pretrained_asl":
        user_model_scores = supplemental_class_scores
        dataset_model_scores = local_class_scores
    else:
        user_model_scores = {}
        dataset_model_scores = {}
    if (
        "O" in user_model_scores
        and "C" not in user_model_scores
        and dataset_model_scores
        and max(user_model_scores, key=user_model_scores.get) == "O"
        and user_model_scores["O"] >= 0.4
        and max(dataset_model_scores, key=dataset_model_scores.get) == "C"
    ):
        return "O"
    return combined_scores.most_common(1)[0][0]


def pretrained_labels_match_model(metadata):
    static_labels = set(metadata.get("static_labels", []))
    feature_schema = metadata.get("feature_schema", "raw_v1")
    model_feature_schema = getattr(model, "handsigns_feature_schema", "raw_v1")
    if feature_schema != model_feature_schema:
        return False
    if static_model_is_compatible():
        if static_labels != {str(label) for label in model.classes_}:
            return False
    elif static_labels:
        return False

    motion_labels = {
        str(label) for label in tensorflow_motion.labels if label != NO_MOTION
    } if tensorflow_motion.network is not None else set()
    metadata_motion_labels = set(metadata.get("motion_labels", []))
    return metadata_motion_labels == motion_labels


def get_supported_vocabulary(metadata=None):
    labels = set()
    if static_model_is_compatible():
        model_labels = {str(label) for label in model.classes_}
        metadata_labels = set(metadata.get("static_labels", [])) if metadata else set()
        labels.update(
            metadata_labels if metadata_labels == model_labels else model_labels
        )
    if active_language in SUPPLEMENTAL_STATIC_MODEL_PATHS:
        dataset_feature_count = getattr(dataset_static_model, "n_features_in_", None)
        if dataset_feature_count == expected_feature_count(active_language):
            labels.update(str(label) for label in dataset_static_model.classes_)
    if tensorflow_motion.network is not None:
        motion_labels = {
            str(label) for label in tensorflow_motion.labels if label != NO_MOTION
        }
        metadata_motion_labels = set(metadata.get("motion_labels", [])) if metadata else set()
        labels.update(
            metadata_motion_labels
            if metadata_motion_labels == motion_labels
            else motion_labels
        )
    return sorted(
        ("Rest position" if label == REST_LABEL else label for label in labels),
        key=str.casefold,
    )


def load_pretrained_metadata(language):
    path = PRETRAINED_LABEL_PATHS[language]
    try:
        with open(path, "r", encoding="utf-8") as file:
            metadata = json.load(file)
    except FileNotFoundError:
        return None, None
    except (OSError, json.JSONDecodeError) as error:
        app.logger.error("Could not load pretrained labels from %s: %s", path, error)
        return None, f"Could not load model labels/report from {path}: {error}"

    if (
        not isinstance(metadata, dict)
        or not isinstance(metadata.get("static_labels"), list)
        or not isinstance(metadata.get("motion_labels"), list)
        or not isinstance(metadata.get("notes"), list)
        or not all(isinstance(label, str) for label in metadata.get("static_labels", []))
        or not all(isinstance(label, str) for label in metadata.get("motion_labels", []))
        or not all(isinstance(note, str) for note in metadata.get("notes", []))
    ):
        return None, f"Invalid pretrained labels/report format in {path}."
    return metadata, None


def pretrained_page_notes(metadata):
    if not metadata:
        return []
    notes = [str(note) for note in metadata["notes"]]
    for reason, count in sorted(metadata.get("issues_by_reason", {}).items()):
        notes.append(f"{count} dataset file(s): {reason}.")
    for issue in metadata.get("issues", [])[:5]:
        notes.append(f"{issue.get('path', 'Dataset file')}: {issue.get('reason', 'error')}")
    return notes


def pretrained_page_status(metadata):
    if not metadata:
        return "Pre-trained model loaded."
    train_images = sum(metadata.get("train_image_counts", {}).values())
    test_images = sum(metadata.get("test_image_counts", {}).values())
    status = (
        f"Model prepared from {train_images} training image(s); "
        f"{test_images} held-out test image(s)."
    )
    accuracy = metadata.get("test_accuracy")
    evaluated = metadata.get("test_images_evaluated", 0)
    if accuracy is not None:
        status += f" Held-out image accuracy: {accuracy:.1%} ({evaluated} sample(s))."
    elif not test_images:
        status += " No held-out image test split is available."
    return status


def translation_entry_label(label, translation_mode):
    if not label:
        return None
    normalized = str(label).strip()
    if normalized.upper() in {"SPACE", REST_LABEL.upper()}:
        return normalized.upper() if normalized.upper() == "SPACE" else None
    if translation_mode == "words":
        return normalized if len(normalized) > 1 else None
    return normalized if len(normalized) == 1 else None


def generate_frames(translate=False, generation=None, translation_mode="letters"):
    global current_prediction
    global predictions
    global is_training
    global training_label
    global training_count
    global dynamic_prediction_frames
    global sentence
    global word_context_frames
    global closed_word_context_frames
    
    while True:
        with state_lock:
            if generation is not None and generation != mode_generation:
                return
            success, img = cap.read()
            if not success:
                if translate and active_language.startswith("pretrained_"):
                    automatic_entry.observe(None)
                continue
            hands, _ = detector.findHands(img, draw=False)
            draw_neon_hands(img, hands)
            if show_face_skeleton:
                draw_face_skeleton(img)
        
        if hands:
            hand = hands[0]
            landmarks = hand["lmList"]
            
            with state_lock:
                if generation is not None and generation != mode_generation:
                    return
                is_isl = active_language in ("isl", "pretrained_isl")
                if translate and len(word_context_frames) < WORD_CONTEXT_MAX_FRAMES:
                    word_context_frames.append(
                        isl_motion_features(hands) if is_isl
                        else frame_features(landmarks)
                    )
                features = (isl_features(hands) if is_isl
                            else extract_hand_features(landmarks))
                motion_input = hands if is_isl else landmarks
                if is_training:
                    motion_recognizer.reset()
                    tensorflow_motion.reset()
                    dynamic_prediction_frames = 0
                    if training_motion:
                        if len(training_motion_frames) < MAX_RECORDING_FRAMES:
                            training_motion_frames.append(
                                isl_motion_features(hands) if is_isl
                                else frame_features(landmarks)
                            )
                        training_count = len(training_motion_frames)
                    elif features:
                        with open(DATA_PATH, "a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow(features + [training_label])
                        training_count += 1
                    display_text = f"Training {training_label}: {training_count}"
                else:
                    learned_motion = set(motion_state["labels"]) - {NO_MOTION}
                    static_prediction = None
                    stable_static_prediction = None
                    if features and (static_model_is_compatible() or dataset_static_model is not None):
                        static_prediction = predict_static_sign(features)
                    motion_sign = tensorflow_motion.update(motion_input)
                    if not motion_sign and active_language in ("asl", "pretrained_asl"):
                        motion_sign = motion_recognizer.update(
                            landmarks, disabled_motion | learned_motion
                        )
                    motion_pending = (
                        tensorflow_motion.in_progress or motion_recognizer.in_progress
                    )
                    # Motion labels still behave as ordinary static signs when
                    # the hand is steady. Once a real motion segment starts,
                    # let its trajectory recognizer handle those labels.
                    if motion_pending and static_prediction in learned_motion:
                        static_prediction = None
                    if (
                        motion_pending
                        and active_language in ("asl", "pretrained_asl")
                        and static_prediction in {"J", "Z"}
                    ):
                        static_prediction = None
                    if motion_sign:
                        current_prediction = motion_sign
                        predictions.clear()
                        dynamic_prediction_frames = STABLE_FRAMES * 3
                    elif dynamic_prediction_frames > 0:
                        dynamic_prediction_frames -= 1
                    elif static_prediction is not None:
                        predictions.append(static_prediction)
                        if len(predictions) > STABLE_FRAMES:
                            predictions.pop(0)
                        if predictions:
                            # Start the hold clock on the first
                            # rolling majority label instead of waiting for a
                            # separate vote threshold to finish first.
                            label = Counter(predictions).most_common(1)[0][0]
                            stable_static_prediction = label
                            current_prediction = label
                    elif features and (model is not None or dataset_static_model is not None):
                        current_prediction = ""
                        predictions.clear()
                    if translate:
                        entry_label = motion_sign
                        if not entry_label:
                            if (
                                dynamic_prediction_frames > 0
                                and static_prediction != REST_LABEL
                            ):
                                entry_label = None
                            else:
                                entry_label = stable_static_prediction
                        pretrained_mode = active_language.startswith("pretrained_")
                        if (
                            active_language in ("asl", "pretrained_asl")
                            and not motion_sign
                            and entry_label in {"J", "Z"}
                        ):
                            entry_label = None
                        entry_label = translation_entry_label(
                            entry_label, translation_mode
                        )
                        entry = automatic_entry.observe(
                            entry_label,
                            motion=bool(motion_sign),
                            # Static signs use the same half-second confirmation
                            # in custom and pre-trained modes. Moving signs are
                            # entered as soon as a recognizer is confident.
                            hold_seconds=PRETRAINED_HOLD_SECONDS,
                        )
                        if entry:
                            if entry.strip().upper() == "SPACE":
                                sentence += " "
                                closed_word_context_frames.append(list(word_context_frames))
                                closed_word_context_frames = closed_word_context_frames[-3:]
                                word_context_frames = []
                            elif len(entry.strip()) > 1:
                                if sentence and not sentence.endswith(" "):
                                    sentence += " "
                                sentence += entry + " "
                            else:
                                sentence += entry
                    display_sign = "Rest position" if current_prediction == REST_LABEL else current_prediction
                    display_text = f"Detected: {display_sign}"
                cv2.putText(img, display_text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (245, 245, 255), 2, cv2.LINE_AA)
        else:
            with state_lock:
                motion_recognizer.reset()
                tensorflow_motion.reset()
                if is_training and training_motion:
                    training_motion_frames.clear()
                    training_count = 0
                if translate:
                    automatic_entry.reset()
                    current_prediction = ""
                    predictions.clear()
                    dynamic_prediction_frames = 0
        cv2.putText(
            img, "HAND LANDMARKS ONLY", (20, img.shape[0] - 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 90, 245), 1, cv2.LINE_AA,
        )
        
        ret, buffer = cv2.imencode('.jpg', img)
        frame = buffer.tobytes()
        
        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            frame +
            b'\r\n'
        )

@app.route('/')
def index():
    return render_template('choose_language.html', pretrained=False)


@app.route('/pretrained')
def pretrained():
    return render_template('choose_language.html', pretrained=True)


@app.route('/app/<language>')
def open_app(language):
    global active_language, mode_generation, MODEL_PATH, DATA_PATH, MOTION_PATH
    global model, disabled_motion, motion_state, tensorflow_motion, dataset_static_model
    global current_prediction, sentence, dynamic_prediction_frames
    if language not in MODE_PATHS:
        abort(404)
    with state_lock:
        if language != active_language:
            if is_training:
                return "Stop recording before switching sign language.", 409
            new_model_path, new_data_path, new_motion_path, _ = MODE_PATHS[language]
            new_model, new_disabled = (
                load_model_state(new_model_path) if os.path.exists(new_model_path)
                else (None, set())
            )
            new_motion_state = load_motion_state(new_motion_path)
            extractor = (isl_motion_features if language in ("isl", "pretrained_isl")
                         else frame_features)
            new_tensorflow_motion = TensorFlowMotionRecognizer(new_motion_state, extractor)
            active_language = language
            MODEL_PATH, DATA_PATH, MOTION_PATH = new_model_path, new_data_path, new_motion_path
            model, disabled_motion = new_model, new_disabled
            dataset_model_path = SUPPLEMENTAL_STATIC_MODEL_PATHS.get(language)
            dataset_static_model = (
                load_model_state(dataset_model_path)[0]
                if dataset_model_path and os.path.exists(dataset_model_path) else None
            )
            motion_state, tensorflow_motion = new_motion_state, new_tensorflow_motion
            sentence = ""
            current_prediction = ""
            dynamic_prediction_frames = 0
            predictions.clear()
            motion_recognizer.reset()
            automatic_entry.reset()
        mode_generation += 1
        pretrained_mode = language.startswith("pretrained_")
        pretrained_metadata = None
        metadata_error = None
        if pretrained_mode:
            pretrained_metadata, metadata_error = load_pretrained_metadata(language)
        if pretrained_mode and model is not None and not static_model_is_compatible():
            app.logger.error(
                "Pre-trained %s model expects %s features; this mode provides %s.",
                "ISL" if language.endswith("_isl") else "ASL",
                getattr(model, "n_features_in_", "an unknown number of"),
                expected_feature_count(language),
            )
            model_status = (
                "Model input mismatch: this mode requires "
                f"{expected_feature_count(language)} features; "
                "install a model trained with this mode's preprocessing."
            )
        elif pretrained_mode and metadata_error:
            model_status = metadata_error
        elif (
            pretrained_mode
            and pretrained_metadata
            and not pretrained_labels_match_model(pretrained_metadata)
        ):
            model_status = (
                "The saved model and labels do not match. Rebuild this pretrained model "
                "from its dataset before relying on its vocabulary."
            )
        elif pretrained_mode and model is None and tensorflow_motion.network is None:
            dataset_name = "isl_sign_data.csv" if language == "pretrained_isl" else "sign_data.csv"
            model_status = (
                f"Model unavailable. Add the labeled dataset {dataset_name} to the project root "
                f"and a compatible model at models/{language}_model.pkl. "
                f"Model labels define its vocabulary; expected inputs are "
                f"{expected_feature_count(language)} features per sample."
            )
        elif pretrained_mode and model is None:
            model_status = "Static model not installed; motion recognition is available."
        elif pretrained_mode:
            model_status = pretrained_page_status(pretrained_metadata)
        else:
            model_status = ""
        supported_vocabulary = (
            get_supported_vocabulary(pretrained_metadata) if pretrained_mode else []
        )
        pretrained_notes = (
            pretrained_page_notes(pretrained_metadata) if pretrained_mode else []
        )
    return render_template(
        'index.html', language=language,
        display_language="ISL" if language in ("isl", "pretrained_isl") else "ASL",
            pretrained_mode=pretrained_mode,
            model_status=model_status,
            supported_vocabulary=supported_vocabulary,
            pretrained_notes=pretrained_notes,
    )


@app.before_request
def ensure_active_language():
    language = request.args.get("language")
    if language and language != active_language:
        return jsonify({"status": "error", "message": "Sign language changed. Reload this page."}), 409
    if (active_language.startswith("pretrained_") and request.endpoint in {
        "start_training", "stop_training", "train_model_route",
        "delete_training_data_route", "get_training_count",
    }):
        return jsonify({"status": "error", "message": "Training is unavailable in pre-trained mode."}), 403

@app.route('/video_feed')
def video_feed():
    translate = request.args.get('mode') == 'translate'
    translation_mode = request.args.get("translation_mode", "letters")
    if translation_mode not in {"letters", "words"}:
        translation_mode = "letters"
    with state_lock:
        generation = mode_generation
        if translate:
            automatic_entry.reset()
    return Response(
        generate_frames(
            translate=translate,
            generation=generation,
            translation_mode=translation_mode,
        ),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/face_skeleton', methods=['POST'])
def set_face_skeleton():
    global show_face_skeleton
    data = request.get_json(silent=True) or {}
    enabled = data.get('enabled')
    if not isinstance(enabled, bool):
        return jsonify({"status": "error", "message": "Provide enabled as true or false."}), 400
    with state_lock:
        show_face_skeleton = enabled
    return jsonify({"status": "ok", "enabled": show_face_skeleton})

@app.route('/sign_image/<letter>')
def sign_image(letter):
    """Serve sign language images"""
    letter = letter.upper()
    signpics_dir = MODE_PATHS[active_language][3]
    
    for ext in ['.jpg', '.png', '.jpeg', '.gif']:
        path = os.path.join(signpics_dir, f"{letter}{ext}")
        if os.path.exists(path):
            with open(path, 'rb') as f:
                return f.read(), 200, {'Content-Type': 'image/jpeg'}
    
    return "", 404

@app.route('/current_sign')
def current_sign():
    with state_lock:
        rest_trained = static_model_is_compatible() and REST_LABEL in model.classes_
        dataset_model_compatible = (
            active_language in SUPPLEMENTAL_STATIC_MODEL_PATHS
            and getattr(dataset_static_model, "n_features_in_", None)
            == expected_feature_count(active_language)
        )
        sign = "Rest position" if current_prediction == REST_LABEL else current_prediction
        result = {"sign": sign, "rest_trained": bool(rest_trained),
                  "model_available": static_model_is_compatible() or dataset_model_compatible or tensorflow_motion.network is not None,
                  "ready": automatic_entry.ready}
        result.update({
            "hold_label": automatic_entry.candidate,
            "hold_progress": automatic_entry.hold_progress,
            "hold_entered": (
                automatic_entry.candidate is not None
                and automatic_entry.candidate == automatic_entry.last_entry
            ),
            "motion_pending": bool(
                tensorflow_motion.in_progress or motion_recognizer.in_progress
            ),
            "motion_required": (
                active_language in ("asl", "pretrained_asl")
                and current_prediction in {"J", "Z"}
                and dynamic_prediction_frames == 0
            ),
        })
        return jsonify(result)

@app.route('/add_letter')
def add_letter():
    global sentence
    with state_lock:
        if active_language.startswith("pretrained_"):
            return jsonify({
                "status": "error",
                "message": "Pre-trained letters are entered through recognition.",
            }), 403
        if current_prediction and current_prediction != REST_LABEL:
            sentence += current_prediction
        return jsonify({"sentence": sentence})

@app.route('/space')
def add_space():
    global sentence, word_context_frames, closed_word_context_frames
    with state_lock:
        sentence += " "
        closed_word_context_frames.append(list(word_context_frames))
        closed_word_context_frames = closed_word_context_frames[-3:]
        word_context_frames = []
        return jsonify({"sentence": sentence})

@app.route('/backspace')
def backspace():
    global sentence, word_context_frames, closed_word_context_frames
    with state_lock:
        if sentence.endswith(" ") and closed_word_context_frames:
            # Undoing a space reopens that word with its temporary motion
            # context intact, so recognition can continue from the same point.
            sentence = sentence[:-1]
            word_context_frames = closed_word_context_frames.pop()
            return jsonify({"sentence": sentence, "restored_word_context": True})
        sentence = sentence[:-1]
        return jsonify({"sentence": sentence})

@app.route('/finish_word', methods=['POST'])
def finish_word():
    global word_context_frames, closed_word_context_frames
    with state_lock:
        # Confirming a word discards its temporary landmark video. New signs
        # begin a fresh in-memory word context immediately.
        word_context_frames = []
        closed_word_context_frames = []
        return jsonify({"status": "ok", "sentence": sentence})

@app.route('/clear')
def clear():
    global sentence, word_context_frames, closed_word_context_frames
    with state_lock:
        sentence = ""
        word_context_frames = []
        closed_word_context_frames = []
        return jsonify({"sentence": sentence})

@app.route('/speak', methods=['GET', 'POST'])
def speak():
    data = request.get_json(silent=True) or {}
    text = str(data.get('text', '')).strip() if request.method == 'POST' else sentence.strip()
    if not text:
        return jsonify({"status": "error", "message": "There is no text to speak."}), 400
    thread = threading.Thread(target=speak_text, args=(text,), daemon=True)
    thread.start()
    return jsonify({"status": "speaking", "text": text})

@app.route('/sentence')
def get_sentence():
    return jsonify({"sentence": sentence})

@app.route('/start_training', methods=['POST'])
def start_training():
    global is_training, training_label, training_count, training_motion
    data = request.get_json(silent=True) or {}
    label = data.get('label', 'A')
    motion = data.get('motion', False)
    if not isinstance(label, str) or not label.strip() or not isinstance(motion, bool):
        return jsonify({"status": "error", "message": "Provide a label and a valid motion setting."}), 400
    if label.strip() == NO_MOTION:
        return jsonify({"status": "error", "message": "That label is reserved."}), 400
    if label.strip().casefold() == REST_LABEL.casefold():
        if motion:
            return jsonify({"status": "error", "message": "Rest position must be recorded without motion."}), 400
        label = REST_LABEL
    with state_lock:
        if is_training:
            return jsonify({"status": "error", "message": "Stop recording first."}), 409
        training_label = label.strip().upper()
        training_motion = motion
        training_motion_frames.clear()
        automatic_entry.reset()
        is_training = True
        training_count = 0
        return jsonify({"status": "training started", "label": training_label})

@app.route('/stop_training', methods=['POST'])
def stop_training():
    global is_training, training_count, motion_state
    with state_lock:
        if not is_training:
            return jsonify({"status": "error", "message": "Not recording."}), 409
        is_training = False
        count = training_count
        training_count = 0
        if training_motion:
            try:
                sequence = prepare_sequence(training_motion_frames)
                if not has_motion(sequence):
                    raise ValueError("No motion detected. Record the full movement again.")
                recordings = motion_state["recordings"] + [{
                    "label": training_label, "frames": list(training_motion_frames)
                }]
                updated = {
                    **motion_state,
                    "recordings": recordings,
                    "motion_dirty": True,
                }
                save_motion_state(MOTION_PATH, updated)
                motion_state = updated
                training_motion_frames.clear()
                return jsonify({"status": "training stopped", "samples": 1,
                                "motion": True, "frames": count})
            except (ValueError, OSError) as e:
                app.logger.warning("Could not save motion recording: %s", e)
                return jsonify({"status": "error", "message": str(e)}), 400
        return jsonify({"status": "training stopped", "samples": count})

@app.route('/delete_training_data', methods=['POST'])
def delete_training_data_route():
    global model, disabled_motion, current_prediction, dynamic_prediction_frames
    global motion_state, tensorflow_motion
    data = request.get_json(silent=True) or {}
    label = data.get('label')
    if not isinstance(label, str) or not label.strip():
        return jsonify({
            "status": "error",
            "message": "Select a valid character to delete."
        }), 400

    with state_lock:
        if is_training:
            return jsonify({
                "status": "error",
                "message": "Stop recording before deleting training data."
            }), 409
        try:
            try:
                samples = pd.read_csv(DATA_PATH, header=None)
            except (pd.errors.EmptyDataError, FileNotFoundError):
                samples = pd.DataFrame()
            normalized = label.strip().casefold()
            if samples.empty:
                remaining = samples
            else:
                remaining = samples[
                    samples.iloc[:, -1].astype(str).str.strip().str.casefold() != normalized
                ]
            rebuilt_model = fit_model(remaining)
            next_disabled = disabled_motion.copy()
            if normalized in ("j", "z"):
                next_disabled.add(normalized.upper())

            remaining_recordings = [
                recording for recording in motion_state["recordings"]
                if recording["label"].strip().casefold() != normalized
            ]
            removed_recordings = len(motion_state["recordings"]) - len(remaining_recordings)
            if removed_recordings:
                trained_labels = {
                    name for name in motion_state["labels"]
                    if name != NO_MOTION and name.strip().casefold() != normalized
                }
                trained_recordings = [
                    recording for recording in remaining_recordings
                    if recording["label"] in trained_labels
                ]
                next_motion = fit_motion(trained_recordings)
                next_motion["recordings"] = remaining_recordings
                next_motion["dataset_inventory"] = None
                next_motion["motion_dirty"] = False
                extractor = isl_motion_features if active_language == "isl" else frame_features
                next_recognizer = TensorFlowMotionRecognizer(next_motion, extractor)
            else:
                next_motion = motion_state
                next_recognizer = tensorflow_motion
            save_model_state(MODEL_PATH, rebuilt_model, next_disabled)
            model = rebuilt_model
            disabled_motion = next_disabled
            save_motion_state(MOTION_PATH, next_motion)
            motion_state = next_motion
            tensorflow_motion = next_recognizer
            current_prediction = ""
            predictions.clear()
            dynamic_prediction_frames = 0
            motion_recognizer.reset()
            automatic_entry.reset()
            removed = delete_label_samples(DATA_PATH, label) if os.path.exists(DATA_PATH) else 0
            return jsonify({
                "status": "success",
                "label": label.strip(),
                "removed": removed,
                "removed_motion": removed_recordings
            })
        except FileNotFoundError:
            return jsonify({
                "status": "error",
                "message": "Training data file was not found."
            }), 404
        except (OSError, ValueError, pd.errors.ParserError) as e:
            app.logger.exception("Could not forget training label")
            return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/train_model', methods=['POST'])
def train_model_route():
    global model, disabled_motion, current_prediction, dynamic_prediction_frames
    global motion_state, tensorflow_motion
    with state_lock:
        if is_training:
            return jsonify({"status": "error", "message": "Stop recording before training."}), 409
        try:
            try:
                data = pd.read_csv(DATA_PATH, header=None)
            except (pd.errors.EmptyDataError, FileNotFoundError):
                data = pd.DataFrame()
            dataset_warning = None
            dataset_inventory = None
            legacy_cache_recovered = False
            try:
                dataset_inventory = motion_dataset_inventory(
                    active_language, DATASETS_PATH
                )
                cached_dataset_motion = [
                    recording for recording in motion_state["recordings"]
                    if recording.get("source_path")
                ]
                if (
                    motion_state.get("dataset_inventory") == dataset_inventory
                    and motion_state.get("dataset_inventory") is not None
                ):
                    dataset_motion = cached_dataset_motion
                elif legacy_motion_cache_matches(motion_state, dataset_inventory, MOTION_PATH):
                    legacy_cache_recovered = True
                    dataset_motion = cached_dataset_motion
                else:
                    dataset_motion = load_motion_dataset(
                        active_language, detector, DATASETS_PATH
                    )
            except FileNotFoundError as error:
                app.logger.warning(
                    "Skipping optional %s motion dataset: %s",
                    active_language.upper(), error,
                )
                dataset_motion = []
                dataset_warning = (
                    f"Optional {active_language.upper()} video dataset unavailable: {error}"
                )
            saved_recordings = [
                recording for recording in motion_state["recordings"]
                if not recording.get("source_path")
            ]
            all_motion_recordings = saved_recordings + dataset_motion
            if data.empty and not all_motion_recordings:
                message = "No training data. Collect data first!"
                if dataset_warning:
                    message += " " + dataset_warning
                return jsonify({
                    "status": "error",
                    "message": message,
                    "dataset_warning": dataset_warning,
                }), 400
            accuracy = "N/A"
            evaluation_note = None
            labels = set()
            model_new = model
            if not data.empty:
                expected_columns = expected_feature_count(active_language) + 1
                if data.shape[1] != expected_columns:
                    return jsonify({
                        "status": "error",
                        "message": (
                            f"{active_language.upper()} training data must have "
                            f"{expected_columns - 1} features and one label; "
                            f"found {data.shape[1] - 1} features and one label."
                        ),
                    }), 400
                X = data.iloc[:, :-1]
                y = data.iloc[:, -1]
                data_signature = training_data_signature(DATA_PATH)
                labels = {str(label).strip().upper() for label in y}
                if (
                    model is not None
                    and static_model_is_compatible()
                    and getattr(model, "handsigns_training_signature", None)
                    == data_signature
                ):
                    model_new = model
                    evaluation_note = (
                        "Static model reused; training data has not changed."
                    )
                else:
                    if len(data) >= 2:
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=0.2, random_state=42
                        )
                        evaluation_model = fit_model(
                            pd.concat([X_train, y_train], axis=1)
                        )
                        accuracy = (
                            f"{accuracy_score(y_test, evaluation_model.predict(X_test)):.2%}"
                        )
                    else:
                        evaluation_note = (
                            "Accuracy not evaluated: record at least two static samples."
                        )
                    model_new = fit_model(data)
                    if model_new is not None:
                        model_new.handsigns_training_signature = data_signature
            recording_counts = Counter(
                recording["label"] for recording in all_motion_recordings
            )
            supported_motion_labels = {
                label for label, count in recording_counts.items()
                if count >= MIN_RECORDINGS
            }
            trainable_recordings = [
                recording for recording in all_motion_recordings
                if recording["label"] in supported_motion_labels
            ]
            legacy_model_is_current = (
                dataset_inventory is not None
                and motion_state.get("dataset_inventory") is None
                and "motion_dirty" not in motion_state
                and motion_state.get("weights") is not None
                and set(motion_state.get("labels", []))
                == supported_motion_labels | {NO_MOTION}
                and all_motion_recordings == motion_state["recordings"]
                and legacy_cache_recovered
            )
            motion_changed = not legacy_model_is_current and (
                motion_state.get("motion_dirty", True)
                or dataset_inventory != motion_state.get("dataset_inventory")
                or all_motion_recordings != motion_state["recordings"]
            )
            if not motion_changed:
                next_motion = motion_state
            elif trainable_recordings:
                next_motion = fit_motion(trainable_recordings)
            else:
                next_motion = {"recordings": [], "labels": [], "weights": None}
            next_motion["recordings"] = all_motion_recordings
            next_motion["dataset_inventory"] = dataset_inventory
            next_motion["motion_dirty"] = False
            extractor = isl_motion_features if active_language == "isl" else frame_features
            next_recognizer = TensorFlowMotionRecognizer(next_motion, extractor)
            next_disabled = disabled_motion - labels
            save_model_state(MODEL_PATH, model_new, next_disabled)
            save_motion_state(MOTION_PATH, next_motion)
            model = model_new
            disabled_motion = next_disabled
            motion_state = next_motion
            tensorflow_motion = next_recognizer
            current_prediction = ""
            predictions.clear()
            dynamic_prediction_frames = 0
            motion_recognizer.reset()
            automatic_entry.reset()
            return jsonify({
                "status": "success",
                "accuracy": accuracy,
                "evaluation_note": evaluation_note,
                "samples": len(data),
                "dataset_warning": dataset_warning,
                "motion_recordings": len(next_motion["recordings"]),
                "motion_labels": sorted(supported_motion_labels),
                "motion_label_count": len(supported_motion_labels),
                "motion_warnings": [
                    f"{label}: {count} training clip(s), need {MIN_RECORDINGS}."
                    for label, count in sorted(recording_counts.items())
                    if count < MIN_RECORDINGS
                ],
                "dataset_motion_recordings": len(dataset_motion),
            })
        except Exception as e:
            app.logger.exception("Could not train model")
            return jsonify({"status": "error", "message": str(e)})


def training_data_signature(path):
    stat = os.stat(path)
    return os.path.abspath(path), stat.st_size, stat.st_mtime_ns


def legacy_motion_cache_matches(state, inventory, motion_path):
    if not inventory or state.get("dataset_inventory") is not None:
        return False
    try:
        saved_at_ns = os.stat(motion_path).st_mtime_ns
        cached_recordings = [
            recording for recording in state["recordings"]
            if recording.get("source_path")
        ]
        if not cached_recordings:
            return False
        for recording in cached_recordings:
            stat = os.stat(recording["source_path"])
            if (
                recording.get("source_size") != stat.st_size
                or recording.get("source_mtime_ns") != stat.st_mtime_ns
            ):
                return False
        return all(item[2] <= saved_at_ns for item in inventory[3])
    except FileNotFoundError:
        return False

@app.route('/training_count')
def get_training_count():
    return jsonify({"count": training_count})


@app.route('/start_listening', methods=['POST'])
def start_listening():
    global is_listening, recognized_text, speech_listener_stop, speech_error
    with speech_state_lock:
        if is_listening:
            return jsonify({"status": "listening"})
        recognized_text = ""
        speech_error = ""
        is_listening = True

    try:
        recognizer = sr.Recognizer()
        recognizer.dynamic_energy_threshold = True
        recognizer.pause_threshold = 0.7
        microphone = sr.Microphone()
        with microphone as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.6)
        stopper = recognizer.listen_in_background(
            microphone, _recognize_microphone_phrase, phrase_time_limit=15
        )
        with speech_state_lock:
            speech_listener_stop = stopper
        return jsonify({"status": "listening started"})
    except Exception as error:
        with speech_state_lock:
            is_listening = False
            speech_listener_stop = None
            speech_error = f"Microphone could not start: {type(error).__name__}: {error}"
        return jsonify({"status": "error", "message": speech_error}), 503

@app.route('/stop_listening', methods=['POST'])
def stop_listening():
    global is_listening, speech_listener_stop
    with speech_state_lock:
        stopper = speech_listener_stop
        speech_listener_stop = None
        is_listening = False
    if stopper:
        try:
            stopper(wait_for_stop=True)
        except Exception as error:
            app.logger.warning("Could not stop microphone listener cleanly: %s", error)
    with speech_state_lock:
        return jsonify({
            "status": "listening stopped",
            "text": recognized_text,
            "error": speech_error,
        })

@app.route('/get_recognized_text')
def get_recognized_text():
    with speech_state_lock:
        return jsonify({
            "text": recognized_text,
            "is_listening": is_listening,
            "error": speech_error,
        })

@app.route('/test_speak', methods=['POST'])
def test_speak():
    try:
        data = request.get_json(silent=True) or {}
        text = str(data.get('text', 'Hello, this is a test')).strip()
        if not text:
            return jsonify({"status": "error", "message": "There is no text to speak."}), 400
        thread = threading.Thread(target=speak_text, args=(text,), daemon=True)
        thread.start()
        return jsonify({"status": "speaking", "text": text})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route('/test_microphone', methods=['POST'])
def test_microphone():
    try:
        mic = sr.Microphone()
        with mic as source:
            recognizer = sr.Recognizer()
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
        return jsonify({"status": "success", "message": "Microphone is available."})
    except Exception as e:
        return jsonify({"status": "error", "message": f"Microphone error: {str(e)}"})

@app.route('/text_to_signs', methods=['POST'])
def text_to_signs():
    data = request.json
    text = data.get('text', '')
    signs = [c.upper() for c in text if c.isalpha()]
    
    return jsonify({
        "signs": signs,
        "text": text
    })

if __name__ == '__main__':
    app.run(debug=False)
