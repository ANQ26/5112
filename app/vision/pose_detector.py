import cv2
import mediapipe as mp
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from loguru import logger

from config import settings


@dataclass
class PoseLandmark:
    x: float
    y: float
    z: float
    visibility: float


@dataclass
class PoseAnalysisResult:
    landmarks: List[PoseLandmark]
    posture_score: float
    activity_type: str
    activity_confidence: float
    calories_burned_estimate: float
    duration_seconds: float


class PoseDetector:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = None
        self._initialized = False
        
        self.pose_connections = self.mp_pose.POSE_CONNECTIONS
        
        self.activity_patterns = {
            "站立": {"angles": [170, 170, 160, 160], "tolerance": 15},
            "行走": {"angles": [150, 150, 140, 140], "tolerance": 20},
            "跑步": {"angles": [120, 120, 110, 110], "tolerance": 25},
            "坐姿": {"angles": [90, 90, 80, 80], "tolerance": 20},
            "弯腰": {"angles": [140, 140, 90, 90], "tolerance": 20},
            "俯卧撑": {"angles": [90, 90, 160, 160], "tolerance": 25},
            "深蹲": {"angles": [160, 160, 90, 90], "tolerance": 20},
        }
        
        self.calories_per_minute = {
            "站立": 1.5,
            "行走": 4.0,
            "跑步": 10.0,
            "坐姿": 1.0,
            "弯腰": 2.5,
            "俯卧撑": 8.0,
            "深蹲": 6.0,
            "未知": 1.2,
        }
        
    def _initialize(self):
        if not self._initialized:
            self.pose = self.mp_pose.Pose(
                min_detection_confidence=settings.MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=settings.MEDIAPIPE_MIN_TRACKING_CONFIDENCE,
            )
            self._initialized = True
            logger.info("姿态检测器初始化完成")
    
    def _calculate_angle(self, point1: PoseLandmark, 
                         point2: PoseLandmark, 
                         point3: PoseLandmark) -> float:
        vector1 = np.array([
            point1.x - point2.x,
            point1.y - point2.y,
            point1.z - point2.z
        ])
        vector2 = np.array([
            point3.x - point2.x,
            point3.y - point2.y,
            point3.z - point2.z
        ])
        
        dot_product = np.dot(vector1, vector2)
        norm1 = np.linalg.norm(vector1)
        norm2 = np.linalg.norm(vector2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        cos_angle = dot_product / (norm1 * norm2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.degrees(np.arccos(cos_angle))
        
        return angle
    
    def _extract_landmarks(self, results) -> List[PoseLandmark]:
        landmarks = []
        if results.pose_landmarks:
            for landmark in results.pose_landmarks.landmark:
                landmarks.append(PoseLandmark(
                    x=landmark.x,
                    y=landmark.y,
                    z=landmark.z,
                    visibility=landmark.visibility
                ))
        return landmarks
    
    def _analyze_posture(self, landmarks: List[PoseLandmark]) -> float:
        if len(landmarks) < 33:
            return 0.5
        
        nose = landmarks[0]
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        
        shoulder_alignment = abs(left_shoulder.y - right_shoulder.y)
        hip_alignment = abs(left_hip.y - right_hip.y)
        
        neck_angle = self._calculate_angle(
            nose, left_shoulder, left_hip
        )
        
        alignment_score = 1.0 - (shoulder_alignment + hip_alignment)
        neck_score = neck_angle / 180.0
        
        posture_score = (alignment_score * 0.4 + neck_score * 0.6)
        posture_score = max(0.0, min(1.0, posture_score))
        
        return posture_score
    
    def _classify_activity(self, landmarks: List[PoseLandmark]) -> Tuple[str, float]:
        if len(landmarks) < 33:
            return "未知", 0.5
        
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        left_elbow = landmarks[13]
        right_elbow = landmarks[14]
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        left_knee = landmarks[25]
        right_knee = landmarks[26]
        left_ankle = landmarks[27]
        right_ankle = landmarks[28]
        
        current_angles = [
            self._calculate_angle(left_shoulder, left_elbow, landmarks[15]),
            self._calculate_angle(right_shoulder, right_elbow, landmarks[16]),
            self._calculate_angle(left_hip, left_knee, left_ankle),
            self._calculate_angle(right_hip, right_knee, right_ankle),
        ]
        
        best_match = "未知"
        best_confidence = 0.5
        
        for activity, pattern in self.activity_patterns.items():
            pattern_angles = pattern["angles"]
            tolerance = pattern["tolerance"]
            
            angle_differences = [
                abs(curr - target) 
                for curr, target in zip(current_angles, pattern_angles)
            ]
            
            avg_difference = sum(angle_differences) / len(angle_differences)
            
            if avg_difference <= tolerance:
                confidence = 1.0 - (avg_difference / tolerance)
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_match = activity
        
        return best_match, best_confidence
    
    def detect(self, image: np.ndarray, 
               duration_seconds: float = 1.0) -> Optional[PoseAnalysisResult]:
        self._initialize()
        
        if image is None:
            logger.warning("输入图像为空")
            return None
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        
        results = self.pose.process(image_rgb)
        
        if not results.pose_landmarks:
            logger.debug("未检测到姿态")
            return None
        
        landmarks = self._extract_landmarks(results)
        
        posture_score = self._analyze_posture(landmarks)
        activity_type, activity_confidence = self._classify_activity(landmarks)
        
        calories_rate = self.calories_per_minute.get(activity_type, 1.2)
        calories_burned = calories_rate * (duration_seconds / 60.0)
        
        return PoseAnalysisResult(
            landmarks=landmarks,
            posture_score=posture_score,
            activity_type=activity_type,
            activity_confidence=activity_confidence,
            calories_burned_estimate=calories_burned,
            duration_seconds=duration_seconds
        )
    
    def draw_landmarks(self, image: np.ndarray, 
                       results: PoseAnalysisResult) -> np.ndarray:
        if not results or not results.landmarks:
            return image
        
        image_copy = image.copy()
        
        landmarks = self.mp_pose.PoseLandmark
        for idx, landmark in enumerate(results.landmarks):
            h, w, _ = image_copy.shape
            cx, cy = int(landmark.x * w), int(landmark.y * h)
            
            visibility = landmark.visibility
            if visibility > 0.5:
                color = (0, int(255 * visibility), int(255 * (1 - visibility)))
                cv2.circle(image_copy, (cx, cy), 5, color, -1)
        
        return image_copy
    
    def release(self):
        if self.pose:
            self.pose.close()
            self._initialized = False
            logger.info("姿态检测器已释放")
    
    def __del__(self):
        self.release()
