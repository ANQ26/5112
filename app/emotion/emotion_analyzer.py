import cv2
import mediapipe as mp
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from enum import Enum
from loguru import logger

from config import settings


class EmotionType(Enum):
    HAPPY = "快乐"
    SAD = "悲伤"
    ANGRY = "愤怒"
    SURPRISED = "惊讶"
    FEARFUL = "恐惧"
    DISGUSTED = "厌恶"
    NEUTRAL = "平静"
    TIRED = "疲惫"
    ANXIOUS = "焦虑"
    EXCITED = "兴奋"
    CALM = "放松"


class PhysiologicalAlert(Enum):
    NORMAL = "正常"
    ELEVATED_HEART_RATE = "心率偏高"
    LOW_HEART_RATE = "心率偏低"
    LOW_SPO2 = "血氧偏低"
    HIGH_STRESS = "压力偏高"
    FATIGUE = "疲劳迹象"
    IRREGULAR_HRV = "心率变异性异常"


@dataclass
class EmotionState:
    emotion_type: EmotionType
    confidence: float
    intensity: float
    facial_features: Dict[str, float] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class PhysiologicalState:
    heart_rate_status: str
    hrv_status: str
    spo2_status: str
    stress_level: int
    fatigue_score: float
    recovery_score: float
    alerts: List[PhysiologicalAlert]
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class EmotionalAnalysisResult:
    primary_emotion: EmotionState
    secondary_emotions: List[EmotionState]
    physiological_state: PhysiologicalState
    overall_mood_score: float
    emotion_trend: str
    recommendations: List[str]
    timestamp: datetime = field(default_factory=datetime.now)


class EmotionAnalyzer:
    EMOTION_KEYWORDS = {
        EmotionType.HAPPY: ["微笑", "笑声", "开心", "快乐", "高兴", "愉悦", "满足", "兴奋"],
        EmotionType.SAD: ["哭泣", "悲伤", "难过", "低落", "忧郁", "沮丧", "失望"],
        EmotionType.ANGRY: ["皱眉", "怒视", "愤怒", "生气", "烦躁", "不满", "恼火"],
        EmotionType.SURPRISED: ["惊讶", "意外", "震惊", "诧异", "惊奇"],
        EmotionType.FEARFUL: ["恐惧", "害怕", "担忧", "紧张", "不安"],
        EmotionType.DISGUSTED: ["厌恶", "反感", "嫌弃", "恶心"],
        EmotionType.NEUTRAL: ["平静", "正常", "中立", "自然"],
        EmotionType.TIRED: ["疲惫", "困倦", "乏力", "无精打采", "疲倦"],
        EmotionType.ANXIOUS: ["焦虑", "担心", "不安", "紧张", "忧虑"],
        EmotionType.EXCITED: ["兴奋", "激动", "期待", "热情", "活跃"],
        EmotionType.CALM: ["放松", "宁静", "舒适", "安详", "从容"],
    }
    
    def __init__(self):
        self.mp_face_mesh = None
        self.face_mesh = None
        self._initialized = False
        
        self.emotion_history: List[EmotionState] = []
        self.physiological_history: List[PhysiologicalState] = []
        
        self.max_history = 100
    
    def _initialize(self):
        if not self._initialized:
            try:
                self.mp_face_mesh = mp.solutions.face_mesh
                self.face_mesh = self.mp_face_mesh.FaceMesh(
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                    max_num_faces=1
                )
                self._initialized = True
                logger.info("情绪分析器初始化完成")
            except Exception as e:
                logger.error(f"情绪分析器初始化失败: {e}")
                self._initialized = True
    
    def _extract_facial_features(self, image: np.ndarray) -> Dict[str, float]:
        if self.face_mesh is None:
            return self._simulate_facial_features()
        
        h, w, _ = image.shape
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(image_rgb)
        
        if not results.multi_face_landmarks:
            return self._simulate_facial_features()
        
        landmarks = results.multi_face_landmarks[0].landmark
        
        features = {}
        
        left_eye_upper = landmarks[386]
        left_eye_lower = landmarks[374]
        right_eye_upper = landmarks[159]
        right_eye_lower = landmarks[145]
        
        left_eye_open = abs(left_eye_upper.y - left_eye_lower.y)
        right_eye_open = abs(right_eye_upper.y - right_eye_lower.y)
        features["eye_openness"] = (left_eye_open + right_eye_open) / 2 * 100
        
        upper_lip = landmarks[13]
        lower_lip = landmarks[14]
        mouth_left = landmarks[61]
        mouth_right = landmarks[291]
        
        mouth_height = abs(upper_lip.y - lower_lip.y) * 100
        mouth_width = abs(mouth_left.x - mouth_right.x) * 100
        
        features["mouth_height"] = mouth_height
        features["mouth_width"] = mouth_width
        features["smile_intensity"] = mouth_width * (1 + mouth_height / 10)
        
        left_eyebrow = landmarks[70]
        right_eyebrow = landmarks[300]
        eye_level = (landmarks[33].y + landmarks[263].y) / 2
        
        features["eyebrow_raise"] = (eye_level - (left_eyebrow.y + right_eyebrow.y) / 2) * 100
        
        nose_tip = landmarks[1]
        forehead = landmarks[10]
        features["head_tilt"] = (nose_tip.y - forehead.y) * 50
        
        return features
    
    def _simulate_facial_features(self) -> Dict[str, float]:
        import random
        return {
            "eye_openness": random.uniform(20, 80),
            "mouth_height": random.uniform(5, 30),
            "mouth_width": random.uniform(15, 40),
            "smile_intensity": random.uniform(10, 80),
            "eyebrow_raise": random.uniform(-10, 20),
            "head_tilt": random.uniform(-20, 20),
        }
    
    def _detect_emotion_from_features(self, features: Dict[str, float]) -> List[Tuple[EmotionType, float]]:
        emotions = []
        
        smile = features.get("smile_intensity", 50)
        eye_open = features.get("eye_openness", 50)
        eyebrow_raise = features.get("eyebrow_raise", 0)
        mouth_height = features.get("mouth_height", 15)
        
        if smile > 60 and eye_open > 40:
            intensity = min(1.0, smile / 80 + eye_open / 100)
            emotions.append((EmotionType.HAPPY, intensity))
        
        if smile < 20 and eye_open < 30:
            intensity = min(1.0, (30 - eye_open) / 30 + (20 - smile) / 20)
            emotions.append((EmotionType.SAD, intensity * 0.5))
        
        if eyebrow_raise < -5 and mouth_height > 15:
            intensity = min(1.0, (20 + eyebrow_raise) / 20 + mouth_height / 30)
            emotions.append((EmotionType.ANGRY, intensity * 0.6))
        
        if eyebrow_raise > 10 and mouth_height > 20:
            intensity = min(1.0, eyebrow_raise / 20 + mouth_height / 40)
            emotions.append((EmotionType.SURPRISED, intensity))
        
        if eye_open < 25 and smile < 30:
            intensity = min(1.0, (30 - eye_open) / 30 + (30 - smile) / 30)
            emotions.append((EmotionType.TIRED, intensity * 0.7))
        
        if eyebrow_raise > 5 and eye_open > 60:
            intensity = min(1.0, eyebrow_raise / 15 + eye_open / 100)
            emotions.append((EmotionType.EXCITED, intensity * 0.6))
        
        neutral_intensity = 0.3
        emotions.append((EmotionType.NEUTRAL, neutral_intensity))
        emotions.append((EmotionType.CALM, 0.25))
        
        emotions.sort(key=lambda x: x[1], reverse=True)
        
        return emotions
    
    def _analyze_physiological_state(self, 
                                       heart_rate: int,
                                       hrv: float,
                                       spo2: float,
                                       stress_level: int,
                                       skin_temp: float,
                                       history_context: Optional[List] = None) -> PhysiologicalState:
        alerts = []
        
        if heart_rate > 100:
            heart_rate_status = "偏高"
            alerts.append(PhysiologicalAlert.ELEVATED_HEART_RATE)
        elif heart_rate < 50:
            heart_rate_status = "偏低"
            alerts.append(PhysiologicalAlert.LOW_HEART_RATE)
        else:
            heart_rate_status = "正常"
        
        if hrv < 30:
            hrv_status = "偏低"
            alerts.append(PhysiologicalAlert.IRREGULAR_HRV)
        elif hrv > 80:
            hrv_status = "优秀"
        else:
            hrv_status = "正常"
        
        if spo2 < 95:
            spo2_status = "偏低"
            alerts.append(PhysiologicalAlert.LOW_SPO2)
        else:
            spo2_status = "正常"
        
        if stress_level > 70:
            alerts.append(PhysiologicalAlert.HIGH_STRESS)
        
        fatigue_score = 0.0
        if heart_rate > 90 and hrv < 40:
            fatigue_score = 0.7
        elif heart_rate > 80 or hrv < 45:
            fatigue_score = 0.4
        elif stress_level > 60:
            fatigue_score = 0.5
        
        if fatigue_score > 0.5:
            alerts.append(PhysiologicalAlert.FATIGUE)
        
        recovery_score = 0.0
        if hrv > 50 and heart_rate < 75 and stress_level < 40:
            recovery_score = 0.8
        elif hrv > 40 and heart_rate < 85 and stress_level < 50:
            recovery_score = 0.5
        else:
            recovery_score = 0.3
        
        if not alerts:
            alerts.append(PhysiologicalAlert.NORMAL)
        
        return PhysiologicalState(
            heart_rate_status=heart_rate_status,
            hrv_status=hrv_status,
            spo2_status=spo2_status,
            stress_level=stress_level,
            fatigue_score=fatigue_score,
            recovery_score=recovery_score,
            alerts=alerts,
        )
    
    def _calculate_mood_score(self, 
                              primary_emotion: EmotionState,
                              physiological_state: PhysiologicalState) -> float:
        emotion_weights = {
            EmotionType.HAPPY: 1.0,
            EmotionType.EXCITED: 0.9,
            EmotionType.CALM: 0.8,
            EmotionType.NEUTRAL: 0.6,
            EmotionType.SURPRISED: 0.5,
            EmotionType.TIRED: 0.4,
            EmotionType.SAD: 0.3,
            EmotionType.ANXIOUS: 0.3,
            EmotionType.FEARFUL: 0.2,
            EmotionType.ANGRY: 0.2,
            EmotionType.DISGUSTED: 0.1,
        }
        
        base_score = emotion_weights.get(primary_emotion.emotion_type, 0.5)
        intensity_factor = primary_emotion.confidence
        
        physio_factor = 0.5
        if physiological_state.recovery_score > 0.6:
            physio_factor = 0.7
        elif physiological_state.fatigue_score > 0.5:
            physio_factor = 0.3
        
        mood_score = (base_score * 0.6 + physio_factor * 0.4) * intensity_factor
        mood_score = max(0.0, min(1.0, mood_score))
        
        return mood_score
    
    def _determine_emotion_trend(self, 
                                   current_emotion: EmotionState,
                                   history: List[EmotionState]) -> str:
        if len(history) < 3:
            return "稳定"
        
        recent = history[-10:]
        
        happy_count = sum(1 for e in recent if e.emotion_type == EmotionType.HAPPY)
        sad_count = sum(1 for e in recent if e.emotion_type in [EmotionType.SAD, EmotionType.TIRED])
        angry_count = sum(1 for e in recent if e.emotion_type in [EmotionType.ANGRY, EmotionType.ANXIOUS])
        
        if current_emotion.emotion_type == EmotionType.HAPPY and happy_count < len(recent) * 0.2:
            return "上升"
        elif current_emotion.emotion_type in [EmotionType.SAD, EmotionType.TIRED] and sad_count > len(recent) * 0.3:
            return "下降"
        elif current_emotion.emotion_type in [EmotionType.ANGRY, EmotionType.ANXIOUS] and angry_count > len(recent) * 0.2:
            return "波动"
        else:
            return "稳定"
    
    def _generate_recommendations(self, 
                                   result: EmotionalAnalysisResult) -> List[str]:
        recommendations = []
        
        primary = result.primary_emotion
        physio = result.physiological_state
        
        if primary.emotion_type == EmotionType.SAD:
            recommendations.append("看起来心情不太好，要不要听听轻松的音乐？")
            recommendations.append("试着做几次深呼吸，让自己放松下来。")
            recommendations.append("也许和朋友聊聊天会让你感觉好一些。")
        
        if primary.emotion_type == EmotionType.ANGRY:
            recommendations.append("我注意到你有些烦躁，先暂停一下冷静几秒吧。")
            recommendations.append("试着慢慢数到10，让情绪先平复下来。")
        
        if primary.emotion_type == EmotionType.TIRED:
            recommendations.append("你看起来有些疲惫，建议休息10-15分钟。")
            recommendations.append("可以做一些简单的伸展运动来缓解疲劳。")
            recommendations.append("记得补充水分，保持身体状态。")
        
        if primary.emotion_type == EmotionType.ANXIOUS:
            recommendations.append("感到焦虑是正常的，试着专注于当下。")
            recommendations.append("4-7-8呼吸法：吸气4秒，屏息7秒，呼气8秒。")
        
        if PhysiologicalAlert.HIGH_STRESS in physio.alerts:
            recommendations.append("压力水平较高，建议进行冥想或放松练习。")
            recommendations.append("暂时离开当前环境，做一些喜欢的事情。")
        
        if PhysiologicalAlert.FATIGUE in physio.alerts:
            recommendations.append("身体疲劳信号明显，请确保充足的休息时间。")
        
        if physio.recovery_score > 0.6:
            recommendations.append("你的恢复状态很好，保持当前的生活节奏！")
        
        if primary.emotion_type == EmotionType.HAPPY:
            recommendations.append("心情不错！继续保持这种积极的状态。")
            recommendations.append("好的情绪可以分享给身边的人哦！")
        
        if len(recommendations) == 0:
            recommendations.append("你的整体状态不错，继续保持健康的生活方式！")
            recommendations.append("记得定期关注自己的身体和心理健康。")
        
        return recommendations[:4]
    
    def analyze(self, 
                image: Optional[np.ndarray] = None,
                heart_rate: int = 72,
                hrv: float = 50.0,
                spo2: float = 98.0,
                stress_level: int = 40,
                skin_temp: float = 32.0) -> EmotionalAnalysisResult:
        self._initialize()
        
        if image is not None:
            features = self._extract_facial_features(image)
        else:
            features = self._simulate_facial_features()
        
        emotion_scores = self._detect_emotion_from_features(features)
        
        primary_type, primary_confidence = emotion_scores[0]
        primary_emotion = EmotionState(
            emotion_type=primary_type,
            confidence=primary_confidence,
            intensity=primary_confidence,
            facial_features=features,
        )
        
        secondary_emotions = []
        for emotion_type, confidence in emotion_scores[1:4]:
            if confidence > 0.2:
                secondary_emotions.append(EmotionState(
                    emotion_type=emotion_type,
                    confidence=confidence,
                    intensity=confidence,
                    facial_features=features,
                ))
        
        physiological_state = self._analyze_physiological_state(
            heart_rate=heart_rate,
            hrv=hrv,
            spo2=spo2,
            stress_level=stress_level,
            skin_temp=skin_temp,
            history_context=self.physiological_history,
        )
        
        mood_score = self._calculate_mood_score(primary_emotion, physiological_state)
        
        emotion_trend = self._determine_emotion_trend(primary_emotion, self.emotion_history)
        
        self.emotion_history.append(primary_emotion)
        self.physiological_history.append(physiological_state)
        
        if len(self.emotion_history) > self.max_history:
            self.emotion_history = self.emotion_history[-self.max_history:]
            self.physiological_history = self.physiological_history[-self.max_history:]
        
        result = EmotionalAnalysisResult(
            primary_emotion=primary_emotion,
            secondary_emotions=secondary_emotions,
            physiological_state=physiological_state,
            overall_mood_score=mood_score,
            emotion_trend=emotion_trend,
            recommendations=[],
        )
        
        recommendations = self._generate_recommendations(result)
        result.recommendations = recommendations
        
        logger.info(f"情绪分析完成: 主要情绪={primary_type.value}, 情绪评分={mood_score:.2f}")
        
        return result
    
    def get_emotion_history_summary(self, 
                                     last_n_minutes: int = 60) -> Dict:
        if not self.emotion_history:
            return {
                "emotion_counts": {},
                "average_mood": 0.5,
                "trend": "无数据",
            }
        
        now = datetime.now()
        cutoff = now - timedelta(minutes=last_n_minutes)
        
        recent_emotions = [
            e for e in self.emotion_history 
            if e.timestamp >= cutoff
        ]
        
        if not recent_emotions:
            recent_emotions = self.emotion_history[-20:]
        
        emotion_counts = {}
        for emotion in recent_emotions:
            emotion_type = emotion.emotion_type.value
            emotion_counts[emotion_type] = emotion_counts.get(emotion_type, 0) + 1
        
        dominant_emotion = max(emotion_counts.items(), key=lambda x: x[1])[0] if emotion_counts else "未知"
        
        return {
            "emotion_counts": emotion_counts,
            "dominant_emotion": dominant_emotion,
            "total_samples": len(recent_emotions),
        }
    
    def release(self):
        if self.face_mesh:
            self.face_mesh.close()
            self._initialized = False
            logger.info("情绪分析器已释放")
    
    def __del__(self):
        self.release()
