"""
数字伴侣模块 - 增强版
包含全面异常捕获、空值保护、Pydantic集成、更拟人化对话话术
"""

import random
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from loguru import logger

from app.schemas import (
    UserProfile,
    HealthContext,
    AnalysisResult,
    InteractionType,
    VoiceTone,
    safe_get,
    sanitize_numeric,
    sanitize_string,
    safe_list_access,
)
from app.utils import (
    safe_execute,
    ErrorHandler,
    safe_json_parse,
    ConversationMemory,
)
from app.ai import EnhancedMultimodalAnalyzer
from app.wearable import WearableSimulator, ActivityLevel, SleepStage
from app.emotion import EmotionAnalyzer
from app.vision import PoseDetector, FoodRecognizer
from config import settings


class Persona:
    NAME = "小安"
    
    CHARACTERISTICS = {
        "温暖": True,
        "同理心": True,
        "积极": True,
        "耐心": True,
        "乐观": True,
    }
    
    GREETINGS = {
        "早晨": [
            "早上好，{name}！新的一天开始了，感觉怎么样？昨晚睡得好吗？",
            "早安呀，{name}！今天的阳光真好，你的精神看起来也不错呢。",
            "嗨，{name}，新的一天又开始了，准备好迎接它了吗？记得先喝杯水哦。",
        ],
        "中午": [
            "中午好，{name}！工作辛苦了一上午，记得休息一下，让眼睛放松放松。",
            "午安，{name}！午饭时间到了，记得好好吃饭，营养均衡很重要哦。",
        ],
        "傍晚": [
            "傍晚好，{name}！一天快要结束了，今天过得怎么样？有没有什么开心的事想分享？",
            "嗨，{name}，夕阳西下，这是放松的好时机。辛苦了一天，该让自己歇歇了。",
        ],
        "晚上": [
            "晚上好，{name}！准备好放松了吗？今天辛苦了，是时候让身心休息一下了。",
            "晚安时光，{name}，今天的你已经做得足够好了。现在，让我们一起为明天的活力充电吧。",
        ],
        "深夜": [
            "这么晚了，{name}，还没睡吗？身体需要好好休息哦，熬夜对身体不好。",
            "夜深了，{name}，如果睡不着，我们可以聊聊天放松一下。或者试着深呼吸，让自己慢慢平静下来。",
        ],
    }
    
    ENCOURAGEMENTS = [
        "你做得很好！每一小步都值得被肯定。继续保持这份努力，我为你感到骄傲！",
        "继续保持，我看到了你的进步！你比想象中更强大，相信自己！",
        "今天的你比昨天更棒，这就是进步！坚持下去，美好的事情正在发生。",
        "你的努力不会白费，我一直在这里支持着你！记住，每一份坚持都有意义。",
        "太棒了！你正在走上坡路，虽然可能有点累，但风景会越来越好的。",
    ]
    
    COMFORTS = {
        "悲伤": [
            "我理解这种感受，难过是完全正常的。你不需要一直坚强，想哭就哭吧，我会一直在这里陪着你。",
            "有时候，允许自己感受悲伤也是一种疗愈。眼泪也是一种释放，让情绪流动起来吧，我在这里倾听。",
            "每个人都会有低落的时候，这并不代表软弱。你愿意告诉我发生了什么吗？说出来可能会好一些。",
        ],
        "焦虑": [
            "深呼吸，让我们一起回到当下。吸气4秒，屏息7秒，呼气8秒。你是安全的，一切都会好起来的。",
            "感到不安是正常的，但请记住：你已经经历过很多困难，这次也不例外。你比想象中更强大。",
            "把注意力集中在呼吸上，慢慢吸气，慢慢呼气。想象那些让你焦虑的想法像云一样飘过，不去评判它们。你做得很好。",
        ],
        "愤怒": [
            "愤怒是一种正常的情绪，它在告诉你有些事情需要改变。我理解你的感受，有时候愤怒是保护自己的方式。",
            "我感受到了你心中的情绪在涌动。可以试着数到10，给自己一点冷静的时间。记住，让这种情绪流动，但不要让它控制你。",
            "你的感受值得被尊重和表达。如果愿意，我们可以一起找到更好的方式来处理这种情绪。你并不孤单。",
        ],
        "疲惫": [
            "你的身体正在发出需要休息的信号，请认真对待。这不是软弱，而是身体在保护自己。",
            "你已经做得够多了。现在，允许自己停下来，让身心得到恢复。休息不是浪费时间，是为了更好地出发。",
            "疲惫是身体在说：'请照顾我'。现在最重要的是休息，不是效率。也许现在就是放下一切，让自己放松的最好时机。",
        ],
    }
    
    CELEBRATIONS = [
        "太棒了！{achievement}！这真的值得庆祝！你的坚持和努力终于有了回报，我为你感到无比骄傲！",
        "哇！{achievement}！你知道吗？这种积极的能量真的很有感染力！继续保持这份好心情，好的状态值得保持！",
        "太棒了！{achievement}！这是你应得的快乐时刻，尽情享受吧！记得把这份积极传递给身边的人哦！",
    ]
    
    THANKS_RESPONSES = [
        "不客气呀，{name}！能帮到你我也很开心。有什么需要随时告诉我，我一直都在。",
        "别这么客气，我们是朋友呀！互相支持是应该的。如果你还有其他需要，尽管说。",
        "哈哈，不用谢！看到你状态好起来，我也很高兴。继续加油哦！",
    ]
    
    APOLOGIES = [
        "抱歉，{name}，我刚才没有完全理解你的意思。能再跟我说一遍吗？我会认真倾听的。",
        "对不起，我好像理解错了。你愿意再解释一下吗？我想更好地理解你的感受。",
    ]
    
    CONCERN_MSGS = {
        "high_heart_rate": "我注意到你的心率有些变化，建议放松一下。试着做几次深呼吸，让自己慢慢平静下来。",
        "high_stress": "压力水平有些高，需要关注一下。要不要试试5-4-3-2-1减压法？说出5个你看到的、4个你听到的、3个你摸到的、2个你闻到的、1个你尝到的。",
        "poor_posture": "姿态需要注意改善哦。建议每30分钟调整一次坐姿，可以尝试靠墙站立练习，每次5-10分钟。",
        "emotional_low": "情绪状态需要关注。没关系，每个人都会有起伏的时候。如果想倾诉，我随时都在这里倾听。",
        "low_activity": "活动量有些低。建议每小时起身活动5分钟，避免久坐。可以试着做一些简单的伸展运动或瑜伽。",
    }
    
    @classmethod
    def get_greeting(cls, time_of_day: str, user_name: str = "") -> str:
        if not user_name or not user_name.strip():
            user_name = "朋友"
        
        greetings = cls.GREETINGS.get(time_of_day, cls.GREETINGS["早晨"])
        selected = random.choice(greetings)
        return selected.format(name=user_name)
    
    @classmethod
    def get_encouragement(cls) -> str:
        return random.choice(cls.ENCOURAGEMENTS)
    
    @classmethod
    def get_comfort(cls, emotion: str) -> str:
        comforts = cls.COMFORTS.get(emotion, [
            "我在这里，无论你经历什么，都不是孤单的。你的感受是真实的，也是重要的。愿意分享更多吗？",
        ])
        return random.choice(comforts)
    
    @classmethod
    def get_celebration(cls, achievement: str) -> str:
        if not achievement:
            achievement = "你今天的状态非常好"
        return random.choice(cls.CELEBRATIONS).format(achievement=achievement)
    
    @classmethod
    def get_thanks_response(cls, user_name: str = "") -> str:
        if not user_name or not user_name.strip():
            user_name = "朋友"
        return random.choice(cls.THANKS_RESPONSES).format(name=user_name)
    
    @classmethod
    def get_apology(cls, user_name: str = "") -> str:
        if not user_name or not user_name.strip():
            user_name = "朋友"
        return random.choice(cls.APOLOGIES).format(name=user_name)


class InteractionContext:
    def __init__(self):
        self.pose_data: Optional[Dict] = None
        self.food_data: Optional[Dict] = None
        self.wearable_reading: Optional[Dict] = None
        self.wearable_metrics: Optional[Dict] = None
        self.emotion_result: Optional[Dict] = None
        self.multimodal_result: Optional[AnalysisResult] = None
        self.user_input: Optional[str] = None
        self.time_of_day: str = "白天"
        self.user_profile: UserProfile = UserProfile()
        self.timestamp: datetime = datetime.now()


class CompanionMessage:
    def __init__(
        self,
        content: str,
        tone: VoiceTone = VoiceTone.WARM,
        interaction_type: InteractionType = InteractionType.LISTENING,
        context_summary: Optional[str] = None,
        suggestions: Optional[List[str]] = None,
        emotional_response: Optional[str] = None,
    ):
        self.content = content
        self.tone = tone
        self.interaction_type = interaction_type
        self.context_summary = context_summary
        self.suggestions = suggestions or []
        self.emotional_response = emotional_response
        self.timestamp = datetime.now()
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "tone": self.tone.value if hasattr(self.tone, 'value') else str(self.tone),
            "interaction_type": self.interaction_type.value if hasattr(self.interaction_type, 'value') else str(self.interaction_type),
            "context_summary": self.context_summary,
            "suggestions": self.suggestions,
            "emotional_response": self.emotional_response,
            "timestamp": self.timestamp.isoformat(),
        }


class DigitalCompanion:
    def __init__(self, user_profile: Optional[Dict] = None):
        self._initialize_components(user_profile)
        logger.info(f"数字伴侣 {Persona.NAME} 已初始化完成")
    
    def _initialize_components(self, user_profile: Optional[Dict] = None):
        try:
            profile_dict = user_profile or {}
            self.user_profile = UserProfile(
                name=sanitize_string(profile_dict.get("name", "")),
                age=int(sanitize_numeric(profile_dict.get("age", 30), 0, 120, 30)),
                weight_kg=sanitize_numeric(profile_dict.get("weight_kg", 70.0), 20, 300, 70.0),
                height_cm=sanitize_numeric(profile_dict.get("height_cm", 175.0), 50, 250, 175.0),
                gender=sanitize_string(profile_dict.get("gender", "male")),
                base_fitness_level=sanitize_string(profile_dict.get("base_fitness_level", "moderate")),
            )
        except Exception as e:
            logger.warning(f"用户配置解析失败，使用默认值: {e}")
            self.user_profile = UserProfile()
        
        self._pose_detector: Optional[PoseDetector] = None
        self._food_recognizer: Optional[FoodRecognizer] = None
        self._wearable_simulator: Optional[WearableSimulator] = None
        self._emotion_analyzer: Optional[EmotionAnalyzer] = None
        self._multimodal_analyzer: Optional[EnhancedMultimodalAnalyzer] = None
        
        self.conversation_memory = ConversationMemory(
            max_messages=settings.MAX_CONVERSATION_HISTORY,
            max_tokens=4000,
        )
        
        self.last_interaction_time: Optional[datetime] = None
        self.user_state: Dict[str, Any] = {
            "last_emotion": "平静",
            "last_activity": "休息",
            "energy_level": 0.7,
            "stress_level": 0.4,
        }
        
        self.daily_reminders: Dict[str, bool] = {
            "喝水提醒": False,
            "运动提醒": False,
            "休息提醒": False,
            "睡眠提醒": False,
        }
        
        self.wearable_data_history: List[Dict] = []
        self.conversation_history: List[CompanionMessage] = []
    
    @property
    def pose_detector(self) -> PoseDetector:
        if self._pose_detector is None:
            try:
                self._pose_detector = PoseDetector()
            except Exception as e:
                logger.error(f"姿态检测器初始化失败: {e}")
                raise
        return self._pose_detector
    
    @property
    def food_recognizer(self) -> FoodRecognizer:
        if self._food_recognizer is None:
            try:
                self._food_recognizer = FoodRecognizer()
            except Exception as e:
                logger.error(f"食物识别器初始化失败: {e}")
                raise
        return self._food_recognizer
    
    @property
    def wearable_simulator(self) -> WearableSimulator:
        if self._wearable_simulator is None:
            try:
                self._wearable_simulator = WearableSimulator(self.user_profile.model_dump())
            except Exception as e:
                logger.error(f"可穿戴设备模拟器初始化失败: {e}")
                raise
        return self._wearable_simulator
    
    @property
    def emotion_analyzer(self) -> EmotionAnalyzer:
        if self._emotion_analyzer is None:
            try:
                self._emotion_analyzer = EmotionAnalyzer()
            except Exception as e:
                logger.error(f"情绪分析器初始化失败: {e}")
                raise
        return self._emotion_analyzer
    
    @property
    def multimodal_analyzer(self) -> EnhancedMultimodalAnalyzer:
        if self._multimodal_analyzer is None:
            try:
                self._multimodal_analyzer = EnhancedMultimodalAnalyzer()
                self._multimodal_analyzer.set_user_profile(self.user_profile)
            except Exception as e:
                logger.error(f"多模态分析器初始化失败: {e}")
                raise
        return self._multimodal_analyzer
    
    def _get_time_of_day(self) -> str:
        hour = datetime.now().hour
        
        if 5 <= hour < 9:
            return "早晨"
        elif 9 <= hour < 14:
            return "中午"
        elif 14 <= hour < 18:
            return "傍晚"
        elif 18 <= hour < 23:
            return "晚上"
        else:
            return "深夜"
    
    def _build_interaction_context(
        self,
        image: Optional[Any] = None,
        user_input: Optional[str] = None,
    ) -> InteractionContext:
        context = InteractionContext()
        context.user_input = sanitize_string(user_input)
        context.time_of_day = self._get_time_of_day()
        context.user_profile = self.user_profile.model_copy()
        
        try:
            if image is not None:
                pose_result = safe_execute(
                    self.pose_detector.detect,
                    image,
                    default=None,
                    log_error=True,
                )
                
                if pose_result:
                    context.pose_data = {
                        "activity_type": sanitize_string(getattr(pose_result, 'activity_type', '未知')),
                        "posture_score": sanitize_numeric(getattr(pose_result, 'posture_score', 0.5), 0, 1, 0.5),
                        "activity_confidence": sanitize_numeric(getattr(pose_result, 'activity_confidence', 0.5), 0, 1, 0.5),
                        "calories_burned_estimate": sanitize_numeric(getattr(pose_result, 'calories_burned_estimate', 0), 0, default=0),
                        "duration_seconds": sanitize_numeric(getattr(pose_result, 'duration_seconds', 0), 0, default=0),
                    }
                
                food_result = safe_execute(
                    self.food_recognizer.recognize,
                    image,
                    default=None,
                    log_error=True,
                )
                
                if food_result and hasattr(food_result, 'food_items') and food_result.food_items:
                    food_items = []
                    for item in food_result.food_items:
                        food_items.append({
                            "name": sanitize_string(getattr(item, 'name', '未知食物')),
                            "calories_estimate": sanitize_numeric(getattr(item, 'calories_estimate', 0), 0, default=0),
                            "confidence": sanitize_numeric(getattr(item, 'confidence', 0.5), 0, 1, 0.5),
                        })
                    
                    context.food_data = {
                        "meal_type": sanitize_string(getattr(food_result, 'meal_type', '未知')),
                        "health_score": sanitize_numeric(getattr(food_result, 'health_score', 0.5), 0, 1, 0.5),
                        "total_calories": sanitize_numeric(getattr(food_result, 'total_calories', 0), 0, default=0),
                        "total_protein": sanitize_numeric(getattr(food_result, 'total_protein', 0), 0, default=0),
                        "total_carbs": sanitize_numeric(getattr(food_result, 'total_carbs', 0), 0, default=0),
                        "total_fat": sanitize_numeric(getattr(food_result, 'total_fat', 0), 0, default=0),
                        "food_items": food_items,
                    }
        except Exception as e:
            logger.error(f"图像处理失败: {e}")
            context.pose_data = None
            context.food_data = None
        
        try:
            wearable_reading = safe_execute(
                self.wearable_simulator.get_reading,
                default=None,
                log_error=True,
            )
            
            if wearable_reading:
                context.wearable_reading = {
                    "heart_rate": int(sanitize_numeric(getattr(wearable_reading, 'heart_rate', 72), 30, 220, 72)),
                    "heart_rate_variability": sanitize_numeric(getattr(wearable_reading, 'heart_rate_variability', 50.0), 10, 200, 50.0),
                    "blood_oxygen_saturation": sanitize_numeric(getattr(wearable_reading, 'blood_oxygen_saturation', 98.0), 70, 100, 98.0),
                    "systolic_blood_pressure": getattr(wearable_reading, 'systolic_blood_pressure', None),
                    "diastolic_blood_pressure": getattr(wearable_reading, 'diastolic_blood_pressure', None),
                    "steps": int(sanitize_numeric(getattr(wearable_reading, 'steps', 0), 0, default=0)),
                    "calories_burned": sanitize_numeric(getattr(wearable_reading, 'calories_burned', 0), 0, default=0),
                    "distance_km": sanitize_numeric(getattr(wearable_reading, 'distance_km', 0), 0, default=0),
                    "active_minutes": int(sanitize_numeric(getattr(wearable_reading, 'active_minutes', 0), 0, default=0)),
                    "skin_temperature": sanitize_numeric(getattr(wearable_reading, 'skin_temperature', 32.0), 25, 42, 32.0),
                    "stress_level": int(sanitize_numeric(getattr(wearable_reading, 'stress_level', 40), 0, 100, 40)),
                    "activity_level": sanitize_string(getattr(getattr(wearable_reading, 'activity_level', None), 'value', '休息')),
                }
                
                self.wearable_data_history.append(context.wearable_reading)
                
                if len(self.wearable_data_history) >= 10:
                    try:
                        recent_data = self.wearable_data_history[-100:]
                        metrics = self.wearable_simulator.calculate_health_metrics(recent_data)
                        if metrics:
                            context.wearable_metrics = {
                                "average_heart_rate": sanitize_numeric(getattr(metrics, 'average_heart_rate', 72.0), 30, 220, 72.0),
                                "resting_heart_rate": int(sanitize_numeric(getattr(metrics, 'resting_heart_rate', 65), 30, 100, 65)),
                                "heart_rate_variability_avg": sanitize_numeric(getattr(metrics, 'heart_rate_variability_avg', 50.0), 10, 200, 50.0),
                                "average_blood_oxygen": sanitize_numeric(getattr(metrics, 'average_blood_oxygen', 98.0), 70, 100, 98.0),
                                "total_steps": int(sanitize_numeric(getattr(metrics, 'total_steps', 0), 0, default=0)),
                                "total_calories": sanitize_numeric(getattr(metrics, 'total_calories', 0), 0, default=0),
                                "average_stress_level": sanitize_numeric(getattr(metrics, 'average_stress_level', 40.0), 0, 100, 40.0),
                                "health_score": sanitize_numeric(getattr(metrics, 'health_score', 0.5), 0, 1, 0.5),
                            }
                    except Exception as e:
                        logger.error(f"健康指标计算失败: {e}")
        except Exception as e:
            logger.error(f"可穿戴数据获取失败: {e}")
        
        try:
            emotion_kwargs = {}
            if context.wearable_reading:
                emotion_kwargs = {
                    "heart_rate": safe_get(context.wearable_reading, 'heart_rate', 72),
                    "hrv": safe_get(context.wearable_reading, 'heart_rate_variability', 50.0),
                    "spo2": safe_get(context.wearable_reading, 'blood_oxygen_saturation', 98.0),
                    "stress_level": safe_get(context.wearable_reading, 'stress_level', 40),
                    "skin_temp": safe_get(context.wearable_reading, 'skin_temperature', 32.0),
                }
            
            emotion_result = safe_execute(
                self.emotion_analyzer.analyze,
                image,
                **emotion_kwargs,
                default=None,
                log_error=True,
            )
            
            if emotion_result:
                primary = getattr(emotion_result, 'primary_emotion', None)
                physio = getattr(emotion_result, 'physiological_state', None)
                
                context.emotion_result = {
                    "primary_emotion": {
                        "emotion_type": sanitize_string(getattr(getattr(primary, 'emotion_type', None), 'value', '平静')),
                        "confidence": sanitize_numeric(getattr(primary, 'confidence', 0.5), 0, 1, 0.5),
                        "intensity": sanitize_numeric(getattr(primary, 'intensity', 0.5), 0, 1, 0.5),
                    },
                    "secondary_emotions": [],
                    "overall_mood_score": sanitize_numeric(getattr(emotion_result, 'overall_mood_score', 0.5), 0, 1, 0.5),
                    "emotion_trend": sanitize_string(getattr(emotion_result, 'emotion_trend', '稳定')),
                    "physiological_state": {
                        "heart_rate_status": sanitize_string(getattr(physio, 'heart_rate_status', '正常')),
                        "hrv_status": sanitize_string(getattr(physio, 'hrv_status', '正常')),
                        "spo2_status": sanitize_string(getattr(physio, 'spo2_status', '正常')),
                        "stress_level": int(sanitize_numeric(getattr(physio, 'stress_level', 40), 0, 100, 40)),
                        "fatigue_score": sanitize_numeric(getattr(physio, 'fatigue_score', 0.0), 0, 1, 0.0),
                        "recovery_score": sanitize_numeric(getattr(physio, 'recovery_score', 0.5), 0, 1, 0.5),
                        "alerts": [],
                    },
                }
                
                secondary = getattr(emotion_result, 'secondary_emotions', [])
                if secondary:
                    for e in secondary[:3]:
                        context.emotion_result["secondary_emotions"].append({
                            "emotion_type": sanitize_string(getattr(getattr(e, 'emotion_type', None), 'value', '平静')),
                            "confidence": sanitize_numeric(getattr(e, 'confidence', 0.5), 0, 1, 0.5),
                        })
                
                alerts = getattr(physio, 'alerts', [])
                if alerts:
                    context.emotion_result["physiological_state"]["alerts"] = [
                        sanitize_string(getattr(a, 'value', str(a))) for a in alerts
                    ]
                
                self.user_state["last_emotion"] = context.emotion_result["primary_emotion"]["emotion_type"]
                self.user_state["stress_level"] = context.emotion_result["physiological_state"]["stress_level"] / 100.0
        except Exception as e:
            logger.error(f"情绪分析失败: {e}")
        
        try:
            health_context = HealthContext(
                pose_data=context.pose_data,
                food_data=context.food_data,
                wearable_data=context.wearable_reading,
                emotion_data=context.emotion_result,
                user_profile=self.user_profile,
            )
            
            multimodal_result = safe_execute(
                self.multimodal_analyzer.analyze,
                health_context,
                default=None,
                log_error=True,
            )
            
            context.multimodal_result = multimodal_result
        except Exception as e:
            logger.error(f"多模态分析失败: {e}")
        
        return context
    
    def _detect_emotional_keywords(self, user_input: str) -> Optional[str]:
        emotion_keywords = {
            "悲伤": ["悲伤", "难过", "不开心", "伤心", "抑郁", "低落", "想哭", "哭了"],
            "焦虑": ["焦虑", "紧张", "担心", "不安", "害怕", "恐惧", "压力大", "压力"],
            "愤怒": ["生气", "愤怒", "烦躁", "恼火", "不爽", "气死", "火大"],
            "疲惫": ["累", "疲惫", "困", "好累", "疲劳", "没力气", "乏力"],
            "开心": ["开心", "高兴", "快乐", "兴奋", "激动", "太好了", "太棒了"],
            "感谢": ["谢谢", "感谢", "多谢", "thanks", "thank"],
        }
        
        user_lower = user_input.lower()
        
        for emotion, keywords in emotion_keywords.items():
            for kw in keywords:
                if kw in user_lower:
                    return emotion
        
        return None
    
    def _generate_emotional_response(self, context: InteractionContext) -> CompanionMessage:
        if not context.emotion_result:
            return self._generate_default_message()
        
        primary_emotion = safe_get(
            context.emotion_result, 
            'primary_emotion.emotion_type', 
            '平静'
        )
        mood_score = safe_get(
            context.emotion_result, 
            'overall_mood_score', 
            0.5
        )
        
        emotional_support_map = {
            "悲伤": {
                "tone": VoiceTone.GENTLE,
                "type": InteractionType.EMOTIONAL_SUPPORT,
                "comfort": Persona.get_comfort("悲伤"),
            },
            "焦虑": {
                "tone": VoiceTone.CALM,
                "type": InteractionType.EMOTIONAL_SUPPORT,
                "comfort": Persona.get_comfort("焦虑"),
            },
            "愤怒": {
                "tone": VoiceTone.CALM,
                "type": InteractionType.EMOTIONAL_SUPPORT,
                "comfort": Persona.get_comfort("愤怒"),
            },
            "疲惫": {
                "tone": VoiceTone.GENTLE,
                "type": InteractionType.EMOTIONAL_SUPPORT,
                "comfort": Persona.get_comfort("疲惫"),
            },
        }
        
        if primary_emotion in emotional_support_map:
            support = emotional_support_map[primary_emotion]
            suggestions = []
            
            if context.multimodal_result:
                for rec in context.multimodal_result.recommendations:
                    if isinstance(rec, dict):
                        suggestions.append(safe_get(rec, 'content', ''))
                    else:
                        suggestions.append(str(rec))
            
            return CompanionMessage(
                content=support["comfort"],
                tone=support["tone"],
                interaction_type=support["type"],
                context_summary=f"检测到{primary_emotion}情绪，情绪评分{mood_score:.2f}",
                suggestions=suggestions[:3],
                emotional_response=f"感受到你的{primary_emotion}，我在这里陪着你。",
            )
        
        positive_emotions = ["快乐", "兴奋", "放松", "平静"]
        if primary_emotion in positive_emotions and mood_score > 0.7:
            achievement = f"你的情绪状态非常好，正处于{primary_emotion}中"
            return CompanionMessage(
                content=Persona.get_celebration(achievement),
                tone=VoiceTone.ENERGETIC,
                interaction_type=InteractionType.CELEBRATION,
                context_summary=f"情绪状态积极：{primary_emotion}，评分{mood_score:.2f}",
                suggestions=["继续保持这份好心情！", "好的情绪值得分享给身边的人"],
                emotional_response="看到你这么开心，我也感到很快乐！",
            )
        
        return self._generate_default_message()
    
    def _generate_concern_response(self, context: InteractionContext) -> Optional[CompanionMessage]:
        if not context.multimodal_result:
            return None
        
        risk_factors = context.multimodal_result.risk_factors
        if not risk_factors:
            return None
        
        concerns = []
        
        if context.wearable_reading:
            hr = safe_get(context.wearable_reading, 'heart_rate', 72)
            if hr > 100:
                concerns.append(Persona.CONCERN_MSGS["high_heart_rate"])
            
            stress = safe_get(context.wearable_reading, 'stress_level', 40)
            if stress > 60:
                concerns.append(Persona.CONCERN_MSGS["high_stress"])
        
        if context.pose_data:
            posture = safe_get(context.pose_data, 'posture_score', 0.5)
            if posture < 0.5:
                concerns.append(Persona.CONCERN_MSGS["poor_posture"])
        
        if not concerns:
            for risk in risk_factors:
                risk_str = str(risk)
                if "心率" in risk_str:
                    concerns.append(Persona.CONCERN_MSGS["high_heart_rate"])
                elif "压力" in risk_str:
                    concerns.append(Persona.CONCERN_MSGS["high_stress"])
                elif "姿态" in risk_str:
                    concerns.append(Persona.CONCERN_MSGS["poor_posture"])
                elif "情绪" in risk_str:
                    concerns.append(Persona.CONCERN_MSGS["emotional_low"])
        
        if concerns:
            main_concern = concerns[0]
            
            suggestions = []
            if context.multimodal_result:
                for rec in context.multimodal_result.recommendations:
                    if isinstance(rec, dict):
                        suggestions.append(safe_get(rec, 'content', ''))
                    else:
                        suggestions.append(str(rec))
            
            return CompanionMessage(
                content=f"{main_concern}不过别担心，我们可以一起调整。有什么想聊聊的吗？",
                tone=VoiceTone.CALM,
                interaction_type=InteractionType.CONCERN,
                context_summary="检测到需要关注的健康指标",
                suggestions=suggestions[:3],
                emotional_response="我在这里陪着你，我们可以一起改善这些情况。",
            )
        
        return None
    
    def _generate_positive_response(self, context: InteractionContext) -> Optional[CompanionMessage]:
        if not context.multimodal_result:
            return None
        
        positive_indicators = context.multimodal_result.positive_indicators
        risk_factors = context.multimodal_result.risk_factors
        
        if positive_indicators and not risk_factors:
            return CompanionMessage(
                content=Persona.get_encouragement(),
                tone=VoiceTone.WARM,
                interaction_type=InteractionType.MOTIVATION,
                context_summary="健康状态良好",
                suggestions=["继续保持当前的健康生活方式", "定期关注身体状态"],
                emotional_response="你的状态很好，继续保持！",
            )
        
        return None
    
    def _generate_default_message(self) -> CompanionMessage:
        user_name = self.user_profile.name or ""
        if not user_name:
            user_name = "朋友"
        
        messages = [
            f"我是{Persona.NAME}，你的健康伴侣。我在这里随时准备倾听和支持你。有什么想聊聊的吗？",
            f"嗨，{user_name}！我是{Persona.NAME}。我不仅可以帮你分析健康状态，也可以陪你聊聊天。今天感觉怎么样？",
            f"{Persona.NAME}随时为你服务。无论是健康问题还是想倾诉心事，我都在这里。想说说吗？",
        ]
        
        return CompanionMessage(
            content=random.choice(messages),
            tone=VoiceTone.WARM,
            interaction_type=InteractionType.LISTENING,
            context_summary="等待用户输入",
            suggestions=["想聊聊什么吗？", "或者让我帮你分析一下健康状态"],
        )
    
    def _generate_greeting(self) -> CompanionMessage:
        time_of_day = self._get_time_of_day()
        user_name = self.user_profile.name or ""
        
        greeting = Persona.get_greeting(time_of_day, user_name)
        
        suggestions = []
        if time_of_day == "早晨":
            suggestions = ["今天有什么计划吗？", "让我们一起看看你的健康状态", "记得先喝杯水哦"]
        elif time_of_day == "中午":
            suggestions = ["记得吃营养均衡的午餐", "工作累了可以休息一下", "适当活动一下身体"]
        elif time_of_day == "傍晚":
            suggestions = ["今天辛苦了，需要我帮你放松一下吗？", "总结一下今天的健康状态", "想聊聊今天发生的事吗"]
        elif time_of_day == "晚上":
            suggestions = ["准备好休息了吗？", "让我们回顾一下今天", "需要我帮你放松吗"]
        else:
            suggestions = ["这么晚了还没睡，需要我陪你聊聊吗？", "身体需要休息了", "试着深呼吸放松一下"]
        
        return CompanionMessage(
            content=greeting,
            tone=VoiceTone.WARM,
            interaction_type=InteractionType.GREETING,
            context_summary=f"{time_of_day}问候",
            suggestions=suggestions,
        )
    
    def _check_reminders(self) -> Optional[CompanionMessage]:
        hour = datetime.now().hour
        now = datetime.now()
        
        if not self.last_interaction_time:
            return None
        
        time_since_last = now - self.last_interaction_time
        
        if time_since_last.total_seconds() < 1800:
            return None
        
        reminders = []
        
        if (9 <= hour <= 21) and not self.daily_reminders["喝水提醒"]:
            if random.random() < 0.5:
                reminders.append((
                    "喝水提醒",
                    "时间差不多了，记得补充水分哦。身体的每一个细胞都在期待着水的滋养。每天喝够水，皮肤和气色都会变好呢！",
                    InteractionType.REMINDER,
                ))
        
        if (10 <= hour <= 18) and not self.daily_reminders["运动提醒"]:
            if time_since_last.total_seconds() > 3600 and random.random() < 0.4:
                reminders.append((
                    "运动提醒",
                    "久坐了一段时间，建议起身活动一下。哪怕只是简单的伸展，对身体也很有好处。可以试着转转头、耸耸肩，缓解一下颈部和肩部的疲劳哦。",
                    InteractionType.REMINDER,
                ))
        
        if (22 <= hour or hour < 6) and not self.daily_reminders["睡眠提醒"]:
            if random.random() < 0.6:
                reminders.append((
                    "睡眠提醒",
                    "现在是休息的好时机。良好的睡眠是健康的基础，让我们为明天的活力充电。试着放下手机，让眼睛和大脑都休息一下吧。",
                    InteractionType.REMINDER,
                ))
        
        if reminders:
            title, content, interaction_type = reminders[0]
            self.daily_reminders[title] = True
            
            return CompanionMessage(
                content=content,
                tone=VoiceTone.GENTLE,
                interaction_type=interaction_type,
                context_summary=title,
                suggestions=["记得照顾好自己的身体"],
            )
        
        return None
    
    def interact(
        self,
        image: Optional[Any] = None,
        user_input: Optional[str] = None,
    ) -> CompanionMessage:
        user_input = sanitize_string(user_input)
        
        logger.info(f"开始交互 - 用户输入: {user_input[:50] if user_input else '无'}")
        
        is_first_interaction = self.last_interaction_time is None
        is_pure_greeting = False
        is_thanks = False
        
        if user_input:
            emotion_keyword = self._detect_emotional_keywords(user_input)
            
            if emotion_keyword == "感谢":
                is_thanks = True
            elif emotion_keyword:
                pass
            else:
                greetings = ["你好", "嗨", "hello", "hi", "早上好", "晚上好", "下午好", "哈喽", "hi"]
                if any(g in user_input.lower() for g in greetings) and len(user_input) < 15:
                    is_pure_greeting = True
        
        if is_first_interaction and not user_input:
            greeting = self._generate_greeting()
            self.conversation_history.append(greeting)
            self.conversation_memory.add_message("assistant", greeting.content)
            self.last_interaction_time = datetime.now()
            return greeting
        
        if is_pure_greeting:
            greeting = self._generate_greeting()
            self.conversation_history.append(greeting)
            self.conversation_memory.add_message("user", user_input)
            self.conversation_memory.add_message("assistant", greeting.content)
            self.last_interaction_time = datetime.now()
            return greeting
        
        if is_thanks:
            user_name = self.user_profile.name or ""
            response = CompanionMessage(
                content=Persona.get_thanks_response(user_name),
                tone=VoiceTone.WARM,
                interaction_type=InteractionType.LISTENING,
                context_summary="用户表达感谢",
                suggestions=["有什么其他需要我帮忙的吗？"],
            )
            self.conversation_history.append(response)
            self.conversation_memory.add_message("user", user_input)
            self.conversation_memory.add_message("assistant", response.content)
            self.last_interaction_time = datetime.now()
            return response
        
        if not user_input:
            reminder = self._check_reminders()
            if reminder:
                self.conversation_history.append(reminder)
                self.conversation_memory.add_message("assistant", reminder.content)
                self.last_interaction_time = datetime.now()
                return reminder
        
        context = self._build_interaction_context(image=image, user_input=user_input)
        
        if user_input:
            emotion_keyword = self._detect_emotional_keywords(user_input)
            
            if emotion_keyword and emotion_keyword in ["悲伤", "焦虑", "愤怒", "疲惫"]:
                comfort = Persona.get_comfort(emotion_keyword)
                
                tone_map = {
                    "悲伤": VoiceTone.GENTLE,
                    "焦虑": VoiceTone.CALM,
                    "愤怒": VoiceTone.CALM,
                    "疲惫": VoiceTone.GENTLE,
                }
                
                response = CompanionMessage(
                    content=comfort,
                    tone=tone_map.get(emotion_keyword, VoiceTone.GENTLE),
                    interaction_type=InteractionType.EMOTIONAL_SUPPORT,
                    context_summary=f"用户表达了{emotion_keyword}情绪",
                    suggestions=["愿意分享更多吗？", "我在这里陪着你"],
                )
                
                self.conversation_history.append(response)
                self.conversation_memory.add_message("user", user_input)
                self.conversation_memory.add_message("assistant", response.content)
                self.last_interaction_time = datetime.now()
                return response
            
            try:
                chat_response = safe_execute(
                    self.multimodal_analyzer.chat,
                    user_input,
                    default="我在这里倾听着。能告诉我更多吗？",
                    log_error=True,
                )
                
                response = CompanionMessage(
                    content=sanitize_string(chat_response),
                    tone=VoiceTone.WARM,
                    interaction_type=InteractionType.LISTENING,
                    context_summary="对话交互",
                )
                
                self.conversation_history.append(response)
                self.last_interaction_time = datetime.now()
                return response
            except Exception as e:
                logger.error(f"聊天处理失败: {e}")
                return self._generate_default_message()
        
        emotional_response = self._generate_emotional_response(context)
        if emotional_response.interaction_type == InteractionType.EMOTIONAL_SUPPORT:
            self.conversation_history.append(emotional_response)
            self.conversation_memory.add_message("assistant", emotional_response.content)
            self.last_interaction_time = datetime.now()
            logger.info(f"交互完成 - 回应类型: 情感支持")
            return emotional_response
        
        concern_response = self._generate_concern_response(context)
        if concern_response:
            self.conversation_history.append(concern_response)
            self.conversation_memory.add_message("assistant", concern_response.content)
            self.last_interaction_time = datetime.now()
            logger.info(f"交互完成 - 回应类型: 关心提醒")
            return concern_response
        
        positive_response = self._generate_positive_response(context)
        if positive_response:
            self.conversation_history.append(positive_response)
            self.conversation_memory.add_message("assistant", positive_response.content)
            self.last_interaction_time = datetime.now()
            logger.info(f"交互完成 - 回应类型: 鼓励")
            return positive_response
        
        default_msg = self._generate_default_message()
        self.conversation_history.append(default_msg)
        self.conversation_memory.add_message("assistant", default_msg.content)
        self.last_interaction_time = datetime.now()
        
        logger.info(f"交互完成 - 回应类型: 默认")
        return default_msg
    
    def get_health_report(self) -> Dict[str, Any]:
        if not self.wearable_data_history:
            return {
                "status": "无数据",
                "message": "尚未收集到足够的健康数据，请先进行交互。",
                "success": True,
                "timestamp": datetime.now().isoformat(),
            }
        
        try:
            recent_data = self.wearable_data_history[-100:]
            metrics = safe_execute(
                self.wearable_simulator.calculate_health_metrics,
                recent_data,
                default=None,
                log_error=True,
            )
            
            if not metrics:
                return {
                    "status": "计算失败",
                    "message": "健康指标计算失败，请稍后重试。",
                    "success": False,
                    "timestamp": datetime.now().isoformat(),
                }
            
            wearable_dict = {
                "heart_rate": sanitize_numeric(getattr(metrics, 'average_heart_rate', 72.0), 30, 220, 72.0),
                "heart_rate_variability": sanitize_numeric(getattr(metrics, 'heart_rate_variability_avg', 50.0), 10, 200, 50.0),
                "blood_oxygen_saturation": sanitize_numeric(getattr(metrics, 'average_blood_oxygen', 98.0), 70, 100, 98.0),
                "steps": int(sanitize_numeric(getattr(metrics, 'total_steps', 0), 0, default=0)),
                "calories_burned": sanitize_numeric(getattr(metrics, 'total_calories', 0), 0, default=0),
                "stress_level": int(sanitize_numeric(getattr(metrics, 'average_stress_level', 40.0), 0, 100, 40.0)),
                "activity_level": "数据分析",
            }
            
            health_context = HealthContext(
                wearable_data=wearable_dict,
                user_profile=self.user_profile,
            )
            
            analysis = safe_execute(
                self.multimodal_analyzer.analyze,
                health_context,
                default=None,
                log_error=True,
            )
            
            result = {
                "report_time": datetime.now().isoformat(),
                "success": True,
                "metrics_summary": {
                    "average_heart_rate": sanitize_numeric(getattr(metrics, 'average_heart_rate', 0), 0, default=0),
                    "resting_heart_rate": int(sanitize_numeric(getattr(metrics, 'resting_heart_rate', 0), 0, default=0)),
                    "average_hrv": sanitize_numeric(getattr(metrics, 'heart_rate_variability_avg', 0), 0, default=0),
                    "average_spo2": sanitize_numeric(getattr(metrics, 'average_blood_oxygen', 0), 0, default=0),
                    "total_steps": int(sanitize_numeric(getattr(metrics, 'total_steps', 0), 0, default=0)),
                    "total_calories": sanitize_numeric(getattr(metrics, 'total_calories', 0), 0, default=0),
                    "total_distance": sanitize_numeric(getattr(metrics, 'total_distance', 0), 0, default=0),
                    "average_stress": sanitize_numeric(getattr(metrics, 'average_stress_level', 0), 0, default=0),
                    "health_score": sanitize_numeric(getattr(metrics, 'health_score', 0.5), 0, 1, 0.5),
                },
            }
            
            if analysis:
                result.update({
                    "analysis_summary": sanitize_string(analysis.summary),
                    "detailed_analysis": analysis.detailed_analysis,
                    "health_priority": safe_get(
                        {'value': getattr(analysis.health_priority, 'value', '低优先级')} 
                        if hasattr(analysis.health_priority, 'value') 
                        else {'value': str(analysis.health_priority)},
                        'value', 
                        '低优先级'
                    ),
                    "recommendations": [
                        (r if isinstance(r, dict) else {"content": str(r)})
                        for r in analysis.recommendations
                    ],
                    "risk_factors": [str(r) for r in analysis.risk_factors],
                    "positive_indicators": [str(p) for p in analysis.positive_indicators],
                    "emotional_state": sanitize_string(analysis.emotional_state),
                    "action_items": [
                        (a if isinstance(a, dict) else {"action": str(a)})
                        for a in analysis.action_items
                    ],
                    "follow_up_suggestions": [str(s) for s in analysis.follow_up_suggestions],
                })
            else:
                result["message"] = "分析完成，但多模态分析结果不可用"
            
            return result
            
        except Exception as e:
            logger.error(f"生成健康报告失败: {e}")
            return {
                "status": "错误",
                "message": f"生成健康报告时发生错误: {str(e)}",
                "success": False,
                "timestamp": datetime.now().isoformat(),
            }
    
    def set_activity_level(self, activity: ActivityLevel):
        try:
            safe_execute(
                self.wearable_simulator.set_activity_level,
                activity,
                log_error=True,
            )
            logger.info(f"活动级别设置为: {activity.value}")
        except Exception as e:
            logger.error(f"设置活动级别失败: {e}")
    
    def set_sleep_stage(self, stage: Optional[SleepStage]):
        try:
            safe_execute(
                self.wearable_simulator.set_sleep_stage,
                stage,
                log_error=True,
            )
            if stage:
                logger.info(f"睡眠阶段设置为: {stage.value}")
            else:
                logger.info("退出睡眠模式")
        except Exception as e:
            logger.error(f"设置睡眠阶段失败: {e}")
    
    def update_user_profile(self, profile: Dict[str, Any]):
        try:
            profile_dict = profile or {}
            
            name = sanitize_string(profile_dict.get("name", self.user_profile.name))
            age = int(sanitize_numeric(profile_dict.get("age", self.user_profile.age), 0, 120, self.user_profile.age))
            weight_kg = sanitize_numeric(profile_dict.get("weight_kg", self.user_profile.weight_kg), 20, 300, self.user_profile.weight_kg)
            height_cm = sanitize_numeric(profile_dict.get("height_cm", self.user_profile.height_cm), 50, 250, self.user_profile.height_cm)
            gender = sanitize_string(profile_dict.get("gender", self.user_profile.gender))
            base_fitness_level = sanitize_string(profile_dict.get("base_fitness_level", self.user_profile.base_fitness_level))
            
            self.user_profile = UserProfile(
                name=name,
                age=age,
                weight_kg=weight_kg,
                height_cm=height_cm,
                gender=gender,
                base_fitness_level=base_fitness_level,
            )
            
            try:
                self._wearable_simulator = WearableSimulator(self.user_profile.model_dump())
            except Exception as e:
                logger.warning(f"重新初始化可穿戴模拟器失败: {e}")
            
            if self._multimodal_analyzer:
                try:
                    self._multimodal_analyzer.set_user_profile(self.user_profile)
                except Exception as e:
                    logger.warning(f"更新多模态分析器用户画像失败: {e}")
            
            logger.info("用户配置已更新")
        except Exception as e:
            logger.error(f"更新用户配置失败: {e}")
    
    def reset_daily_reminders(self):
        try:
            for key in self.daily_reminders:
                self.daily_reminders[key] = False
            logger.info("每日提醒已重置")
        except Exception as e:
            logger.error(f"重置每日提醒失败: {e}")
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        if not self.conversation_history:
            return {
                "total_interactions": 0,
                "summary": "暂无交互记录",
                "success": True,
            }
        
        try:
            interaction_types = {}
            for msg in self.conversation_history:
                itype = safe_get(
                    {'value': getattr(msg.interaction_type, 'value', str(msg.interaction_type))} 
                    if hasattr(msg.interaction_type, 'value') 
                    else {'value': str(msg.interaction_type)},
                    'value', 
                    str(msg.interaction_type)
                )
                interaction_types[itype] = interaction_types.get(itype, 0) + 1
            
            recent = self.conversation_history[-5:]
            
            return {
                "total_interactions": len(self.conversation_history),
                "interaction_breakdown": interaction_types,
                "recent_messages": [
                    {
                        "content": sanitize_string(msg.content),
                        "type": safe_get(
                            {'value': getattr(msg.interaction_type, 'value', str(msg.interaction_type))} 
                            if hasattr(msg.interaction_type, 'value') 
                            else {'value': str(msg.interaction_type)},
                            'value', 
                            str(msg.interaction_type)
                        ),
                        "tone": safe_get(
                            {'value': getattr(msg.tone, 'value', str(msg.tone))} 
                            if hasattr(msg.tone, 'value') 
                            else {'value': str(msg.tone)},
                            'value', 
                            str(msg.tone)
                        ),
                        "time": msg.timestamp.isoformat(),
                    }
                    for msg in recent
                ],
                "last_interaction": self.last_interaction_time.isoformat() if self.last_interaction_time else None,
                "memory_stats": self.conversation_memory.get_stats(),
                "success": True,
            }
        except Exception as e:
            logger.error(f"获取对话摘要失败: {e}")
            return {
                "total_interactions": len(self.conversation_history),
                "summary": "获取摘要时发生错误",
                "success": False,
                "error": str(e),
            }
    
    def release(self):
        try:
            if self._pose_detector:
                safe_execute(self._pose_detector.release, log_error=True)
            if self._food_recognizer:
                safe_execute(self._food_recognizer.release, log_error=True)
            if self._emotion_analyzer:
                safe_execute(self._emotion_analyzer.release, log_error=True)
            
            logger.info("数字伴侣资源已释放")
        except Exception as e:
            logger.error(f"释放资源失败: {e}")
    
    def __del__(self):
        try:
            self.release()
        except Exception:
            pass
