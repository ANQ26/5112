import cv2
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable
from enum import Enum
from loguru import logger

from app.vision import PoseDetector, FoodRecognizer
from app.wearable import WearableSimulator, WearableData, HealthMetrics, ActivityLevel, SleepStage
from app.emotion import EmotionAnalyzer, EmotionalAnalysisResult
from app.ai import MultimodalAnalyzer, HealthContext, AnalysisResult


class InteractionType(Enum):
    GREETING = "问候"
    HEALTH_CHECK = "健康检查"
    EMOTIONAL_SUPPORT = "情感支持"
    MOTIVATION = "鼓励"
    REMINDER = "提醒"
    CONCERN = "关心"
    CELEBRATION = "庆祝"
    LISTENING = "倾听"


class VoiceTone(Enum):
    WARM = "温暖"
    ENERGETIC = "活力"
    CALM = "平静"
    GENTLE = "温柔"
    SERIOUS = "严肃"
    PLAYFUL = "活泼"


@dataclass
class CompanionMessage:
    content: str
    tone: VoiceTone
    interaction_type: InteractionType
    context_summary: Optional[str] = None
    suggestions: List[str] = field(default_factory=list)
    emotional_response: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class InteractionContext:
    pose_data: Optional[Dict] = None
    food_data: Optional[Dict] = None
    wearable_reading: Optional[WearableData] = None
    wearable_metrics: Optional[HealthMetrics] = None
    emotion_result: Optional[EmotionalAnalysisResult] = None
    multimodal_result: Optional[AnalysisResult] = None
    user_input: Optional[str] = None
    time_of_day: str = "白天"
    recent_interactions: List[CompanionMessage] = field(default_factory=list)
    user_profile: Dict = field(default_factory=dict)


class Persona:
    NAME = "小安"
    
    CHARACTERISTICS = {
        "温暖": True,
        "同理心": True,
        "积极": True,
        "耐心": True,
        "乐观": True,
    }
    
    SPEAKING_STYLE = {
        "使用_emoji": False,
        "简短回应": False,
        "使用比喻": True,
        "提及_用户名字": True,
    }
    
    @classmethod
    def get_greeting(cls, time_of_day: str, user_name: str = "") -> str:
        if not user_name:
            user_name = "朋友"
        
        greetings = {
            "早晨": [
                f"早上好，{user_name}！新的一天开始了，感觉怎么样？",
                f"早安呀，{user_name}！今天的你看起来精神不错呢。",
                f"嗨，{user_name}，新的一天又开始了，准备好迎接它了吗？",
            ],
            "中午": [
                f"中午好，{user_name}！工作辛苦了，记得休息一下。",
                f"午安，{user_name}！午饭时间到了，记得好好吃饭。",
            ],
            "傍晚": [
                f"傍晚好，{user_name}！一天快要结束了，感觉怎么样？",
                f"嗨，{user_name}，夕阳西下，这是放松的好时机。",
            ],
            "晚上": [
                f"晚上好，{user_name}！准备好放松了吗？",
                f"晚安时光，{user_name}，今天辛苦了，是时候让身心休息了。",
            ],
            "深夜": [
                f"这么晚了，{user_name}，还没睡吗？身体需要好好休息哦。",
                f"夜深了，{user_name}，如果睡不着，我们可以聊聊天放松一下。",
            ],
        }
        
        import random
        return random.choice(greetings.get(time_of_day, greetings["早晨"]))
    
    @classmethod
    def get_encouragement(cls, context: str = "") -> str:
        import random
        
        encouragements = [
            "你做得很好！每一小步都值得被肯定。",
            "继续保持这份努力，我看到了你的进步！",
            "你比想象中更强大，相信自己！",
            "今天的你比昨天更棒，这就是进步！",
            "坚持下去，美好的事情正在发生。",
            "你的努力不会白费，我为你感到骄傲！",
        ]
        
        return random.choice(encouragements)
    
    @classmethod
    def get_comfort(cls, emotion: str) -> str:
        import random
        
        comforts = {
            "悲伤": [
                "我理解这种感受，难过是完全正常的。你不需要一直坚强。",
                "有时候，允许自己感受悲伤也是一种疗愈。我在这里陪着你。",
                "眼泪也是一种释放，想哭就哭吧。我会一直在这里倾听。",
            ],
            "焦虑": [
                "深呼吸，让我们一起回到当下。你是安全的，一切都会好起来的。",
                "感到不安是正常的，但请记住：你已经经历过很多困难，这次也不例外。",
                "把注意力集中在呼吸上，慢慢吸气，慢慢呼气。你做得很好。",
            ],
            "愤怒": [
                "愤怒是一种正常的情绪，它在告诉你有些事情需要改变。",
                "我理解你的感受，有时候愤怒是保护自己的方式。你可以安全地表达它。",
                "让这种情绪流动，但不要让它控制你。我们可以一起找到更好的方式。",
            ],
            "疲惫": [
                "疲惫是身体在说：'请照顾我'。现在最重要的是休息，不是效率。",
                "你已经做得够多了。现在，允许自己停下来，让身心得到恢复。",
                "休息不是浪费时间，是为了更好地出发。你的身体值得被善待。",
            ],
        }
        
        return random.choice(comforts.get(emotion, [
            "我在这里，无论你经历什么，都不是孤单的。",
            "你的感受是真实的，也是重要的。愿意分享更多吗？",
        ]))
    
    @classmethod
    def get_celebration(cls, achievement: str) -> str:
        import random
        
        celebrations = [
            f"太棒了！{achievement}！这真的值得庆祝！",
            f"哇！{achievement}！我为你感到无比骄傲！",
            f"太棒了！{achievement}！你的坚持和努力终于有了回报！",
        ]
        
        return random.choice(celebrations)


class DigitalCompanion:
    def __init__(self, user_profile: Optional[Dict] = None):
        self.user_profile = user_profile or {
            "name": "",
            "age": 30,
            "goals": [],
            "preferences": {},
        }
        
        self.pose_detector = PoseDetector()
        self.food_recognizer = FoodRecognizer()
        self.wearable_simulator = WearableSimulator(self.user_profile)
        self.emotion_analyzer = EmotionAnalyzer()
        self.multimodal_analyzer = MultimodalAnalyzer()
        
        self.conversation_history: List[CompanionMessage] = []
        self.last_interaction_time: Optional[datetime] = None
        self.user_state: Dict = {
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
        
        self.wearable_data_history: List[WearableData] = []
        
        logger.info(f"数字伴侣 {Persona.NAME} 已初始化完成")
    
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
    
    def _build_interaction_context(self,
                                    image: Optional[np.ndarray] = None,
                                    user_input: Optional[str] = None) -> InteractionContext:
        context = InteractionContext(
            user_input=user_input,
            time_of_day=self._get_time_of_day(),
            user_profile=self.user_profile.copy(),
            recent_interactions=self.conversation_history[-10:] if self.conversation_history else [],
        )
        
        if image is not None:
            pose_result = self.pose_detector.detect(image)
            if pose_result:
                context.pose_data = {
                    "activity_type": pose_result.activity_type,
                    "posture_score": pose_result.posture_score,
                    "activity_confidence": pose_result.activity_confidence,
                    "calories_burned_estimate": pose_result.calories_burned_estimate,
                    "duration_seconds": pose_result.duration_seconds,
                }
            
            food_result = self.food_recognizer.recognize(image)
            if food_result.food_items:
                context.food_data = {
                    "meal_type": food_result.meal_type,
                    "health_score": food_result.health_score,
                    "total_calories": food_result.total_calories,
                    "total_protein": food_result.total_protein,
                    "total_carbs": food_result.total_carbs,
                    "total_fat": food_result.total_fat,
                    "food_items": [
                        {
                            "name": item.name,
                            "calories_estimate": item.calories_estimate,
                            "confidence": item.confidence,
                        }
                        for item in food_result.food_items
                    ],
                }
        
        wearable_reading = self.wearable_simulator.get_reading()
        context.wearable_reading = wearable_reading
        self.wearable_data_history.append(wearable_reading)
        
        if len(self.wearable_data_history) >= 10:
            recent_data = self.wearable_data_history[-100:]
            metrics = self.wearable_simulator.calculate_health_metrics(recent_data)
            context.wearable_metrics = metrics
        
        emotion_input = {
            "heart_rate": wearable_reading.heart_rate,
            "hrv": wearable_reading.heart_rate_variability,
            "spo2": wearable_reading.blood_oxygen_saturation,
            "stress": wearable_reading.stress_level,
            "skin_temp": wearable_reading.skin_temperature,
        }
        
        emotion_result = self.emotion_analyzer.analyze(
            image=image,
            heart_rate=emotion_input["heart_rate"],
            hrv=emotion_input["hrv"],
            spo2=emotion_input["spo2"],
            stress_level=emotion_input["stress"],
            skin_temp=emotion_input["skin_temp"],
        )
        context.emotion_result = emotion_result
        
        self.user_state["last_emotion"] = emotion_result.primary_emotion.emotion_type.value
        self.user_state["stress_level"] = emotion_result.physiological_state.stress_level / 100.0
        
        health_context = HealthContext(
            pose_data=context.pose_data,
            food_data=context.food_data,
            wearable_data={
                "heart_rate": wearable_reading.heart_rate,
                "heart_rate_variability": wearable_reading.heart_rate_variability,
                "blood_oxygen_saturation": wearable_reading.blood_oxygen_saturation,
                "systolic_blood_pressure": wearable_reading.systolic_blood_pressure,
                "diastolic_blood_pressure": wearable_reading.diastolic_blood_pressure,
                "steps": wearable_reading.steps,
                "calories_burned": wearable_reading.calories_burned,
                "skin_temperature": wearable_reading.skin_temperature,
                "stress_level": wearable_reading.stress_level,
                "activity_level": wearable_reading.activity_level.value,
            },
            emotion_data={
                "primary_emotion": {
                    "emotion_type": emotion_result.primary_emotion.emotion_type.value,
                    "confidence": emotion_result.primary_emotion.confidence,
                },
                "secondary_emotions": [
                    {
                        "emotion_type": e.emotion_type.value,
                        "confidence": e.confidence,
                    }
                    for e in emotion_result.secondary_emotions
                ],
                "overall_mood_score": emotion_result.overall_mood_score,
                "emotion_trend": emotion_result.emotion_trend,
                "physiological_state": {
                    "heart_rate_status": emotion_result.physiological_state.heart_rate_status,
                    "hrv_status": emotion_result.physiological_state.hrv_status,
                    "spo2_status": emotion_result.physiological_state.spo2_status,
                    "fatigue_score": emotion_result.physiological_state.fatigue_score,
                    "recovery_score": emotion_result.physiological_state.recovery_score,
                    "alerts": [a.value for a in emotion_result.physiological_state.alerts],
                },
            },
            user_profile=self.user_profile,
        )
        
        multimodal_result = self.multimodal_analyzer.analyze(health_context)
        context.multimodal_result = multimodal_result
        
        return context
    
    def _generate_response_based_on_context(self, context: InteractionContext) -> CompanionMessage:
        emotion_result = context.emotion_result
        multimodal_result = context.multimodal_result
        
        if not emotion_result or not multimodal_result:
            return CompanionMessage(
                content="你好！我是小安，很乐意为你提供健康建议和支持。",
                tone=VoiceTone.WARM,
                interaction_type=InteractionType.GREETING,
            )
        
        primary_emotion = emotion_result.primary_emotion.emotion_type.value
        mood_score = emotion_result.overall_mood_score
        
        needs_emotional_support = primary_emotion in ["悲伤", "焦虑", "愤怒", "疲惫"]
        is_positive = primary_emotion in ["快乐", "兴奋", "放松"]
        
        risk_factors = multimodal_result.risk_factors
        positive_indicators = multimodal_result.positive_indicators
        
        if needs_emotional_support:
            comfort = Persona.get_comfort(primary_emotion)
            
            suggestions = []
            if context.multimodal_result:
                for rec in context.multimodal_result.recommendations:
                    suggestions.append(rec["content"])
            
            return CompanionMessage(
                content=comfort,
                tone=VoiceTone.GENTLE,
                interaction_type=InteractionType.EMOTIONAL_SUPPORT,
                context_summary=f"检测到{primary_emotion}情绪，情绪评分{mood_score:.2f}",
                suggestions=suggestions[:3],
                emotional_response=f"感受到你的{primary_emotion}，我在这里陪着你。",
            )
        
        if is_positive and mood_score > 0.7:
            celebration = Persona.get_celebration("你的情绪状态非常好")
            
            return CompanionMessage(
                content=celebration,
                tone=VoiceTone.ENERGETIC,
                interaction_type=InteractionType.CELEBRATION,
                context_summary=f"情绪状态积极：{primary_emotion}，评分{mood_score:.2f}",
                suggestions=["继续保持这份好心情！", "好的情绪值得分享给身边的人"],
                emotional_response="看到你这么开心，我也感到很快乐！",
            )
        
        if risk_factors:
            concerns = []
            if "心率" in str(risk_factors) or "HRV" in str(risk_factors):
                concerns.append("我注意到你的心率有些变化，建议放松一下")
            if "压力" in str(risk_factors):
                concerns.append("压力水平有些高，需要关注一下")
            if "姿态" in str(risk_factors):
                concerns.append("姿态需要注意改善")
            if "情绪" in str(risk_factors):
                concerns.append("情绪状态需要关注")
            
            if concerns:
                main_concern = concerns[0]
                
                suggestions = []
                if context.multimodal_result:
                    for rec in context.multimodal_result.recommendations:
                        suggestions.append(rec["content"])
                
                return CompanionMessage(
                    content=f"{main_concern}。不过别担心，我们可以一起调整。",
                    tone=VoiceTone.CALM,
                    interaction_type=InteractionType.CONCERN,
                    context_summary="检测到需要关注的健康指标",
                    suggestions=suggestions[:3],
                    emotional_response="我在这里陪着你，我们可以一起改善这些情况。",
                )
        
        if positive_indicators and not risk_factors:
            encouragement = Persona.get_encouragement()
            
            return CompanionMessage(
                content=encouragement,
                tone=VoiceTone.WARM,
                interaction_type=InteractionType.MOTIVATION,
                context_summary="健康状态良好",
                suggestions=["继续保持当前的健康生活方式", "定期关注身体状态"],
                emotional_response="你的状态很好，继续保持！",
            )
        
        return CompanionMessage(
            content="我是小安，你的健康伴侣。我在这里随时准备倾听和支持你。",
            tone=VoiceTone.WARM,
            interaction_type=InteractionType.LISTENING,
            context_summary="等待用户输入",
            suggestions=["想聊聊什么吗？", "或者让我帮你分析一下健康状态"],
        )
    
    def _generate_time_based_greeting(self) -> CompanionMessage:
        time_of_day = self._get_time_of_day()
        user_name = self.user_profile.get("name", "")
        
        greeting = Persona.get_greeting(time_of_day, user_name)
        
        suggestions = []
        if time_of_day == "早晨":
            suggestions = ["今天有什么计划吗？", "让我们一起看看你的健康状态"]
        elif time_of_day == "中午":
            suggestions = ["记得吃营养均衡的午餐", "工作累了可以休息一下"]
        elif time_of_day == "傍晚":
            suggestions = ["今天辛苦了，需要我帮你放松一下吗？", "总结一下今天的健康状态"]
        elif time_of_day == "晚上":
            suggestions = ["准备好休息了吗？", "让我们回顾一下今天"]
        else:
            suggestions = ["这么晚了还没睡，需要我陪你聊聊吗？", "身体需要休息了"]
        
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
            reminders.append((
                "喝水提醒",
                "时间差不多了，记得补充水分哦。身体的每一个细胞都在期待着水的滋养。",
                InteractionType.REMINDER,
            ))
        
        if (10 <= hour <= 18) and not self.daily_reminders["运动提醒"]:
            if time_since_last.total_seconds() > 3600:
                reminders.append((
                    "运动提醒",
                    "久坐了一段时间，建议起身活动一下。哪怕只是简单的伸展，对身体也很有好处。",
                    InteractionType.REMINDER,
                ))
        
        if (22 <= hour or hour < 6) and not self.daily_reminders["睡眠提醒"]:
            reminders.append((
                "睡眠提醒",
                "现在是休息的好时机。良好的睡眠是健康的基础，让我们为明天的活力充电。",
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
    
    def interact(self,
                 image: Optional[np.ndarray] = None,
                 user_input: Optional[str] = None) -> CompanionMessage:
        logger.info(f"开始交互 - 用户输入: {user_input}")
        
        if not self.last_interaction_time and not user_input:
            greeting = self._generate_time_based_greeting()
            self.conversation_history.append(greeting)
            self.last_interaction_time = datetime.now()
            return greeting
        
        reminder = self._check_reminders()
        if reminder and not user_input:
            self.conversation_history.append(reminder)
            self.last_interaction_time = datetime.now()
            return reminder
        
        context = self._build_interaction_context(image=image, user_input=user_input)
        
        if user_input:
            chat_response = self.multimodal_analyzer.chat(user_input)
            
            emotion_map = {
                "悲伤": "悲伤", "难过": "悲伤", "不开心": "悲伤",
                "焦虑": "焦虑", "紧张": "焦虑", "担心": "焦虑",
                "生气": "愤怒", "愤怒": "愤怒", "烦躁": "愤怒",
                "累": "疲惫", "疲惫": "疲惫", "困": "疲惫",
                "开心": "快乐", "高兴": "快乐", "快乐": "快乐",
            }
            
            needs_support = any(kw in user_input for kw in emotion_map.keys())
            
            if needs_support:
                for kw, emotion in emotion_map.items():
                    if kw in user_input:
                        comfort = Persona.get_comfort(emotion)
                        return CompanionMessage(
                            content=comfort,
                            tone=VoiceTone.GENTLE,
                            interaction_type=InteractionType.EMOTIONAL_SUPPORT,
                            context_summary=f"用户表达了{emotion}情绪",
                            suggestions=["愿意分享更多吗？", "我在这里陪着你"],
                        )
            
            response = CompanionMessage(
                content=chat_response,
                tone=VoiceTone.WARM,
                interaction_type=InteractionType.LISTENING,
                context_summary="对话交互",
            )
            self.conversation_history.append(response)
            self.last_interaction_time = datetime.now()
            return response
        
        response = self._generate_response_based_on_context(context)
        self.conversation_history.append(response)
        self.last_interaction_time = datetime.now()
        
        logger.info(f"交互完成 - 回应类型: {response.interaction_type.value}")
        return response
    
    def get_health_report(self) -> Dict:
        if not self.wearable_data_history:
            return {
                "status": "无数据",
                "message": "尚未收集到足够的健康数据，请先进行交互。",
            }
        
        recent_data = self.wearable_data_history[-100:]
        metrics = self.wearable_simulator.calculate_health_metrics(recent_data)
        
        health_context = HealthContext(
            wearable_data={
                "heart_rate": metrics.average_heart_rate,
                "heart_rate_variability": metrics.heart_rate_variability_avg,
                "blood_oxygen_saturation": metrics.average_blood_oxygen,
                "steps": metrics.total_steps,
                "calories_burned": metrics.total_calories,
                "stress_level": int(metrics.average_stress_level),
                "activity_level": "数据分析",
            },
            user_profile=self.user_profile,
        )
        
        analysis = self.multimodal_analyzer.analyze(health_context)
        
        return {
            "report_time": datetime.now().isoformat(),
            "metrics_summary": {
                "average_heart_rate": metrics.average_heart_rate,
                "resting_heart_rate": metrics.resting_heart_rate,
                "average_hrv": metrics.heart_rate_variability_avg,
                "average_spo2": metrics.average_blood_oxygen,
                "total_steps": metrics.total_steps,
                "total_calories": metrics.total_calories,
                "total_distance": metrics.total_distance,
                "average_stress": metrics.average_stress_level,
                "health_score": metrics.health_score,
            },
            "analysis_summary": analysis.summary,
            "detailed_analysis": analysis.detailed_analysis,
            "health_priority": analysis.health_priority.value,
            "recommendations": analysis.recommendations,
            "risk_factors": analysis.risk_factors,
            "positive_indicators": analysis.positive_indicators,
            "emotional_state": analysis.emotional_state,
            "action_items": analysis.action_items,
            "follow_up_suggestions": analysis.follow_up_suggestions,
        }
    
    def set_activity_level(self, activity: ActivityLevel):
        self.wearable_simulator.set_activity_level(activity)
        logger.info(f"活动级别设置为: {activity.value}")
    
    def set_sleep_stage(self, stage: Optional[SleepStage]):
        self.wearable_simulator.set_sleep_stage(stage)
        logger.info(f"睡眠阶段设置为: {stage.value if stage else '唤醒'}")
    
    def update_user_profile(self, profile: Dict):
        self.user_profile.update(profile)
        self.wearable_simulator = WearableSimulator(self.user_profile)
        logger.info("用户配置已更新")
    
    def reset_daily_reminders(self):
        for key in self.daily_reminders:
            self.daily_reminders[key] = False
        logger.info("每日提醒已重置")
    
    def get_conversation_summary(self) -> Dict:
        if not self.conversation_history:
            return {
                "total_interactions": 0,
                "summary": "暂无交互记录",
            }
        
        interaction_types = {}
        for msg in self.conversation_history:
            itype = msg.interaction_type.value
            interaction_types[itype] = interaction_types.get(itype, 0) + 1
        
        recent = self.conversation_history[-5:]
        
        return {
            "total_interactions": len(self.conversation_history),
            "interaction_breakdown": interaction_types,
            "recent_messages": [
                {
                    "content": msg.content,
                    "type": msg.interaction_type.value,
                    "tone": msg.tone.value,
                    "time": msg.timestamp.isoformat(),
                }
                for msg in recent
            ],
            "last_interaction": self.last_interaction_time.isoformat() if self.last_interaction_time else None,
        }
    
    def release(self):
        self.pose_detector.release()
        self.food_recognizer.release()
        self.emotion_analyzer.release()
        logger.info("数字伴侣资源已释放")
    
    def __del__(self):
        self.release()
