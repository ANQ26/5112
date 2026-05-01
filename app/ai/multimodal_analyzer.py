import json
import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any
from enum import Enum
from loguru import logger

from config import settings

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI模块未安装，将使用模拟模式")


class HealthPriority(Enum):
    CRITICAL = "紧急"
    HIGH = "高优先级"
    MEDIUM = "中优先级"
    LOW = "低优先级"
    POSITIVE = "积极反馈"


@dataclass
class HealthContext:
    pose_data: Optional[Dict] = None
    food_data: Optional[Dict] = None
    wearable_data: Optional[Dict] = None
    emotion_data: Optional[Dict] = None
    user_profile: Dict = field(default_factory=dict)
    historical_data: List[Dict] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class AnalysisResult:
    summary: str
    detailed_analysis: Dict[str, Any]
    health_priority: HealthPriority
    recommendations: List[Dict]
    risk_factors: List[str]
    positive_indicators: List[str]
    emotional_state: str
    action_items: List[Dict]
    follow_up_suggestions: List[str]
    timestamp: datetime = field(default_factory=datetime.now)


class MultimodalAnalyzer:
    HEALTH_TEMPLATES = {
        "exercise": [
            "你今天的运动状态{status}，{activity}表现{performance}。",
            "根据姿态分析，你的{body_part}状态{condition}。",
            "运动时长{duration}，消耗{calories}卡路里，{feedback}。",
        ],
        "nutrition": [
            "今日饮食包含{foods}，营养{assessment}。",
            "热量摄入{calories_status}，蛋白质{protein_status}。",
            "饮食健康评分{score}分，{suggestion}。",
        ],
        "physiology": [
            "心率{hr_status}（{hr_value} bpm），{hr_comment}。",
            "血氧饱和度{spo2_value}%，{spo2_comment}。",
            "压力水平{stress_level}，{stress_comment}。",
            "恢复状态{recovery_status}，{recovery_comment}。",
        ],
        "emotion": [
            "当前情绪状态：{emotion}，{emotion_comment}。",
            "情绪趋势{trend}，{trend_comment}。",
            "根据面部表情分析，你看起来{facial_analysis}。",
        ],
    }
    
    RECOMMENDATION_KNOWLEDGE = {
        "high_heart_rate": [
            "建议进行深呼吸练习：吸气4秒，屏息4秒，呼气6秒",
            "找一个安静的地方坐下，闭眼休息5-10分钟",
            "可以尝试渐进式肌肉放松法",
        ],
        "low_activity": [
            "建议进行30分钟的中等强度运动，如快走或骑车",
            "每小时起身活动5分钟，避免久坐",
            "可以尝试简单的伸展运动或瑜伽",
        ],
        "poor_sleep": [
            "建议睡前1小时避免使用电子设备",
            "保持卧室温度在18-22度之间",
            "建立规律的睡眠作息时间",
            "睡前可以尝试温水泡脚或冥想",
        ],
        "high_stress": [
            "尝试5-4-3-2-1感官减压法：说出5个你看到的、4个你听到的、3个你摸到的、2个你闻到的、1个你尝到的",
            "进行10分钟的正念冥想",
            "到户外呼吸新鲜空气，晒太阳",
        ],
        "unhealthy_food": [
            "建议增加蔬菜和水果的摄入",
            "减少加工食品和高糖食物的消费",
            "注意饮食的多样性和营养均衡",
            "可以尝试用健康零食替代高热量零食",
        ],
        "tired": [
            "你的身体需要休息，建议小睡15-20分钟",
            "如果持续感到疲劳，建议检查睡眠质量",
            "确保充足的水分摄入，脱水也会导致疲劳",
        ],
        "good_health": [
            "继续保持当前的健康生活方式！",
            "你的健康状态很好，记得定期体检",
            "好的状态值得保持，分享给身边的人吧",
        ],
    }
    
    EMOTIONAL_SUPPORT = {
        "sad": [
            "我注意到你今天看起来有些低落，这是完全正常的。",
            "每个人都会有情绪起伏的时候，你并不孤单。",
            "如果想倾诉，我随时都在这里倾听。",
            "也许可以做一些让自己开心的小事，比如听听喜欢的歌。",
        ],
        "anxious": [
            "感到焦虑时，记住：你的感受是真实的，但不一定是事实。",
            "试着把注意力集中在当下，而不是未知的未来。",
            "深呼吸可以帮助你缓解当下的紧张感。",
            "你已经很努力了，对自己宽容一些。",
        ],
        "angry": [
            "我理解你的感受，愤怒是一种正常的情绪。",
            "有时候暂停一下，给自己一点冷静的时间会有帮助。",
            "可以试着通过运动或写日记来释放这种情绪。",
            "记住，你的感受值得被尊重和表达。",
        ],
        "tired": [
            "你的身体正在发出需要休息的信号，请认真对待。",
            "疲劳是身体的保护机制，不是软弱的表现。",
            "适当的休息会让你更有效率，不要有负罪感。",
            "也许现在就是最好的休息时机。",
        ],
        "happy": [
            "太棒了！看到你心情这么好真好！",
            "这种积极的能量很有感染力，继续保持！",
            "好的情绪值得分享，告诉身边的人你的快乐吧！",
            "这是你应得的快乐时刻，尽情享受吧！",
        ],
    }
    
    def __init__(self, use_openai: bool = False):
        self.use_openai = use_openai and OPENAI_AVAILABLE and settings.OPENAI_API_KEY
        self.client = None
        self.conversation_history: List[Dict] = []
        
        if self.use_openai:
            self.client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
            logger.info("OpenAI客户端初始化完成")
        else:
            logger.info("使用模拟模式进行多模态分析")
    
    def _build_context_prompt(self, context: HealthContext) -> str:
        prompt_parts = [
            "你是一个专业、温暖、有同理心的健康管理顾问。",
            "请基于以下多模态健康数据进行综合分析，提供个性化的健康建议。",
            "",
        ]
        
        if context.user_profile:
            profile = context.user_profile
            prompt_parts.extend([
                "【用户基本信息】",
                f"年龄: {profile.get('age', '未知')}",
                f"性别: {profile.get('gender', '未知')}",
                f"体重: {profile.get('weight_kg', '未知')} kg",
                f"身高: {profile.get('height_cm', '未知')} cm",
                f"基础健康水平: {profile.get('base_fitness_level', '中等')}",
                "",
            ])
        
        if context.pose_data:
            pose = context.pose_data
            prompt_parts.extend([
                "【姿态与运动数据】",
                f"活动类型: {pose.get('activity_type', '未知')}",
                f"姿态评分: {pose.get('posture_score', 0):.2f}/1.0",
                f"活动置信度: {pose.get('activity_confidence', 0):.2f}",
                f"估算消耗卡路里: {pose.get('calories_burned_estimate', 0):.1f} kcal",
                f"运动时长: {pose.get('duration_seconds', 0)} 秒",
                "",
            ])
        
        if context.food_data:
            food = context.food_data
            prompt_parts.extend([
                "【饮食与营养数据】",
                f"餐次类型: {food.get('meal_type', '未知')}",
                f"健康评分: {food.get('health_score', 0):.2f}/1.0",
                f"总热量: {food.get('total_calories', 0):.1f} kcal",
                f"蛋白质: {food.get('total_protein', 0):.1f} g",
                f"碳水化合物: {food.get('total_carbs', 0):.1f} g",
                f"脂肪: {food.get('total_fat', 0):.1f} g",
            ])
            
            food_items = food.get('food_items', [])
            if food_items:
                prompt_parts.append("检测到的食物:")
                for item in food_items[:5]:
                    prompt_parts.append(f"  - {item.get('name', '未知')}: {item.get('calories_estimate', 0):.0f} kcal")
            prompt_parts.append("")
        
        if context.wearable_data:
            wearable = context.wearable_data
            prompt_parts.extend([
                "【可穿戴设备生理数据】",
                f"心率: {wearable.get('heart_rate', '未知')} bpm",
                f"心率变异性(HRV): {wearable.get('heart_rate_variability', '未知')} ms",
                f"血氧饱和度: {wearable.get('blood_oxygen_saturation', '未知')}%",
            ])
            
            if wearable.get('systolic_blood_pressure'):
                prompt_parts.append(
                    f"血压: {wearable['systolic_blood_pressure']}/{wearable.get('diastolic_blood_pressure', '?')} mmHg"
                )
            
            prompt_parts.extend([
                f"累计步数: {wearable.get('steps', 0)}",
                f"累计消耗: {wearable.get('calories_burned', 0):.1f} kcal",
                f"皮肤温度: {wearable.get('skin_temperature', '未知')} °C",
                f"压力水平: {wearable.get('stress_level', 0)}/100",
                f"活动级别: {wearable.get('activity_level', '未知')}",
                "",
            ])
        
        if context.emotion_data:
            emotion = context.emotion_data
            prompt_parts.extend([
                "【情绪与心理状态分析】",
                f"主要情绪: {emotion.get('primary_emotion', {}).get('emotion_type', '未知')}",
                f"情绪置信度: {emotion.get('primary_emotion', {}).get('confidence', 0):.2f}",
                f"整体情绪评分: {emotion.get('overall_mood_score', 0):.2f}/1.0",
                f"情绪趋势: {emotion.get('emotion_trend', '未知')}",
            ])
            
            secondary = emotion.get('secondary_emotions', [])
            if secondary:
                prompt_parts.append("次要情绪:")
                for e in secondary[:3]:
                    prompt_parts.append(f"  - {e.get('emotion_type', '未知')}: {e.get('confidence', 0):.2f}")
            
            physio = emotion.get('physiological_state', {})
            if physio:
                prompt_parts.extend([
                    "",
                    "生理状态分析:",
                    f"  心率状态: {physio.get('heart_rate_status', '未知')}",
                    f"  HRV状态: {physio.get('hrv_status', '未知')}",
                    f"  血氧状态: {physio.get('spo2_status', '未知')}",
                    f"  疲劳评分: {physio.get('fatigue_score', 0):.2f}",
                    f"  恢复评分: {physio.get('recovery_score', 0):.2f}",
                ])
                
                alerts = physio.get('alerts', [])
                if alerts:
                    prompt_parts.append("  警示信号: " + ", ".join(alerts))
            prompt_parts.append("")
        
        prompt_parts.extend([
            "【分析要求】",
            "1. 综合所有数据进行深度分析",
            "2. 识别潜在的健康风险和积极因素",
            "3. 提供具体、可执行的个性化建议",
            "4. 语气要温暖、有同理心，像一个关心你的朋友",
            "5. 如果发现需要关注的问题，请明确指出优先级",
            "",
            "请用JSON格式输出分析结果，包含以下字段:",
            "- summary: 简要总结",
            "- detailed_analysis: 详细分析（分运动、营养、生理、情绪四个维度）",
            "- health_priority: 健康优先级（CRITICAL/HIGH/MEDIUM/LOW/POSITIVE）",
            "- recommendations: 建议列表，每个建议包含title、content、priority",
            "- risk_factors: 风险因素列表",
            "- positive_indicators: 积极指标列表",
            "- emotional_state: 情绪状态总结",
            "- action_items: 行动事项列表，每个包含action、deadline、urgency",
            "- follow_up_suggestions: 后续建议列表",
        ])
        
        return "\n".join(prompt_parts)
    
    def _simulate_analysis(self, context: HealthContext) -> AnalysisResult:
        summary_parts = []
        risk_factors = []
        positive_indicators = []
        
        if context.wearable_data:
            hr = context.wearable_data.get('heart_rate', 72)
            spo2 = context.wearable_data.get('blood_oxygen_saturation', 98)
            stress = context.wearable_data.get('stress_level', 40)
            
            if hr > 100:
                risk_factors.append(f"心率偏高 ({hr} bpm)")
                summary_parts.append(f"心率处于较高水平")
            elif hr < 50:
                risk_factors.append(f"心率偏低 ({hr} bpm)")
            else:
                positive_indicators.append(f"心率正常 ({hr} bpm)")
            
            if spo2 < 95:
                risk_factors.append(f"血氧饱和度偏低 ({spo2}%)")
            else:
                positive_indicators.append(f"血氧饱和度良好 ({spo2}%)")
            
            if stress > 60:
                risk_factors.append(f"压力水平较高 ({stress}/100)")
                summary_parts.append(f"压力需要关注")
            else:
                positive_indicators.append("压力水平适中")
        
        if context.pose_data:
            activity = context.pose_data.get('activity_type', '未知')
            posture = context.pose_data.get('posture_score', 0.5)
            
            if activity not in ["未知", "休息", "坐姿"]:
                positive_indicators.append(f"正在进行{activity}活动")
            elif posture > 0.7:
                positive_indicators.append("姿态良好")
            else:
                risk_factors.append("姿态需要注意改善")
        
        if context.food_data:
            health_score = context.food_data.get('health_score', 0.5)
            calories = context.food_data.get('total_calories', 0)
            meal_type = context.food_data.get('meal_type', '未知')
            
            if health_score > 0.6:
                positive_indicators.append(f"{meal_type}选择较为健康")
            elif health_score < 0.4:
                risk_factors.append(f"{meal_type}热量较高，营养不够均衡")
            
            summary_parts.append(f"本次{meal_type}摄入约{calories:.0f}卡路里")
        
        if context.emotion_data:
            primary = context.emotion_data.get('primary_emotion', {})
            emotion_type = primary.get('emotion_type', '平静')
            mood_score = context.emotion_data.get('overall_mood_score', 0.5)
            
            if emotion_type in ["快乐", "兴奋", "放松", "平静"]:
                positive_indicators.append(f"情绪状态积极: {emotion_type}")
            elif emotion_type in ["悲伤", "愤怒", "焦虑", "疲惫"]:
                risk_factors.append(f"情绪需要关注: {emotion_type}")
            
            summary_parts.append(f"情绪状态: {emotion_type}")
        
        summary = "综合分析: " + "，".join(summary_parts) if summary_parts else "整体状态稳定"
        
        detailed_analysis = {
            "运动分析": self._generate_exercise_analysis(context.pose_data),
            "营养分析": self._generate_nutrition_analysis(context.food_data),
            "生理分析": self._generate_physiology_analysis(context.wearable_data),
            "情绪分析": self._generate_emotion_analysis(context.emotion_data),
        }
        
        if any("偏高" in r or "需要关注" in r for r in risk_factors):
            health_priority = HealthPriority.MEDIUM
        elif len(risk_factors) > 2:
            health_priority = HealthPriority.HIGH
        elif len(positive_indicators) > len(risk_factors):
            health_priority = HealthPriority.POSITIVE
        else:
            health_priority = HealthPriority.LOW
        
        recommendations = self._generate_recommendations(context, risk_factors, positive_indicators)
        action_items = self._generate_action_items(recommendations)
        follow_up = self._generate_follow_up(context)
        
        emotional_state = self._generate_emotional_state(context.emotion_data)
        
        return AnalysisResult(
            summary=summary,
            detailed_analysis=detailed_analysis,
            health_priority=health_priority,
            recommendations=recommendations,
            risk_factors=risk_factors,
            positive_indicators=positive_indicators,
            emotional_state=emotional_state,
            action_items=action_items,
            follow_up_suggestions=follow_up,
        )
    
    def _generate_exercise_analysis(self, pose_data: Optional[Dict]) -> str:
        if not pose_data:
            return "暂无运动数据"
        
        activity = pose_data.get('activity_type', '未知')
        posture = pose_data.get('posture_score', 0.5)
        calories = pose_data.get('calories_burned_estimate', 0)
        
        parts = []
        parts.append(f"当前活动类型: {activity}")
        
        if posture > 0.7:
            parts.append(f"姿态评分优秀 ({posture:.2f}/1.0)")
        elif posture > 0.5:
            parts.append(f"姿态评分良好 ({posture:.2f}/1.0)")
        else:
            parts.append(f"姿态需要注意改善 ({posture:.2f}/1.0)")
        
        if calories > 0:
            parts.append(f"本次活动估算消耗 {calories:.1f} 卡路里")
        
        return "。".join(parts)
    
    def _generate_nutrition_analysis(self, food_data: Optional[Dict]) -> str:
        if not food_data:
            return "暂无饮食数据"
        
        meal_type = food_data.get('meal_type', '未知')
        health_score = food_data.get('health_score', 0.5)
        calories = food_data.get('total_calories', 0)
        protein = food_data.get('total_protein', 0)
        carbs = food_data.get('total_carbs', 0)
        fat = food_data.get('total_fat', 0)
        
        parts = [f"餐次类型: {meal_type}"]
        parts.append(f"总热量: {calories:.1f} kcal")
        parts.append(f"宏量营养素 - 蛋白质: {protein:.1f}g, 碳水: {carbs:.1f}g, 脂肪: {fat:.1f}g")
        
        if health_score > 0.7:
            parts.append("本次饮食选择健康，营养搭配良好")
        elif health_score > 0.5:
            parts.append("本次饮食整体尚可，可以进一步优化")
        else:
            parts.append("建议增加蔬菜和蛋白质的摄入，减少高热量食物")
        
        return "。".join(parts)
    
    def _generate_physiology_analysis(self, wearable_data: Optional[Dict]) -> str:
        if not wearable_data:
            return "暂无生理数据"
        
        hr = wearable_data.get('heart_rate', 72)
        hrv = wearable_data.get('heart_rate_variability', 50)
        spo2 = wearable_data.get('blood_oxygen_saturation', 98)
        stress = wearable_data.get('stress_level', 40)
        steps = wearable_data.get('steps', 0)
        
        parts = []
        
        if 60 <= hr <= 80:
            parts.append(f"心率正常 ({hr} bpm)")
        elif hr > 100:
            parts.append(f"心率偏高 ({hr} bpm)，建议放松")
        elif hr < 50:
            parts.append(f"心率偏低 ({hr} bpm)，如无运动习惯建议关注")
        else:
            parts.append(f"心率: {hr} bpm")
        
        if hrv > 50:
            parts.append(f"HRV良好 ({hrv:.1f} ms)，自主神经调节能力强")
        elif hrv > 30:
            parts.append(f"HRV正常 ({hrv:.1f} ms)")
        else:
            parts.append(f"HRV偏低 ({hrv:.1f} ms)，建议减少压力")
        
        if spo2 >= 97:
            parts.append(f"血氧饱和度优秀 ({spo2}%)")
        elif spo2 >= 95:
            parts.append(f"血氧饱和度正常 ({spo2}%)")
        else:
            parts.append(f"血氧饱和度偏低 ({spo2}%)，建议关注")
        
        if stress <= 30:
            parts.append(f"压力水平低 ({stress}/100)，状态良好")
        elif stress <= 50:
            parts.append(f"压力适中 ({stress}/100)")
        else:
            parts.append(f"压力偏高 ({stress}/100)，建议放松")
        
        if steps > 0:
            parts.append(f"今日步数: {steps}")
        
        return "。".join(parts)
    
    def _generate_emotion_analysis(self, emotion_data: Optional[Dict]) -> str:
        if not emotion_data:
            return "暂无情绪数据"
        
        primary = emotion_data.get('primary_emotion', {})
        emotion_type = primary.get('emotion_type', '平静')
        mood_score = emotion_data.get('overall_mood_score', 0.5)
        trend = emotion_data.get('emotion_trend', '稳定')
        
        parts = [f"主要情绪状态: {emotion_type}"]
        
        if mood_score > 0.7:
            parts.append(f"情绪评分优秀 ({mood_score:.2f}/1.0)")
        elif mood_score > 0.5:
            parts.append(f"情绪状态良好 ({mood_score:.2f}/1.0)")
        else:
            parts.append(f"情绪需要关注 ({mood_score:.2f}/1.0)")
        
        parts.append(f"情绪趋势: {trend}")
        
        return "。".join(parts)
    
    def _generate_recommendations(self, context: HealthContext,
                                   risk_factors: List[str],
                                   positive_indicators: List[str]) -> List[Dict]:
        recommendations = []
        
        for risk in risk_factors:
            if "心率" in risk or "HRV" in risk:
                for rec in self.RECOMMENDATION_KNOWLEDGE["high_heart_rate"][:2]:
                    recommendations.append({
                        "title": "心率调节建议",
                        "content": rec,
                        "priority": "高" if "偏高" in risk or "偏低" in risk else "中"
                    })
                    break
            
            if "压力" in risk:
                for rec in self.RECOMMENDATION_KNOWLEDGE["high_stress"][:2]:
                    recommendations.append({
                        "title": "压力管理建议",
                        "content": rec,
                        "priority": "高"
                    })
                    break
            
            if "姿态" in risk:
                recommendations.append({
                    "title": "姿态改善建议",
                    "content": "建议每30分钟调整一次坐姿，保持脊柱自然曲线。可以尝试靠墙站立练习，每次5-10分钟。",
                    "priority": "中"
                })
            
            if "营养" in risk or "热量" in risk:
                for rec in self.RECOMMENDATION_KNOWLEDGE["unhealthy_food"][:2]:
                    recommendations.append({
                        "title": "饮食优化建议",
                        "content": rec,
                        "priority": "中"
                    })
                    break
        
        if context.emotion_data:
            primary = context.emotion_data.get('primary_emotion', {})
            emotion_type = primary.get('emotion_type', '')
            
            emotion_map = {
                "悲伤": "sad",
                "焦虑": "anxious",
                "愤怒": "angry",
                "疲惫": "tired",
                "快乐": "happy",
            }
            
            if emotion_type in emotion_map:
                key = emotion_map[emotion_type]
                support = self.EMOTIONAL_SUPPORT.get(key, [])
                if support and emotion_type != "快乐":
                    recommendations.append({
                        "title": "情感支持",
                        "content": support[0],
                        "priority": "中"
                    })
        
        if not recommendations:
            for rec in self.RECOMMENDATION_KNOWLEDGE["good_health"]:
                recommendations.append({
                    "title": "健康维护",
                    "content": rec,
                    "priority": "低"
                })
        
        return recommendations
    
    def _generate_action_items(self, recommendations: List[Dict]) -> List[Dict]:
        action_items = []
        
        for i, rec in enumerate(recommendations[:5]):
            priority = rec.get('priority', '中')
            urgency = 3 if priority == "高" else 2 if priority == "中" else 1
            
            action_items.append({
                "action": rec.get('content', ''),
                "deadline": "今天" if urgency == 3 else "本周" if urgency == 2 else "近期",
                "urgency": urgency,
                "category": rec.get('title', '健康建议')
            })
        
        return action_items
    
    def _generate_follow_up(self, context: HealthContext) -> List[str]:
        suggestions = []
        
        if context.pose_data:
            suggestions.append("建议定期记录运动数据，观察身体状态变化")
        
        if context.food_data:
            suggestions.append("可以尝试记录连续3天的饮食，我可以帮你分析营养摄入趋势")
        
        if context.emotion_data:
            primary = context.emotion_data.get('primary_emotion', {})
            emotion = primary.get('emotion_type', '')
            if emotion in ["悲伤", "焦虑", "愤怒", "疲惫"]:
                suggestions.append("如果情绪状态持续不佳，建议考虑与朋友或专业人士交流")
        
        suggestions.append("建议每天在固定时间进行健康检查，建立良好的健康习惯")
        suggestions.append("可以尝试将健康目标分解为小步骤，更容易坚持")
        
        return suggestions[:4]
    
    def _generate_emotional_state(self, emotion_data: Optional[Dict]) -> str:
        if not emotion_data:
            return "状态平稳"
        
        primary = emotion_data.get('primary_emotion', {})
        emotion_type = primary.get('emotion_type', '平静')
        mood_score = emotion_data.get('overall_mood_score', 0.5)
        
        if emotion_type == "快乐" and mood_score > 0.7:
            return "情绪非常好，充满正能量！继续保持这份好心情。"
        elif emotion_type == "快乐":
            return "心情不错，这是美好的一天。"
        elif emotion_type == "放松" or emotion_type == "平静":
            return "心境平和，这是很好的状态。"
        elif emotion_type == "兴奋":
            return "充满活力和热情！"
        elif emotion_type == "悲伤":
            return "有些低落，但这没关系。情绪就像天气，会变化的。"
        elif emotion_type == "焦虑":
            return "感到有些不安，试着深呼吸，让自己慢慢平静下来。"
        elif emotion_type == "愤怒":
            return "心中有一些情绪需要释放，这是正常的。"
        elif emotion_type == "疲惫":
            return "身体需要休息，这是在提醒你该放慢脚步了。"
        else:
            return "状态平稳，一切正常。"
    
    def analyze(self, context: HealthContext) -> AnalysisResult:
        logger.info("开始多模态健康分析")
        
        if self.use_openai and self.client:
            return self._analyze_with_openai(context)
        else:
            return self._simulate_analysis(context)
    
    def _analyze_with_openai(self, context: HealthContext) -> AnalysisResult:
        prompt = self._build_context_prompt(context)
        
        try:
            response = self.client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个专业、温暖、有同理心的健康管理顾问。请用JSON格式输出分析结果。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=2000,
            )
            
            result_text = response.choices[0].message.content
            
            try:
                json_start = result_text.find('{')
                json_end = result_text.rfind('}') + 1
                json_str = result_text[json_start:json_end]
                parsed = json.loads(json_str)
                
                priority_map = {
                    "CRITICAL": HealthPriority.CRITICAL,
                    "HIGH": HealthPriority.HIGH,
                    "MEDIUM": HealthPriority.MEDIUM,
                    "LOW": HealthPriority.LOW,
                    "POSITIVE": HealthPriority.POSITIVE,
                }
                
                return AnalysisResult(
                    summary=parsed.get('summary', '分析完成'),
                    detailed_analysis=parsed.get('detailed_analysis', {}),
                    health_priority=priority_map.get(parsed.get('health_priority', 'LOW'), HealthPriority.LOW),
                    recommendations=parsed.get('recommendations', []),
                    risk_factors=parsed.get('risk_factors', []),
                    positive_indicators=parsed.get('positive_indicators', []),
                    emotional_state=parsed.get('emotional_state', ''),
                    action_items=parsed.get('action_items', []),
                    follow_up_suggestions=parsed.get('follow_up_suggestions', []),
                )
            except json.JSONDecodeError:
                logger.warning("OpenAI返回结果解析失败，使用模拟分析")
                return self._simulate_analysis(context)
                
        except Exception as e:
            logger.error(f"OpenAI分析失败: {e}")
            return self._simulate_analysis(context)
    
    def chat(self, user_message: str, context: Optional[HealthContext] = None) -> str:
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })
        
        if self.use_openai and self.client:
            system_prompt = """你是一个温暖、有同理心的健康管理数字伴侣。你的角色是：
1. 像一个关心的朋友一样倾听和回应
2. 提供专业但易懂的健康建议
3. 给予情感支持和鼓励
4. 语气要自然、亲切，避免过于机械

请记住，你不仅仅是提供信息，更是建立情感连接。"""
            
            messages = [{"role": "system", "content": system_prompt}]
            messages.extend(self.conversation_history[-10:])
            
            try:
                response = self.client.chat.completions.create(
                    model=settings.OPENAI_MODEL,
                    messages=messages,
                    temperature=0.8,
                    max_tokens=500,
                )
                
                assistant_message = response.choices[0].message.content
                self.conversation_history.append({
                    "role": "assistant",
                    "content": assistant_message
                })
                
                return assistant_message
            except Exception as e:
                logger.error(f"OpenAI聊天失败: {e}")
        
        return self._simulate_chat(user_message, context)
    
    def _simulate_chat(self, user_message: str, context: Optional[HealthContext]) -> str:
        message_lower = user_message.lower()
        
        greetings = ["你好", "嗨", "hello", "hi", "早上好", "晚上好", "下午好"]
        if any(g in message_lower for g in greetings):
            responses = [
                "你好呀！今天感觉怎么样？有什么我可以帮你的吗？",
                "嗨，很高兴见到你！今天过得如何？",
                "你好！我是你的健康伴侣，随时准备倾听你的心声。",
            ]
            return random.choice(responses)
        
        thanks = ["谢谢", "感谢", "thank", "thanks"]
        if any(t in message_lower for t in thanks):
            responses = [
                "不客气！能帮到你我很开心。还有什么需要我帮助的吗？",
                "这是我应该做的！你的健康和快乐是我最关心的。",
                "别客气～ 有任何问题随时找我聊。",
            ]
            return random.choice(responses)
        
        health_questions = ["健康", "身体", "状态", "怎么样", "如何", "感觉"]
        if any(q in message_lower for q in health_questions):
            if context:
                analysis = self._simulate_analysis(context)
                return f"根据你最近的数据分析，{analysis.summary}。{analysis.emotional_state}"
            else:
                responses = [
                    "我很关心你的健康状态！如果你能分享更多数据，我可以给你更详细的分析。",
                    "健康是我们最重要的财富。你最近感觉怎么样？睡眠、饮食、运动方面都还好吗？",
                    "想要了解你的健康状态，最好结合一些具体数据。不过无论如何，记得好好照顾自己哦！",
                ]
                return random.choice(responses)
        
        tired_words = ["累", "疲惫", "困", "疲劳", "没精神"]
        if any(w in message_lower for w in tired_words):
            responses = [
                "我理解这种感觉。身体发出疲惫的信号时，最好的回应就是好好休息。也许现在就是放下一切，给自己一点放松时间的好时机。",
                "累了就休息吧，这不是软弱，而是智慧。你的身体在告诉你它需要照顾。试着小睡一会儿，或者做一些让自己完全放松的事情。",
                "我感受到了你的疲惫。有时候，承认自己需要休息也是一种勇气。今天可以对自己宽容一些，做一些简单让自己舒服的事。",
            ]
            return random.choice(responses)
        
        sad_words = ["难过", "伤心", "不开心", "郁闷", "心情不好", "低落"]
        if any(w in message_lower for w in sad_words):
            responses = [
                "我听到了你的难过。这种感觉一定不好受。你知道吗？允许自己感受这些情绪，是走向疗愈的第一步。我在这里陪着你。",
                "心情不好的时候，想哭就哭吧，眼泪也是一种释放。你不需要一直坚强。如果愿意的话，可以告诉我发生了什么，或者只是想让我陪着你也可以。",
                "我感受到了你心中的低落。每个人都会有这样的时刻，这并不代表你软弱。记住，黑夜再长，黎明总会到来。你愿意说说是什么让你这么难过吗？",
            ]
            return random.choice(responses)
        
        anxious_words = ["焦虑", "担心", "害怕", "紧张", "不安", "压力"]
        if any(w in message_lower for w in anxious_words):
            responses = [
                "焦虑是我们身体对未知的一种反应，它在提醒我们有些事情需要关注。但你知道吗？你比你想象的更强大。试着深呼吸，感受当下的这一刻。",
                "我理解那种心中七上八下的感觉。但请记住，大多数让我们焦虑的事情，往往不会发生。你已经做得很好了。现在，试着把注意力转移到呼吸上，慢慢吸气，慢慢呼气。",
                "感到紧张和不安是正常的反应。你的感受是真实的，但它们不一定代表事实。你有能力应对眼前的一切。也许可以先从一件小事开始，一步一步来。",
            ]
            return random.choice(responses)
        
        happy_words = ["开心", "高兴", "快乐", "兴奋", "好心情", "太棒了"]
        if any(w in message_lower for w in happy_words):
            responses = [
                "太棒了！听到你这么开心我也感到高兴！好的心情是会传染的，继续保持这份积极的能量吧！是什么让你这么开心呢？",
                "哇，这真是太好了！快乐是最好的良药，也是送给自己最好的礼物。希望这份好心情能一直陪伴着你。愿意分享一下是什么让你这么开心吗？",
                "我能感受到你的快乐！这种积极的能量真的很有感染力。享受当下的每一刻吧，你值得拥有这样的好心情！",
            ]
            return random.choice(responses)
        
        advice_requests = ["建议", "推荐", "应该", "怎么办", "如何", "怎么"]
        if any(r in message_lower for r in advice_requests):
            responses = [
                "我很乐意为你提供建议！不过每个人的情况都不同，最了解你的人是你自己。我的建议只是一个参考，最终的决定还是要听从你内心的声音。你具体想了解哪方面的建议呢？",
                "关于健康生活，我有一些想法可以分享：首先，倾听身体的声音，它比任何专家都了解你；其次，小而持续的改变比一次性的大改变更有效；最后，善待自己，进步比完美更重要。",
                "我可以给你一些建议，但请记住，你是自己生活的专家。我的建议只是基于一般情况，你可以根据自己的实际情况调整。你想讨论什么话题呢？",
            ]
            return random.choice(responses)
        
        default_responses = [
            "我在认真听你说。你愿意分享更多吗？无论是什么，我都在这里陪着你。",
            "我理解你的感受。每个人都是独特的，你的经历和感受都值得被尊重和倾听。",
            "谢谢你和我分享。我在这里，随时准备倾听你的心声，或者只是陪伴你度过这一刻。",
            "我感受到了你话语中的温度。无论你想聊什么，或者只是想有人倾听，我都在这里。",
        ]
        
        return random.choice(default_responses)
