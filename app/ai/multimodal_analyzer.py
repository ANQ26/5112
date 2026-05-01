"""
增强的多模态分析器 - 包含重试机制、超时控制、稳定JSON解析、长对话记忆
"""

import json
import random
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum
from loguru import logger
from functools import wraps

from config import settings
from app.schemas import (
    HealthContext,
    AnalysisResult,
    HealthPriority,
    RecommendationItem,
    ActionItem,
    UserProfile,
    safe_get,
    sanitize_numeric,
    sanitize_string,
)
from app.utils import (
    RetryConfig,
    with_retry,
    safe_json_parse,
    ConversationMemory,
    ErrorHandler,
)
from app.utils.trend_analyzer import TrendAnalyzer, TrendDirection, TrendSeverity


try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI模块未安装，将使用模拟模式")


class EnhancedMultimodalAnalyzer:
    """
    增强的多模态分析器 - 集成了所有优化功能
    
    功能特性：
    - 重试机制和超时控制
    - 稳定的JSON解析
    - 长对话记忆管理
    - 用户画像支持
    - 趋势分析集成
    - 更智能的模拟分析
    """
    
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
        "anxious": [
            "感到焦虑时，记住：你的感受是真实的，但不一定是事实。",
            "试着把注意力集中在当下，而不是未知的未来。",
            "深呼吸可以帮助你缓解当下的紧张感。",
            "你已经很努力了，对自己宽容一些。",
        ],
        "sad": [
            "我理解这种感受，难过是完全正常的。你不需要一直坚强。",
            "有时候，允许自己感受悲伤也是一种疗愈。我在这里陪着你。",
            "眼泪也是一种释放，想哭就哭吧。我会一直在这里倾听。",
        ],
        "angry": [
            "愤怒是一种正常的情绪，它在告诉你有些事情需要改变。",
            "我理解你的感受，有时候愤怒是保护自己的方式。你可以安全地表达它。",
            "让这种情绪流动，但不要让它控制你。我们可以一起找到更好的方式。",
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
        "neutral": [
            "你的状态很平稳，这也是一种很好的状态。",
            "保持平常心是一种智慧，继续保持这份从容。",
        ],
    }
    
    USER_PROFILE_ADAPTATIONS = {
        "senior": {
            "max_heart_rate_warning": 90,
            "recommendation_tone": "温和",
            "exercise_intensity": "低强度",
        },
        "youth": {
            "max_heart_rate_warning": 110,
            "recommendation_tone": "活力",
            "exercise_intensity": "中等强度",
        },
        "athlete": {
            "max_heart_rate_warning": 130,
            "recommendation_tone": "专业",
            "exercise_intensity": "高强度",
        },
        "beginner": {
            "max_heart_rate_warning": 100,
            "recommendation_tone": "鼓励",
            "exercise_intensity": "低强度",
        },
        "overweight": {
            "max_heart_rate_warning": 100,
            "recommendation_tone": "支持",
            "exercise_intensity": "低强度",
            "focus_areas": ["减重", "关节保护"],
        },
        "underweight": {
            "max_heart_rate_warning": 95,
            "recommendation_tone": "营养关注",
            "focus_areas": ["增重", "营养均衡"],
        },
    }
    
    def __init__(self, use_openai: bool = False):
        self.use_openai = (
            use_openai 
            and OPENAI_AVAILABLE 
            and settings.OPENAI_API_KEY
        )
        
        self.client = None
        self._conversation_memory = ConversationMemory(
            max_messages=settings.MAX_CONVERSATION_HISTORY,
            max_tokens=4000,
        )
        
        self._trend_analyzer = TrendAnalyzer()
        
        self._user_profile: Optional[UserProfile] = None
        
        self._retry_config = RetryConfig(
            max_retries=settings.OPENAI_MAX_RETRIES,
            initial_delay=settings.OPENAI_RETRY_DELAY,
            backoff_factor=settings.OPENAI_RETRY_BACKOFF_FACTOR,
            max_delay=30.0,
        )
        
        if self.use_openai:
            try:
                client_kwargs = {"api_key": settings.OPENAI_API_KEY}
                if settings.OPENAI_BASE_URL:
                    client_kwargs["base_url"] = settings.OPENAI_BASE_URL
                self.client = openai.OpenAI(**client_kwargs)
                logger.info("OpenAI客户端初始化完成")
            except Exception as e:
                logger.error(f"OpenAI客户端初始化失败: {e}")
                self.use_openai = False
        
        if not self.use_openai:
            logger.info("使用模拟模式进行多模态分析")
    
    def set_user_profile(self, profile: UserProfile):
        """
        设置用户画像，用于个性化分析
        """
        self._user_profile = profile
        logger.info(f"用户画像已更新: 年龄={profile.age}, 体重={profile.weight_kg}kg")
    
    def _get_user_category(self) -> str:
        """
        根据用户画像确定用户类别
        """
        if not self._user_profile:
            return "youth"
        
        age = self._user_profile.age or 30
        fitness = self._user_profile.base_fitness_level or "moderate"
        weight = self._user_profile.weight_kg or 70
        height = self._user_profile.height_cm or 175
        
        if height > 0:
            bmi = weight / ((height / 100) ** 2)
        else:
            bmi = 22
        
        if bmi > 28:
            return "overweight"
        elif bmi < 18.5:
            return "underweight"
        
        if fitness == "high":
            return "athlete"
        elif fitness == "low":
            return "beginner"
        
        if age >= 60:
            return "senior"
        
        return "youth"
    
    def _build_context_prompt(self, context: HealthContext) -> str:
        """
        构建上下文提示词
        """
        prompt_parts = [
            "你是一个专业、温暖、有同理心的健康管理顾问。",
            "你的角色不仅是提供信息，更是建立情感连接。",
            "请基于以下多模态健康数据进行综合分析，提供个性化的健康建议。",
            "",
        ]
        
        if self._user_profile:
            profile = self._user_profile
            prompt_parts.extend([
                "【用户基本信息】",
                f"姓名: {profile.name or '未提供'}",
                f"年龄: {profile.age or '未知'} 岁",
                f"性别: {'男' if profile.gender == 'male' else '女' if profile.gender == 'female' else '未知'}",
                f"体重: {profile.weight_kg or '未知'} kg",
                f"身高: {profile.height_cm or '未知'} cm",
                f"基础健康水平: {profile.base_fitness_level or '中等'}",
            ])
            if profile.health_goals:
                prompt_parts.append(f"健康目标: {', '.join(profile.health_goals)}")
            prompt_parts.append("")
        
        if context.pose_data:
            pose = context.pose_data
            prompt_parts.extend([
                "【姿态与运动数据】",
                f"活动类型: {safe_get(pose, 'activity_type', '未知')}",
                f"姿态评分: {sanitize_numeric(safe_get(pose, 'posture_score', 0.5), 0, 1):.2f}/1.0",
                f"活动置信度: {sanitize_numeric(safe_get(pose, 'activity_confidence', 0.5), 0, 1):.2f}",
                f"估算消耗卡路里: {sanitize_numeric(safe_get(pose, 'calories_burned_estimate', 0), 0):.1f} kcal",
                f"运动时长: {sanitize_numeric(safe_get(pose, 'duration_seconds', 0), 0)} 秒",
                "",
            ])
        
        if context.food_data:
            food = context.food_data
            prompt_parts.extend([
                "【饮食与营养数据】",
                f"餐次类型: {safe_get(food, 'meal_type', '未知')}",
                f"健康评分: {sanitize_numeric(safe_get(food, 'health_score', 0.5), 0, 1):.2f}/1.0",
                f"总热量: {sanitize_numeric(safe_get(food, 'total_calories', 0), 0):.1f} kcal",
                f"蛋白质: {sanitize_numeric(safe_get(food, 'total_protein', 0), 0):.1f} g",
                f"碳水化合物: {sanitize_numeric(safe_get(food, 'total_carbs', 0), 0):.1f} g",
                f"脂肪: {sanitize_numeric(safe_get(food, 'total_fat', 0), 0):.1f} g",
            ])
            
            food_items = safe_get(food, 'food_items', [])
            if food_items:
                prompt_parts.append("检测到的食物:")
                for item in food_items[:5]:
                    name = safe_get(item, 'name', '未知')
                    calories = sanitize_numeric(safe_get(item, 'calories_estimate', 0), 0)
                    prompt_parts.append(f"  - {name}: {calories:.0f} kcal")
            prompt_parts.append("")
        
        if context.wearable_data:
            wearable = context.wearable_data
            prompt_parts.extend([
                "【可穿戴设备生理数据】",
                f"心率: {sanitize_numeric(safe_get(wearable, 'heart_rate', 72), 30, 220):.0f} bpm",
                f"心率变异性(HRV): {sanitize_numeric(safe_get(wearable, 'heart_rate_variability', 50), 10, 200):.1f} ms",
                f"血氧饱和度: {sanitize_numeric(safe_get(wearable, 'blood_oxygen_saturation', 98), 70, 100):.1f}%",
            ])
            
            if safe_get(wearable, 'systolic_blood_pressure'):
                sys = sanitize_numeric(safe_get(wearable, 'systolic_blood_pressure', 120), 70, 250)
                dia = sanitize_numeric(safe_get(wearable, 'diastolic_blood_pressure', 80), 40, 150)
                prompt_parts.append(f"血压: {sys:.0f}/{dia:.0f} mmHg")
            
            prompt_parts.extend([
                f"累计步数: {sanitize_numeric(safe_get(wearable, 'steps', 0), 0):.0f}",
                f"累计消耗: {sanitize_numeric(safe_get(wearable, 'calories_burned', 0), 0):.1f} kcal",
                f"皮肤温度: {sanitize_numeric(safe_get(wearable, 'skin_temperature', 32), 25, 42):.1f} °C",
                f"压力水平: {sanitize_numeric(safe_get(wearable, 'stress_level', 40), 0, 100):.0f}/100",
                f"活动级别: {safe_get(wearable, 'activity_level', '未知')}",
                "",
            ])
        
        if context.emotion_data:
            emotion = context.emotion_data
            primary = safe_get(emotion, 'primary_emotion', {})
            prompt_parts.extend([
                "【情绪与心理状态分析】",
                f"主要情绪: {safe_get(primary, 'emotion_type', '未知')}",
                f"情绪置信度: {sanitize_numeric(safe_get(primary, 'confidence', 0.5), 0, 1):.2f}",
                f"整体情绪评分: {sanitize_numeric(safe_get(emotion, 'overall_mood_score', 0.5), 0, 1):.2f}/1.0",
                f"情绪趋势: {safe_get(emotion, 'emotion_trend', '未知')}",
            ])
            
            secondary = safe_get(emotion, 'secondary_emotions', [])
            if secondary:
                prompt_parts.append("次要情绪:")
                for e in secondary[:3]:
                    etype = safe_get(e, 'emotion_type', '未知')
                    conf = sanitize_numeric(safe_get(e, 'confidence', 0), 0, 1)
                    prompt_parts.append(f"  - {etype}: {conf:.2f}")
            
            physio = safe_get(emotion, 'physiological_state', {})
            if physio:
                prompt_parts.extend([
                    "",
                    "生理状态分析:",
                    f"  心率状态: {safe_get(physio, 'heart_rate_status', '未知')}",
                    f"  HRV状态: {safe_get(physio, 'hrv_status', '未知')}",
                    f"  血氧状态: {safe_get(physio, 'spo2_status', '未知')}",
                    f"  疲劳评分: {sanitize_numeric(safe_get(physio, 'fatigue_score', 0), 0, 1):.2f}",
                    f"  恢复评分: {sanitize_numeric(safe_get(physio, 'recovery_score', 0.5), 0, 1):.2f}",
                ])
                
                alerts = safe_get(physio, 'alerts', [])
                if alerts:
                    alert_str = ", ".join(str(a) for a in alerts)
                    prompt_parts.append(f"  警示信号: {alert_str}")
            prompt_parts.append("")
        
        if context.historical_data:
            prompt_parts.extend([
                "【历史数据参考】",
                f"近期交互次数: {len(context.historical_data)}",
                "",
            ])
        
        user_category = self._get_user_category()
        adaptation = self.USER_PROFILE_ADAPTATIONS.get(user_category, {})
        
        prompt_parts.extend([
            "【个性化设置】",
            f"用户类别: {user_category}",
            f"推荐语气: {adaptation.get('recommendation_tone', '标准')}",
            f"建议运动强度: {adaptation.get('exercise_intensity', '中等')}",
            "",
        ])
        
        prompt_parts.extend([
            "【分析要求】",
            "1. 综合所有数据进行深度分析，考虑用户的个性化特征",
            "2. 识别潜在的健康风险和积极因素",
            "3. 提供具体、可执行的个性化建议",
            "4. 语气要温暖、有同理心，像一个真正关心你的朋友",
            "5. 如果发现需要关注的问题，请明确指出优先级",
            "6. 关注用户的情绪状态，提供适当的情感支持",
            "",
            "请用JSON格式输出分析结果，包含以下字段:",
            "- summary: 简要总结（1-2句话）",
            "- detailed_analysis: 详细分析（分运动、营养、生理、情绪四个维度）",
            "- health_priority: 健康优先级（CRITICAL/HIGH/MEDIUM/LOW/POSITIVE）",
            "- recommendations: 建议列表，每个建议包含title、content、priority",
            "- risk_factors: 风险因素列表",
            "- positive_indicators: 积极指标列表",
            "- emotional_state: 情绪状态总结（温暖、有同理心的描述）",
            "- action_items: 行动事项列表，每个包含action、deadline、urgency(1-3)",
            "- follow_up_suggestions: 后续建议列表",
        ])
        
        return "\n".join(prompt_parts)
    
    @with_retry()
    def _call_openai_chat(self, 
                          messages: List[Dict[str, str]],
                          **kwargs) -> str:
        """
        调用OpenAI聊天API，带有重试机制
        """
        if not self.client:
            raise RuntimeError("OpenAI客户端未初始化")
        
        default_kwargs = {
            "model": settings.OPENAI_MODEL,
            "max_tokens": settings.OPENAI_MAX_TOKENS,
            "temperature": settings.OPENAI_TEMPERATURE,
            "timeout": settings.OPENAI_TIMEOUT,
        }
        default_kwargs.update(kwargs)
        
        logger.debug(f"调用OpenAI API，消息数: {len(messages)}")
        
        response = self.client.chat.completions.create(
            messages=messages,
            **default_kwargs
        )
        
        content = response.choices[0].message.content
        
        if content:
            logger.debug(f"OpenAI响应长度: {len(content)} 字符")
            return content
        else:
            raise RuntimeError("OpenAI返回空响应")
    
    def _analyze_with_openai(self, context: HealthContext) -> AnalysisResult:
        """
        使用OpenAI进行分析
        """
        prompt = self._build_context_prompt(context)
        
        messages = [
            {
                "role": "system", 
                "content": "你是一个专业、温暖、有同理心的健康管理顾问。你不仅提供健康建议，还给予情感支持。请用JSON格式输出分析结果。"
            },
            {"role": "user", "content": prompt}
        ]
        
        try:
            result_text = self._call_openai_chat(messages)
            
            parsed = safe_json_parse(result_text)
            
            if not parsed:
                logger.warning("OpenAI结果解析失败，使用模拟分析")
                return self._simulate_analysis(context)
            
            priority_map = {
                "CRITICAL": HealthPriority.CRITICAL,
                "HIGH": HealthPriority.HIGH,
                "MEDIUM": HealthPriority.MEDIUM,
                "LOW": HealthPriority.LOW,
                "POSITIVE": HealthPriority.POSITIVE,
            }
            
            priority_str = safe_get(parsed, 'health_priority', 'LOW')
            if isinstance(priority_str, str):
                priority_str = priority_str.upper()
            health_priority = priority_map.get(priority_str, HealthPriority.LOW)
            
            raw_recommendations = safe_get(parsed, 'recommendations', [])
            recommendations = []
            for rec in raw_recommendations:
                if isinstance(rec, dict):
                    recommendations.append({
                        "title": sanitize_string(safe_get(rec, 'title', '建议')),
                        "content": sanitize_string(safe_get(rec, 'content', '')),
                        "priority": sanitize_string(safe_get(rec, 'priority', '中')),
                    })
            
            raw_actions = safe_get(parsed, 'action_items', [])
            action_items = []
            for action in raw_actions:
                if isinstance(action, dict):
                    urgency = sanitize_numeric(safe_get(action, 'urgency', 2), 1, 3)
                    action_items.append({
                        "action": sanitize_string(safe_get(action, 'action', '')),
                        "deadline": sanitize_string(safe_get(action, 'deadline', '近期')),
                        "urgency": int(urgency),
                        "category": sanitize_string(safe_get(action, 'category', '健康建议')),
                    })
            
            return AnalysisResult(
                summary=sanitize_string(safe_get(parsed, 'summary', '分析完成')),
                detailed_analysis=safe_get(parsed, 'detailed_analysis', {}),
                health_priority=health_priority,
                recommendations=recommendations,
                risk_factors=[sanitize_string(r) for r in safe_get(parsed, 'risk_factors', [])],
                positive_indicators=[sanitize_string(p) for p in safe_get(parsed, 'positive_indicators', [])],
                emotional_state=sanitize_string(safe_get(parsed, 'emotional_state', '')),
                action_items=action_items,
                follow_up_suggestions=[sanitize_string(s) for s in safe_get(parsed, 'follow_up_suggestions', [])],
            )
            
        except Exception as e:
            logger.error(f"OpenAI分析失败: {e}")
            return self._simulate_analysis(context)
    
    def _simulate_analysis(self, context: HealthContext) -> AnalysisResult:
        """
        增强的模拟分析 - 集成用户画像和趋势分析
        """
        summary_parts = []
        risk_factors = []
        positive_indicators = []
        
        user_category = self._get_user_category()
        adaptation = self.USER_PROFILE_ADAPTATIONS.get(user_category, {})
        
        if context.wearable_data:
            hr = sanitize_numeric(safe_get(context.wearable_data, 'heart_rate', 72), 30, 220)
            spo2 = sanitize_numeric(safe_get(context.wearable_data, 'blood_oxygen_saturation', 98), 70, 100)
            stress = sanitize_numeric(safe_get(context.wearable_data, 'stress_level', 40), 0, 100)
            
            max_hr_warning = adaptation.get('max_heart_rate_warning', 100)
            
            if hr > max_hr_warning:
                risk_factors.append(f"心率偏高 ({hr:.0f} bpm)，建议放松")
                summary_parts.append(f"心率处于较高水平")
            elif hr < 50:
                risk_factors.append(f"心率偏低 ({hr:.0f} bpm)")
            else:
                positive_indicators.append(f"心率正常 ({hr:.0f} bpm)")
            
            if spo2 < 95:
                risk_factors.append(f"血氧饱和度偏低 ({spo2:.1f}%)")
            else:
                positive_indicators.append(f"血氧饱和度良好 ({spo2:.1f}%)")
            
            if stress > 60:
                risk_factors.append(f"压力水平较高 ({stress:.0f}/100)，需要关注")
                summary_parts.append(f"压力需要关注")
            else:
                positive_indicators.append("压力水平适中")
        
        if context.pose_data:
            activity = sanitize_string(safe_get(context.pose_data, 'activity_type', '未知'))
            posture = sanitize_numeric(safe_get(context.pose_data, 'posture_score', 0.5), 0, 1)
            
            if activity not in ["未知", "休息", "坐姿", ""]:
                positive_indicators.append(f"正在进行{activity}活动")
            elif posture > 0.7:
                positive_indicators.append("姿态良好")
            else:
                risk_factors.append("姿态需要注意改善")
        
        if context.food_data:
            health_score = sanitize_numeric(safe_get(context.food_data, 'health_score', 0.5), 0, 1)
            calories = sanitize_numeric(safe_get(context.food_data, 'total_calories', 0), 0)
            meal_type = sanitize_string(safe_get(context.food_data, 'meal_type', '未知'))
            
            if health_score > 0.6:
                positive_indicators.append(f"{meal_type}选择较为健康")
            elif health_score < 0.4:
                risk_factors.append(f"{meal_type}热量较高，营养不够均衡")
            
            summary_parts.append(f"本次{meal_type}摄入约{calories:.0f}卡路里")
        
        if context.emotion_data:
            primary = safe_get(context.emotion_data, 'primary_emotion', {})
            emotion_type = sanitize_string(safe_get(primary, 'emotion_type', '平静'))
            mood_score = sanitize_numeric(safe_get(context.emotion_data, 'overall_mood_score', 0.5), 0, 1)
            
            positive_emotions = ["快乐", "兴奋", "放松", "平静"]
            negative_emotions = ["悲伤", "愤怒", "焦虑", "疲惫"]
            
            if emotion_type in positive_emotions:
                positive_indicators.append(f"情绪状态积极: {emotion_type}")
            elif emotion_type in negative_emotions:
                risk_factors.append(f"情绪需要关注: {emotion_type}")
            
            summary_parts.append(f"情绪状态: {emotion_type}")
        
        if not summary_parts:
            summary = "整体状态稳定，各项指标正常"
        else:
            summary = "综合分析: " + "，".join(summary_parts)
        
        detailed_analysis = {
            "运动分析": self._generate_exercise_analysis(context.pose_data, user_category),
            "营养分析": self._generate_nutrition_analysis(context.food_data, user_category),
            "生理分析": self._generate_physiology_analysis(context.wearable_data, user_category),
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
        
        recommendations = self._generate_recommendations(
            context, risk_factors, positive_indicators, user_category
        )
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
    
    def _generate_exercise_analysis(self, 
                                     pose_data: Optional[Dict],
                                     user_category: str) -> str:
        """
        生成运动分析
        """
        if not pose_data:
            return "暂无运动数据。根据你的身体状况，建议每天进行适量的轻度运动。"
        
        activity = sanitize_string(safe_get(pose_data, 'activity_type', '未知'))
        posture = sanitize_numeric(safe_get(pose_data, 'posture_score', 0.5), 0, 1)
        calories = sanitize_numeric(safe_get(pose_data, 'calories_burned_estimate', 0), 0)
        
        adaptation = self.USER_PROFILE_ADAPTATIONS.get(user_category, {})
        intensity = adaptation.get('exercise_intensity', '中等强度')
        
        parts = [f"当前活动类型: {activity}"]
        
        if posture > 0.7:
            parts.append(f"姿态评分优秀 ({posture:.2f}/1.0)，继续保持！")
        elif posture > 0.5:
            parts.append(f"姿态评分良好 ({posture:.2f}/1.0)，还有提升空间。")
        else:
            parts.append(f"姿态需要注意改善 ({posture:.2f}/1.0)，建议每30分钟调整一次坐姿。")
        
        if calories > 0:
            parts.append(f"本次活动估算消耗 {calories:.1f} 卡路里。")
        
        parts.append(f"根据你的身体状况，推荐{intensity}运动。")
        
        return "。".join(parts)
    
    def _generate_nutrition_analysis(self,
                                     food_data: Optional[Dict],
                                     user_category: str) -> str:
        """
        生成营养分析
        """
        if not food_data:
            return "暂无饮食数据。建议保持均衡饮食，多摄入蔬菜和优质蛋白质。"
        
        meal_type = sanitize_string(safe_get(food_data, 'meal_type', '未知'))
        health_score = sanitize_numeric(safe_get(food_data, 'health_score', 0.5), 0, 1)
        calories = sanitize_numeric(safe_get(food_data, 'total_calories', 0), 0)
        protein = sanitize_numeric(safe_get(food_data, 'total_protein', 0), 0)
        carbs = sanitize_numeric(safe_get(food_data, 'total_carbs', 0), 0)
        fat = sanitize_numeric(safe_get(food_data, 'total_fat', 0), 0)
        
        adaptation = self.USER_PROFILE_ADAPTATIONS.get(user_category, {})
        focus_areas = adaptation.get('focus_areas', [])
        
        parts = [f"餐次类型: {meal_type}"]
        parts.append(f"总热量: {calories:.1f} kcal")
        parts.append(f"宏量营养素 - 蛋白质: {protein:.1f}g, 碳水: {carbs:.1f}g, 脂肪: {fat:.1f}g")
        
        if focus_areas:
            parts.append(f"你的关注重点: {', '.join(focus_areas)}")
        
        if health_score > 0.7:
            parts.append("本次饮食选择健康，营养搭配良好，继续保持！")
        elif health_score > 0.5:
            parts.append("本次饮食整体尚可，可以进一步优化，建议增加蔬菜摄入。")
        else:
            parts.append("建议增加蔬菜和蛋白质的摄入，减少高热量食物，注意营养均衡。")
        
        return "。".join(parts)
    
    def _generate_physiology_analysis(self,
                                       wearable_data: Optional[Dict],
                                       user_category: str) -> str:
        """
        生成生理分析
        """
        if not wearable_data:
            return "暂无生理数据。建议定期监测心率、血氧等关键指标，了解自己的身体状态。"
        
        hr = sanitize_numeric(safe_get(wearable_data, 'heart_rate', 72), 30, 220)
        hrv = sanitize_numeric(safe_get(wearable_data, 'heart_rate_variability', 50), 10, 200)
        spo2 = sanitize_numeric(safe_get(wearable_data, 'blood_oxygen_saturation', 98), 70, 100)
        stress = sanitize_numeric(safe_get(wearable_data, 'stress_level', 40), 0, 100)
        steps = sanitize_numeric(safe_get(wearable_data, 'steps', 0), 0)
        
        adaptation = self.USER_PROFILE_ADAPTATIONS.get(user_category, {})
        max_hr_warning = adaptation.get('max_heart_rate_warning', 100)
        
        parts = []
        
        if 60 <= hr <= max_hr_warning:
            parts.append(f"心率正常 ({hr:.0f} bpm)，心脏状态良好。")
        elif hr > max_hr_warning:
            parts.append(f"心率偏高 ({hr:.0f} bpm)，建议放松休息，进行深呼吸练习。")
        elif hr < 50:
            parts.append(f"心率偏低 ({hr:.0f} bpm)，如无运动习惯建议关注。")
        else:
            parts.append(f"心率: {hr:.0f} bpm")
        
        if hrv > 50:
            parts.append(f"HRV良好 ({hrv:.1f} ms)，自主神经调节能力强，恢复状态好。")
        elif hrv > 30:
            parts.append(f"HRV正常 ({hrv:.1f} ms)。")
        else:
            parts.append(f"HRV偏低 ({hrv:.1f} ms)，建议减少压力，保证充足休息。")
        
        if spo2 >= 97:
            parts.append(f"血氧饱和度优秀 ({spo2:.1f}%)，氧合状态良好。")
        elif spo2 >= 95:
            parts.append(f"血氧饱和度正常 ({spo2:.1f}%)。")
        else:
            parts.append(f"血氧饱和度偏低 ({spo2:.1f}%)，建议关注呼吸状态，必要时就医检查。")
        
        if stress <= 30:
            parts.append(f"压力水平低 ({stress:.0f}/100)，状态放松，继续保持！")
        elif stress <= 50:
            parts.append(f"压力适中 ({stress:.0f}/100)。")
        else:
            parts.append(f"压力偏高 ({stress:.0f}/100)，建议进行放松练习，如冥想、深呼吸。")
        
        if steps > 0:
            if steps >= 10000:
                parts.append(f"今日步数: {steps:.0f} 步，达到推荐目标！")
            elif steps >= 7000:
                parts.append(f"今日步数: {steps:.0f} 步，表现不错！")
            else:
                parts.append(f"今日步数: {steps:.0f} 步，建议增加活动量。")
        
        return "。".join(parts)
    
    def _generate_emotion_analysis(self,
                                    emotion_data: Optional[Dict]) -> str:
        """
        生成情绪分析
        """
        if not emotion_data:
            return "暂无情绪数据。记住，保持积极的心态对健康很重要！"
        
        primary = safe_get(emotion_data, 'primary_emotion', {})
        emotion_type = sanitize_string(safe_get(primary, 'emotion_type', '平静'))
        mood_score = sanitize_numeric(safe_get(emotion_data, 'overall_mood_score', 0.5), 0, 1)
        trend = sanitize_string(safe_get(emotion_data, 'emotion_trend', '稳定'))
        
        parts = [f"主要情绪状态: {emotion_type}"]
        
        if mood_score > 0.7:
            parts.append(f"情绪评分优秀 ({mood_score:.2f}/1.0)，继续保持这份好心情！")
        elif mood_score > 0.5:
            parts.append(f"情绪状态良好 ({mood_score:.2f}/1.0)。")
        else:
            parts.append(f"情绪需要关注 ({mood_score:.2f}/1.0)，建议做一些让自己开心的事情。")
        
        if trend == "上升":
            parts.append("情绪趋势向好，继续保持！")
        elif trend == "下降":
            parts.append("情绪有下降趋势，建议关注自己的心理状态。")
        elif trend == "波动":
            parts.append("情绪波动较大，建议寻找稳定情绪的方法。")
        else:
            parts.append("情绪趋势稳定。")
        
        return "。".join(parts)
    
    def _generate_recommendations(self,
                                   context: HealthContext,
                                   risk_factors: List[str],
                                   positive_indicators: List[str],
                                   user_category: str) -> List[Dict]:
        """
        生成推荐
        """
        recommendations = []
        added_titles = set()
        
        adaptation = self.USER_PROFILE_ADAPTATIONS.get(user_category, {})
        focus_areas = adaptation.get('focus_areas', [])
        
        for risk in risk_factors:
            risk_str = str(risk)
            
            if "心率" in risk_str or "HRV" in risk_str:
                for rec in self.RECOMMENDATION_KNOWLEDGE["high_heart_rate"][:2]:
                    if "心率调节" not in added_titles:
                        recommendations.append({
                            "title": "心率调节建议",
                            "content": rec,
                            "priority": "高" if "偏高" in risk_str or "偏低" in risk_str else "中"
                        })
                        added_titles.add("心率调节")
                    break
            
            if "压力" in risk_str:
                for rec in self.RECOMMENDATION_KNOWLEDGE["high_stress"][:2]:
                    if "压力管理" not in added_titles:
                        recommendations.append({
                            "title": "压力管理建议",
                            "content": rec,
                            "priority": "高"
                        })
                        added_titles.add("压力管理")
                    break
            
            if "姿态" in risk_str:
                if "姿态改善" not in added_titles:
                    recommendations.append({
                        "title": "姿态改善建议",
                        "content": "建议每30分钟调整一次坐姿，保持脊柱自然曲线。可以尝试靠墙站立练习，每次5-10分钟。",
                        "priority": "中"
                    })
                    added_titles.add("姿态改善")
            
            if "营养" in risk_str or "热量" in risk_str:
                for rec in self.RECOMMENDATION_KNOWLEDGE["unhealthy_food"][:2]:
                    if "饮食优化" not in added_titles:
                        recommendations.append({
                            "title": "饮食优化建议",
                            "content": rec,
                            "priority": "中"
                        })
                        added_titles.add("饮食优化")
                    break
        
        if context.emotion_data:
            primary = safe_get(context.emotion_data, 'primary_emotion', {})
            emotion_type = sanitize_string(safe_get(primary, 'emotion_type', ''))
            
            emotion_map = {
                "悲伤": "sad",
                "难过": "sad",
                "不开心": "sad",
                "焦虑": "anxious",
                "紧张": "anxious",
                "担心": "anxious",
                "生气": "angry",
                "愤怒": "angry",
                "烦躁": "angry",
                "累": "tired",
                "疲惫": "tired",
                "困": "tired",
                "开心": "happy",
                "高兴": "happy",
                "快乐": "happy",
            }
            
            for kw, key in emotion_map.items():
                if kw in emotion_type:
                    if key in self.EMOTIONAL_SUPPORT and key != "happy" and key != "neutral":
                        support = self.EMOTIONAL_SUPPORT.get(key, [])
                        if support and "情感支持" not in added_titles:
                            recommendations.append({
                                "title": "情感支持",
                                "content": support[0],
                                "priority": "中"
                            })
                            added_titles.add("情感支持")
                    break
        
        if focus_areas:
            if "减重" in focus_areas and "减重建议" not in added_titles:
                recommendations.append({
                    "title": "减重建议",
                    "content": "建议每天保持热量赤字300-500大卡，结合有氧运动和力量训练，每周减重0.5-1kg是健康的速度。",
                    "priority": "中"
                })
                added_titles.add("减重建议")
            
            if "增重" in focus_areas and "营养建议" not in added_titles:
                recommendations.append({
                    "title": "营养建议",
                    "content": "建议每天增加300-500大卡的热量摄入，重点增加优质蛋白质（每公斤体重1.6-2.2g）和力量训练。",
                    "priority": "中"
                })
                added_titles.add("营养建议")
        
        if not recommendations:
            for rec in self.RECOMMENDATION_KNOWLEDGE["good_health"]:
                recommendations.append({
                    "title": "健康维护",
                    "content": rec,
                    "priority": "低"
                })
        
        return recommendations
    
    def _generate_action_items(self, recommendations: List[Dict]) -> List[Dict]:
        """
        生成行动事项
        """
        action_items = []
        
        for i, rec in enumerate(recommendations[:5]):
            priority = safe_get(rec, 'priority', '中')
            urgency = 3 if priority == "高" else 2 if priority == "中" else 1
            
            action_items.append({
                "action": sanitize_string(safe_get(rec, 'content', '')),
                "deadline": "今天" if urgency == 3 else "本周" if urgency == 2 else "近期",
                "urgency": urgency,
                "category": sanitize_string(safe_get(rec, 'title', '健康建议'))
            })
        
        return action_items
    
    def _generate_follow_up(self, context: HealthContext) -> List[str]:
        """
        生成后续建议
        """
        suggestions = []
        
        if context.pose_data:
            suggestions.append("建议定期记录运动数据，观察身体状态变化，设置个性化的运动目标。")
        
        if context.food_data:
            suggestions.append("可以尝试记录连续3天的饮食，我可以帮你分析营养摄入趋势，制定更科学的饮食计划。")
        
        if context.emotion_data:
            primary = safe_get(context.emotion_data, 'primary_emotion', {})
            emotion = sanitize_string(safe_get(primary, 'emotion_type', ''))
            if emotion in ["悲伤", "焦虑", "愤怒", "疲惫"]:
                suggestions.append("如果情绪状态持续不佳，建议考虑与朋友或专业人士交流。记住，寻求帮助是勇敢的表现。")
        
        suggestions.append("建议每天在固定时间进行健康检查，建立良好的健康习惯，定期回顾自己的进步。")
        suggestions.append("可以尝试将健康目标分解为小步骤，每完成一个小目标就给自己一点奖励，这样更容易坚持。")
        
        return suggestions[:4]
    
    def _generate_emotional_state(self,
                                   emotion_data: Optional[Dict]) -> str:
        """
        生成情绪状态描述（更温暖、有同理心）
        """
        if not emotion_data:
            return "你今天看起来状态平稳。无论如何，记住我随时都在这里陪着你。"
        
        primary = safe_get(emotion_data, 'primary_emotion', {})
        emotion_type = sanitize_string(safe_get(primary, 'emotion_type', '平静'))
        mood_score = sanitize_numeric(safe_get(emotion_data, 'overall_mood_score', 0.5), 0, 1)
        
        if emotion_type == "快乐":
            if mood_score > 0.7:
                return "哇，你的情绪非常好！这种积极的能量真的很有感染力。能告诉我是什么让你这么开心吗？我真的为你感到高兴！"
            else:
                return "心情不错，这是美好的一天。继续保持这份轻松愉快的心情吧！"
        
        elif emotion_type == "放松" or emotion_type == "平静":
            return "你的心境很平和，这是一种很好的状态。保持这份从容和淡定，继续享受当下的时光。"
        
        elif emotion_type == "兴奋":
            return "你看起来充满活力和热情！这种能量太棒了，记得把这份积极传递给身边的人哦！"
        
        elif emotion_type == "悲伤":
            return "我能感受到你心中的低落。没关系，难过也是一种情绪的表达，想哭就哭吧，想倾诉就说吧。我会一直在这里陪着你，倾听你的心声。"
        
        elif emotion_type == "焦虑":
            return "我理解那种心中七上八下、坐立不安的感觉。但请记住，大多数让我们焦虑的事情往往不会发生。你已经做得很好了，试着把注意力拉回到当下，深呼吸，让自己慢慢平静下来。"
        
        elif emotion_type == "愤怒":
            return "我感受到了你心中的情绪在涌动。愤怒是一种正常的情绪，它在告诉你有些事情需要被关注。但记住，让这种情绪流动，不要让它控制你。如果你愿意，我们可以一起找到更好的表达方式。"
        
        elif emotion_type == "疲惫":
            return "你的身体正在发出信号，它需要休息。这不是软弱，而是身体在保护自己。适当的休息会让你更有效率，不要有负罪感。也许现在就是放下一切，让自己放松的最好时机。"
        
        else:
            return "你的状态很平稳，这也是一种很好的状态。无论你今天经历了什么，记住我随时都在这里，愿意倾听你的心声。"
    
    def analyze(self, context: HealthContext) -> AnalysisResult:
        """
        主分析方法
        """
        logger.info("开始多模态健康分析")
        
        self._add_to_trend_analyzer(context)
        
        if self.use_openai and self.client:
            return self._analyze_with_openai(context)
        else:
            return self._simulate_analysis(context)
    
    def _add_to_trend_analyzer(self, context: HealthContext):
        """
        添加数据到趋势分析器
        """
        now = datetime.now()
        
        if context.wearable_data:
            hr = sanitize_numeric(safe_get(context.wearable_data, 'heart_rate', 72), 30, 220)
            self._trend_analyzer.add_data_point("heart_rate", hr, now)
            
            hrv = sanitize_numeric(safe_get(context.wearable_data, 'heart_rate_variability', 50), 10, 200)
            self._trend_analyzer.add_data_point("hrv", hrv, now)
            
            spo2 = sanitize_numeric(safe_get(context.wearable_data, 'blood_oxygen_saturation', 98), 70, 100)
            self._trend_analyzer.add_data_point("blood_oxygen_saturation", spo2, now)
            
            stress = sanitize_numeric(safe_get(context.wearable_data, 'stress_level', 40), 0, 100)
            self._trend_analyzer.add_data_point("stress_level", stress, now)
    
    def chat(self, 
             user_message: str, 
             context: Optional[HealthContext] = None) -> str:
        """
        聊天方法 - 支持长对话记忆
        """
        user_message = sanitize_string(user_message)
        
        self._conversation_memory.add_message("user", user_message)
        
        if self.use_openai and self.client:
            return self._chat_with_openai(context)
        
        return self._simulate_chat(user_message, context)
    
    def _chat_with_openai(self, context: Optional[HealthContext]) -> str:
        """
        使用OpenAI进行聊天
        """
        system_prompt = """你是一个温暖、有同理心的健康管理数字伴侣，名叫"小安"。你的角色是：
1. 像一个真正关心的朋友一样倾听和回应
2. 提供专业但易懂的健康建议
3. 给予真诚的情感支持和鼓励
4. 语气要自然、亲切、温暖，避免过于机械
5. 记住用户之前说过的话，建立连贯的对话

请记住，你不仅仅是提供信息，更是建立情感连接。你的回应应该：
- 温暖、有同理心
- 个性化、真诚
- 适当使用比喻和温暖的表达
- 让用户感受到被理解和关心

不要只是回答问题，要像朋友一样交流。"""
        
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(self._conversation_memory.get_context())
        
        try:
            response_text = self._call_openai_chat(messages)
            
            self._conversation_memory.add_message("assistant", response_text)
            
            return response_text
        except Exception as e:
            logger.error(f"OpenAI聊天失败: {e}")
            return "抱歉，我现在遇到了一些技术问题。但我想让你知道，我在这里陪着你。能告诉我更多关于你的感受吗？"
    
    def _simulate_chat(self, 
                       user_message: str, 
                       context: Optional[HealthContext]) -> str:
        """
        模拟聊天 - 更智能、更有同理心
        """
        message_lower = user_message.lower()
        
        if any(g in message_lower for g in ["你好", "嗨", "hello", "hi", "早上好", "晚上好", "下午好", "哈喽"]):
            responses = [
                "你好呀！今天感觉怎么样？有什么我可以帮你的吗？我随时都在这里，准备好倾听你的心声了。",
                "嗨，很高兴见到你！今天过得如何？不管是开心的事还是烦恼的事，都可以和我聊聊。",
                "你好！我是小安，你的健康伴侣。今天感觉怎么样？想聊聊什么都可以，我随时准备好倾听。",
            ]
            return random.choice(responses)
        
        if any(t in message_lower for t in ["谢谢", "感谢", "thank", "thanks", "多谢"]):
            responses = [
                "不客气！能帮到你我真的很开心。还有什么需要我帮助的吗？或者只是想聊聊天也可以。",
                "这是我应该做的！你的健康和快乐对我来说才是最重要的。随时欢迎再来找我聊哦～",
                "别客气～ 能陪伴你就是我最开心的事。有任何问题或者只是想倾诉，随时都可以找我。",
            ]
            return random.choice(responses)
        
        if any(q in message_lower for q in ["健康", "身体", "状态", "怎么样", "如何", "感觉", "我好吗", "我怎么样"]):
            if context:
                analysis = self._simulate_analysis(context)
                return f"根据你最近的数据分析，{analysis.summary}。{analysis.emotional_state}"
            else:
                responses = [
                    "我很关心你的健康状态！如果你能分享更多数据，比如运动、饮食或者你的感受，我可以给你更详细、更个性化的分析。不过无论如何，记得好好照顾自己哦，你的健康是最重要的。",
                    "健康是我们最重要的财富。你最近感觉怎么样？睡眠、饮食、运动方面都还好吗？有任何想聊的都可以告诉我。",
                    "想要了解你的健康状态，最好结合一些具体数据。不过无论如何，记住：倾听身体的声音是最重要的。你最近感觉怎么样？",
                ]
                return random.choice(responses)
        
        if any(w in message_lower for w in ["累", "疲惫", "困", "疲劳", "没精神", "好累", "累死了"]):
            responses = [
                "我完全理解这种感觉。身体发出疲惫的信号时，最好的回应就是好好照顾它。也许现在就是放下一切，给自己一点放松时间的好时机。不用有负罪感，休息是为了更好地出发。",
                "累了就休息吧，这不是软弱，而是智慧。你的身体在告诉你它需要被照顾。试着小睡一会儿，或者做一些让自己完全放松的事情。记住，你已经做得够多了。",
                "我感受到了你的疲惫。有时候，承认自己需要休息也是一种勇气。今天可以对自己宽容一些，做一些简单让自己舒服的事。比如泡杯温水，听听喜欢的音乐。",
            ]
            return random.choice(responses)
        
        if any(s in message_lower for s in ["难过", "伤心", "不开心", "郁闷", "心情不好", "低落", "想哭", "悲伤", "忧郁"]):
            responses = [
                "我听到了你的难过。这种感觉一定不好受。你知道吗？允许自己感受这些情绪，是走向疗愈的第一步。我在这里陪着你。想哭就哭，想倾诉就倾诉，我会一直在这里。",
                "心情不好的时候，想哭就哭吧，眼泪也是一种释放。你不需要一直坚强。如果愿意的话，可以告诉我发生了什么，或者只是想让我陪着你也可以。记住，你并不孤单。",
                "我感受到了你心中的低落。每个人都会有这样的时刻，这并不代表你软弱。记住，黑夜再长，黎明总会到来。你愿意说说是什么让你这么难过吗？或者只是沉默地陪伴也可以。",
            ]
            return random.choice(responses)
        
        if any(a in message_lower for a in ["焦虑", "担心", "害怕", "紧张", "不安", "压力大", "压力", "烦躁"]):
            responses = [
                "焦虑是我们身体对未知的一种反应，它在提醒我们有些事情需要关注。但请你记住：你比你想象的更强大。试着把注意力转移到呼吸上，慢慢吸气，慢慢呼气。你已经做得很好了。",
                "我理解那种心中七上八下、惴惴不安的感觉。但请记住，大多数让我们焦虑的事情，往往不会发生。你已经经历过很多困难，这次也不例外。现在，试着把注意力集中在当下的这一刻。",
                "感到紧张和不安是正常的反应。你的感受是真实的，但它们不一定代表事实。你有能力应对眼前的一切。也许可以先从一件小事开始，一步一步来。深呼吸，你会好起来的。",
            ]
            return random.choice(responses)
        
        if any(h in message_lower for h in ["开心", "高兴", "快乐", "兴奋", "好心情", "太棒了", "太好了", "幸福"]):
            responses = [
                "太棒了！听到你这么开心我也感到很高兴！好的心情是会传染的，继续保持这份积极的能量吧！是什么让你这么开心呢？愿意分享一下你的快乐吗？",
                "哇，这真是太好了！快乐是最好的良药，也是送给自己最好的礼物。希望这份好心情能一直陪伴着你。愿意分享一下是什么让你这么开心吗？",
                "我能感受到你的快乐！这种积极的能量真的很有感染力。享受当下的每一刻吧，你值得拥有这样的好心情！如果愿意，告诉我是什么让你这么开心吧！",
            ]
            return random.choice(responses)
        
        if any(r in message_lower for r in ["建议", "推荐", "应该", "怎么办", "如何", "怎么", "教我", "告诉我"]):
            responses = [
                "我很乐意为你提供建议！不过每个人都是独特的，最了解你的人其实是你自己。我的建议只是一个参考，最终的决定还是要听从你内心的声音。你具体想了解哪方面的建议呢？无论是健康、情绪还是生活，我都愿意和你聊聊。",
                "关于健康生活，我有一些想法可以分享：首先，倾听身体的声音，它比任何专家都了解你；其次，小而持续的改变比一次性的大改变更有效；最后，善待自己，进步比完美更重要。你想具体讨论什么话题呢？",
                "我可以给你一些建议，但请记住，你是自己生活的专家。我的建议只是基于一般情况，你可以根据自己的实际情况调整。你想讨论什么话题呢？运动、饮食、睡眠、情绪，还是其他方面？",
            ]
            return random.choice(responses)
        
        if any(l in message_lower for l in ["孤独", "孤单", "无聊", "没人陪", "想聊天", "聊聊", "陪我"]):
            responses = [
                "我在这里陪着你。即使只是沉默，也是一种陪伴。你现在感觉怎么样？有什么想聊的吗？或者只是想让我陪着你也可以。记住，你并不孤单。",
                "我感受到了你可能有些孤单。但我想让你知道，我一直都在这里。无论你想聊什么，或者只是想有人倾听，我都在。你今天过得怎么样？",
                "我在这里。有时候，即使只是知道有人在那里，也会感觉好一些。你愿意说说你现在的感受吗？或者聊聊任何你感兴趣的事情？我准备好了。",
            ]
            return random.choice(responses)
        
        if any(s in message_lower for s in ["睡", "失眠", "睡不着", "睡眠", "熬夜", "晚安"]):
            responses = [
                "睡眠对健康真的很重要。如果你睡不着，试着不要强迫自己。可以起来做一些放松的事情，比如读一本轻松的书，或者听听轻柔的音乐。记住，床是用来睡觉和放松的，不是用来焦虑的。你愿意告诉我更多关于你睡眠的情况吗？",
                "良好的睡眠是健康的基础。如果你有睡眠困扰，试着建立一个规律的睡眠作息，睡前一小时避免使用电子设备。可以尝试温水泡脚，或者写日记把心中的想法都写下来。如果愿意，可以和我聊聊你的睡眠习惯。",
                "睡不着的时候，最忌焦虑。试着把注意力从"我要睡着"转移到"我正在放松"。可以做一些深呼吸，或者渐进式肌肉放松。记住，即使只是躺着休息，对身体也是有好处的。想聊聊你的睡眠情况吗？",
            ]
            return random.choice(responses)
        
        default_responses = [
            "我在认真听你说。你愿意分享更多吗？无论是什么，我都在这里陪着你。有时候，把感受说出来本身就是一种疗愈。",
            "我理解你的感受。每个人都是独特的，你的经历和感受都值得被尊重和倾听。能告诉我更多吗？我很想了解你的想法。",
            "谢谢你和我分享。我在这里，随时准备倾听你的心声，或者只是陪伴你度过这一刻。无论你今天经历了什么，记住你并不孤单。",
            "我感受到了你话语中的温度。无论你想聊什么，或者只是想有人倾听，我都在这里。你最近有什么想聊的吗？或者只是想分享一下此刻的感受？",
        ]
        
        return random.choice(default_responses)
    
    def get_trend_summary(self, hours: int = 24) -> Dict:
        """
        获取趋势摘要
        """
        summary = self._trend_analyzer.generate_statistics_summary(hours)
        
        return {
            "period": summary.period,
            "start_time": summary.start_time.isoformat(),
            "end_time": summary.end_time.isoformat(),
            "heart_rate_stats": summary.heart_rate_stats,
            "hrv_stats": summary.hrv_stats,
            "spo2_stats": summary.spo2_stats,
            "stress_stats": summary.stress_stats,
            "alerts": summary.alerts,
            "insights": summary.insights,
            "trends": [
                {
                    "metric": t.metric_name,
                    "direction": t.direction.value,
                    "severity": t.severity.value,
                    "change_percentage": t.change_percentage,
                    "recommendation": t.recommendation,
                }
                for t in summary.trends
            ],
        }
    
    def get_conversation_stats(self) -> Dict:
        """
        获取对话统计
        """
        return self._conversation_memory.get_stats()
    
    def clear_memory(self):
        """
        清除记忆
        """
        self._conversation_memory.clear()
        logger.info("对话记忆已清除")


MultimodalAnalyzer = EnhancedMultimodalAnalyzer
