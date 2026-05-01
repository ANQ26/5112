"""
Pydantic数据模型 - 提供强类型校验和空值保护
"""

from pydantic import BaseModel, Field, validator, root_validator
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum
import numpy as np


class ActivityLevel(str, Enum):
    RESTING = "休息"
    LIGHT = "轻度活动"
    MODERATE = "中度活动"
    INTENSE = "高强度活动"


class SleepStage(str, Enum):
    WAKE = "清醒"
    LIGHT = "浅睡"
    DEEP = "深睡"
    REM = "REM睡眠"


class EmotionType(str, Enum):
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


class HealthPriority(str, Enum):
    CRITICAL = "紧急"
    HIGH = "高优先级"
    MEDIUM = "中优先级"
    LOW = "低优先级"
    POSITIVE = "积极反馈"


class InteractionType(str, Enum):
    GREETING = "问候"
    HEALTH_CHECK = "健康检查"
    EMOTIONAL_SUPPORT = "情感支持"
    MOTIVATION = "鼓励"
    REMINDER = "提醒"
    CONCERN = "关心"
    CELEBRATION = "庆祝"
    LISTENING = "倾听"


class VoiceTone(str, Enum):
    WARM = "温暖"
    ENERGETIC = "活力"
    CALM = "平静"
    GENTLE = "温柔"
    SERIOUS = "严肃"
    PLAYFUL = "活泼"


class PhysiologicalAlert(str, Enum):
    NORMAL = "正常"
    ELEVATED_HEART_RATE = "心率偏高"
    LOW_HEART_RATE = "心率偏低"
    LOW_SPO2 = "血氧偏低"
    HIGH_STRESS = "压力偏高"
    FATIGUE = "疲劳迹象"
    IRREGULAR_HRV = "心率变异性异常"


class TrendDirection(str, Enum):
    UP = "上升"
    DOWN = "下降"
    STABLE = "稳定"
    FLUCTUATING = "波动"


class TrendSeverity(str, Enum):
    CRITICAL = "严重"
    WARNING = "警告"
    NOTICE = "注意"
    NORMAL = "正常"


class UserProfile(BaseModel):
    name: Optional[str] = Field(default="", description="用户姓名")
    age: Optional[int] = Field(default=30, ge=0, le=120, description="年龄")
    weight_kg: Optional[float] = Field(default=70.0, ge=20, le=300, description="体重(kg)")
    height_cm: Optional[float] = Field(default=175.0, ge=50, le=250, description="身高(cm)")
    gender: Optional[str] = Field(default="male", description="性别")
    base_fitness_level: Optional[str] = Field(default="moderate", description="基础健康水平")
    health_goals: List[str] = Field(default_factory=list, description="健康目标")
    preferences: Dict[str, Any] = Field(default_factory=dict, description="个人偏好")
    
    class Config:
        schema_extra = {
            "example": {
                "name": "小明",
                "age": 28,
                "weight_kg": 68.5,
                "height_cm": 172.0,
                "gender": "male",
                "base_fitness_level": "moderate",
                "health_goals": ["减重", "增肌"],
                "preferences": {"喜欢的运动": ["跑步", "游泳"]}
            }
        }
    
    @validator('base_fitness_level')
    def validate_fitness_level(cls, v):
        valid_levels = ['low', 'moderate', 'high']
        if v not in valid_levels:
            raise ValueError(f'健康水平必须是以下之一: {valid_levels}')
        return v
    
    @validator('gender')
    def validate_gender(cls, v):
        valid_genders = ['male', 'female', 'other']
        if v not in valid_genders:
            raise ValueError(f'性别必须是以下之一: {valid_genders}')
        return v


class PoseLandmark(BaseModel):
    x: float = Field(..., ge=0.0, le=1.0, description="X坐标(归一化)")
    y: float = Field(..., ge=0.0, le=1.0, description="Y坐标(归一化)")
    z: float = Field(..., description="Z坐标(相对深度)")
    visibility: float = Field(..., ge=0.0, le=1.0, description="可见度")
    
    class Config:
        schema_extra = {
            "example": {"x": 0.5, "y": 0.5, "z": 0.0, "visibility": 0.9}
        }


class PoseAnalysisResult(BaseModel):
    landmarks: List[PoseLandmark] = Field(default_factory=list, description="姿态关键点")
    posture_score: float = Field(default=0.5, ge=0.0, le=1.0, description="姿态评分")
    activity_type: str = Field(default="未知", description="活动类型")
    activity_confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="活动置信度")
    calories_burned_estimate: float = Field(default=0.0, ge=0.0, description="估算卡路里消耗")
    duration_seconds: float = Field(default=0.0, ge=0.0, description="活动时长(秒)")
    
    class Config:
        schema_extra = {
            "example": {
                "landmarks": [],
                "posture_score": 0.85,
                "activity_type": "行走",
                "activity_confidence": 0.9,
                "calories_burned_estimate": 50.5,
                "duration_seconds": 600.0
            }
        }


class FoodItem(BaseModel):
    name: str = Field(default="未知食物", description="食物名称")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="识别置信度")
    bbox: List[float] = Field(default_factory=list, description="边界框坐标")
    calories_estimate: float = Field(default=0.0, ge=0.0, description="估算热量(kcal)")
    protein_estimate: float = Field(default=0.0, ge=0.0, description="估算蛋白质(g)")
    carbs_estimate: float = Field(default=0.0, ge=0.0, description="估算碳水化合物(g)")
    fat_estimate: float = Field(default=0.0, ge=0.0, description="估算脂肪(g)")
    
    class Config:
        schema_extra = {
            "example": {
                "name": "苹果",
                "confidence": 0.92,
                "bbox": [0.1, 0.1, 0.3, 0.3],
                "calories_estimate": 52.0,
                "protein_estimate": 0.3,
                "carbs_estimate": 14.0,
                "fat_estimate": 0.2
            }
        }


class FoodAnalysisResult(BaseModel):
    food_items: List[FoodItem] = Field(default_factory=list, description="检测到的食物列表")
    total_calories: float = Field(default=0.0, ge=0.0, description="总热量(kcal)")
    total_protein: float = Field(default=0.0, ge=0.0, description="总蛋白质(g)")
    total_carbs: float = Field(default=0.0, ge=0.0, description="总碳水化合物(g)")
    total_fat: float = Field(default=0.0, ge=0.0, description="总脂肪(g)")
    meal_type: str = Field(default="未知", description="餐次类型")
    health_score: float = Field(default=0.5, ge=0.0, le=1.0, description="健康评分")
    
    class Config:
        schema_extra = {
            "example": {
                "food_items": [],
                "total_calories": 450.0,
                "total_protein": 25.0,
                "total_carbs": 50.0,
                "total_fat": 15.0,
                "meal_type": "正餐",
                "health_score": 0.75
            }
        }


class WearableData(BaseModel):
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")
    heart_rate: int = Field(default=72, ge=30, le=220, description="心率(bpm)")
    heart_rate_variability: float = Field(default=50.0, ge=10.0, le=200.0, description="心率变异性(ms)")
    blood_oxygen_saturation: float = Field(default=98.0, ge=70.0, le=100.0, description="血氧饱和度(%)")
    systolic_blood_pressure: Optional[int] = Field(default=None, ge=70, le=250, description="收缩压")
    diastolic_blood_pressure: Optional[int] = Field(default=None, ge=40, le=150, description="舒张压")
    steps: int = Field(default=0, ge=0, description="步数")
    calories_burned: float = Field(default=0.0, ge=0.0, description="消耗卡路里(kcal)")
    distance_km: float = Field(default=0.0, ge=0.0, description="距离(km)")
    active_minutes: int = Field(default=0, ge=0, description="活动分钟数")
    skin_temperature: float = Field(default=32.0, ge=25.0, le=42.0, description="皮肤温度(°C)")
    stress_level: int = Field(default=40, ge=0, le=100, description="压力水平")
    activity_level: ActivityLevel = Field(default=ActivityLevel.RESTING, description="活动级别")
    sleep_stage: Optional[SleepStage] = Field(default=None, description="睡眠阶段")
    accelerometer_data: List[float] = Field(default_factory=list, description="加速度计数据")
    gyroscope_data: List[float] = Field(default_factory=list, description="陀螺仪数据")
    
    class Config:
        schema_extra = {
            "example": {
                "timestamp": "2024-01-15T10:30:00",
                "heart_rate": 72,
                "heart_rate_variability": 55.0,
                "blood_oxygen_saturation": 98.0,
                "systolic_blood_pressure": 120,
                "diastolic_blood_pressure": 80,
                "steps": 100,
                "calories_burned": 5.0,
                "distance_km": 0.1,
                "active_minutes": 1,
                "skin_temperature": 32.2,
                "stress_level": 35,
                "activity_level": "轻度活动",
                "sleep_stage": None,
                "accelerometer_data": [0.1, 1.0, 0.05],
                "gyroscope_data": [0.0, 0.0, 0.0]
            }
        }
    
    @root_validator
    def validate_blood_pressure(cls, values):
        sys = values.get('systolic_blood_pressure')
        dia = values.get('diastolic_blood_pressure')
        if sys and dia and sys <= dia:
            raise ValueError('收缩压必须大于舒张压')
        return values


class HealthMetrics(BaseModel):
    average_heart_rate: float = Field(default=72.0, ge=30.0, le=220.0, description="平均心率")
    resting_heart_rate: int = Field(default=65, ge=30, le=100, description="静息心率")
    heart_rate_variability_avg: float = Field(default=50.0, ge=10.0, le=200.0, description="平均HRV")
    average_blood_oxygen: float = Field(default=98.0, ge=70.0, le=100.0, description="平均血氧")
    total_steps: int = Field(default=0, ge=0, description="总步数")
    total_calories: float = Field(default=0.0, ge=0.0, description="总消耗卡路里")
    total_distance: float = Field(default=0.0, ge=0.0, description="总距离")
    total_active_minutes: int = Field(default=0, ge=0, description="总活动分钟")
    average_skin_temp: float = Field(default=32.0, ge=25.0, le=42.0, description="平均皮肤温度")
    average_stress_level: float = Field(default=40.0, ge=0.0, le=100.0, description="平均压力水平")
    sleep_summary: Optional[Dict[str, Any]] = Field(default=None, description="睡眠摘要")
    activity_breakdown: Dict[str, int] = Field(default_factory=dict, description="活动统计")
    health_score: float = Field(default=0.5, ge=0.0, le=1.0, description="健康评分")


class EmotionState(BaseModel):
    emotion_type: EmotionType = Field(default=EmotionType.NEUTRAL, description="情绪类型")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="置信度")
    intensity: float = Field(default=0.5, ge=0.0, le=1.0, description="强度")
    facial_features: Dict[str, float] = Field(default_factory=dict, description="面部特征")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")


class PhysiologicalState(BaseModel):
    heart_rate_status: str = Field(default="正常", description="心率状态")
    hrv_status: str = Field(default="正常", description="HRV状态")
    spo2_status: str = Field(default="正常", description="血氧状态")
    stress_level: int = Field(default=40, ge=0, le=100, description="压力水平")
    fatigue_score: float = Field(default=0.0, ge=0.0, le=1.0, description="疲劳评分")
    recovery_score: float = Field(default=0.5, ge=0.0, le=1.0, description="恢复评分")
    alerts: List[PhysiologicalAlert] = Field(default_factory=list, description="警示信号")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")


class EmotionalAnalysisResult(BaseModel):
    primary_emotion: EmotionState = Field(..., description="主要情绪")
    secondary_emotions: List[EmotionState] = Field(default_factory=list, description="次要情绪")
    physiological_state: PhysiologicalState = Field(..., description="生理状态")
    overall_mood_score: float = Field(default=0.5, ge=0.0, le=1.0, description="整体情绪评分")
    emotion_trend: str = Field(default="稳定", description="情绪趋势")
    recommendations: List[str] = Field(default_factory=list, description="建议")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")


class HealthContext(BaseModel):
    pose_data: Optional[Dict[str, Any]] = Field(default=None, description="姿态数据")
    food_data: Optional[Dict[str, Any]] = Field(default=None, description="饮食数据")
    wearable_data: Optional[Dict[str, Any]] = Field(default=None, description="可穿戴数据")
    emotion_data: Optional[Dict[str, Any]] = Field(default=None, description="情绪数据")
    user_profile: UserProfile = Field(default_factory=UserProfile, description="用户画像")
    historical_data: List[Dict[str, Any]] = Field(default_factory=list, description="历史数据")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")


class RecommendationItem(BaseModel):
    title: str = Field(default="", description="建议标题")
    content: str = Field(default="", description="建议内容")
    priority: str = Field(default="中", description="优先级")
    category: str = Field(default="通用", description="分类")
    
    class Config:
        schema_extra = {
            "example": {
                "title": "压力管理建议",
                "content": "建议进行深呼吸练习",
                "priority": "高",
                "category": "心理健康"
            }
        }


class ActionItem(BaseModel):
    action: str = Field(default="", description="行动内容")
    deadline: str = Field(default="近期", description="截止时间")
    urgency: int = Field(default=2, ge=1, le=3, description="紧急程度(1-3)")
    category: str = Field(default="通用", description="分类")


class AnalysisResult(BaseModel):
    summary: str = Field(default="", description="分析摘要")
    detailed_analysis: Dict[str, Any] = Field(default_factory=dict, description="详细分析")
    health_priority: HealthPriority = Field(default=HealthPriority.LOW, description="健康优先级")
    recommendations: List[RecommendationItem] = Field(default_factory=list, description="建议列表")
    risk_factors: List[str] = Field(default_factory=list, description="风险因素")
    positive_indicators: List[str] = Field(default_factory=list, description="积极指标")
    emotional_state: str = Field(default="", description="情绪状态")
    action_items: List[ActionItem] = Field(default_factory=list, description="行动事项")
    follow_up_suggestions: List[str] = Field(default_factory=list, description="后续建议")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")


class CompanionMessage(BaseModel):
    content: str = Field(default="", description="消息内容")
    tone: VoiceTone = Field(default=VoiceTone.WARM, description="语气")
    interaction_type: InteractionType = Field(default=InteractionType.LISTENING, description="交互类型")
    context_summary: Optional[str] = Field(default=None, description="上下文摘要")
    suggestions: List[str] = Field(default_factory=list, description="建议")
    emotional_response: Optional[str] = Field(default=None, description="情感回应")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")


class TrendDataPoint(BaseModel):
    timestamp: datetime = Field(..., description="时间戳")
    value: float = Field(..., description="数值")
    label: str = Field(default="", description="标签")


class TrendAnalysis(BaseModel):
    metric_name: str = Field(..., description="指标名称")
    direction: TrendDirection = Field(default=TrendDirection.STABLE, description="趋势方向")
    severity: TrendSeverity = Field(default=TrendSeverity.NORMAL, description="严重程度")
    change_percentage: float = Field(default=0.0, description="变化百分比")
    change_absolute: float = Field(default=0.0, description="绝对变化值")
    data_points: List[TrendDataPoint] = Field(default_factory=list, description="数据点")
    threshold_value: Optional[float] = Field(default=None, description="阈值")
    recommendation: str = Field(default="", description="建议")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")


class StatisticsSummary(BaseModel):
    period: str = Field(default="24小时", description="统计周期")
    start_time: datetime = Field(..., description="开始时间")
    end_time: datetime = Field(..., description="结束时间")
    
    heart_rate_stats: Dict[str, float] = Field(default_factory=dict, description="心率统计")
    hrv_stats: Dict[str, float] = Field(default_factory=dict, description="HRV统计")
    spo2_stats: Dict[str, float] = Field(default_factory=dict, description="血氧统计")
    stress_stats: Dict[str, float] = Field(default_factory=dict, description="压力统计")
    steps_stats: Dict[str, Any] = Field(default_factory=dict, description="步数统计")
    activity_distribution: Dict[str, int] = Field(default_factory=dict, description="活动分布")
    emotion_distribution: Dict[str, int] = Field(default_factory=dict, description="情绪分布")
    
    trends: List[TrendAnalysis] = Field(default_factory=list, description="趋势分析")
    alerts: List[str] = Field(default_factory=list, description="警告")
    insights: List[str] = Field(default_factory=list, description="洞察")


class APIResponse(BaseModel):
    success: bool = Field(default=True, description="是否成功")
    message: str = Field(default="", description="消息")
    data: Optional[Dict[str, Any]] = Field(default=None, description="数据")
    error: Optional[str] = Field(default=None, description="错误信息")
    timestamp: datetime = Field(default_factory=datetime.now, description="时间戳")
    
    class Config:
        schema_extra = {
            "example": {
                "success": True,
                "message": "操作成功",
                "data": {"result": "test"},
                "error": None,
                "timestamp": "2024-01-15T10:30:00"
            }
        }


def safe_get(data: Optional[Dict], key: str, default: Any = None) -> Any:
    """
    安全获取字典值的工具函数
    
    Args:
        data: 字典数据，可能为None
        key: 键名
        default: 默认值
    
    Returns:
        对应的值或默认值
    """
    if data is None:
        return default
    return data.get(key, default)


def validate_dict_keys(data: Dict, required_keys: List[str]) -> bool:
    """
    验证字典是否包含所有必需的键
    
    Args:
        data: 字典数据
        required_keys: 必需的键列表
    
    Returns:
        是否所有键都存在
    """
    if not data:
        return False
    return all(key in data for key in required_keys)


def sanitize_numeric(value: Any, min_val: float = -float('inf'), 
                       max_val: float = float('inf'), default: float = 0.0) -> float:
    """
    清理数值数据，确保在有效范围内
    
    Args:
        value: 输入值
        min_val: 最小值
        max_val: 最大值
        default: 默认值
    
    Returns:
        清理后的数值
    """
    try:
        num = float(value)
        if np.isnan(num) or np.isinf(num):
            return default
        return max(min_val, min(max_val, num))
    except (TypeError, ValueError):
        return default


def sanitize_string(value: Any, default: str = "", max_length: int = 1000) -> str:
    """
    清理字符串数据
    
    Args:
        value: 输入值
        default: 默认值
        max_length: 最大长度
    
    Returns:
        清理后的字符串
    """
    try:
        if value is None:
            return default
        s = str(value).strip()
        return s[:max_length]
    except (TypeError, ValueError):
        return default


def safe_list_access(lst: List, index: int, default: Any = None) -> Any:
    """
    安全访问列表元素
    
    Args:
        lst: 列表
        index: 索引
        default: 默认值
    
    Returns:
        列表元素或默认值
    """
    if not lst:
        return default
    try:
        return lst[index]
    except (IndexError, TypeError):
        return default
