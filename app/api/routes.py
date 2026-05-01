import cv2
import numpy as np
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, Dict, List, Any
from datetime import datetime
from loguru import logger
import io

from app.companion import DigitalCompanion
from app.wearable import ActivityLevel, SleepStage


router = APIRouter()

companion_instance: Optional[DigitalCompanion] = None


def get_companion():
    global companion_instance
    if companion_instance is None:
        companion_instance = DigitalCompanion()
    return companion_instance


class UserProfile(BaseModel):
    name: Optional[str] = ""
    age: Optional[int] = 30
    weight_kg: Optional[float] = 70.0
    height_cm: Optional[float] = 175.0
    gender: Optional[str] = "male"
    base_fitness_level: Optional[str] = "moderate"


class ChatMessage(BaseModel):
    message: str
    image_available: bool = False


class ActivityUpdate(BaseModel):
    activity_level: str


class SleepUpdate(BaseModel):
    sleep_stage: Optional[str] = None


class APIResponse(BaseModel):
    success: bool
    message: str
    data: Optional[Dict[str, Any]] = None
    timestamp: datetime = datetime.now()


@router.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "智能健康管理系统",
        "timestamp": datetime.now().isoformat()
    }


@router.post("/companion/initialize")
async def initialize_companion(profile: UserProfile):
    try:
        user_profile = {
            "name": profile.name,
            "age": profile.age,
            "weight_kg": profile.weight_kg,
            "height_cm": profile.height_cm,
            "gender": profile.gender,
            "base_fitness_level": profile.base_fitness_level,
        }
        
        global companion_instance
        companion_instance = DigitalCompanion(user_profile=user_profile)
        
        return {
            "success": True,
            "message": "数字伴侣初始化成功",
            "data": {
                "companion_name": "小安",
                "user_profile": user_profile
            }
        }
    except Exception as e:
        logger.error(f"初始化数字伴侣失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/companion/interact")
async def interact_with_companion(
    background_tasks: BackgroundTasks,
    image: Optional[UploadFile] = File(None),
    message: Optional[str] = Form(None),
    companion: DigitalCompanion = Depends(get_companion)
):
    try:
        np_image = None
        
        if image:
            contents = await image.read()
            nparr = np.frombuffer(contents, np.uint8)
            np_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            logger.info(f"接收到图像，尺寸: {np_image.shape if np_image is not None else 'None'}")
        
        response = companion.interact(image=np_image, user_input=message)
        
        result = {
            "success": True,
            "data": {
                "content": response.content,
                "tone": response.tone.value,
                "interaction_type": response.interaction_type.value,
                "context_summary": response.context_summary,
                "suggestions": response.suggestions,
                "emotional_response": response.emotional_response,
                "timestamp": response.timestamp.isoformat()
            }
        }
        
        return result
    except Exception as e:
        logger.error(f"交互失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/companion/chat")
async def chat_with_companion(
    chat_message: ChatMessage,
    companion: DigitalCompanion = Depends(get_companion)
):
    try:
        response = companion.interact(user_input=chat_message.message)
        
        return {
            "success": True,
            "data": {
                "response": response.content,
                "tone": response.tone.value,
                "interaction_type": response.interaction_type.value,
                "suggestions": response.suggestions,
            }
        }
    except Exception as e:
        logger.error(f"聊天失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/companion/analyze-image")
async def analyze_image(
    image: UploadFile = File(...),
    companion: DigitalCompanion = Depends(get_companion)
):
    try:
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        np_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if np_image is None:
            raise HTTPException(status_code=400, detail="无法解析图像")
        
        response = companion.interact(image=np_image)
        
        return {
            "success": True,
            "data": {
                "content": response.content,
                "tone": response.tone.value,
                "interaction_type": response.interaction_type.value,
                "context_summary": response.context_summary,
                "suggestions": response.suggestions,
                "emotional_response": response.emotional_response,
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"图像分析失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/companion/health-report")
async def get_health_report(companion: DigitalCompanion = Depends(get_companion)):
    try:
        report = companion.get_health_report()
        
        return {
            "success": True,
            "data": report
        }
    except Exception as e:
        logger.error(f"获取健康报告失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/companion/conversation-history")
async def get_conversation_history(companion: DigitalCompanion = Depends(get_companion)):
    try:
        summary = companion.get_conversation_summary()
        
        return {
            "success": True,
            "data": summary
        }
    except Exception as e:
        logger.error(f"获取对话历史失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/companion/update-activity")
async def update_activity(
    activity_update: ActivityUpdate,
    companion: DigitalCompanion = Depends(get_companion)
):
    try:
        activity_map = {
            "休息": ActivityLevel.RESTING,
            "轻度活动": ActivityLevel.LIGHT,
            "中度活动": ActivityLevel.MODERATE,
            "高强度活动": ActivityLevel.INTENSE,
        }
        
        activity = activity_map.get(activity_update.activity_level, ActivityLevel.RESTING)
        companion.set_activity_level(activity)
        
        return {
            "success": True,
            "message": f"活动级别已设置为: {activity.value}"
        }
    except Exception as e:
        logger.error(f"更新活动级别失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/companion/update-sleep")
async def update_sleep(
    sleep_update: SleepUpdate,
    companion: DigitalCompanion = Depends(get_companion)
):
    try:
        if sleep_update.sleep_stage is None:
            companion.set_sleep_stage(None)
            return {
                "success": True,
                "message": "已退出睡眠模式"
            }
        
        sleep_map = {
            "清醒": SleepStage.WAKE,
            "浅睡": SleepStage.LIGHT,
            "深睡": SleepStage.DEEP,
            "REM睡眠": SleepStage.REM,
        }
        
        stage = sleep_map.get(sleep_update.sleep_stage, SleepStage.LIGHT)
        companion.set_sleep_stage(stage)
        
        return {
            "success": True,
            "message": f"睡眠阶段已设置为: {stage.value}"
        }
    except Exception as e:
        logger.error(f"更新睡眠阶段失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/companion/update-profile")
async def update_profile(
    profile: UserProfile,
    companion: DigitalCompanion = Depends(get_companion)
):
    try:
        user_profile = {
            "name": profile.name,
            "age": profile.age,
            "weight_kg": profile.weight_kg,
            "height_cm": profile.height_cm,
            "gender": profile.gender,
            "base_fitness_level": profile.base_fitness_level,
        }
        
        companion.update_user_profile(user_profile)
        
        return {
            "success": True,
            "message": "用户配置已更新",
            "data": user_profile
        }
    except Exception as e:
        logger.error(f"更新用户配置失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/companion/reset-reminders")
async def reset_reminders(companion: DigitalCompanion = Depends(get_companion)):
    try:
        companion.reset_daily_reminders()
        
        return {
            "success": True,
            "message": "每日提醒已重置"
        }
    except Exception as e:
        logger.error(f"重置提醒失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/vision/pose/activities")
async def get_available_activities():
    return {
        "success": True,
        "data": {
            "activities": [
                "站立", "行走", "跑步", "坐姿", "弯腰", "俯卧撑", "深蹲", "未知"
            ]
        }
    }


@router.get("/vision/food/database")
async def get_food_database():
    from app.vision import FoodRecognizer
    
    food_items = list(FoodRecognizer.FOOD_DATABASE.keys())
    
    return {
        "success": True,
        "data": {
            "total_foods": len(food_items),
            "foods": food_items
        }
    }


@router.get("/wearable/activity-levels")
async def get_activity_levels():
    return {
        "success": True,
        "data": {
            "levels": [
                {"name": "休息", "description": "静止状态"},
                {"name": "轻度活动", "description": "日常活动如走路"},
                {"name": "中度活动", "description": "中等强度运动"},
                {"name": "高强度活动", "description": "剧烈运动"},
            ]
        }
    }


@router.get("/wearable/sleep-stages")
async def get_sleep_stages():
    return {
        "success": True,
        "data": {
            "stages": [
                {"name": "清醒", "description": "完全清醒状态"},
                {"name": "浅睡", "description": "轻度睡眠阶段"},
                {"name": "深睡", "description": "深度睡眠阶段"},
                {"name": "REM睡眠", "description": "快速眼动睡眠"},
            ]
        }
    }


@router.get("/emotion/types")
async def get_emotion_types():
    return {
        "success": True,
        "data": {
            "emotions": [
                "快乐", "悲伤", "愤怒", "惊讶", "恐惧", "厌恶",
                "平静", "疲惫", "焦虑", "兴奋", "放松"
            ]
        }
    }
