from pydantic_settings import BaseSettings
from typing import Optional
from functools import lru_cache


class Settings(BaseSettings):
    PROJECT_NAME: str = "智能健康管理系统"
    VERSION: str = "1.0.0"
    DESCRIPTION: str = "融合计算机视觉与生成式AI的个性化健康管理系统"
    
    API_PREFIX: str = "/api/v1"
    DEBUG: bool = True
    
    DATABASE_URL: str = "sqlite+aiosqlite:///./health_management.db"
    
    MEDIAPIPE_MIN_DETECTION_CONFIDENCE: float = 0.5
    MEDIAPIPE_MIN_TRACKING_CONFIDENCE: float = 0.5
    
    YOLO_MODEL_PATH: str = "yolov8n.pt"
    YOLO_CONFIDENCE_THRESHOLD: float = 0.25
    
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4"
    
    EMOTION_MODEL_PATH: Optional[str] = None
    
    WEARABLE_SIMULATION: bool = True
    
    MAX_IMAGE_SIZE: int = 10 * 1024 * 1024
    ALLOWED_IMAGE_TYPES: list = ["image/jpeg", "image/png", "image/webp"]
    
    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
