"""
增强的配置管理系统 - 提供完整的配置选项和类型安全
"""

from pydantic_settings import BaseSettings
from typing import Optional, List, Dict, Any
from functools import lru_cache
from datetime import timedelta
from enum import Enum
from loguru import logger


class LogLevel(str, Enum):
    TRACE = "TRACE"
    DEBUG = "DEBUG"
    INFO = "INFO"
    SUCCESS = "SUCCESS"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class SimulationMode(str, Enum):
    FULL = "full"
    PARTIAL = "partial"
    NONE = "none"


class Settings(BaseSettings):
    PROJECT_NAME: str = "智能健康管理系统"
    VERSION: str = "2.0.0"
    DESCRIPTION: str = "融合计算机视觉与生成式AI的个性化健康管理系统"
    ENVIRONMENT: str = "development"
    
    API_PREFIX: str = "/api/v1"
    DEBUG: bool = True
    
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    DATABASE_URL: str = "sqlite+aiosqlite:///./health_management.db"
    
    MEDIAPIPE_MIN_DETECTION_CONFIDENCE: float = 0.5
    MEDIAPIPE_MIN_TRACKING_CONFIDENCE: float = 0.5
    MEDIAPIPE_MAX_NUM_FACES: int = 1
    
    YOLO_MODEL_PATH: str = "yolov8n.pt"
    YOLO_CONFIDENCE_THRESHOLD: float = 0.25
    YOLO_IOU_THRESHOLD: float = 0.45
    
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4o-mini"
    OPENAI_BASE_URL: Optional[str] = None
    OPENAI_MAX_RETRIES: int = 3
    OPENAI_RETRY_DELAY: float = 1.0
    OPENAI_RETRY_BACKOFF_FACTOR: float = 2.0
    OPENAI_TIMEOUT: float = 30.0
    OPENAI_MAX_TOKENS: int = 4096
    OPENAI_TEMPERATURE: float = 0.7
    
    MAX_CONVERSATION_HISTORY: int = 50
    MAX_CONTEXT_SIZE: int = 10
    
    EMOTION_MODEL_PATH: Optional[str] = None
    EMOTION_HISTORY_SIZE: int = 100
    
    WEARABLE_SIMULATION: bool = True
    WEARABLE_HISTORY_SIZE: int = 1000
    
    SIMULATION_MODE: SimulationMode = SimulationMode.FULL
    SIMULATE_POSE: bool = True
    SIMULATE_FOOD: bool = True
    SIMULATE_EMOTION: bool = True
    SIMULATE_WEARABLE: bool = True
    
    MAX_IMAGE_SIZE: int = 10 * 1024 * 1024
    ALLOWED_IMAGE_TYPES: List[str] = ["image/jpeg", "image/png", "image/webp"]
    MAX_IMAGE_WIDTH: int = 1920
    MAX_IMAGE_HEIGHT: int = 1080
    
    LOG_LEVEL: LogLevel = LogLevel.INFO
    LOG_FORMAT: str = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    LOG_FILE: Optional[str] = None
    LOG_ROTATION: str = "10 MB"
    LOG_RETENTION: str = "7 days"
    
    COMPANION_NAME: str = "小安"
    COMPANION_PERSONA_TRAITS: List[str] = ["温暖", "同理心", "积极", "耐心", "乐观"]
    
    TREND_WINDOW_HOURS: int = 24
    TREND_WARNING_THRESHOLD: float = 0.3
    TREND_CRITICAL_THRESHOLD: float = 0.5
    
    DEFAULT_USER_AGE: int = 30
    DEFAULT_USER_WEIGHT_KG: float = 70.0
    DEFAULT_USER_HEIGHT_CM: float = 175.0
    DEFAULT_USER_GENDER: str = "male"
    DEFAULT_FITNESS_LEVEL: str = "moderate"
    
    REMINDER_INTERVAL_MINUTES: int = 30
    WATER_REMINDER_INTERVAL_HOURS: int = 2
    EXERCISE_REMINDER_INTERVAL_MINUTES: int = 60
    SLEEP_REMINDER_HOUR: int = 22
    
    HEALTH_CHECK_INTERVAL_MINUTES: int = 60
    
    class Config:
        env_file = ".env"
        case_sensitive = True
        extra = "ignore"
    
    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT.lower() == "production"
    
    @property
    def is_staging(self) -> bool:
        return self.ENVIRONMENT.lower() == "staging"
    
    @property
    def is_development(self) -> bool:
        return self.ENVIRONMENT.lower() == "development"
    
    def get_openai_kwargs(self) -> Dict[str, Any]:
        kwargs = {
            "model": self.OPENAI_MODEL,
            "max_tokens": self.OPENAI_MAX_TOKENS,
            "temperature": self.OPENAI_TEMPERATURE,
            "timeout": self.OPENAI_TIMEOUT,
        }
        if self.OPENAI_BASE_URL:
            kwargs["base_url"] = self.OPENAI_BASE_URL
        return kwargs
    
    def validate(self) -> bool:
        if self.OPENAI_API_KEY and not self.is_production:
            logger.warning("OpenAI API key configured in non-production environment")
        if self.DEBUG and self.is_production:
            logger.warning("Debug mode enabled in production environment")
        return True


@lru_cache()
def get_settings() -> Settings:
    settings = Settings()
    settings.validate()
    return settings


settings = get_settings()


def configure_logging():
    from loguru import logger
    import sys
    
    logger.remove()
    
    log_format = settings.LOG_FORMAT
    log_level = settings.LOG_LEVEL.value
    
    logger.add(
        sys.stderr,
        format=log_format,
        level=log_level,
        colorize=True,
    )
    
    if settings.LOG_FILE:
        logger.add(
            settings.LOG_FILE,
            format=log_format,
            level=log_level,
            rotation=settings.LOG_ROTATION,
            retention=settings.LOG_RETENTION,
            compression="zip",
        )
    
    logger.info(f"日志系统已配置 - 级别: {log_level}")


configure_logging()
