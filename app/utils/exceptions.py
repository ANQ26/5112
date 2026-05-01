"""
异常处理和重试机制工具 - 提供健壮的异常捕获和重试功能
"""

import time
import json
import re
from typing import TypeVar, Callable, Any, Optional, List, Tuple, Dict, Type
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from loguru import logger
from functools import wraps


T = TypeVar('T')


class RetryStrategy(str, Enum):
    EXPONENTIAL = "exponential"
    FIXED = "fixed"
    LINEAR = "linear"


@dataclass
class RetryConfig:
    max_retries: int = 3
    initial_delay: float = 1.0
    backoff_factor: float = 2.0
    max_delay: float = 60.0
    strategy: RetryStrategy = RetryStrategy.EXPONENTIAL
    jitter: bool = True
    retry_exceptions: Tuple[Type[Exception], ...] = (Exception,)
    
    def calculate_delay(self, attempt: int) -> float:
        import random
        
        if self.strategy == RetryStrategy.EXPONENTIAL:
            delay = self.initial_delay * (self.backoff_factor ** (attempt - 1))
        elif self.strategy == RetryStrategy.LINEAR:
            delay = self.initial_delay * attempt
        else:
            delay = self.initial_delay
        
        delay = min(delay, self.max_delay)
        
        if self.jitter:
            delay *= random.uniform(0.8, 1.2)
        
        return max(0, delay)


DEFAULT_RETRY_CONFIG = RetryConfig(
    max_retries=3,
    initial_delay=1.0,
    backoff_factor=2.0,
    max_delay=30.0,
)


def with_retry(
    config: Optional[RetryConfig] = None,
    before_retry: Optional[Callable[[int, Exception], None]] = None,
    on_success: Optional[Callable[[Any], None]] = None,
    on_failure: Optional[Callable[[Exception], None]] = None,
):
    """
    装饰器：添加重试机制
    
    Args:
        config: 重试配置
        before_retry: 重试前回调，参数为(尝试次数, 异常)
        on_success: 成功回调
        on_failure: 失败回调
    """
    if config is None:
        config = DEFAULT_RETRY_CONFIG
    
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception: Optional[Exception] = None
            
            for attempt in range(1, config.max_retries + 1):
                try:
                    result = func(*args, **kwargs)
                    if on_success:
                        on_success(result)
                    return result
                    
                except Exception as e:
                    last_exception = e
                    
                    if not isinstance(e, config.retry_exceptions):
                        logger.warning(f"异常类型 {type(e).__name__} 不在重试列表中，停止重试")
                        raise
                    
                    if attempt == config.max_retries:
                        logger.error(f"函数 {func.__name__} 在 {config.max_retries} 次尝试后失败: {e}")
                        if on_failure:
                            on_failure(e)
                        raise
                    
                    delay = config.calculate_delay(attempt)
                    
                    if before_retry:
                        before_retry(attempt, e)
                    
                    logger.warning(
                        f"函数 {func.__name__} 第 {attempt} 次尝试失败: {e}。"
                        f"将在 {delay:.2f} 秒后进行第 {attempt + 1} 次尝试..."
                    )
                    
                    time.sleep(delay)
            
            if last_exception:
                raise last_exception
            else:
                raise RuntimeError("重试逻辑异常")
        
        return wrapper
    return decorator


class JSONParseError(Exception):
    """JSON解析错误"""
    pass


def safe_json_parse(text: str, 
                     default: Optional[Dict[str, Any]] = None,
                     allow_partial: bool = True) -> Dict[str, Any]:
    """
    安全解析JSON，处理各种异常格式
    
    Args:
        text: 待解析的文本
        default: 解析失败时的默认值
        allow_partial: 是否允许部分解析
    
    Returns:
        解析后的字典
    """
    if not text or not text.strip():
        logger.warning("空文本无法解析JSON")
        return default or {}
    
    text = text.strip()
    
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    try:
        json_start = text.find('{')
        json_end = text.rfind('}') + 1
        
        if json_start >= 0 and json_end > json_start:
            json_str = text[json_start:json_end]
            try:
                result = json.loads(json_str)
                logger.info("从文本中提取出JSON")
                return result
            except json.JSONDecodeError:
                pass
    except Exception:
        pass
    
    if allow_partial:
        try:
            result = _parse_json_robust(text)
            if result:
                logger.info("使用稳健解析成功")
                return result
        except Exception:
            pass
    
    logger.warning(f"JSON解析失败: {text[:200]}...")
    return default or {}


def _parse_json_robust(text: str) -> Optional[Dict[str, Any]]:
    """
    稳健解析JSON，处理常见的格式问题
    """
    text = text.strip()
    
    text = re.sub(r'//.*?$', '', text, flags=re.MULTILINE)
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.DOTALL)
    
    text = text.replace("'", '"')
    
    text = re.sub(r'(?<!\\)\\(?![\"\\/bfnrtu])', '', text)
    
    try:
        import ast
        result = ast.literal_eval(text)
        if isinstance(result, dict):
            return result
    except Exception:
        pass
    
    patterns = [
        r'"(\w+)"\s*:\s*"([^"]*)"',
        r'"(\w+)"\s*:\s*(\d+\.?\d*)',
        r'"(\w+)"\s*:\s*(true|false|null)',
        r'"(\w+)"\s*:\s*\[([^\]]*)\]',
    ]
    
    result = {}
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            key = match.group(1)
            value = match.group(2)
            
            if value in ('true', 'True'):
                result[key] = True
            elif value in ('false', 'False'):
                result[key] = False
            elif value in ('null', 'None'):
                result[key] = None
            elif re.match(r'^\d+\.\d+$', value):
                result[key] = float(value)
            elif re.match(r'^\d+$', value):
                result[key] = int(value)
            else:
                result[key] = value
    
    return result if result else None


def safe_get(data: Optional[Dict], 
             key: str, 
             default: Optional[Any] = None,
             type_cast: Optional[Type[T]] = None) -> Optional[T]:
    """
    安全获取字典值，支持类型转换和嵌套路径
    
    Args:
        data: 字典数据
        key: 键名，支持点分隔的嵌套路径
        default: 默认值
        type_cast: 类型转换函数
    
    Returns:
        获取到的值或默认值
    """
    if data is None:
        return default
    
    if '.' in key:
        parts = key.split('.')
        current = data
        for part in parts:
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return default
        value = current
    else:
        value = data.get(key, default)
    
    if value is None:
        return default
    
    if type_cast is not None:
        try:
            return type_cast(value)
        except (ValueError, TypeError):
            return default
    
    return value


def safe_list_access(lst: Optional[List], 
                      index: int, 
                      default: Optional[Any] = None) -> Optional[Any]:
    """
    安全访问列表元素
    """
    if lst is None:
        return default
    
    try:
        return lst[index]
    except (IndexError, TypeError):
        return default


def sanitize_numeric(value: Any,
                      min_val: float = -float('inf'),
                      max_val: float = float('inf'),
                      default: float = 0.0) -> float:
    """
    清理数值数据，确保在有效范围内
    """
    try:
        num = float(value)
        
        import numpy as np
        if np.isnan(num) or np.isinf(num):
            return default
        
        return max(min_val, min(max_val, num))
    except (TypeError, ValueError):
        return default


def sanitize_string(value: Any,
                    default: str = "",
                    max_length: int = 10000) -> str:
    """
    清理字符串数据
    """
    try:
        if value is None:
            return default
        
        s = str(value).strip()
        
        control_chars = ''.join(map(chr, range(0, 32)))
        s = s.translate(str.maketrans('', '', control_chars))
        
        return s[:max_length]
    except (TypeError, ValueError):
        return default


def validate_required_keys(data: Optional[Dict], 
                           required_keys: List[str]) -> Tuple[bool, List[str]]:
    """
    验证字典是否包含所有必需的键
    
    Returns:
        (是否有效, 缺失的键列表)
    """
    if not data:
        return False, required_keys
    
    missing = [key for key in required_keys if key not in data]
    return len(missing) == 0, missing


def safe_execute(func: Callable[..., T],
                 *args,
                 default: Optional[T] = None,
                 log_error: bool = True,
                 reraise: bool = False) -> Optional[T]:
    """
    安全执行函数，捕获所有异常
    
    Args:
        func: 要执行的函数
        *args: 函数参数
        default: 异常时返回的默认值
        log_error: 是否记录错误日志
        reraise: 是否重新抛出异常
    
    Returns:
        函数执行结果或默认值
    """
    try:
        return func(*args)
    except Exception as e:
        if log_error:
            logger.error(f"函数 {func.__name__} 执行失败: {e}")
        
        if reraise:
            raise
        
        return default


class ConversationMemory:
    """
    长对话记忆管理 - 支持滑动窗口和摘要压缩
    """
    
    def __init__(self, 
                 max_messages: int = 50,
                 max_tokens: int = 4000,
                 compression_threshold: int = 20):
        self.max_messages = max_messages
        self.max_tokens = max_tokens
        self.compression_threshold = compression_threshold
        
        self._messages: List[Dict[str, Any]] = []
        self._summaries: List[str] = []
        self._total_tokens: int = 0
        
        self._metadata: Dict[str, Any] = {
            "total_interactions": 0,
            "first_message_time": None,
            "last_message_time": None,
            "topics": [],
            "entities": [],
        }
    
    def add_message(self, 
                    role: str, 
                    content: str,
                    metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        添加消息到记忆
        
        Args:
            role: 角色 (system/user/assistant)
            content: 消息内容
            metadata: 附加元数据
        """
        import tiktoken
        
        try:
            encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
            token_count = len(encoding.encode(content))
        except Exception:
            token_count = len(content) // 4
        
        message = {
            "role": role,
            "content": content,
            "tokens": token_count,
            "timestamp": datetime.now(),
            "metadata": metadata or {},
        }
        
        self._messages.append(message)
        self._total_tokens += token_count
        
        if self._metadata["first_message_time"] is None:
            self._metadata["first_message_time"] = datetime.now()
        self._metadata["last_message_time"] = datetime.now()
        self._metadata["total_interactions"] += 1
        
        self._maintain_limits()
    
    def _maintain_limits(self) -> None:
        """
        维护记忆限制，当超过时进行压缩或截断
        """
        while len(self._messages) > self.max_messages:
            self._compress_older_messages()
        
        while self._total_tokens > self.max_tokens:
            self._compress_older_messages()
    
    def _compress_older_messages(self) -> None:
        """
        压缩较早的消息
        """
        if len(self._messages) <= 2:
            if self._messages:
                removed = self._messages.pop(0)
                self._total_tokens -= removed["tokens"]
            return
        
        messages_to_compress = self._messages[:min(3, len(self._messages) // 2)]
        
        summary = self._generate_summary(messages_to_compress)
        self._summaries.append(summary)
        
        for msg in messages_to_compress:
            self._total_tokens -= msg["tokens"]
        
        self._messages = self._messages[len(messages_to_compress):]
        
        logger.info(f"已压缩 {len(messages_to_compress)} 条历史消息")
    
    def _generate_summary(self, messages: List[Dict]) -> str:
        """
        生成消息摘要
        """
        if not messages:
            return ""
        
        user_messages = [m["content"] for m in messages if m["role"] == "user"]
        assistant_messages = [m["content"] for m in messages if m["role"] == "assistant"]
        
        summary_parts = []
        
        if user_messages:
            first_user = user_messages[0][:100] if len(user_messages[0]) > 100 else user_messages[0]
            summary_parts.append(f"用户提到: {first_user}...")
        
        if assistant_messages:
            last_assistant = assistant_messages[-1][:80] if len(assistant_messages[-1]) > 80 else assistant_messages[-1]
            summary_parts.append(f"助手回应: {last_assistant}...")
        
        return " | ".join(summary_parts)
    
    def get_context(self, 
                     include_system: bool = True,
                     max_context_messages: Optional[int] = None) -> List[Dict[str, str]]:
        """
        获取对话上下文用于API调用
        
        Returns:
            格式化的消息列表，可直接用于OpenAI API
        """
        context = []
        
        if self._summaries:
            summary_text = "之前的对话摘要: " + " | ".join(self._summaries[-3:])
            context.append({
                "role": "system",
                "content": summary_text
            })
        
        messages = self._messages
        
        if max_context_messages:
            messages = messages[-max_context_messages:]
        
        for msg in messages:
            context.append({
                "role": msg["role"],
                "content": msg["content"]
            })
        
        return context
    
    def clear(self) -> None:
        """
        清除所有记忆
        """
        self._messages.clear()
        self._summaries.clear()
        self._total_tokens = 0
        logger.info("对话记忆已清除")
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取记忆统计信息
        """
        return {
            "total_messages": len(self._messages),
            "total_summaries": len(self._summaries),
            "total_tokens": self._total_tokens,
            "metadata": self._metadata.copy(),
        }


class ErrorHandler:
    """
    统一错误处理类
    """
    
    @staticmethod
    def handle_api_error(e: Exception, 
                          context: str = "",
                          reraise: bool = False) -> Dict[str, Any]:
        """
        处理API错误
        
        Returns:
            标准化的错误响应
        """
        error_type = type(e).__name__
        error_msg = str(e)
        
        logger.error(f"API错误 [{context}]: {error_type}: {error_msg}")
        
        is_retryable = ErrorHandler._is_retryable_error(e)
        
        response = {
            "success": False,
            "error": {
                "type": error_type,
                "message": error_msg,
                "context": context,
                "retryable": is_retryable,
            },
            "timestamp": datetime.now().isoformat(),
        }
        
        if reraise:
            raise e
        
        return response
    
    @staticmethod
    def _is_retryable_error(e: Exception) -> bool:
        """
        判断错误是否可重试
        """
        retryable_errors = [
            "timeout",
            "connection",
            "network",
            "rate_limit",
            "server_error",
            "500",
            "502",
            "503",
            "504",
        ]
        
        error_str = str(e).lower()
        return any(err in error_str for err in retryable_errors)
    
    @staticmethod
    def wrap_result(success: bool, 
                    data: Optional[Any] = None,
                    error: Optional[str] = None,
                    message: str = "") -> Dict[str, Any]:
        """
        包装结果为统一格式
        """
        return {
            "success": success,
            "data": data,
            "error": error,
            "message": message,
            "timestamp": datetime.now().isoformat(),
        }
