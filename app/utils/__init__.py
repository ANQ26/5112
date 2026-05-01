"""
工具模块 - 提供通用工具函数
"""

from app.utils.exceptions import (
    RetryConfig,
    RetryStrategy,
    DEFAULT_RETRY_CONFIG,
    with_retry,
    safe_json_parse,
    safe_get,
    safe_list_access,
    sanitize_numeric,
    sanitize_string,
    validate_required_keys,
    safe_execute,
    ConversationMemory,
    ErrorHandler,
    JSONParseError,
)

from app.utils.trend_analyzer import (
    TrendDirection,
    TrendSeverity,
    TrendAnalysis,
    TrendDataPoint,
    TrendAnalyzer,
)

__all__ = [
    # 异常处理和重试
    "RetryConfig",
    "RetryStrategy",
    "DEFAULT_RETRY_CONFIG",
    "with_retry",
    "safe_json_parse",
    "safe_get",
    "safe_list_access",
    "sanitize_numeric",
    "sanitize_string",
    "validate_required_keys",
    "safe_execute",
    "ConversationMemory",
    "ErrorHandler",
    "JSONParseError",
    # 趋势分析
    "TrendDirection",
    "TrendSeverity",
    "TrendAnalysis",
    "TrendDataPoint",
    "TrendAnalyzer",
]
