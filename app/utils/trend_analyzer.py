"""
趋势分析和统计模块 - 提供历史数据分析和趋势预警
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple, Callable
from enum import Enum
from loguru import logger
from collections import defaultdict
import statistics
import math

from config import settings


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


@dataclass
class TrendDataPoint:
    timestamp: datetime
    value: float
    label: str = ""


@dataclass
class TrendAnalysis:
    metric_name: str
    direction: TrendDirection = TrendDirection.STABLE
    severity: TrendSeverity = TrendSeverity.NORMAL
    change_percentage: float = 0.0
    change_absolute: float = 0.0
    data_points: List[TrendDataPoint] = field(default_factory=list)
    threshold_value: Optional[float] = None
    recommendation: str = ""
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class StatisticsSummary:
    period: str = "24小时"
    start_time: datetime = field(default_factory=datetime.now)
    end_time: datetime = field(default_factory=datetime.now)
    
    heart_rate_stats: Dict[str, float] = field(default_factory=dict)
    hrv_stats: Dict[str, float] = field(default_factory=dict)
    spo2_stats: Dict[str, float] = field(default_factory=dict)
    stress_stats: Dict[str, float] = field(default_factory=dict)
    steps_stats: Dict[str, Any] = field(default_factory=dict)
    activity_distribution: Dict[str, int] = field(default_factory=dict)
    emotion_distribution: Dict[str, int] = field(default_factory=dict)
    
    trends: List[TrendAnalysis] = field(default_factory=list)
    alerts: List[str] = field(default_factory=list)
    insights: List[str] = field(default_factory=list)


class TrendAnalyzer:
    """
    趋势分析器 - 分析历史数据，检测趋势和预警
    """
    
    METRIC_CONFIG = {
        "heart_rate": {
            "normal_range": (60, 100),
            "warning_low": 50,
            "warning_high": 100,
            "critical_low": 40,
            "critical_high": 120,
            "trend_threshold_warning": 0.2,
            "trend_threshold_critical": 0.4,
            "label": "心率",
            "unit": "bpm",
        },
        "hrv": {
            "normal_range": (30, 100),
            "warning_low": 30,
            "warning_high": 120,
            "critical_low": 20,
            "critical_high": 150,
            "trend_threshold_warning": 0.25,
            "trend_threshold_critical": 0.5,
            "label": "心率变异性",
            "unit": "ms",
        },
        "blood_oxygen_saturation": {
            "normal_range": (95, 100),
            "warning_low": 95,
            "warning_high": 100,
            "critical_low": 92,
            "critical_high": 100,
            "trend_threshold_warning": 0.03,
            "trend_threshold_critical": 0.05,
            "label": "血氧饱和度",
            "unit": "%",
        },
        "stress_level": {
            "normal_range": (0, 50),
            "warning_low": 0,
            "warning_high": 60,
            "critical_low": 0,
            "critical_high": 80,
            "trend_threshold_warning": 0.3,
            "trend_threshold_critical": 0.5,
            "label": "压力水平",
            "unit": "/100",
        },
        "skin_temperature": {
            "normal_range": (31, 34),
            "warning_low": 30,
            "warning_high": 35,
            "critical_low": 28,
            "critical_high": 37,
            "trend_threshold_warning": 0.05,
            "trend_threshold_critical": 0.1,
            "label": "皮肤温度",
            "unit": "°C",
        },
        "calories_burned": {
            "normal_range": (0, 500),
            "warning_low": 0,
            "warning_high": 1000,
            "critical_low": 0,
            "critical_high": 2000,
            "trend_threshold_warning": 0.5,
            "trend_threshold_critical": 1.0,
            "label": "卡路里消耗",
            "unit": "kcal",
        },
        "steps": {
            "normal_range": (0, 15000),
            "warning_low": 1000,
            "warning_high": 20000,
            "critical_low": 500,
            "critical_high": 30000,
            "trend_threshold_warning": 0.3,
            "trend_threshold_critical": 0.5,
            "label": "步数",
            "unit": "步",
        },
    }
    
    def __init__(self):
        self._history: Dict[str, List[TrendDataPoint]] = defaultdict(list)
        self._max_history_size: int = 10000
        
        logger.info("趋势分析器初始化完成")
    
    def add_data_point(self, 
                       metric_name: str,
                       value: float,
                       timestamp: Optional[datetime] = None,
                       label: str = "") -> None:
        """
        添加数据点
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        data_point = TrendDataPoint(
            timestamp=timestamp,
            value=float(value),
            label=label
        )
        
        self._history[metric_name].append(data_point)
        
        if len(self._history[metric_name]) > self._max_history_size:
            self._history[metric_name] = self._history[metric_name][-self._max_history_size:]
    
    def add_batch_data(self, 
                       metric_name: str,
                       values: List[Tuple[datetime, float]],
                       labels: Optional[List[str]] = None) -> None:
        """
        批量添加数据
        """
        for i, (ts, val) in enumerate(values):
            label = labels[i] if labels and i < len(labels) else ""
            self.add_data_point(metric_name, val, ts, label)
    
    def get_data_points(self, 
                       metric_name: str,
                       start_time: Optional[datetime] = None,
                       end_time: Optional[datetime] = None,
                       max_points: int = 100) -> List[TrendDataPoint]:
        """
        获取指定时间范围内的数据点
        """
        points = self._history.get(metric_name, [])
        
        if not points:
            return []
        
        filtered = points
        
        if start_time:
            filtered = [p for p in filtered if p.timestamp >= start_time]
        
        if end_time:
            filtered = [p for p in filtered if p.timestamp <= end_time]
        
        if len(filtered) > max_points:
            step = len(filtered) // max_points
            filtered = filtered[::step]
        
        return filtered
    
    def calculate_basic_stats(self, 
                            metric_name: str,
                            start_time: Optional[datetime] = None,
                            end_time: Optional[datetime] = None) -> Dict[str, float]:
        """
        计算基本统计指标
        """
        points = self.get_data_points(metric_name, start_time, end_time)
        
        if not points:
            return {
                "count": 0,
                "mean": 0.0,
                "median": 0.0,
                "min": 0.0,
                "max": 0.0,
                "std": 0.0,
                "range": 0.0,
            }
        
        values = [p.value for p in points]
        
        try:
            return {
                "count": len(values),
                "mean": statistics.mean(values),
                "median": statistics.median(values),
                "min": min(values),
                "max": max(values),
                "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "range": max(values) - min(values),
            }
        except Exception as e:
            logger.error(f"统计计算失败: {e}")
            return {
                "count": len(values),
                "mean": sum(values) / len(values) if values else 0.0,
                "median": 0.0,
                "min": min(values) if values else 0.0,
                "max": max(values) if values else 0.0,
                "std": 0.0,
                "range": 0.0,
            }
    
    def analyze_trend(self,
                      metric_name: str,
                      start_time: Optional[datetime] = None,
                      end_time: Optional[datetime] = None,
                      window_size: int = 10) -> TrendAnalysis:
        """
        分析趋势
        """
        points = self.get_data_points(metric_name, start_time, end_time)
        
        config = self.METRIC_CONFIG.get(metric_name, {
            "label": metric_name,
            "unit": "",
            "trend_threshold_warning": 0.3,
            "trend_threshold_critical": 0.5,
        })
        
        analysis = TrendAnalysis(
            metric_name=metric_name,
            data_points=points[-50:],
        )
        
        if len(points) < 3:
            analysis.direction = TrendDirection.STABLE
            analysis.severity = TrendSeverity.NORMAL
            analysis.recommendation = f"{config['label']}: 数据量不足，无法分析趋势"
            return analysis
        
        values = [p.value for p in points]
        
        first_half = values[:len(values) // 2]
        second_half = values[len(values) // 2:]
        
        first_mean = statistics.mean(first_half) if first_half else 0
        second_mean = statistics.mean(second_half) if second_half else 0
        
        if first_mean > 0:
            change_percentage = (second_mean - first_mean) / first_mean
        else:
            change_percentage = 0.0
        
        analysis.change_percentage = change_percentage
        analysis.change_absolute = second_mean - first_mean
        
        if change_percentage > 0.1:
            analysis.direction = TrendDirection.UP
        elif change_percentage < -0.1:
            analysis.direction = TrendDirection.DOWN
        else:
            analysis.direction = TrendDirection.STABLE
        
        recent = values[-window_size:] if len(values) >= window_size else values
        recent_std = statistics.stdev(recent) if len(recent) > 1 else 0
        
        if len(values) > 20:
            older = values[-20:-10]
            if older:
                older_std = statistics.stdev(older) if len(older) > 1 else 0
                if recent_std > older_std * 1.5:
                    analysis.direction = TrendDirection.FLUCTUATING
        
        warning_threshold = config.get("trend_threshold_warning", 0.3)
        critical_threshold = config.get("trend_threshold_critical", 0.5)
        
        abs_change = abs(change_percentage)
        
        if abs_change >= critical_threshold:
            analysis.severity = TrendSeverity.CRITICAL
        elif abs_change >= warning_threshold:
            analysis.severity = TrendSeverity.WARNING
        else:
            analysis.severity = TrendSeverity.NORMAL
        
        analysis.recommendation = self._generate_recommendation(
            metric_name, analysis, config
        )
        
        return analysis
    
    def _generate_recommendation(self,
                                  metric_name: str,
                                  analysis: TrendAnalysis,
                                  config: Dict) -> str:
        """
        生成趋势建议
        """
        label = config.get("label", metric_name)
        direction = analysis.direction.value
        severity = analysis.severity.value
        
        recommendations = []
        
        if analysis.severity == TrendSeverity.CRITICAL:
            recommendations.append(f"【严重警告】{label}出现{direction}趋势，变化幅度{analysis.change_percentage:.1%}")
            
            if metric_name == "heart_rate":
                if analysis.direction == TrendDirection.UP:
                    recommendations.append("心率持续上升，建议立即休息并监测身体状态")
                else:
                    recommendations.append("心率持续下降，建议关注身体恢复状态")
            
            elif metric_name == "blood_oxygen_saturation":
                recommendations.append("血氧趋势异常，建议立即关注呼吸状态")
            
            elif metric_name == "stress_level":
                recommendations.append("压力水平{direction}，建议立即进行放松练习")
        
        elif analysis.severity == TrendSeverity.WARNING:
            recommendations.append(f"【警告】{label}出现{direction}趋势，变化幅度{analysis.change_percentage:.1%}")
            
            if metric_name == "heart_rate":
                recommendations.append("建议适当休息，避免过度劳累")
            
            elif metric_name == "stress_level":
                recommendations.append("建议进行深呼吸或短暂休息")
        
        elif analysis.severity == TrendSeverity.NOTICE:
            recommendations.append(f"{label}趋势{direction}，变化幅度{analysis.change_percentage:.1%}")
            recommendations.append("建议继续观察，保持良好习惯")
        
        else:
            if analysis.direction == TrendDirection.STABLE:
                recommendations.append(f"{label}保持稳定，状态良好")
            elif analysis.direction == TrendDirection.UP:
                recommendations.append(f"{label}略有{direction}，建议关注")
            else:
                recommendations.append(f"{label}略有{direction}，建议关注")
        
        return " | ".join(recommendations)
    
    def check_thresholds(self,
                         metric_name: str,
                         value: Optional[float] = None) -> List[str]:
        """
        检查阈值
        """
        config = self.METRIC_CONFIG.get(metric_name, {})
        
        if value is None:
            points = self._history.get(metric_name, [])
            if not points:
                return []
            value = points[-1].value
        
        alerts = []
        
        normal_low, normal_high = config.get("normal_range", (0, 100))
        warning_low = config.get("warning_low", normal_low)
        warning_high = config.get("warning_high", normal_high)
        critical_low = config.get("critical_low", warning_low)
        critical_high = config.get("critical_high", warning_high)
        
        label = config.get("label", metric_name)
        unit = config.get("unit", "")
        
        if value > critical_high:
            alerts.append(f"【严重】{label}过高: {value}{unit}，已超过临界值 {critical_high}{unit}")
        elif value > warning_high:
            alerts.append(f"【警告】{label}偏高: {value}{unit}，已超过警告值 {warning_high}{unit}")
        
        if value < critical_low:
            alerts.append(f"【严重】{label}过低: {value}{unit}，已低于临界值 {critical_low}{unit}")
        elif value < warning_low:
            alerts.append(f"【警告】{label}偏低: {value}{unit}，已低于警告值 {warning_low}{unit}")
        
        return alerts
    
    def analyze_all_trends(self,
                           start_time: Optional[datetime] = None,
                           end_time: Optional[datetime] = None) -> List[TrendAnalysis]:
        """
        分析所有指标的趋势
        """
        results = []
        
        for metric_name in self._history:
            if self._history[metric_name]:
                trend = self.analyze_trend(metric_name, start_time, end_time)
                results.append(trend)
        
        return results
    
    def generate_statistics_summary(self,
                                     hours: int = 24) -> StatisticsSummary:
        """
        生成统计摘要
        """
        end_time = datetime.now()
        start_time = end_time - timedelta(hours=hours)
        
        summary = StatisticsSummary(
            period=f"{hours}小时",
            start_time=start_time,
            end_time=end_time,
        )
        
        self._populate_metric_stats(summary, "heart_rate", start_time, end_time)
        self._populate_metric_stats(summary, "hrv", start_time, end_time)
        self._populate_metric_stats(summary, "blood_oxygen_saturation", start_time, end_time)
        self._populate_metric_stats(summary, "stress_level", start_time, end_time)
        
        summary.trends = self.analyze_all_trends(start_time, end_time)
        
        summary.alerts = []
        for metric_name in self._history:
            points = self.get_data_points(metric_name, start_time, end_time)
            if points:
                alerts = self.check_thresholds(metric_name, points[-1].value)
                summary.alerts.extend(alerts)
        
        summary.insights = self._generate_insights(summary)
        
        return summary
    
    def _populate_metric_stats(self,
                                summary: StatisticsSummary,
                                metric_name: str,
                                start_time: datetime,
                                end_time: datetime) -> None:
        """
        填充指标统计
        """
        stats = self.calculate_basic_stats(metric_name, start_time, end_time)
        
        if metric_name == "heart_rate":
            summary.heart_rate_stats = stats
        elif metric_name == "hrv":
            summary.hrv_stats = stats
        elif metric_name == "blood_oxygen_saturation":
            summary.spo2_stats = stats
        elif metric_name == "stress_level":
            summary.stress_stats = stats
        elif metric_name == "steps":
            summary.steps_stats = stats
    
    def _generate_insights(self, summary: StatisticsSummary) -> List[str]:
        """
        生成洞察
        """
        insights = []
        
        hr_stats = summary.heart_rate_stats
        if hr_stats.get("count", 0) > 0:
            hr_mean = hr_stats.get("mean", 70)
            if 60 <= hr_mean <= 80:
                insights.append(f"平均心率 {hr_mean:.0f} bpm，心率状态良好")
            elif hr_mean > 80:
                insights.append(f"平均心率 {hr_mean:.0f} bpm，略高于理想范围")
            else:
                insights.append(f"平均心率 {hr_mean:.0f} bpm，略低于理想范围")
        
        spo2_stats = summary.spo2_stats
        if spo2_stats.get("count", 0) > 0:
            spo2_mean = spo2_stats.get("mean", 98)
            if spo2_mean >= 97:
                insights.append(f"平均血氧饱和度 {spo2_mean:.1f}%，状态优秀")
            elif spo2_mean >= 95:
                insights.append(f"平均血氧饱和度 {spo2_mean:.1f}%，状态正常")
            else:
                insights.append(f"平均血氧饱和度 {spo2_mean:.1f}%，需要关注")
        
        stress_stats = summary.stress_stats
        if stress_stats.get("count", 0) > 0:
            stress_mean = stress_stats.get("mean", 40)
            if stress_mean <= 30:
                insights.append("压力水平低，状态放松")
            elif stress_mean <= 50:
                insights.append("压力水平适中")
            else:
                insights.append("压力水平偏高，建议放松")
        
        for trend in summary.trends:
            if trend.severity in [TrendSeverity.CRITICAL, TrendSeverity.WARNING]:
                insights.append(trend.recommendation)
        
        return insights
    
    def clear_history(self, metric_name: Optional[str] = None) -> None:
        """
        清除历史数据
        """
        if metric_name:
            if metric_name in self._history:
                del self._history[metric_name]
                logger.info(f"已清除 {metric_name} 的历史数据")
        else:
            self._history.clear()
            logger.info("已清除所有历史数据")
    
    def get_available_metrics(self) -> List[str]:
        """
        获取可用的指标列表
        """
        return list(self._history.keys())
