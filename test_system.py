#!/usr/bin/env python3
"""
智能健康管理系统测试脚本
用于验证所有核心模块的功能
"""

import sys
import os
from loguru import logger

logger.remove()
logger.add(sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>")


def test_imports():
    """测试所有模块是否可以正确导入"""
    logger.info("=" * 60)
    logger.info("测试模块导入")
    logger.info("=" * 60)
    
    try:
        from config import settings
        logger.success("✓ 配置模块导入成功")
        logger.info(f"  - 项目名称: {settings.PROJECT_NAME}")
        logger.info(f"  - 版本: {settings.VERSION}")
    except Exception as e:
        logger.error(f"✗ 配置模块导入失败: {e}")
        return False
    
    try:
        from app.vision import PoseDetector, FoodRecognizer
        logger.success("✓ 计算机视觉模块导入成功")
    except Exception as e:
        logger.error(f"✗ 计算机视觉模块导入失败: {e}")
        return False
    
    try:
        from app.wearable import WearableSimulator, ActivityLevel, SleepStage
        logger.success("✓ 可穿戴设备模块导入成功")
    except Exception as e:
        logger.error(f"✗ 可穿戴设备模块导入失败: {e}")
        return False
    
    try:
        from app.emotion import EmotionAnalyzer, EmotionType
        logger.success("✓ 情绪分析模块导入成功")
    except Exception as e:
        logger.error(f"✗ 情绪分析模块导入失败: {e}")
        return False
    
    try:
        from app.ai import MultimodalAnalyzer, HealthContext
        logger.success("✓ 多模态AI模块导入成功")
    except Exception as e:
        logger.error(f"✗ 多模态AI模块导入失败: {e}")
        return False
    
    try:
        from app.companion import DigitalCompanion, Persona
        logger.success("✓ 数字伴侣模块导入成功")
    except Exception as e:
        logger.error(f"✗ 数字伴侣模块导入失败: {e}")
        return False
    
    try:
        from app.api import router
        logger.success("✓ API路由模块导入成功")
    except Exception as e:
        logger.error(f"✗ API路由模块导入失败: {e}")
        return False
    
    logger.info("")
    return True


def test_wearable_simulator():
    """测试可穿戴设备模拟器"""
    logger.info("=" * 60)
    logger.info("测试可穿戴设备模拟器")
    logger.info("=" * 60)
    
    try:
        from app.wearable import WearableSimulator, ActivityLevel, SleepStage
        
        user_profile = {
            "age": 30,
            "weight_kg": 70,
            "height_cm": 175,
            "gender": "male",
            "base_fitness_level": "moderate"
        }
        
        simulator = WearableSimulator(user_profile)
        logger.success("✓ 可穿戴模拟器初始化成功")
        
        reading = simulator.get_reading(duration_seconds=60.0)
        logger.info(f"  - 心率: {reading.heart_rate} bpm")
        logger.info(f"  - HRV: {reading.heart_rate_variability:.1f} ms")
        logger.info(f"  - 血氧: {reading.blood_oxygen_saturation:.1f}%")
        logger.info(f"  - 压力: {reading.stress_level}/100")
        logger.info(f"  - 活动级别: {reading.activity_level.value}")
        logger.success("✓ 数据读取成功")
        
        simulator.set_activity_level(ActivityLevel.MODERATE)
        logger.success("✓ 活动级别设置成功")
        
        readings = simulator.generate_daily_data(num_readings=10)
        logger.info(f"  - 生成模拟数据点: {len(readings)}")
        logger.success("✓ 每日数据生成成功")
        
        metrics = simulator.calculate_health_metrics(readings)
        logger.info(f"  - 平均心率: {metrics.average_heart_rate} bpm")
        logger.info(f"  - 健康评分: {metrics.health_score:.2f}")
        logger.success("✓ 健康指标计算成功")
        
        logger.info("")
        return True
        
    except Exception as e:
        logger.error(f"✗ 可穿戴设备模拟器测试失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


def test_emotion_analyzer():
    """测试情绪分析器"""
    logger.info("=" * 60)
    logger.info("测试情绪分析器")
    logger.info("=" * 60)
    
    try:
        from app.emotion import EmotionAnalyzer
        
        analyzer = EmotionAnalyzer()
        logger.success("✓ 情绪分析器初始化成功")
        
        result = analyzer.analyze(
            heart_rate=72,
            hrv=50.0,
            spo2=98.0,
            stress_level=40,
            skin_temp=32.0
        )
        
        logger.info(f"  - 主要情绪: {result.primary_emotion.emotion_type.value}")
        logger.info(f"  - 置信度: {result.primary_emotion.confidence:.2f}")
        logger.info(f"  - 情绪评分: {result.overall_mood_score:.2f}")
        logger.info(f"  - 情绪趋势: {result.emotion_trend}")
        logger.success("✓ 情绪分析成功")
        
        if result.secondary_emotions:
            logger.info(f"  - 次要情绪数量: {len(result.secondary_emotions)}")
        
        logger.info(f"  - 建议数量: {len(result.recommendations)}")
        for i, rec in enumerate(result.recommendations[:2]):
            logger.info(f"    {i+1}. {rec}")
        
        logger.success("✓ 建议生成成功")
        
        logger.info("")
        return True
        
    except Exception as e:
        logger.error(f"✗ 情绪分析器测试失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


def test_multimodal_analyzer():
    """测试多模态分析器"""
    logger.info("=" * 60)
    logger.info("测试多模态分析器")
    logger.info("=" * 60)
    
    try:
        from app.ai import MultimodalAnalyzer, HealthContext
        
        analyzer = MultimodalAnalyzer(use_openai=False)
        logger.success("✓ 多模态分析器初始化成功 (模拟模式)")
        
        health_context = HealthContext(
            wearable_data={
                "heart_rate": 75,
                "heart_rate_variability": 55.0,
                "blood_oxygen_saturation": 98.0,
                "steps": 5000,
                "calories_burned": 200,
                "stress_level": 35,
                "activity_level": "轻度活动",
            },
            user_profile={
                "name": "测试用户",
                "age": 30,
            }
        )
        logger.success("✓ 健康上下文构建成功")
        
        result = analyzer.analyze(health_context)
        logger.info(f"  - 分析摘要: {result.summary}")
        logger.info(f"  - 健康优先级: {result.health_priority.value}")
        logger.success("✓ 多模态分析成功")
        
        logger.info(f"  - 风险因素: {len(result.risk_factors)} 个")
        for i, risk in enumerate(result.risk_factors):
            logger.info(f"    {i+1}. {risk}")
        
        logger.info(f"  - 积极指标: {len(result.positive_indicators)} 个")
        for i, positive in enumerate(result.positive_indicators):
            logger.info(f"    {i+1}. {positive}")
        
        logger.info(f"  - 建议数量: {len(result.recommendations)}")
        for i, rec in enumerate(result.recommendations[:2]):
            logger.info(f"    {i+1}. {rec.get('title', '建议')}: {rec.get('content', '')[:50]}...")
        
        chat_response = analyzer.chat("你好，我今天感觉怎么样？")
        logger.info(f"  - 聊天响应: {chat_response[:80]}...")
        logger.success("✓ 聊天功能正常")
        
        logger.info("")
        return True
        
    except Exception as e:
        logger.error(f"✗ 多模态分析器测试失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


def test_digital_companion():
    """测试数字伴侣"""
    logger.info("=" * 60)
    logger.info("测试数字伴侣")
    logger.info("=" * 60)
    
    try:
        from app.companion import DigitalCompanion, Persona
        
        user_profile = {
            "name": "小明",
            "age": 28,
            "weight_kg": 68,
            "height_cm": 172,
            "gender": "male",
            "base_fitness_level": "moderate"
        }
        
        companion = DigitalCompanion(user_profile=user_profile)
        logger.success(f"✓ 数字伴侣初始化成功 - 名字: {Persona.NAME}")
        logger.info(f"  - 性格特征: {list(Persona.CHARACTERISTICS.keys())}")
        
        greeting = companion.interact()
        logger.info(f"  - 问候内容: {greeting.content[:80]}...")
        logger.info(f"  - 交互类型: {greeting.interaction_type.value}")
        logger.info(f"  - 语气: {greeting.tone.value}")
        logger.success("✓ 问候交互成功")
        
        chat_message = companion.interact(user_input="我今天感觉有点累")
        logger.info(f"  - 用户输入: 我今天感觉有点累")
        logger.info(f"  - 伴侣回应: {chat_message.content[:80]}...")
        logger.info(f"  - 交互类型: {chat_message.interaction_type.value}")
        logger.success("✓ 情感支持交互成功")
        
        for i in range(5):
            companion.interact()
        
        report = companion.get_health_report()
        if report.get("status") == "无数据":
            logger.info(f"  - 健康报告状态: {report.get('message')}")
        else:
            logger.info(f"  - 报告时间: {report.get('report_time')}")
            logger.info(f"  - 健康优先级: {report.get('health_priority')}")
        logger.success("✓ 健康报告生成成功")
        
        conversation_summary = companion.get_conversation_summary()
        logger.info(f"  - 总交互次数: {conversation_summary.get('total_interactions')}")
        logger.success("✓ 对话历史记录成功")
        
        companion.release()
        logger.success("✓ 资源释放成功")
        
        logger.info("")
        return True
        
    except Exception as e:
        logger.error(f"✗ 数字伴侣测试失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


def test_vision_modules():
    """测试计算机视觉模块（模拟模式）"""
    logger.info("=" * 60)
    logger.info("测试计算机视觉模块")
    logger.info("=" * 60)
    
    try:
        import numpy as np
        
        logger.info("创建测试图像...")
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        logger.success("✓ 测试图像创建成功")
        
        from app.vision import PoseDetector
        
        pose_detector = PoseDetector()
        logger.success("✓ 姿态检测器初始化成功")
        
        result = pose_detector.detect(test_image)
        if result:
            logger.info(f"  - 活动类型: {result.activity_type}")
            logger.info(f"  - 姿态评分: {result.posture_score:.2f}")
            logger.info(f"  - 卡路里估算: {result.calories_burned_estimate:.1f} kcal")
            logger.success("✓ 姿态检测成功")
        else:
            logger.info("  - 未检测到姿态（模拟模式）")
        
        pose_detector.release()
        logger.success("✓ 姿态检测器资源释放")
        
        from app.vision import FoodRecognizer
        
        food_recognizer = FoodRecognizer()
        logger.success("✓ 食物识别器初始化成功")
        
        food_result = food_recognizer.recognize(test_image)
        logger.info(f"  - 餐次类型: {food_result.meal_type}")
        logger.info(f"  - 健康评分: {food_result.health_score:.2f}")
        logger.info(f"  - 总热量: {food_result.total_calories:.1f} kcal")
        logger.info(f"  - 蛋白质: {food_result.total_protein:.1f} g")
        logger.info(f"  - 碳水: {food_result.total_carbs:.1f} g")
        logger.info(f"  - 脂肪: {food_result.total_fat:.1f} g")
        logger.info(f"  - 检测食物数量: {len(food_result.food_items)}")
        
        for i, item in enumerate(food_result.food_items[:3]):
            logger.info(f"    {i+1}. {item.name}: {item.calories_estimate:.0f} kcal")
        
        logger.success("✓ 食物识别成功")
        
        food_recognizer.release()
        logger.success("✓ 食物识别器资源释放")
        
        logger.info("")
        return True
        
    except Exception as e:
        logger.error(f"✗ 计算机视觉模块测试失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


def main():
    """主测试函数"""
    logger.info("\n" + "=" * 60)
    logger.info("智能健康管理系统 - 核心模块测试")
    logger.info("=" * 60 + "\n")
    
    results = {}
    
    results["导入测试"] = test_imports()
    
    if results["导入测试"]:
        results["可穿戴设备模拟器"] = test_wearable_simulator()
        results["情绪分析器"] = test_emotion_analyzer()
        results["多模态分析器"] = test_multimodal_analyzer()
        results["数字伴侣"] = test_digital_companion()
        results["计算机视觉模块"] = test_vision_modules()
    
    logger.info("\n" + "=" * 60)
    logger.info("测试结果汇总")
    logger.info("=" * 60)
    
    passed = sum(1 for result in results.values() if result)
    total = len(results)
    
    for test_name, result in results.items():
        if result:
            logger.success(f"✓ {test_name}: 通过")
        else:
            logger.error(f"✗ {test_name}: 失败")
    
    logger.info("")
    if passed == total:
        logger.success(f"🎉 所有测试通过！({passed}/{total})")
        logger.info("\n系统已准备就绪，可以运行:")
        logger.info("  python main.py          # 启动Web服务器")
        logger.info("  然后访问 http://localhost:8000 查看界面")
        logger.info("  或访问 http://localhost:8000/docs 查看API文档")
    else:
        logger.error(f"⚠️ 部分测试失败 ({passed}/{total})")
    
    logger.info("")
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
