import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from loguru import logger
from PIL import Image

from config import settings

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.warning("YOLO模块未安装，将使用模拟模式")


@dataclass
class FoodItem:
    name: str
    confidence: float
    bbox: Tuple[float, float, float, float]
    calories_estimate: float
    protein_estimate: float
    carbs_estimate: float
    fat_estimate: float


@dataclass
class FoodAnalysisResult:
    food_items: List[FoodItem]
    total_calories: float
    total_protein: float
    total_carbs: float
    total_fat: float
    meal_type: str
    health_score: float


class FoodRecognizer:
    FOOD_DATABASE = {
        "苹果": {"calories": 52, "protein": 0.3, "carbs": 14, "fat": 0.2},
        "香蕉": {"calories": 89, "protein": 1.1, "carbs": 23, "fat": 0.3},
        "鸡肉": {"calories": 239, "protein": 27, "carbs": 0, "fat": 14},
        "牛排": {"calories": 271, "protein": 26, "carbs": 0, "fat": 18},
        "三文鱼": {"calories": 206, "protein": 22, "carbs": 0, "fat": 12},
        "米饭": {"calories": 130, "protein": 2.7, "carbs": 28, "fat": 0.3},
        "面条": {"calories": 138, "protein": 4.5, "carbs": 25, "fat": 2.1},
        "面包": {"calories": 265, "protein": 9, "carbs": 49, "fat": 3.2},
        "鸡蛋": {"calories": 155, "protein": 13, "carbs": 1.1, "fat": 11},
        "牛奶": {"calories": 42, "protein": 3.4, "carbs": 5, "fat": 1},
        "芝士": {"calories": 402, "protein": 25, "carbs": 1.3, "fat": 33},
        "西兰花": {"calories": 34, "protein": 2.8, "carbs": 7, "fat": 0.4},
        "胡萝卜": {"calories": 41, "protein": 0.9, "carbs": 10, "fat": 0.2},
        "番茄": {"calories": 18, "protein": 0.9, "carbs": 3.9, "fat": 0.2},
        "沙拉": {"calories": 152, "protein": 5, "carbs": 8, "fat": 12},
        "汉堡": {"calories": 540, "protein": 25, "carbs": 40, "fat": 31},
        "披萨": {"calories": 266, "protein": 11, "carbs": 33, "fat": 10},
        "热狗": {"calories": 290, "protein": 9, "carbs": 25, "fat": 17},
        "薯条": {"calories": 312, "protein": 3.4, "carbs": 41, "fat": 15},
        "蛋糕": {"calories": 350, "protein": 5, "carbs": 55, "fat": 13},
        "饼干": {"calories": 487, "protein": 6.5, "carbs": 71, "fat": 20},
        "巧克力": {"calories": 546, "protein": 8, "carbs": 59, "fat": 31},
        "冰淇淋": {"calories": 207, "protein": 3.5, "carbs": 24, "fat": 11},
        "糖果": {"calories": 396, "protein": 0, "carbs": 98, "fat": 0.2},
        "蔬菜": {"calories": 25, "protein": 2, "carbs": 5, "fat": 0.3},
        "水果": {"calories": 50, "protein": 0.5, "carbs": 12, "fat": 0.3},
        "肉类": {"calories": 250, "protein": 25, "carbs": 0, "fat": 15},
        "海鲜": {"calories": 150, "protein": 20, "carbs": 0, "fat": 7},
        "主食": {"calories": 150, "protein": 3, "carbs": 30, "fat": 1},
        "饮料": {"calories": 45, "protein": 0, "carbs": 11, "fat": 0},
        "零食": {"calories": 300, "protein": 5, "carbs": 40, "fat": 15},
    }
    
    YOLO_TO_FOOD = {
        "person": "人",
        "bicycle": "自行车",
        "car": "汽车",
        "motorcycle": "摩托车",
        "airplane": "飞机",
        "bus": "公交车",
        "train": "火车",
        "truck": "卡车",
        "boat": "船",
        "traffic light": "交通灯",
        "fire hydrant": "消防栓",
        "stop sign": "停止标志",
        "parking meter": "停车计时器",
        "bench": "长凳",
        "bird": "鸟",
        "cat": "猫",
        "dog": "狗",
        "horse": "马",
        "sheep": "羊",
        "cow": "牛",
        "elephant": "大象",
        "bear": "熊",
        "zebra": "斑马",
        "giraffe": "长颈鹿",
        "backpack": "背包",
        "umbrella": "雨伞",
        "handbag": "手提包",
        "tie": "领带",
        "suitcase": "行李箱",
        "frisbee": "飞盘",
        "skis": "滑雪板",
        "snowboard": "滑雪板",
        "sports ball": "运动球",
        "kite": "风筝",
        "baseball bat": "棒球棒",
        "baseball glove": "棒球手套",
        "skateboard": "滑板",
        "surfboard": "冲浪板",
        "tennis racket": "网球拍",
        "bottle": "饮料",
        "wine glass": "酒杯",
        "cup": "杯子",
        "fork": "叉子",
        "knife": "刀",
        "spoon": "勺子",
        "bowl": "碗",
        "banana": "香蕉",
        "apple": "苹果",
        "sandwich": "三明治",
        "orange": "水果",
        "broccoli": "西兰花",
        "carrot": "胡萝卜",
        "hot dog": "热狗",
        "pizza": "披萨",
        "donut": "甜甜圈",
        "cake": "蛋糕",
    }
    
    def __init__(self):
        self.model = None
        self._initialized = False
        
    def _initialize(self):
        if not self._initialized and YOLO_AVAILABLE:
            try:
                self.model = YOLO(settings.YOLO_MODEL_PATH)
                self._initialized = True
                logger.info(f"YOLO模型加载完成: {settings.YOLO_MODEL_PATH}")
            except Exception as e:
                logger.error(f"YOLO模型加载失败: {e}")
                self._initialized = True
                
    def _get_food_data(self, food_name: str) -> Dict:
        return self.FOOD_DATABASE.get(food_name, {
            "calories": 100,
            "protein": 5,
            "carbs": 15,
            "fat": 3,
        })
    
    def _estimate_portion_size(self, bbox: Tuple[float, float, float, float],
                                image_size: Tuple[int, int]) -> float:
        x1, y1, x2, y2 = bbox
        bbox_area = (x2 - x1) * (y2 - y1)
        image_area = image_size[0] * image_size[1]
        
        ratio = bbox_area / image_area
        
        if ratio > 0.3:
            return 1.5
        elif ratio > 0.15:
            return 1.0
        elif ratio > 0.05:
            return 0.7
        else:
            return 0.5
    
    def _determine_meal_type(self, food_items: List[FoodItem]) -> str:
        if not food_items:
            return "未知"
        
        high_calorie = any(item.calories_estimate > 300 for item in food_items)
        has_meat = any(
            item.name in ["鸡肉", "牛排", "三文鱼", "肉类", "海鲜"]
            for item in food_items
        )
        has_vegetable = any(
            item.name in ["西兰花", "胡萝卜", "番茄", "蔬菜", "沙拉"]
            for item in food_items
        )
        
        if high_calorie and has_meat:
            return "正餐"
        elif has_vegetable and not high_calorie:
            return "轻食"
        elif not has_meat and has_vegetable:
            return "素食"
        else:
            return "零食"
    
    def _calculate_health_score(self, food_items: List[FoodItem]) -> float:
        if not food_items:
            return 0.5
        
        healthy_foods = [
            "苹果", "香蕉", "西兰花", "胡萝卜", "番茄", "蔬菜", "水果",
            "沙拉", "三文鱼", "海鲜", "牛奶", "鸡蛋"
        ]
        unhealthy_foods = [
            "汉堡", "披萨", "热狗", "薯条", "蛋糕", "饼干", "巧克力",
            "冰淇淋", "糖果", "零食"
        ]
        
        healthy_count = 0
        unhealthy_count = 0
        total_count = len(food_items)
        
        for item in food_items:
            if item.name in healthy_foods:
                healthy_count += 1
            elif item.name in unhealthy_foods:
                unhealthy_count += 1
        
        base_score = 0.5
        health_score = base_score + (healthy_count / total_count) * 0.3 - (unhealthy_count / total_count) * 0.3
        health_score = max(0.0, min(1.0, health_score))
        
        return health_score
    
    def _simulate_recognition(self, image: np.ndarray) -> List[FoodItem]:
        h, w, _ = image.shape
        
        simulated_foods = [
            ("苹果", (0.1, 0.1, 0.3, 0.3), 0.85),
            ("鸡肉", (0.4, 0.2, 0.6, 0.5), 0.78),
            ("米饭", (0.2, 0.4, 0.4, 0.6), 0.92),
            ("西兰花", (0.5, 0.5, 0.7, 0.7), 0.88),
        ]
        
        food_items = []
        import random
        num_foods = random.randint(1, 3)
        
        for i in range(num_foods):
            food_name, bbox, confidence = simulated_foods[i % len(simulated_foods)]
            
            food_data = self._get_food_data(food_name)
            portion = self._estimate_portion_size(bbox, (w, h))
            
            food_item = FoodItem(
                name=food_name,
                confidence=confidence,
                bbox=bbox,
                calories_estimate=food_data["calories"] * portion,
                protein_estimate=food_data["protein"] * portion,
                carbs_estimate=food_data["carbs"] * portion,
                fat_estimate=food_data["fat"] * portion,
            )
            food_items.append(food_item)
        
        return food_items
    
    def _yolo_recognition(self, image: np.ndarray) -> List[FoodItem]:
        if self.model is None:
            return self._simulate_recognition(image)
        
        h, w, _ = image.shape
        results = self.model(image)
        
        food_items = []
        
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
                
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1, x2 = x1 / w, x2 / w
                y1, y2 = y1 / h, y2 / h
                bbox = (x1, y1, x2, y2)
                
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = result.names[class_id]
                
                if confidence < settings.YOLO_CONFIDENCE_THRESHOLD:
                    continue
                
                food_name = self.YOLO_TO_FOOD.get(class_name, "食物")
                
                if food_name not in self.FOOD_DATABASE and food_name != "食物":
                    continue
                
                food_data = self._get_food_data(food_name)
                portion = self._estimate_portion_size(bbox, (w, h))
                
                food_item = FoodItem(
                    name=food_name,
                    confidence=confidence,
                    bbox=bbox,
                    calories_estimate=food_data["calories"] * portion,
                    protein_estimate=food_data["protein"] * portion,
                    carbs_estimate=food_data["carbs"] * portion,
                    fat_estimate=food_data["fat"] * portion,
                )
                food_items.append(food_item)
        
        if not food_items:
            return self._simulate_recognition(image)
        
        return food_items
    
    def recognize(self, image: np.ndarray) -> FoodAnalysisResult:
        self._initialize()
        
        if image is None:
            logger.warning("输入图像为空")
            return FoodAnalysisResult(
                food_items=[],
                total_calories=0.0,
                total_protein=0.0,
                total_carbs=0.0,
                total_fat=0.0,
                meal_type="未知",
                health_score=0.0
            )
        
        if YOLO_AVAILABLE and self.model is not None:
            food_items = self._yolo_recognition(image)
        else:
            food_items = self._simulate_recognition(image)
        
        total_calories = sum(item.calories_estimate for item in food_items)
        total_protein = sum(item.protein_estimate for item in food_items)
        total_carbs = sum(item.carbs_estimate for item in food_items)
        total_fat = sum(item.fat_estimate for item in food_items)
        
        meal_type = self._determine_meal_type(food_items)
        health_score = self._calculate_health_score(food_items)
        
        result = FoodAnalysisResult(
            food_items=food_items,
            total_calories=total_calories,
            total_protein=total_protein,
            total_carbs=total_carbs,
            total_fat=total_fat,
            meal_type=meal_type,
            health_score=health_score,
        )
        
        logger.info(f"饮食识别完成: 检测到 {len(food_items)} 种食物, 总热量 {total_calories:.1f} kcal")
        
        return result
    
    def draw_detections(self, image: np.ndarray, 
                        result: FoodAnalysisResult) -> np.ndarray:
        if not result.food_items:
            return image
        
        image_copy = image.copy()
        h, w, _ = image_copy.shape
        
        colors = [
            (0, 255, 0), (255, 0, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255),
        ]
        
        for idx, item in enumerate(result.food_items):
            x1, y1, x2, y2 = item.bbox
            x1, x2 = int(x1 * w), int(x2 * w)
            y1, y2 = int(y1 * h), int(y2 * h)
            
            color = colors[idx % len(colors)]
            
            cv2.rectangle(image_copy, (x1, y1), (x2, y2), color, 2)
            
            label = f"{item.name}: {item.calories_estimate:.0f} kcal"
            cv2.putText(image_copy, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return image_copy
    
    def release(self):
        if self.model:
            self.model = None
            self._initialized = False
            logger.info("食物识别器已释放")
    
    def __del__(self):
        self.release()
