import random
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from enum import Enum
from loguru import logger


class ActivityLevel(Enum):
    RESTING = "休息"
    LIGHT = "轻度活动"
    MODERATE = "中度活动"
    INTENSE = "高强度活动"


class SleepStage(Enum):
    WAKE = "清醒"
    LIGHT = "浅睡"
    DEEP = "深睡"
    REM = "REM睡眠"


@dataclass
class WearableData:
    timestamp: datetime
    heart_rate: int
    heart_rate_variability: float
    blood_oxygen_saturation: float
    systolic_blood_pressure: Optional[int]
    diastolic_blood_pressure: Optional[int]
    steps: int
    calories_burned: float
    distance_km: float
    active_minutes: int
    skin_temperature: float
    stress_level: int
    activity_level: ActivityLevel
    sleep_stage: Optional[SleepStage]
    accelerometer_data: Tuple[float, float, float]
    gyroscope_data: Tuple[float, float, float]


@dataclass
class HealthMetrics:
    average_heart_rate: float
    resting_heart_rate: int
    heart_rate_variability_avg: float
    average_blood_oxygen: float
    total_steps: int
    total_calories: float
    total_distance: float
    total_active_minutes: int
    average_skin_temp: float
    average_stress_level: float
    sleep_summary: Optional[Dict]
    activity_breakdown: Dict[str, int]
    health_score: float


class WearableSimulator:
    BASE_HEART_RATE = 72
    MIN_HEART_RATE = 40
    MAX_HEART_RATE = 180
    
    BASE_HRV = 50.0
    BASE_SPO2 = 98.0
    MIN_SPO2 = 90.0
    
    BASE_SKIN_TEMP = 32.0
    MIN_SKIN_TEMP = 30.0
    MAX_SKIN_TEMP = 35.0
    
    STEPS_PER_MINUTE_REST = 0
    STEPS_PER_MINUTE_LIGHT = 30
    STEPS_PER_MINUTE_MODERATE = 80
    STEPS_PER_MINUTE_INTENSE = 140
    
    CALORIES_PER_STEP = 0.04
    DISTANCE_PER_STEP_KM = 0.0008
    
    def __init__(self, user_profile: Optional[Dict] = None):
        self.user_profile = user_profile or {
            "age": 30,
            "weight_kg": 70,
            "height_cm": 175,
            "gender": "male",
            "base_fitness_level": "moderate"
        }
        
        self.current_activity = ActivityLevel.RESTING
        self.current_sleep_stage = None
        self.last_update = datetime.now()
        
        self._initialize_baselines()
        
        self.heart_rate_history: List[int] = []
        self.hrv_history: List[float] = []
        self.spo2_history: List[float] = []
        
        logger.info("可穿戴设备模拟器初始化完成")
    
    def _initialize_baselines(self):
        age = self.user_profile.get("age", 30)
        fitness = self.user_profile.get("base_fitness_level", "moderate")
        
        if fitness == "high":
            self.resting_hr_base = max(45, 65 - age * 0.2)
        elif fitness == "low":
            self.resting_hr_base = min(85, 75 + age * 0.1)
        else:
            self.resting_hr_base = 72 - age * 0.15
        
        self.hrv_base = 50.0 + (100 - age) * 0.3
        self.spo2_base = 98.0
        
        if fitness == "high":
            self.stress_base = 20
        elif fitness == "low":
            self.stress_base = 60
        else:
            self.stress_base = 40
    
    def _simulate_heart_rate(self) -> int:
        if self.current_sleep_stage:
            if self.current_sleep_stage == SleepStage.DEEP:
                base = self.resting_hr_base - 8
            elif self.current_sleep_stage == SleepStage.REM:
                base = self.resting_hr_base + 5
            else:
                base = self.resting_hr_base - 3
        else:
            if self.current_activity == ActivityLevel.RESTING:
                base = self.resting_hr_base
            elif self.current_activity == ActivityLevel.LIGHT:
                base = self.resting_hr_base + 20
            elif self.current_activity == ActivityLevel.MODERATE:
                base = self.resting_hr_base + 50
            else:
                base = self.resting_hr_base + 80
        
        variation = random.randint(-5, 5)
        heart_rate = int(base + variation)
        
        return max(self.MIN_HEART_RATE, min(self.MAX_HEART_RATE, heart_rate))
    
    def _simulate_hrv(self, heart_rate: int) -> float:
        hr_ratio = heart_rate / self.resting_hr_base
        base_hrv = self.hrv_base / (1 + (hr_ratio - 1) * 0.5)
        
        variation = random.uniform(-5, 5)
        hrv = base_hrv + variation
        
        return max(10.0, min(100.0, hrv))
    
    def _simulate_spo2(self) -> float:
        base = self.spo2_base
        
        if self.current_activity == ActivityLevel.INTENSE:
            base -= 2.0
        elif self.current_sleep_stage == SleepStage.DEEP:
            base -= 0.5
        
        variation = random.uniform(-0.5, 0.5)
        spo2 = base + variation
        
        return max(self.MIN_SPO2, min(100.0, spo2))
    
    def _simulate_blood_pressure(self) -> Tuple[Optional[int], Optional[int]]:
        age = self.user_profile.get("age", 30)
        base_systolic = 110 + age * 0.3
        base_diastolic = 70 + age * 0.15
        
        if self.current_activity == ActivityLevel.INTENSE:
            base_systolic += 30
            base_diastolic += 10
        elif self.current_activity == ActivityLevel.MODERATE:
            base_systolic += 15
            base_diastolic += 5
        
        if random.random() < 0.7:
            systolic = int(base_systolic + random.randint(-5, 5))
            diastolic = int(base_diastolic + random.randint(-3, 3))
            return systolic, diastolic
        return None, None
    
    def _simulate_steps(self, duration_seconds: float) -> int:
        if self.current_sleep_stage:
            return 0
        
        if self.current_activity == ActivityLevel.RESTING:
            steps_per_min = self.STEPS_PER_MINUTE_REST
        elif self.current_activity == ActivityLevel.LIGHT:
            steps_per_min = self.STEPS_PER_MINUTE_LIGHT
        elif self.current_activity == ActivityLevel.MODERATE:
            steps_per_min = self.STEPS_PER_MINUTE_MODERATE
        else:
            steps_per_min = self.STEPS_PER_MINUTE_INTENSE
        
        minutes = duration_seconds / 60.0
        base_steps = int(steps_per_min * minutes)
        variation = random.randint(-int(base_steps * 0.1), int(base_steps * 0.1))
        
        return max(0, base_steps + variation)
    
    def _simulate_skin_temperature(self) -> float:
        base = self.BASE_SKIN_TEMP
        
        if self.current_activity == ActivityLevel.INTENSE:
            base += 1.5
        elif self.current_activity == ActivityLevel.MODERATE:
            base += 0.8
        elif self.current_sleep_stage:
            base -= 0.5
        
        variation = random.uniform(-0.2, 0.2)
        temp = base + variation
        
        return max(self.MIN_SKIN_TEMP, min(self.MAX_SKIN_TEMP, temp))
    
    def _simulate_stress_level(self) -> int:
        base = self.stress_base
        
        if self.current_activity == ActivityLevel.INTENSE:
            base += 20
        elif self.current_activity == ActivityLevel.MODERATE:
            base += 10
        elif self.current_sleep_stage:
            base -= 15
        
        variation = random.randint(-5, 5)
        stress = base + variation
        
        return max(0, min(100, stress))
    
    def _simulate_accelerometer(self) -> Tuple[float, float, float]:
        if self.current_activity == ActivityLevel.RESTING:
            base_intensity = 0.1
        elif self.current_activity == ActivityLevel.LIGHT:
            base_intensity = 0.5
        elif self.current_activity == ActivityLevel.MODERATE:
            base_intensity = 1.5
        else:
            base_intensity = 3.0
        
        x = random.uniform(-base_intensity, base_intensity)
        y = random.uniform(-base_intensity, base_intensity) + 1.0
        z = random.uniform(-base_intensity, base_intensity)
        
        return (round(x, 3), round(y, 3), round(z, 3))
    
    def _simulate_gyroscope(self) -> Tuple[float, float, float]:
        if self.current_activity in [ActivityLevel.RESTING, ActivityLevel.LIGHT]:
            intensity = 0.1
        elif self.current_activity == ActivityLevel.MODERATE:
            intensity = 0.5
        else:
            intensity = 1.5
        
        x = random.uniform(-intensity, intensity)
        y = random.uniform(-intensity, intensity)
        z = random.uniform(-intensity, intensity)
        
        return (round(x, 3), round(y, 3), round(z, 3))
    
    def set_activity_level(self, activity: ActivityLevel):
        self.current_activity = activity
        logger.debug(f"活动级别设置为: {activity.value}")
    
    def set_sleep_stage(self, stage: Optional[SleepStage]):
        self.current_sleep_stage = stage
        if stage:
            logger.debug(f"睡眠阶段设置为: {stage.value}")
        else:
            logger.debug("退出睡眠模式")
    
    def get_reading(self, duration_seconds: float = 1.0) -> WearableData:
        timestamp = datetime.now()
        
        heart_rate = self._simulate_heart_rate()
        hrv = self._simulate_hrv(heart_rate)
        spo2 = self._simulate_spo2()
        systolic, diastolic = self._simulate_blood_pressure()
        steps = self._simulate_steps(duration_seconds)
        skin_temp = self._simulate_skin_temperature()
        stress = self._simulate_stress_level()
        accel = self._simulate_accelerometer()
        gyro = self._simulate_gyroscope()
        
        calories = steps * self.CALORIES_PER_STEP
        distance = steps * self.DISTANCE_PER_STEP_KM
        active_minutes = int(duration_seconds / 60) if self.current_activity != ActivityLevel.RESTING else 0
        
        self.heart_rate_history.append(heart_rate)
        self.hrv_history.append(hrv)
        self.spo2_history.append(spo2)
        
        max_history = 1000
        if len(self.heart_rate_history) > max_history:
            self.heart_rate_history = self.heart_rate_history[-max_history:]
            self.hrv_history = self.hrv_history[-max_history:]
            self.spo2_history = self.spo2_history[-max_history:]
        
        return WearableData(
            timestamp=timestamp,
            heart_rate=heart_rate,
            heart_rate_variability=hrv,
            blood_oxygen_saturation=spo2,
            systolic_blood_pressure=systolic,
            diastolic_blood_pressure=diastolic,
            steps=steps,
            calories_burned=calories,
            distance_km=distance,
            active_minutes=active_minutes,
            skin_temperature=skin_temp,
            stress_level=stress,
            activity_level=self.current_activity,
            sleep_stage=self.current_sleep_stage,
            accelerometer_data=accel,
            gyroscope_data=gyro,
        )
    
    def calculate_health_metrics(self, readings: List[WearableData]) -> HealthMetrics:
        if not readings:
            return HealthMetrics(
                average_heart_rate=0,
                resting_heart_rate=0,
                heart_rate_variability_avg=0,
                average_blood_oxygen=0,
                total_steps=0,
                total_calories=0,
                total_distance=0,
                total_active_minutes=0,
                average_skin_temp=0,
                average_stress_level=0,
                sleep_summary=None,
                activity_breakdown={},
                health_score=0.5
            )
        
        heart_rates = [r.heart_rate for r in readings]
        hrvs = [r.heart_rate_variability for r in readings]
        spo2s = [r.blood_oxygen_saturation for r in readings]
        temps = [r.skin_temperature for r in readings]
        stresses = [r.stress_level for r in readings]
        
        resting_hrs = [
            r.heart_rate for r in readings
            if r.activity_level == ActivityLevel.RESTING
        ]
        resting_heart_rate = int(sum(resting_hrs) / len(resting_hrs)) if resting_hrs else int(min(heart_rates))
        
        sleep_readings = [r for r in readings if r.sleep_stage]
        sleep_summary = None
        if sleep_readings:
            sleep_summary = {
                "total_minutes": len(sleep_readings),
                "deep_sleep_minutes": len([r for r in sleep_readings if r.sleep_stage == SleepStage.DEEP]),
                "light_sleep_minutes": len([r for r in sleep_readings if r.sleep_stage == SleepStage.LIGHT]),
                "rem_sleep_minutes": len([r for r in sleep_readings if r.sleep_stage == SleepStage.REM]),
                "awake_minutes": len([r for r in sleep_readings if r.sleep_stage == SleepStage.WAKE]),
            }
        
        activity_breakdown = {}
        for activity in ActivityLevel:
            activity_breakdown[activity.value] = len(
                [r for r in readings if r.activity_level == activity]
            )
        
        avg_hr = sum(heart_rates) / len(heart_rates)
        avg_hrv = sum(hrvs) / len(hrvs)
        avg_spo2 = sum(spo2s) / len(spo2s)
        avg_temp = sum(temps) / len(temps)
        avg_stress = sum(stresses) / len(stresses)
        
        total_steps = sum(r.steps for r in readings)
        total_calories = sum(r.calories_burned for r in readings)
        total_distance = sum(r.distance_km for r in readings)
        total_active = sum(r.active_minutes for r in readings)
        
        health_score = self._calculate_health_score(
            avg_hr=avg_hr,
            resting_hr=resting_heart_rate,
            avg_hrv=avg_hrv,
            avg_spo2=avg_spo2,
            avg_stress=avg_stress,
            total_steps=total_steps,
            sleep_summary=sleep_summary,
        )
        
        return HealthMetrics(
            average_heart_rate=round(avg_hr, 1),
            resting_heart_rate=resting_heart_rate,
            heart_rate_variability_avg=round(avg_hrv, 1),
            average_blood_oxygen=round(avg_spo2, 1),
            total_steps=total_steps,
            total_calories=round(total_calories, 1),
            total_distance=round(total_distance, 2),
            total_active_minutes=total_active,
            average_skin_temp=round(avg_temp, 1),
            average_stress_level=round(avg_stress, 1),
            sleep_summary=sleep_summary,
            activity_breakdown=activity_breakdown,
            health_score=round(health_score, 2),
        )
    
    def _calculate_health_score(self, avg_hr: float, resting_hr: int,
                                 avg_hrv: float, avg_spo2: float,
                                 avg_stress: float, total_steps: int,
                                 sleep_summary: Optional[Dict]) -> float:
        scores = []
        
        if 60 <= avg_hr <= 80:
            scores.append(1.0)
        elif 50 <= avg_hr <= 90:
            scores.append(0.7)
        else:
            scores.append(0.4)
        
        if resting_hr <= 65:
            scores.append(1.0)
        elif resting_hr <= 75:
            scores.append(0.8)
        else:
            scores.append(0.5)
        
        if avg_hrv >= 60:
            scores.append(1.0)
        elif avg_hrv >= 40:
            scores.append(0.7)
        else:
            scores.append(0.4)
        
        if avg_spo2 >= 97:
            scores.append(1.0)
        elif avg_spo2 >= 95:
            scores.append(0.8)
        else:
            scores.append(0.5)
        
        if avg_stress <= 30:
            scores.append(1.0)
        elif avg_stress <= 50:
            scores.append(0.7)
        else:
            scores.append(0.4)
        
        if total_steps >= 10000:
            scores.append(1.0)
        elif total_steps >= 7000:
            scores.append(0.8)
        elif total_steps >= 5000:
            scores.append(0.6)
        else:
            scores.append(0.3)
        
        if sleep_summary:
            deep_ratio = sleep_summary["deep_sleep_minutes"] / max(1, sleep_summary["total_minutes"])
            if deep_ratio >= 0.25:
                scores.append(1.0)
            elif deep_ratio >= 0.15:
                scores.append(0.7)
            else:
                scores.append(0.4)
        
        return sum(scores) / len(scores)
    
    def generate_daily_data(self, num_readings: int = 1440) -> List[WearableData]:
        readings = []
        current_activity = ActivityLevel.RESTING
        in_sleep = False
        sleep_stage = SleepStage.LIGHT
        
        for i in range(num_readings):
            hour = (i // 60) % 24
            
            if 22 <= hour or hour < 6:
                in_sleep = True
                if random.random() < 0.1:
                    stages = [SleepStage.LIGHT, SleepStage.DEEP, SleepStage.REM, SleepStage.WAKE]
                    weights = [0.4, 0.25, 0.25, 0.1]
                    sleep_stage = random.choices(stages, weights=weights)[0]
            else:
                in_sleep = False
                
                if random.random() < 0.05:
                    activities = [ActivityLevel.RESTING, ActivityLevel.LIGHT, 
                                  ActivityLevel.MODERATE, ActivityLevel.INTENSE]
                    weights = [0.4, 0.3, 0.2, 0.1]
                    current_activity = random.choices(activities, weights=weights)[0]
            
            self.current_activity = current_activity
            self.current_sleep_stage = sleep_stage if in_sleep else None
            
            reading = self.get_reading(duration_seconds=60.0)
            readings.append(reading)
        
        return readings
