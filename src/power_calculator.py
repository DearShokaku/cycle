import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class PowerMetrics:
    ftp: float
    np: Optional[float]
    ap: Optional[float]
    tss: Optional[float]
    if_value: Optional[float]
    vi: Optional[float]
    duration_hours: float
    total_work: Optional[float]
    intensity_factor_description: str
    tss_description: str


class PowerCalculator:
    WINDOW_SIZE = 30
    
    def __init__(self, ftp: float = 200.0):
        self.ftp = ftp
        self.power_data: Optional[np.ndarray] = None
        self.metrics: Optional[PowerMetrics] = None

    def set_ftp(self, ftp: float):
        if ftp <= 0:
            raise ValueError("FTP must be a positive number")
        self.ftp = ftp

    def calculate_metrics(self, power_data: pd.Series, duration_seconds: float) -> PowerMetrics:
        valid_power = power_data.dropna().values
        
        if len(valid_power) == 0:
            return PowerMetrics(
                ftp=self.ftp,
                np=None,
                ap=None,
                tss=None,
                if_value=None,
                vi=None,
                duration_hours=duration_seconds / 3600,
                total_work=None,
                intensity_factor_description="No data",
                tss_description="No data"
            )
        
        self.power_data = valid_power
        
        ap = float(np.mean(valid_power))
        np_value = self._calculate_normalized_power(valid_power)
        
        if_value = np_value / self.ftp if np_value and self.ftp > 0 else None
        vi = np_value / ap if np_value and ap > 0 else None
        
        total_work = self._calculate_total_work(valid_power)
        
        tss = self._calculate_tss(np_value, duration_seconds, if_value)
        
        intensity_factor_desc = self._describe_intensity_factor(if_value)
        tss_desc = self._describe_tss(tss)
        
        self.metrics = PowerMetrics(
            ftp=self.ftp,
            np=np_value,
            ap=ap,
            tss=tss,
            if_value=if_value,
            vi=vi,
            duration_hours=duration_seconds / 3600,
            total_work=total_work,
            intensity_factor_description=intensity_factor_desc,
            tss_description=tss_desc
        )
        
        return self.metrics

    def _calculate_normalized_power(self, power: np.ndarray) -> Optional[float]:
        if len(power) < self.WINDOW_SIZE:
            return float(np.mean(power))
        
        rolling_means = []
        for i in range(len(power) - self.WINDOW_SIZE + 1):
            window = power[i:i + self.WINDOW_SIZE]
            rolling_means.append(np.mean(window))
        
        rolling_means = np.array(rolling_means)
        
        fourth_power = rolling_means ** 4
        mean_fourth = np.mean(fourth_power)
        np_value = mean_fourth ** 0.25
        
        return float(np_value)

    def _calculate_total_work(self, power: np.ndarray) -> Optional[float]:
        work = np.sum(power)
        return float(work / 1000)

    def _calculate_tss(self, np_value: Optional[float], duration_seconds: float, 
                       if_value: Optional[float]) -> Optional[float]:
        if np_value is None or if_value is None or self.ftp <= 0:
            return None
        
        duration_hours = duration_seconds / 3600
        
        tss = (duration_seconds * np_value * if_value) / (self.ftp * 3600) * 100
        
        return float(tss)

    def _describe_intensity_factor(self, if_value: Optional[float]) -> str:
        if if_value is None:
            return "No data"
        
        if if_value < 0.6:
            return "非常轻松 - 恢复骑"
        elif if_value < 0.75:
            return "轻松 - 耐力骑"
        elif if_value < 0.85:
            return "中等强度 - 节奏骑"
        elif if_value < 0.95:
            return "高强度 - 阈值骑"
        elif if_value < 1.05:
            return "非常高强度 - 间歇训练"
        else:
            return "极高强度 - 全力冲刺"

    def _describe_tss(self, tss: Optional[float]) -> str:
        if tss is None:
            return "No data"
        
        if tss < 30:
            return "非常低 - 基本无压力"
        elif tss < 60:
            return "低 - 轻度压力，恢复快"
        elif tss < 100:
            return "中等 - 有压力，需要适当恢复"
        elif tss < 150:
            return "高 - 较大压力，需要恢复"
        elif tss < 200:
            return "很高 - 很大压力，需要充分恢复"
        else:
            return "极高 - 极限压力，需要长时间恢复"

    def calculate_power_profile(self, power_data: pd.Series) -> Dict[str, Dict]:
        valid_power = power_data.dropna()
        
        if len(valid_power) == 0:
            return {}
        
        durations = {
            '5秒': 5,
            '30秒': 30,
            '1分钟': 60,
            '5分钟': 300,
            '10分钟': 600,
            '20分钟': 1200,
            '30分钟': 1800,
            '60分钟': 3600
        }
        
        profile = {}
        
        for name, seconds in durations.items():
            best_power = self._find_best_power(valid_power.values, seconds)
            
            if best_power:
                power_percentage = (best_power / self.ftp * 100) if self.ftp > 0 else None
                
                profile[name] = {
                    'duration_seconds': seconds,
                    'best_power': best_power,
                    'ftp_percentage': power_percentage,
                    'classification': self._classify_power_output(best_power)
                }
        
        return profile

    def _find_best_power(self, power: np.ndarray, duration_seconds: int) -> Optional[float]:
        if len(power) < duration_seconds:
            return float(np.mean(power)) if len(power) > 0 else None
        
        best_avg = 0
        
        for i in range(len(power) - duration_seconds + 1):
            window = power[i:i + duration_seconds]
            avg = np.mean(window)
            if avg > best_avg:
                best_avg = avg
        
        return float(best_avg)

    def _classify_power_output(self, power: float) -> str:
        if self.ftp <= 0:
            return "未知"
        
        ratio = power / self.ftp
        
        if ratio < 0.55:
            return "主动恢复区"
        elif ratio < 0.75:
            return "耐力区"
        elif ratio < 0.90:
            return "节奏区"
        elif ratio < 1.05:
            return "阈值区"
        elif ratio < 1.20:
            return "VO2MAX区"
        elif ratio < 1.50:
            return "无氧区"
        else:
            return "冲刺区"

    def get_metrics_dict(self) -> Dict:
        if self.metrics is None:
            return {}
        
        return {
            'FTP': self.metrics.ftp,
            '标准化功率 (NP)': self.metrics.np,
            '平均功率 (AP)': self.metrics.ap,
            '训练压力分数 (TSS)': self.metrics.tss,
            '强度因子 (IF)': self.metrics.if_value,
            '变异系数 (VI)': self.metrics.vi,
            '总功 (kJ)': self.metrics.total_work,
            '骑行时长 (小时)': self.metrics.duration_hours,
            '强度描述': self.metrics.intensity_factor_description,
            '压力描述': self.metrics.tss_description
        }
