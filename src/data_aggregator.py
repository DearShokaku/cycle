import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class IntervalStats:
    start_index: int
    end_index: int
    start_time: float
    end_time: float
    duration: float
    avg_power: Optional[float]
    max_power: Optional[float]
    avg_heart_rate: Optional[float]
    max_heart_rate: Optional[float]
    avg_cadence: Optional[float]
    max_cadence: Optional[float]
    avg_speed: Optional[float]
    distance: Optional[float]
    elevation_gain: Optional[float]


class DataAggregator:
    def __init__(self):
        self.df: Optional[pd.DataFrame] = None
        self.intervals: List[IntervalStats] = []

    def set_dataframe(self, df: pd.DataFrame):
        self.df = df.copy()
        self._preprocess_data()

    def _preprocess_data(self):
        if self.df is None:
            return
        
        if 'elapsed_time' not in self.df.columns:
            self.df['elapsed_time'] = self.df.index
        
        if 'speed' not in self.df.columns and 'distance' in self.df.columns:
            self.df['speed'] = self.df['distance'].diff() / self.df['elapsed_time'].diff()
            self.df['speed'] = self.df['speed'] * 3.6
            self.df.loc[0, 'speed'] = 0
            self.df['speed'] = self.df['speed'].fillna(0)

    def aggregate_by_time(self, interval_seconds: int = 60) -> pd.DataFrame:
        if self.df is None:
            return pd.DataFrame()
        
        df = self.df.copy()
        df['time_bin'] = (df['elapsed_time'] // interval_seconds) * interval_seconds
        
        agg_dict = {
            'power': ['mean', 'max', 'min'],
            'heart_rate': ['mean', 'max', 'min'],
            'cadence': ['mean', 'max', 'min'],
            'elevation': ['mean', 'max', 'min'],
            'distance': ['last'],
            'speed': ['mean', 'max'],
            'elapsed_time': ['first', 'last']
        }
        
        result = df.groupby('time_bin').agg(agg_dict)
        result.columns = ['_'.join(col).strip() for col in result.columns.values]
        result = result.reset_index()
        
        return result

    def get_power_zones(self, ftp: float) -> Dict[str, Dict]:
        if self.df is None or 'power' not in self.df.columns:
            return {}
        
        df = self.df.dropna(subset=['power'])
        
        zones = {
            'Zone 1 (Recovery)': {'min': 0, 'max': ftp * 0.55},
            'Zone 2 (Endurance)': {'min': ftp * 0.55, 'max': ftp * 0.75},
            'Zone 3 (Tempo)': {'min': ftp * 0.75, 'max': ftp * 0.90},
            'Zone 4 (Threshold)': {'min': ftp * 0.90, 'max': ftp * 1.05},
            'Zone 5 (VO2 Max)': {'min': ftp * 1.05, 'max': ftp * 1.20},
            'Zone 6 (Anaerobic)': {'min': ftp * 1.20, 'max': ftp * 1.50},
            'Zone 7 (Sprint)': {'min': ftp * 1.50, 'max': float('inf')}
        }
        
        zone_stats = {}
        total_time = len(df)
        
        for zone_name, zone_range in zones.items():
            mask = (df['power'] >= zone_range['min']) & (df['power'] < zone_range['max'])
            time_in_zone = mask.sum()
            zone_stats[zone_name] = {
                'time_seconds': time_in_zone,
                'time_percentage': (time_in_zone / total_time * 100) if total_time > 0 else 0,
                'min_power': zone_range['min'],
                'max_power': zone_range['max']
            }
        
        return zone_stats

    def get_best_interval(self, duration_seconds: int, metric: str = 'power') -> Optional[IntervalStats]:
        if self.df is None or metric not in self.df.columns:
            return None
        
        df = self.df.dropna(subset=[metric])
        
        if len(df) < 2:
            return None
        
        best_avg = -1
        best_start_idx = 0
        
        time_col = 'elapsed_time'
        if time_col not in df.columns:
            time_col = df.index.name if df.index.name else 'index'
        
        for i in range(len(df)):
            start_time = df.iloc[i][time_col]
            end_time = start_time + duration_seconds
            
            window = df[(df[time_col] >= start_time) & (df[time_col] <= end_time)]
            
            if len(window) > 0:
                avg_value = window[metric].mean()
                
                if avg_value > best_avg:
                    best_avg = avg_value
                    best_start_idx = i
        
        start_idx = df.index[best_start_idx]
        start_time = df.iloc[best_start_idx][time_col]
        end_time = start_time + duration_seconds
        
        window = df[(df[time_col] >= start_time) & (df[time_col] <= end_time)]
        
        if len(window) == 0:
            return None
        
        end_idx = window.index[-1]
        
        return IntervalStats(
            start_index=start_idx,
            end_index=end_idx,
            start_time=start_time,
            end_time=end_time,
            duration=duration_seconds,
            avg_power=window['power'].mean() if 'power' in window.columns else None,
            max_power=window['power'].max() if 'power' in window.columns else None,
            avg_heart_rate=window['heart_rate'].mean() if 'heart_rate' in window.columns else None,
            max_heart_rate=window['heart_rate'].max() if 'heart_rate' in window.columns else None,
            avg_cadence=window['cadence'].mean() if 'cadence' in window.columns else None,
            max_cadence=window['cadence'].max() if 'cadence' in window.columns else None,
            avg_speed=window['speed'].mean() if 'speed' in window.columns else None,
            distance=window['distance'].iloc[-1] - window['distance'].iloc[0] if 'distance' in window.columns else None,
            elevation_gain=self._calculate_elevation_gain(window)
        )

    def _calculate_elevation_gain(self, df: pd.DataFrame) -> Optional[float]:
        if 'elevation' not in df.columns:
            return None
        
        elevation = df['elevation'].dropna()
        if len(elevation) < 2:
            return 0
        
        gain = 0.0
        for i in range(1, len(elevation)):
            diff = elevation.iloc[i] - elevation.iloc[i-1]
            if diff > 0:
                gain += diff
        
        return gain

    def get_interval_by_indices(self, start_idx: int, end_idx: int) -> Optional[IntervalStats]:
        if self.df is None or start_idx >= len(self.df) or end_idx > len(self.df):
            return None
        
        window = self.df.iloc[start_idx:end_idx+1]
        
        if len(window) == 0:
            return None
        
        time_col = 'elapsed_time' if 'elapsed_time' in window.columns else window.index.name
        
        return IntervalStats(
            start_index=start_idx,
            end_index=end_idx,
            start_time=window.iloc[0][time_col],
            end_time=window.iloc[-1][time_col],
            duration=window.iloc[-1][time_col] - window.iloc[0][time_col],
            avg_power=window['power'].mean() if 'power' in window.columns else None,
            max_power=window['power'].max() if 'power' in window.columns else None,
            avg_heart_rate=window['heart_rate'].mean() if 'heart_rate' in window.columns else None,
            max_heart_rate=window['heart_rate'].max() if 'heart_rate' in window.columns else None,
            avg_cadence=window['cadence'].mean() if 'cadence' in window.columns else None,
            max_cadence=window['cadence'].max() if 'cadence' in window.columns else None,
            avg_speed=window['speed'].mean() if 'speed' in window.columns else None,
            distance=window['distance'].iloc[-1] - window['distance'].iloc[0] if 'distance' in window.columns else None,
            elevation_gain=self._calculate_elevation_gain(window)
        )

    def filter_by_power_range(self, min_power: float, max_power: float) -> pd.DataFrame:
        if self.df is None or 'power' not in self.df.columns:
            return pd.DataFrame()
        
        return self.df[(self.df['power'] >= min_power) & (self.df['power'] <= max_power)].copy()

    def get_summary_statistics(self) -> Dict:
        if self.df is None:
            return {}
        
        stats = {
            'total_samples': len(self.df),
        }
        
        numeric_cols = ['power', 'heart_rate', 'cadence', 'elevation', 'speed', 'distance']
        for col in numeric_cols:
            if col in self.df.columns:
                stats[f'{col}_mean'] = self.df[col].mean()
                stats[f'{col}_max'] = self.df[col].max()
                stats[f'{col}_min'] = self.df[col].min()
                stats[f'{col}_std'] = self.df[col].std()
        
        return stats
