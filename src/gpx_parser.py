import gpxpy
import gpxpy.gpx
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime


EARTH_RADIUS = 6371000


@dataclass
class TrackPoint:
    latitude: float
    longitude: float
    elevation: Optional[float]
    time: Optional[datetime]
    power: Optional[int]
    heart_rate: Optional[int]
    cadence: Optional[int]
    distance: Optional[float] = None


@dataclass
class TrackSummary:
    total_distance: float
    total_time: float
    avg_speed: float
    avg_power: Optional[float]
    avg_heart_rate: Optional[float]
    avg_cadence: Optional[float]
    max_elevation: Optional[float]
    min_elevation: Optional[float]
    elevation_gain: Optional[float]


class GPXParser:
    def __init__(self):
        self.track_points: List[TrackPoint] = []
        self.summary: Optional[TrackSummary] = None
        self.gpx: Optional[gpxpy.gpx.GPX] = None

    def parse_file(self, filepath: str) -> pd.DataFrame:
        with open(filepath, 'r', encoding='utf-8') as f:
            self.gpx = gpxpy.parse(f)
        
        self.track_points = []
        
        for track in self.gpx.tracks:
            for segment in track.segments:
                for point in segment.points:
                    track_point = self._parse_point(point)
                    self.track_points.append(track_point)
        
        self._calculate_distances_vectorized()
        self._calculate_summary()
        
        return self.to_dataframe()

    def _parse_point(self, point: gpxpy.gpx.GPXTrackPoint) -> TrackPoint:
        power = None
        heart_rate = None
        cadence = None
        
        if point.extensions:
            for ext in point.extensions:
                extracted = self._extract_all_extensions(ext)
                power = extracted.get('power') or power
                heart_rate = extracted.get('heart_rate') or heart_rate
                cadence = extracted.get('cadence') or cadence
        
        return TrackPoint(
            latitude=point.latitude,
            longitude=point.longitude,
            elevation=point.elevation,
            time=point.time,
            power=power,
            heart_rate=heart_rate,
            cadence=cadence
        )

    def _extract_all_extensions(self, element) -> Dict[str, Optional[int]]:
        result = {}
        
        def _get_local_tag(tag: str) -> str:
            if '}' in tag:
                return tag.split('}', 1)[1].lower()
            return tag.lower()
        
        def _search_element(elem):
            tag = _get_local_tag(elem.tag)
            
            if elem.text and elem.text.strip():
                if tag == 'power':
                    try:
                        result['power'] = int(float(elem.text.strip()))
                    except (ValueError, TypeError):
                        pass
                elif tag in ['hr', 'heartrate', 'heart_rate', 'heartratebpm']:
                    try:
                        result['heart_rate'] = int(float(elem.text.strip()))
                    except (ValueError, TypeError):
                        pass
                elif tag in ['cad', 'cadence', 'runcadence']:
                    try:
                        result['cadence'] = int(float(elem.text.strip()))
                    except (ValueError, TypeError):
                        pass
            
            for child in elem:
                _search_element(child)
        
        _search_element(element)
        return result

    def _extract_extension(self, extension, tag_name: str) -> Optional[int]:
        for child in extension:
            if tag_name in child.tag.lower():
                try:
                    return int(float(child.text))
                except (ValueError, TypeError):
                    return None
        return None

    def _calculate_distances_vectorized(self):
        if len(self.track_points) < 2:
            if len(self.track_points) == 1:
                self.track_points[0].distance = 0.0
            return
        
        n = len(self.track_points)
        
        latitudes = np.array([p.latitude for p in self.track_points], dtype=np.float64)
        longitudes = np.array([p.longitude for p in self.track_points], dtype=np.float64)
        
        lat_rad = np.radians(latitudes)
        lon_rad = np.radians(longitudes)
        
        lat1 = lat_rad[:-1]
        lat2 = lat_rad[1:]
        lon1 = lon_rad[:-1]
        lon2 = lon_rad[1:]
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        
        segment_distances = EARTH_RADIUS * c
        
        cumulative_distances = np.concatenate([[0.0], np.cumsum(segment_distances)])
        
        for i, point in enumerate(self.track_points):
            point.distance = cumulative_distances[i]

    def _calculate_summary(self):
        if not self.track_points:
            self.summary = None
            return
        
        elevations = np.array([p.elevation for p in self.track_points], dtype=np.float64)
        powers = np.array([p.power for p in self.track_points], dtype=np.float64)
        heart_rates = np.array([p.heart_rate for p in self.track_points], dtype=np.float64)
        cadences = np.array([p.cadence for p in self.track_points], dtype=np.float64)
        
        total_distance = self.track_points[-1].distance if self.track_points else 0.0
        total_time = self._calculate_total_time_vectorized()
        
        elevation_gain = self._calculate_elevation_gain_vectorized()
        
        valid_elevations = elevations[~np.isnan(elevations)]
        valid_powers = powers[~np.isnan(powers)]
        valid_hrs = heart_rates[~np.isnan(heart_rates)]
        valid_cadences = cadences[~np.isnan(cadences)]
        
        self.summary = TrackSummary(
            total_distance=total_distance / 1000 if total_distance else 0.0,
            total_time=total_time / 3600 if total_time else 0.0,
            avg_speed=(total_distance / total_time) * 3.6 if total_time > 0 else 0.0,
            avg_power=np.mean(valid_powers) if len(valid_powers) > 0 else None,
            avg_heart_rate=np.mean(valid_hrs) if len(valid_hrs) > 0 else None,
            avg_cadence=np.mean(valid_cadences) if len(valid_cadences) > 0 else None,
            max_elevation=np.max(valid_elevations) if len(valid_elevations) > 0 else None,
            min_elevation=np.min(valid_elevations) if len(valid_elevations) > 0 else None,
            elevation_gain=elevation_gain
        )

    def _calculate_total_time_vectorized(self) -> float:
        if len(self.track_points) < 2:
            return 0.0
        
        times = np.array([p.time for p in self.track_points], dtype=object)
        
        valid_mask = np.array([t is not None for t in times], dtype=bool)
        
        if np.sum(valid_mask) < 2:
            return float(len(self.track_points) - 1)
        
        valid_times = times[valid_mask]
        
        time_deltas = np.diff(valid_times)
        
        total_seconds = np.sum([delta.total_seconds() for delta in time_deltas])
        
        return float(total_seconds)

    def _calculate_elevation_gain_vectorized(self) -> float:
        if len(self.track_points) < 2:
            return 0.0
        
        elevations = np.array([p.elevation for p in self.track_points], dtype=np.float64)
        
        valid_mask = ~np.isnan(elevations)
        
        if np.sum(valid_mask) < 2:
            return 0.0
        
        valid_indices = np.where(valid_mask)[0]
        
        if len(valid_indices) < 2:
            return 0.0
        
        valid_elevations = elevations[valid_indices]
        
        elevation_diffs = np.diff(valid_elevations)
        
        gains = elevation_diffs[elevation_diffs > 0]
        
        total_gain = np.sum(gains)
        
        return float(total_gain)

    def to_dataframe(self) -> pd.DataFrame:
        data = {
            'time': [p.time for p in self.track_points],
            'latitude': [p.latitude for p in self.track_points],
            'longitude': [p.longitude for p in self.track_points],
            'elevation': [p.elevation for p in self.track_points],
            'distance': [p.distance for p in self.track_points],
            'power': [p.power for p in self.track_points],
            'heart_rate': [p.heart_rate for p in self.track_points],
            'cadence': [p.cadence for p in self.track_points]
        }
        
        df = pd.DataFrame(data)
        
        df['elapsed_time'] = df.index
        if df['time'].notna().any():
            valid_times = df['time'].dropna()
            if len(valid_times) >= 2:
                first_valid_time = valid_times.iloc[0]
                df['elapsed_time'] = (df['time'] - first_valid_time).dt.total_seconds()
        
        return df

    def get_summary(self) -> Optional[TrackSummary]:
        return self.summary
