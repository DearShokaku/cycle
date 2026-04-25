import gpxpy
import gpxpy.gpx
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime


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
        
        self._calculate_distances()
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

    def _calculate_distances(self):
        if len(self.track_points) < 2:
            return
        
        self.track_points[0].distance = 0.0
        
        for i in range(1, len(self.track_points)):
            prev = self.track_points[i-1]
            curr = self.track_points[i]
            
            dist = self._haversine_distance(
                prev.latitude, prev.longitude,
                curr.latitude, curr.longitude
            )
            
            curr.distance = prev.distance + dist

    def _haversine_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        import math
        R = 6371000
        lat1_rad = math.radians(lat1)
        lat2_rad = math.radians(lat2)
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        
        a = math.sin(dlat/2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon/2)**2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        
        return R * c

    def _calculate_summary(self):
        if not self.track_points:
            self.summary = None
            return
        
        elevations = [p.elevation for p in self.track_points if p.elevation is not None]
        powers = [p.power for p in self.track_points if p.power is not None]
        heart_rates = [p.heart_rate for p in self.track_points if p.heart_rate is not None]
        cadences = [p.cadence for p in self.track_points if p.cadence is not None]
        
        total_distance = self.track_points[-1].distance if self.track_points else 0
        total_time = self._calculate_total_time()
        
        elevation_gain = self._calculate_elevation_gain()
        
        self.summary = TrackSummary(
            total_distance=total_distance / 1000,
            total_time=total_time / 3600,
            avg_speed=(total_distance / total_time) * 3.6 if total_time > 0 else 0,
            avg_power=sum(powers) / len(powers) if powers else None,
            avg_heart_rate=sum(heart_rates) / len(heart_rates) if heart_rates else None,
            avg_cadence=sum(cadences) / len(cadences) if cadences else None,
            max_elevation=max(elevations) if elevations else None,
            min_elevation=min(elevations) if elevations else None,
            elevation_gain=elevation_gain
        )

    def _calculate_total_time(self) -> float:
        if len(self.track_points) < 2:
            return 0
        
        first_time = self.track_points[0].time
        last_time = self.track_points[-1].time
        
        if first_time and last_time:
            return (last_time - first_time).total_seconds()
        
        return (len(self.track_points) - 1)

    def _calculate_elevation_gain(self) -> float:
        if len(self.track_points) < 2:
            return 0
        
        gain = 0.0
        for i in range(1, len(self.track_points)):
            prev_elev = self.track_points[i-1].elevation
            curr_elev = self.track_points[i].elevation
            
            if prev_elev is not None and curr_elev is not None:
                diff = curr_elev - prev_elev
                if diff > 0:
                    gain += diff
        
        return gain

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
            df['elapsed_time'] = (df['time'] - df['time'].iloc[0]).dt.total_seconds()
        
        return df

    def get_summary(self) -> Optional[TrackSummary]:
        return self.summary
