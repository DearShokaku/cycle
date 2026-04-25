import sys
import os
import tempfile
from typing import Optional, Dict, List

import pandas as pd
import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QMenuBar, QMenu, QAction, QFileDialog, QLabel,
    QGroupBox, QGridLayout, QLineEdit, QPushButton, QTabWidget,
    QTableWidget, QTableWidgetItem, QHeaderView, QStatusBar,
    QMessageBox, QSpinBox, QFrame
)
from PyQt5.QtCore import Qt, QUrl, pyqtSignal
from PyQt5.QtGui import QFont, QColor
from PyQt5.QtWebEngineWidgets import QWebEngineView

from src.gpx_parser import GPXParser, TrackSummary
from src.data_aggregator import DataAggregator, IntervalStats
from src.power_calculator import PowerCalculator, PowerMetrics

import folium


class CustomPlotWidget(pg.PlotWidget):
    region_selected = pyqtSignal(int, int)
    
    def __init__(self, parent=None, y_min: float = 0, y_max_padding: float = 1.2):
        super().__init__(parent)
        self.setMenuEnabled(True)
        self.setBackground('w')
        
        self.pen_colors = {
            'power': (200, 50, 50),
            'heart_rate': (200, 50, 200),
            'cadence': (50, 150, 50),
            'elevation': (50, 100, 200),
            'speed': (200, 150, 50)
        }
        
        self.region = pg.LinearRegionItem()
        self.region.setZValue(10)
        self.region.sigRegionChanged.connect(self._on_region_changed)
        
        self.data_x = None
        self.data_df = None
        self.has_region = False
        self.start_idx = 0
        self.end_idx = 0
        
        self.x_min_limit = None
        self.x_max_limit = None
        self.y_min_limit = y_min
        self.y_max_limit = None
        self.y_max_padding = y_max_padding
        
        self.setMouseEnabled(x=True, y=True)
        self.enableAutoRange()

    def set_data(self, df: pd.DataFrame, x_col: str = 'elapsed_time'):
        self.data_df = df
        self.data_x = df[x_col].values
        
        if len(self.data_x) > 0:
            self.x_min_limit = self.data_x[0]
            self.x_max_limit = self.data_x[-1]
        
        self.clear()
        if self.has_region:
            self.removeItem(self.region)
            self.has_region = False
        
        self.enableAutoRange()

    def plot_curve(self, y_col: str, label: str, color=None):
        if self.data_df is None or y_col not in self.data_df.columns:
            return
        
        y_data = self.data_df[y_col].values
        
        valid_mask = ~pd.isna(y_data)
        if not np.any(valid_mask):
            return
        
        valid_y = y_data[valid_mask]
        if len(valid_y) > 0:
            self.y_max_limit = np.max(valid_y) * self.y_max_padding
        
        if color is None:
            color = self.pen_colors.get(y_col, (100, 100, 100))
        
        pen = pg.mkPen(color=color, width=2)
        self.plot(self.data_x, y_data, pen=pen, name=label)
        
        self.setLabel('left', label)
        self.setLabel('bottom', '时间 (秒)')
        
        self.addLegend()
        self.enableAutoRange()
        
        self._apply_zoom_limits()

    def _apply_zoom_limits(self):
        if self.x_min_limit is not None and self.x_max_limit is not None:
            x_padding = (self.x_max_limit - self.x_min_limit) * 0.05
            min_x_range = (self.x_max_limit - self.x_min_limit) * 0.02
            
            self.setXRange(
                self.x_min_limit - x_padding, 
                self.x_max_limit + x_padding,
                padding=0
            )
            
            self.getViewBox().setLimits(
                xMin=self.x_min_limit - x_padding,
                xMax=self.x_max_limit + x_padding,
                yMin=self.y_min_limit,
                yMax=self.y_max_limit if self.y_max_limit else None,
                minXRange=min_x_range
            )

    def wheelEvent(self, event):
        if self.data_x is None or len(self.data_x) < 2:
            super().wheelEvent(event)
            return
        
        view_box = self.getViewBox()
        current_range = view_box.viewRange()
        x_min, x_max = current_range[0]
        y_min, y_max = current_range[1]
        
        total_x_range = self.x_max_limit - self.x_min_limit if self.x_max_limit and self.x_min_limit else 1
        min_x_range = total_x_range * 0.02
        
        super().wheelEvent(event)
        
        new_range = view_box.viewRange()
        new_x_min, new_x_max = new_range[0]
        new_x_width = new_x_max - new_x_min
        
        if new_x_width < min_x_range:
            center = (new_x_min + new_x_max) / 2
            view_box.setXRange(center - min_x_range/2, center + min_x_range/2, padding=0)
        
        view_box.autoRange(padding=0.05)

    def enable_region_selection(self):
        if not self.has_region and self.data_x is not None:
            self.region.setBounds([self.data_x[0], self.data_x[-1]])
            self.region.setRegion([self.data_x[0], self.data_x[-1]])
            self.addItem(self.region)
            self.has_region = True

    def disable_region_selection(self):
        if self.has_region:
            self.removeItem(self.region)
            self.has_region = False

    def _on_region_changed(self):
        if not self.has_region or self.data_x is None:
            return
        
        region = self.region.getRegion()
        start_val, end_val = region
        
        start_idx = np.searchsorted(self.data_x, start_val)
        end_idx = np.searchsorted(self.data_x, end_val) - 1
        
        start_idx = max(0, start_idx)
        end_idx = min(len(self.data_x) - 1, end_idx)
        
        self.start_idx = start_idx
        self.end_idx = end_idx
        
        if start_idx <= end_idx:
            self.region_selected.emit(start_idx, end_idx)

    def get_selected_indices(self):
        return self.start_idx, self.end_idx


class MapWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout = QVBoxLayout(self)
        self.web_view = QWebEngineView()
        self.layout.addWidget(self.web_view)
        self.current_map_path = None

    def plot_route(self, df: pd.DataFrame):
        if 'latitude' not in df.columns or 'longitude' not in df.columns:
            return
        
        latitudes = df['latitude'].dropna().values
        longitudes = df['longitude'].dropna().values
        
        if len(latitudes) < 2 or len(longitudes) < 2:
            return
        
        center_lat = np.mean(latitudes)
        center_lon = np.mean(longitudes)
        
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=13,
            tiles='OpenStreetMap'
        )
        
        coords = list(zip(latitudes, longitudes))
        
        folium.PolyLine(
            coords,
            color='blue',
            weight=3,
            opacity=0.7
        ).add_to(m)
        
        folium.Marker(
            [latitudes[0], longitudes[0]],
            popup='起点',
            icon=folium.Icon(color='green', icon='play')
        ).add_to(m)
        
        folium.Marker(
            [latitudes[-1], longitudes[-1]],
            popup='终点',
            icon=folium.Icon(color='red', icon='stop')
        ).add_to(m)
        
        if 'power' in df.columns:
            power_data = df['power'].dropna()
            if len(power_data) > 0:
                max_power_idx = power_data.idxmax()
                if max_power_idx < len(latitudes):
                    folium.Marker(
                        [latitudes[max_power_idx], longitudes[max_power_idx]],
                        popup=f'最大功率: {int(power_data.max())} W',
                        icon=folium.Icon(color='orange', icon='fire')
                    ).add_to(m)
        
        temp_dir = tempfile.gettempdir()
        self.current_map_path = os.path.join(temp_dir, 'cycle_route_map.html')
        m.save(self.current_map_path)
        
        self.web_view.setUrl(QUrl.fromLocalFile(self.current_map_path))


class MetricsWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        
        summary_group = QGroupBox("骑行概览")
        summary_layout = QGridLayout(summary_group)
        
        self.summary_labels = {}
        summary_items = [
            ('总距离', 'total_distance', 'km'),
            ('总时长', 'total_time', '小时'),
            ('平均速度', 'avg_speed', 'km/h'),
            ('平均功率', 'avg_power', 'W'),
            ('平均心率', 'avg_heart_rate', 'bpm'),
            ('平均踏频', 'avg_cadence', 'rpm'),
            ('最大海拔', 'max_elevation', 'm'),
            ('累计爬升', 'elevation_gain', 'm')
        ]
        
        for i, (label, key, unit) in enumerate(summary_items):
            row = i // 2
            col = (i % 2) * 2
            
            label_widget = QLabel(f"{label}:")
            label_widget.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            summary_layout.addWidget(label_widget, row, col)
            
            value_label = QLabel("--")
            value_label.setStyleSheet("font-weight: bold; font-size: 14px;")
            summary_layout.addWidget(value_label, row, col + 1)
            
            unit_label = QLabel(unit)
            unit_label.setStyleSheet("color: gray;")
            summary_layout.addWidget(unit_label, row, col + 2)
            
            self.summary_labels[key] = value_label
        
        layout.addWidget(summary_group)
        
        power_group = QGroupBox("功率指标 (基于 FTP)")
        power_layout = QGridLayout(power_group)
        
        ftp_layout = QHBoxLayout()
        ftp_label = QLabel("FTP:")
        ftp_layout.addWidget(ftp_label)
        
        self.ftp_input = QSpinBox()
        self.ftp_input.setRange(100, 500)
        self.ftp_input.setValue(200)
        self.ftp_input.setSuffix(" W")
        ftp_layout.addWidget(self.ftp_input)
        
        self.ftp_button = QPushButton("更新计算")
        ftp_layout.addWidget(self.ftp_button)
        
        power_layout.addLayout(ftp_layout, 0, 0, 1, 4)
        
        self.power_labels = {}
        power_items = [
            ('标准化功率 (NP)', 'np', 'W'),
            ('平均功率 (AP)', 'ap', 'W'),
            ('强度因子 (IF)', 'if_value', ''),
            ('训练压力分数 (TSS)', 'tss', ''),
            ('变异系数 (VI)', 'vi', ''),
            ('总功', 'total_work', 'kJ')
        ]
        
        for i, (label, key, unit) in enumerate(power_items):
            row = (i // 2) + 1
            col = (i % 2) * 3
            
            label_widget = QLabel(f"{label}:")
            label_widget.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            power_layout.addWidget(label_widget, row, col)
            
            value_label = QLabel("--")
            value_label.setStyleSheet("font-weight: bold; color: darkblue; font-size: 14px;")
            power_layout.addWidget(value_label, row, col + 1)
            
            if unit:
                unit_label = QLabel(unit)
                unit_label.setStyleSheet("color: gray;")
                power_layout.addWidget(unit_label, row, col + 2)
            
            self.power_labels[key] = value_label
        
        self.intensity_desc_label = QLabel("")
        self.intensity_desc_label.setStyleSheet("color: green; font-weight: bold;")
        power_layout.addWidget(self.intensity_desc_label, 5, 0, 1, 4)
        
        self.tss_desc_label = QLabel("")
        self.tss_desc_label.setStyleSheet("color: green; font-weight: bold;")
        power_layout.addWidget(self.tss_desc_label, 6, 0, 1, 4)
        
        layout.addWidget(power_group)
        
        interval_group = QGroupBox("区间统计")
        interval_layout = QVBoxLayout(interval_group)
        
        self.interval_table = QTableWidget()
        self.interval_table.setColumnCount(4)
        self.interval_table.setHorizontalHeaderLabels(['指标', '平均值', '最大值', '单位'])
        self.interval_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.interval_table.setSelectionBehavior(QTableWidget.SelectRows)
        
        interval_layout.addWidget(self.interval_table)
        
        self.interval_info_label = QLabel("选择图表区域以查看区间统计")
        self.interval_info_label.setStyleSheet("color: gray; font-style: italic;")
        interval_layout.addWidget(self.interval_info_label)
        
        layout.addWidget(interval_group)
        
        layout.addStretch()

    def update_summary(self, summary: TrackSummary):
        if summary is None:
            return
        
        value_map = {
            'total_distance': f"{summary.total_distance:.2f}" if summary.total_distance else "--",
            'total_time': f"{summary.total_time:.2f}" if summary.total_time else "--",
            'avg_speed': f"{summary.avg_speed:.1f}" if summary.avg_speed else "--",
            'avg_power': f"{summary.avg_power:.0f}" if summary.avg_power else "--",
            'avg_heart_rate': f"{summary.avg_heart_rate:.0f}" if summary.avg_heart_rate else "--",
            'avg_cadence': f"{summary.avg_cadence:.0f}" if summary.avg_cadence else "--",
            'max_elevation': f"{summary.max_elevation:.1f}" if summary.max_elevation else "--",
            'elevation_gain': f"{summary.elevation_gain:.1f}" if summary.elevation_gain else "--"
        }
        
        for key, value in value_map.items():
            if key in self.summary_labels:
                self.summary_labels[key].setText(value)

    def update_power_metrics(self, metrics: PowerMetrics):
        if metrics is None:
            return
        
        value_map = {
            'np': f"{metrics.np:.0f}" if metrics.np else "--",
            'ap': f"{metrics.ap:.0f}" if metrics.ap else "--",
            'if_value': f"{metrics.if_value:.2f}" if metrics.if_value else "--",
            'tss': f"{metrics.tss:.1f}" if metrics.tss else "--",
            'vi': f"{metrics.vi:.2f}" if metrics.vi else "--",
            'total_work': f"{metrics.total_work:.1f}" if metrics.total_work else "--"
        }
        
        for key, value in value_map.items():
            if key in self.power_labels:
                self.power_labels[key].setText(value)
        
        if metrics.intensity_factor_description:
            self.intensity_desc_label.setText(f"强度: {metrics.intensity_factor_description}")
        
        if metrics.tss_description:
            self.tss_desc_label.setText(f"压力: {metrics.tss_description}")

    def update_interval_stats(self, stats: IntervalStats):
        if stats is None:
            return
        
        self.interval_table.setRowCount(0)
        
        interval_data = [
            ('持续时间', f"{stats.duration:.1f}", '', '秒'),
            ('平均功率', f"{stats.avg_power:.0f}" if stats.avg_power else '--',
             f"{stats.max_power:.0f}" if stats.max_power else '--', 'W'),
            ('平均心率', f"{stats.avg_heart_rate:.0f}" if stats.avg_heart_rate else '--',
             f"{stats.max_heart_rate:.0f}" if stats.max_heart_rate else '--', 'bpm'),
            ('平均踏频', f"{stats.avg_cadence:.0f}" if stats.avg_cadence else '--',
             f"{stats.max_cadence:.0f}" if stats.max_cadence else '--', 'rpm'),
            ('平均速度', f"{stats.avg_speed:.1f}" if stats.avg_speed else '--', '', 'km/h'),
            ('距离', f"{stats.distance:.2f}" if stats.distance else '--', '', 'km'),
            ('爬升', f"{stats.elevation_gain:.1f}" if stats.elevation_gain else '--', '', 'm')
        ]
        
        for i, (metric, avg, max_val, unit) in enumerate(interval_data):
            self.interval_table.insertRow(i)
            self.interval_table.setItem(i, 0, QTableWidgetItem(metric))
            self.interval_table.setItem(i, 1, QTableWidgetItem(avg))
            self.interval_table.setItem(i, 2, QTableWidgetItem(max_val))
            self.interval_table.setItem(i, 3, QTableWidgetItem(unit))
        
        self.interval_info_label.setText(f"区间: 索引 {stats.start_index} - {stats.end_index}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        
        self.gpx_parser = GPXParser()
        self.data_aggregator = DataAggregator()
        self.power_calculator = PowerCalculator()
        
        self.current_df: Optional[pd.DataFrame] = None
        self.current_summary: Optional[TrackSummary] = None
        
        self.init_ui()
        self.create_menu_bar()
        self.create_status_bar()

    def init_ui(self):
        self.setWindowTitle("骑行记录分析软件")
        self.setGeometry(100, 100, 1400, 900)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        
        left_splitter = QSplitter(Qt.Horizontal)
        
        self.metrics_widget = MetricsWidget()
        self.metrics_widget.ftp_button.clicked.connect(self.on_ftp_changed)
        left_splitter.addWidget(self.metrics_widget)
        
        right_tab = QTabWidget()
        
        self.plot_tab = QWidget()
        plot_layout = QVBoxLayout(self.plot_tab)
        
        self.region_button = QPushButton("启用区间选择")
        self.region_button.setCheckable(True)
        self.region_button.clicked.connect(self.toggle_region_selection)
        plot_layout.addWidget(self.region_button)
        
        self.power_plot = CustomPlotWidget()
        self.power_plot.region_selected.connect(self.on_region_selected)
        self.power_plot.setWindowTitle("功率曲线")
        
        self.hr_plot = CustomPlotWidget()
        self.hr_plot.setWindowTitle("心率曲线")
        
        self.cadence_plot = CustomPlotWidget()
        self.cadence_plot.setWindowTitle("踏频曲线")
        
        self.elevation_plot = CustomPlotWidget()
        self.elevation_plot.setWindowTitle("海拔曲线")
        
        plot_layout.addWidget(self.power_plot)
        plot_layout.addWidget(self.hr_plot)
        plot_layout.addWidget(self.cadence_plot)
        plot_layout.addWidget(self.elevation_plot)
        
        right_tab.addTab(self.plot_tab, "数据曲线")
        
        self.map_widget = MapWidget()
        right_tab.addTab(self.map_widget, "轨迹地图")
        
        left_splitter.addWidget(right_tab)
        left_splitter.setSizes([350, 1000])
        
        main_layout.addWidget(left_splitter)

    def create_menu_bar(self):
        menubar = self.menuBar()
        
        file_menu = menubar.addMenu("文件")
        
        open_action = QAction("打开 GPX 文件", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_file)
        file_menu.addAction(open_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("退出", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        view_menu = menubar.addMenu("视图")
        
        power_action = QAction("功率曲线", self)
        power_action.triggered.connect(lambda: self.focus_plot(self.power_plot))
        view_menu.addAction(power_action)
        
        hr_action = QAction("心率曲线", self)
        hr_action.triggered.connect(lambda: self.focus_plot(self.hr_plot))
        view_menu.addAction(hr_action)
        
        cadence_action = QAction("踏频曲线", self)
        cadence_action.triggered.connect(lambda: self.focus_plot(self.cadence_plot))
        view_menu.addAction(cadence_action)
        
        elevation_action = QAction("海拔曲线", self)
        elevation_action.triggered.connect(lambda: self.focus_plot(self.elevation_plot))
        view_menu.addAction(elevation_action)
        
        help_menu = menubar.addMenu("帮助")
        
        about_action = QAction("关于", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def create_status_bar(self):
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        self.statusbar.showMessage("就绪 - 请打开 GPX 文件开始分析")

    def open_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 GPX 文件",
            "",
            "GPX 文件 (*.gpx);;所有文件 (*.*)"
        )
        
        if file_path:
            self.load_gpx_file(file_path)

    def load_gpx_file(self, file_path: str):
        try:
            self.statusbar.showMessage(f"正在加载: {file_path}...")
            
            self.current_df = self.gpx_parser.parse_file(file_path)
            self.current_summary = self.gpx_parser.get_summary()
            
            self.data_aggregator.set_dataframe(self.current_df)
            
            self.update_ui()
            
            self.statusbar.showMessage(f"已加载: {os.path.basename(file_path)} - 共 {len(self.current_df)} 个数据点")
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载文件失败: {str(e)}")
            self.statusbar.showMessage("加载失败")

    def update_ui(self):
        if self.current_df is None:
            return
        
        self.metrics_widget.update_summary(self.current_summary)
        
        self.power_plot.set_data(self.current_df)
        self.power_plot.plot_curve('power', '功率 (W)')
        
        self.hr_plot.set_data(self.current_df)
        self.hr_plot.plot_curve('heart_rate', '心率 (bpm)')
        
        self.cadence_plot.set_data(self.current_df)
        self.cadence_plot.plot_curve('cadence', '踏频 (rpm)')
        
        self.elevation_plot.set_data(self.current_df)
        self.elevation_plot.plot_curve('elevation', '海拔 (m)')
        
        self.map_widget.plot_route(self.current_df)
        
        self.update_power_calculation()

    def update_power_calculation(self):
        if self.current_df is None or 'power' not in self.current_df.columns:
            return
        
        ftp = self.metrics_widget.ftp_input.value()
        self.power_calculator.set_ftp(ftp)
        
        duration_seconds = self.current_df['elapsed_time'].iloc[-1] - self.current_df['elapsed_time'].iloc[0]
        if duration_seconds <= 0:
            duration_seconds = len(self.current_df)
        
        metrics = self.power_calculator.calculate_metrics(
            self.current_df['power'],
            duration_seconds
        )
        
        self.metrics_widget.update_power_metrics(metrics)

    def on_ftp_changed(self):
        self.update_power_calculation()

    def toggle_region_selection(self, enabled: bool):
        plots = [self.power_plot, self.hr_plot, self.cadence_plot, self.elevation_plot]
        
        for plot in plots:
            if enabled:
                plot.enable_region_selection()
                self.region_button.setText("禁用区间选择")
            else:
                plot.disable_region_selection()
                self.region_button.setText("启用区间选择")

    def on_region_selected(self, start_idx: int, end_idx: int):
        if self.data_aggregator is None:
            return
        
        stats = self.data_aggregator.get_interval_by_indices(start_idx, end_idx)
        if stats:
            self.metrics_widget.update_interval_stats(stats)

    def focus_plot(self, plot_widget):
        self.plot_tab.raise_()

    def show_about(self):
        QMessageBox.about(
            self,
            "关于",
            "骑行记录分析软件 v1.0\n\n"
            "基于 Python 开发\n"
            "支持 GPX 文件解析、功率数据分析、地图可视化\n\n"
            "技术栈:\n"
            "  - PyQt5 (GUI)\n"
            "  - gpxpy (GPX 解析)\n"
            "  - pandas (数据处理)\n"
            "  - pyqtgraph (图表绘制)\n"
            "  - folium (地图可视化)"
        )


def main():
    app = QApplication(sys.argv)
    
    app.setStyle('Fusion')
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
