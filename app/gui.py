"""
FSW MEASUREMENT TOOL — DESKTOP GUI
====================================
Industrial-grade PyQt6 desktop application.

Features:
  - Drop zone for zip file upload
  - Runs inference pipeline in background thread (no UI freeze)
  - Image viewer: review annotated welds one by one
  - Measurements panel: live values with PASS/FAIL indicators
  - Export button: fills Excel template and opens file

HOW TO RUN:
  pip install PyQt6
  python gui.py
"""
import os
import sys
from pathlib import Path

# This prevents the DLL initialization conflict for OpenMP
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QFrame, QScrollArea,
    QProgressBar, QSplitter, QSizePolicy, QMessageBox
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage, QFont, QDragEnterEvent, QDropEvent
import cv2
import numpy as np

# ─────────────────────────────────────────────
# CONFIG & COLORS
# ─────────────────────────────────────────────

SPEC = {
    "top_penetration_um": {"min": 3000, "max": None},
    "bot_penetration_um": {"min": 3000, "max": None},
    "top_misalignment_um": {"min": None, "max": 1500},
    "bot_misalignment_um": {"min": None, "max": 1500},
}

C = {
    "bg": "#0d1117",
    "surface": "#161b22",
    "surface2": "#21262d",
    "border": "#30363d",
    "accent": "#00b4d8",
    "accent2": "#f97316",
    "pass_": "#3fb950",
    "fail": "#f85149",
    "warn": "#d29922",
    "text": "#e6edf3",
    "muted": "#7d8590",
    "white": "#ffffff",
}


# ─────────────────────────────────────────────
# INFERENCE WORKER
# ─────────────────────────────────────────────

class InferenceWorker(QThread):
    progress = pyqtSignal(int, str)
    result = pyqtSignal(list, str)
    error = pyqtSignal(str)

    def __init__(self, zip_path: str):
        super().__init__()
        self.zip_path = zip_path

    def run(self):
        try:
            from pipeline import run_weld_pipeline
            results, out_dir = run_weld_pipeline(
                zip_path=self.zip_path,
                progress_callback=self._update_progress
            )

            self.result.emit(results, str(out_dir))

        except Exception as e:
            import traceback
            self.error.emit(f"{str(e)}\n\n{traceback.format_exc()}")

    def _update_progress(self, pct: int, msg: str):
        """Helper to pipe pipeline updates to the Qt signal."""
        self.progress.emit(pct, msg)


# ─────────────────────────────────────────────
# DROP ZONE WIDGET
# ─────────────────────────────────────────────

class DropZone(QLabel):
    file_dropped = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(160)
        self._idle_text()
        self._reset_style()

    def _idle_text(self):
        self.setText("⬇  Drop .zip file here\nor click to browse")

    def mousePressEvent(self, e):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select zip file", "", "Zip files (*.zip)"
        )
        if path:
            self.file_dropped.emit(path)

    def dragEnterEvent(self, e: QDragEnterEvent):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self.setStyleSheet(self.styleSheet().replace(C['border'], C['accent']))

    def dragLeaveEvent(self, e):
        self._reset_style()

    def dropEvent(self, e: QDropEvent):
        urls = e.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path.endswith(".zip"):
                self.file_dropped.emit(path)
            else:
                self.setText("⚠  Please drop a .zip file")
        self._reset_style()

    def _reset_style(self):
        self.setStyleSheet(f"""
            QLabel {{
                background: {C['surface']};
                border: 2px dashed {C['border']};
                border-radius: 12px;
                color: {C['muted']};
                font-size: 14px;
                font-family: 'Consolas', monospace;
                padding: 24px;
            }}
            QLabel:hover {{
                border-color: {C['accent']};
                color: {C['accent']};
                background: #0d1f2b;
            }}
        """)


# ─────────────────────────────────────────────
# MEASUREMENT ROW WIDGET
# ─────────────────────────────────────────────

class MeasurementRow(QWidget):
    def __init__(self, label: str, param_key: str):
        super().__init__()
        self.param_key = param_key
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)

        self.label_w = QLabel(label)
        self.label_w.setFixedWidth(160)
        self.label_w.setStyleSheet(f"color: {C['muted']}; font-size: 12px; font-family: 'Consolas';")

        self.value_w = QLabel("—")
        self.value_w.setFixedWidth(110)
        self.value_w.setStyleSheet(f"color: {C['text']}; font-size: 13px; font-family: 'Consolas'; font-weight: bold;")

        self.status_w = QLabel("")
        self.status_w.setFixedWidth(60)
        self.status_w.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_w.setStyleSheet(f"""
            color: {C['muted']}; font-size: 11px;
            font-family: 'Consolas'; font-weight: bold;
            border-radius: 4px; padding: 2px 6px;
        """)

        layout.addWidget(self.label_w)
        layout.addWidget(self.value_w)
        layout.addWidget(self.status_w)
        layout.addStretch()

    def update(self, value_um: float | None):
        if value_um is None:
            self.value_w.setText("—")
            self.status_w.setText("")
            return

        self.value_w.setText(f"{value_um:.0f} µm")

        spec = SPEC.get(self.param_key, {})
        mn, mx = spec.get("min"), spec.get("max")
        failed = (mn is not None and value_um < mn) or (mx is not None and value_um > mx)

        if failed:
            self.value_w.setStyleSheet(
                f"color: {C['fail']}; font-size: 13px; font-family: 'Consolas'; font-weight: bold;")
            self.status_w.setText("FAIL")
            self.status_w.setStyleSheet(f"""
                color: {C['fail']}; font-size: 11px; font-family: 'Consolas';
                font-weight: bold; background: #2d1a1a;
                border-radius: 4px; padding: 2px 6px;
            """)
        else:
            self.value_w.setStyleSheet(
                f"color: {C['pass_']}; font-size: 13px; font-family: 'Consolas'; font-weight: bold;")
            self.status_w.setText("PASS")
            self.status_w.setStyleSheet(f"""
                color: {C['pass_']}; font-size: 11px; font-family: 'Consolas';
                font-weight: bold; background: #1a2d1a;
                border-radius: 4px; padding: 2px 6px;
            """)


# ─────────────────────────────────────────────
# MAIN WINDOW
# ─────────────────────────────────────────────

class FSWMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.results = []
        self.current_idx = 0
        self.output_dir = ""

        self.setWindowTitle("FSW Measurement Tool")
        self.setMinimumSize(1200, 780)
        self._apply_theme()
        self._build_ui()

    def _apply_theme(self):
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{
                background-color: {C['bg']};
                color: {C['text']};
            }}
            QScrollBar:vertical {{
                background: {C['surface']};
                width: 8px; border-radius: 4px;
            }}
            QScrollBar::handle:vertical {{
                background: {C['border']};
                border-radius: 4px; min-height: 20px;
            }}
            QSplitter::handle {{ background: {C['border']}; }}
            QMessageBox {{ background: {C['surface']}; color: {C['text']}; }}
        """)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Header ──
        header = QWidget()
        header.setFixedHeight(56)
        header.setStyleSheet(f"""
            background: {C['surface']};
            border-bottom: 1px solid {C['border']};
        """)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(24, 0, 24, 0)

        title = QLabel("FSW  Measurement Tool")
        title.setStyleSheet(f"""
            color: {C['accent']};
            font-size: 16px;
            font-family: 'Consolas', monospace;
            font-weight: bold;
            letter-spacing: 2px;
        """)

        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet(f"color: {C['muted']}; font-size: 12px; font-family: 'Consolas';")

        h_layout.addWidget(title)
        h_layout.addStretch()
        h_layout.addWidget(self.status_label)
        root.addWidget(header)

        # ── Main splitter ──
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(1)

        # ── LEFT PANEL ──
        left = QWidget()
        left.setFixedWidth(320)
        left.setStyleSheet(f"background: {C['surface']}; border-right: 1px solid {C['border']};")
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(20, 20, 20, 20)
        left_layout.setSpacing(16)

        self.drop_zone = DropZone()
        self.drop_zone.file_dropped.connect(self._on_zip_selected)
        left_layout.addWidget(self.drop_zone)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.setTextVisible(False)
        self.progress.setStyleSheet(f"""
            QProgressBar {{
                background: {C['surface2']};
                border-radius: 3px;
                border: none;
            }}
            QProgressBar::chunk {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {C['accent']}, stop:1 {C['accent2']});
                border-radius: 3px;
            }}
        """)
        left_layout.addWidget(self.progress)

        self.progress_label = QLabel("")
        self.progress_label.setStyleSheet(f"color: {C['muted']}; font-size: 11px; font-family: 'Consolas';")
        self.progress_label.setWordWrap(True)
        left_layout.addWidget(self.progress_label)

        div = QFrame()
        div.setFrameShape(QFrame.Shape.HLine)
        div.setStyleSheet(f"color: {C['border']};")
        left_layout.addWidget(div)

        weld_label = QLabel("WELD")
        weld_label.setStyleSheet(f"color: {C['muted']}; font-size: 10px; font-family: 'Consolas'; letter-spacing: 2px;")
        left_layout.addWidget(weld_label)

        self.weld_id_label = QLabel("—")
        self.weld_id_label.setStyleSheet(f"""
            color: {C['text']}; font-size: 20px;
            font-family: 'Consolas'; font-weight: bold;
        """)
        left_layout.addWidget(self.weld_id_label)

        self.overall_badge = QLabel("")
        self.overall_badge.setFixedHeight(28)
        self.overall_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.overall_badge.setStyleSheet(f"""
            color: {C['muted']}; font-size: 12px;
            font-family: 'Consolas'; font-weight: bold;
            border-radius: 6px; padding: 4px 12px;
            background: {C['surface2']};
        """)
        left_layout.addWidget(self.overall_badge)

        self.counter_label = QLabel("0 / 0")
        self.counter_label.setStyleSheet(f"color: {C['muted']}; font-size: 11px; font-family: 'Consolas';")
        left_layout.addWidget(self.counter_label)

        meas_label = QLabel("MEASUREMENTS")
        meas_label.setStyleSheet(
            f"color: {C['muted']}; font-size: 10px; font-family: 'Consolas'; letter-spacing: 2px; margin-top: 8px;")
        left_layout.addWidget(meas_label)

        self.rows = {
            "top_penetration_um": MeasurementRow("Top penetration", "top_penetration_um"),
            "bot_penetration_um": MeasurementRow("Bot penetration", "bot_penetration_um"),
            "top_misalignment_um": MeasurementRow("Top misalignment", "top_misalignment_um"),
            "bot_misalignment_um": MeasurementRow("Bot misalignment", "bot_misalignment_um"),
        }
        for row in self.rows.values():
            left_layout.addWidget(row)

        left_layout.addStretch()

        nav_layout = QHBoxLayout()
        self.btn_prev = self._make_btn("◀  Prev", C['surface2'])
        self.btn_next = self._make_btn("Next  ▶", C['accent'])
        self.btn_prev.clicked.connect(self._prev_weld)
        self.btn_next.clicked.connect(self._next_weld)
        nav_layout.addWidget(self.btn_prev)
        nav_layout.addWidget(self.btn_next)
        left_layout.addLayout(nav_layout)

        self.btn_export = self._make_btn("📊  Export Excel", C['accent2'])
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_excel)
        left_layout.addWidget(self.btn_export)

        splitter.addWidget(left)

        # ── RIGHT PANEL — image viewer ──
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        self.img_label = QLabel()
        self.img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_label.setStyleSheet(f"background: {C['bg']}; border: none;")
        self.img_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._show_placeholder()

        scroll = QScrollArea()
        scroll.setWidget(self.img_label)
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(f"background: {C['bg']}; border: none;")
        right_layout.addWidget(scroll)

        img_bar = QWidget()
        img_bar.setFixedHeight(32)
        img_bar.setStyleSheet(f"background: {C['surface']}; border-top: 1px solid {C['border']};")
        bar_layout = QHBoxLayout(img_bar)
        bar_layout.setContentsMargins(16, 0, 16, 0)
        self.img_info = QLabel("Drop a zip file to begin")
        self.img_info.setStyleSheet(f"color: {C['muted']}; font-size: 11px; font-family: 'Consolas';")
        bar_layout.addWidget(self.img_info)
        bar_layout.addStretch()
        right_layout.addWidget(img_bar)

        splitter.addWidget(right)
        splitter.setSizes([320, 880])
        root.addWidget(splitter)

    def _make_btn(self, text: str, color: str) -> QPushButton:
        btn = QPushButton(text)
        btn.setFixedHeight(36)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(f"""
            QPushButton {{
                background: {color};
                color: {C['white']};
                border: none;
                border-radius: 6px;
                font-size: 13px;
                font-family: 'Consolas';
                font-weight: bold;
                padding: 0 16px;
            }}
            QPushButton:hover {{ opacity: 0.85; filter: brightness(1.1); }}
            QPushButton:disabled {{
                background: {C['surface2']};
                color: {C['muted']};
            }}
        """)
        return btn

    def _show_placeholder(self):
        w, h = 880, 500
        img = np.full((h, w, 3), 13, dtype=np.uint8)
        cv2.putText(img, "No image loaded", (w // 2 - 100, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 70, 80), 1)
        self._display_cv_image(img)

    def _on_zip_selected(self, zip_path: str):
        self.drop_zone.setText(f"📦  {Path(zip_path).name}")
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.btn_export.setEnabled(False)
        self.results = []
        self._set_status("Running inference...")

        self.worker = InferenceWorker(zip_path)
        self.worker.progress.connect(self._on_progress)
        self.worker.result.connect(self._on_result)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    def _on_progress(self, pct: int, msg: str):
        self.progress.setValue(pct)
        self.progress_label.setText(msg)
        self._set_status(msg)

    def _on_result(self, results: list, output_dir: str):
        self.results = results
        self.output_dir = output_dir
        self.current_idx = 0
        self.progress_label.setText(f"✅ {len(results)} welds processed")
        self._set_status(f"Done — {len(results)} welds")
        self.btn_export.setEnabled(True)
        if results:
            self._show_weld(0)

    def _on_error(self, msg: str):
        self.progress_label.setText("❌ Error")
        self._set_status("Error")
        QMessageBox.critical(self, "Inference Error", msg[:800])

    def _show_weld(self, idx: int):
        if not self.results or idx < 0 or idx >= len(self.results):
            return

        self.current_idx = idx
        r = self.results[idx]

        self.weld_id_label.setText(r["weld_id"])
        self.counter_label.setText(f"{idx + 1} / {len(self.results)}")

        overall = r["status"].get("overall", "?")
        if overall == "PASS":
            self.overall_badge.setText("✓  PASS")
            self.overall_badge.setStyleSheet(f"""
                color: {C['pass_']}; font-size: 12px;
                font-family: 'Consolas'; font-weight: bold;
                border-radius: 6px; padding: 4px 12px;
                background: #0d2b0d;
                border: 1px solid {C['pass_']};
            """)
        else:
            self.overall_badge.setText("✗  FAIL")
            self.overall_badge.setStyleSheet(f"""
                color: {C['fail']}; font-size: 12px;
                font-family: 'Consolas'; font-weight: bold;
                border-radius: 6px; padding: 4px 12px;
                background: #2b0d0d;
                border: 1px solid {C['fail']};
            """)

        m = r["measurements"]
        for key, row in self.rows.items():
            row.update(m.get(key))

        ann_path = r.get("annotated", "")
        if ann_path and Path(ann_path).exists():
            img = cv2.imread(ann_path)
            if img is not None:
                self._display_cv_image(img)
                self.img_info.setText(f"{r['weld_id']}   |   {ann_path}")

        self.btn_prev.setEnabled(idx > 0)
        self.btn_next.setEnabled(idx < len(self.results) - 1)

    def _display_cv_image(self, img_bgr: np.ndarray):
        h, w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        label_w = max(self.img_label.width(), 600)
        label_h = max(self.img_label.height(), 400)
        scale = min(label_w / w, label_h / h, 1.0)
        new_w = int(w * scale)
        new_h = int(h * scale)

        if scale < 1.0:
            img_rgb = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            h, w = new_h, new_w

        qimg = QImage(img_rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        self.img_label.setPixmap(QPixmap.fromImage(qimg))

    def _prev_weld(self):
        self._show_weld(self.current_idx - 1)

    def _next_weld(self):
        self._show_weld(self.current_idx + 1)

    def _export_excel(self):
        if not self.output_dir:
            return
        excel_files = list(Path(self.output_dir).glob("*.xlsx"))
        if excel_files:
            excel_path = str(sorted(excel_files)[-1])
            os.startfile(excel_path)
            self._set_status(f"Opened: {Path(excel_path).name}")
        else:
            QMessageBox.warning(self, "Export", "No Excel file found. Re-run inference.")

    def _set_status(self, msg: str):
        self.status_label.setText(msg)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Left:
            self._prev_weld()
        elif e.key() == Qt.Key.Key_Right:
            self._next_weld()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("FSW Measurement Tool")
    font = QFont("Consolas", 10)
    app.setFont(font)
    window = FSWMainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()

