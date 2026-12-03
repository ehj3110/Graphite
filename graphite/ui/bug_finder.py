"""Bug Finder snipping & feedback capture tool for Graphite Implicit Studio."""

from __future__ import annotations

from datetime import datetime
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)


def pil_to_qpixmap(img: Image.Image) -> QPixmap:
    """Convert a PIL Image to a QPixmap safely without temporary disk files."""
    buf = io.BytesIO()
    img.convert("RGBA").save(buf, format="PNG")
    qimg = QImage.fromData(buf.getvalue(), "PNG")
    return QPixmap.fromImage(qimg)


def save_bug_report(
    output_root: Path,
    *,
    full_image: Image.Image,
    snip_rect: tuple[int, int, int, int] | None,
    comment: str,
    category: str = "Bug",
    active_tab: str = "",
    state_dict: dict[str, Any] | None = None,
) -> Path:
    """Save full window screenshot, snipped region, and structured report JSON."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    report_dir = Path(output_root) / stamp
    idx = 1
    while report_dir.exists():
        report_dir = Path(output_root) / f"{stamp}_{idx}"
        idx += 1
    report_dir.mkdir(parents=True, exist_ok=True)

    full_rgb = full_image.convert("RGB")
    full_path = report_dir / "full_window.png"
    full_rgb.save(full_path)

    img_w, img_h = full_rgb.size
    clamped_rect: tuple[int, int, int, int] | None = None
    if snip_rect is not None:
        rx, ry, rw, rh = snip_rect
        x0 = max(0, min(int(rx), img_w - 1))
        y0 = max(0, min(int(ry), img_h - 1))
        x1 = max(x0 + 1, min(int(rx + rw), img_w))
        y1 = max(y0 + 1, min(int(ry + rh), img_h))
        if (x1 - x0) >= 4 and (y1 - y0) >= 4:
            clamped_rect = (x0, y0, x1 - x0, y1 - y0)
            snip_img = full_rgb.crop((x0, y0, x1, y1))
        else:
            snip_img = full_rgb
    else:
        snip_img = full_rgb

    snip_path = report_dir / "snip.png"
    snip_img.save(snip_path)

    payload = {
        "timestamp": stamp,
        "category": str(category or "Bug"),
        "comment": str(comment or "").strip(),
        "active_tab": str(active_tab or ""),
        "snip_rect": list(clamped_rect) if clamped_rect is not None else None,
        "full_window_png": full_path.name,
        "snip_png": snip_path.name,
        "studio_state": state_dict or {},
    }
    (report_dir / "report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return report_dir


class _SnipOverlayDialog(QDialog):
    """Interactive drag-to-snip overlay over the captured Studio window image."""

    def __init__(self, full_image: Image.Image, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Bug Finder — Select Area to Snip")
        self._full_image = full_image.convert("RGB")
        self._src_pixmap = pil_to_qpixmap(self._full_image)
        self._origin: QPoint | None = None
        self._current: QPoint | None = None
        self.selected_rect: tuple[int, int, int, int] | None = None

        # Fit comfortably inside desktop while preserving aspect ratio
        screen = self.screen().availableGeometry() if self.screen() else QRect(0, 0, 1440, 900)
        max_w = max(int(screen.width() * 0.90), 640)
        max_h = max(int(screen.height() * 0.88), 480)
        self._display_pixmap = self._src_pixmap.scaled(
            max_w,
            max_h,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.setFixedSize(self._display_pixmap.size())
        self.setCursor(Qt.CrossCursor)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._display_pixmap)
        painter.fillRect(self.rect(), QColor(5, 7, 11, 125))

        if self._origin is not None and self._current is not None:
            sel = QRect(self._origin, self._current).normalized()
            if sel.width() > 2 and sel.height() > 2:
                painter.drawPixmap(sel, self._display_pixmap, sel)
                painter.setPen(QPen(QColor("#00f5d4"), 2))
                painter.drawRect(sel)

        # Top instruction banner
        banner = QRect(0, 0, self.width(), 28)
        painter.fillRect(banner, QColor(15, 23, 42, 220))
        painter.setPen(QColor("#00f5d4"))
        painter.drawText(
            banner,
            Qt.AlignCenter,
            "Drag a box to snip the bug area (Esc to cancel, or press Enter for full window)",
        )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._origin is not None:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._origin is not None:
            self._current = event.position().toPoint()
            sel = QRect(self._origin, self._current).normalized()
            if sel.width() >= 8 and sel.height() >= 8:
                sx = self._src_pixmap.width() / max(self._display_pixmap.width(), 1)
                sy = self._src_pixmap.height() / max(self._display_pixmap.height(), 1)
                self.selected_rect = (
                    int(round(sel.x() * sx)),
                    int(round(sel.y() * sy)),
                    int(round(sel.width() * sx)),
                    int(round(sel.height() * sy)),
                )
                self.accept()
            else:
                self._origin = None
                self._current = None
                self.update()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.selected_rect = None
            self.accept()
            return
        super().keyPressEvent(event)


class BugReportDialog(QDialog):
    """Comment & category dialog displaying the snipped screenshot preview."""

    def __init__(
        self,
        full_image: Image.Image,
        snip_rect: tuple[int, int, int, int] | None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Bug Finder — Save Snip & Comment")
        self.resize(540, 480)
        self.setStyleSheet(
            "QDialog, QWidget { background-color: #0b111e; color: #e2e8f0; font-family: 'Segoe UI', sans-serif; }"
            "QComboBox, QPlainTextEdit { background-color: #0f172a; border: 1px solid #334155; border-radius: 4px; padding: 4px; color: #e2e8f0; }"
            "QPushButton { background-color: #1e293b; border: 1px solid #334155; border-radius: 4px; padding: 6px 12px; color: #e2e8f0; }"
            "QPushButton#saveBtn { background-color: #00c4a7; color: #041016; font-weight: 700; border: none; }"
        )

        layout = QVBoxLayout(self)

        # Preview thumbnail
        preview_img = full_image.convert("RGB")
        if snip_rect is not None:
            x, y, w, h = snip_rect
            preview_img = preview_img.crop((x, y, x + w, y + h))
        pix = pil_to_qpixmap(preview_img).scaled(480, 210, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        lbl_pix = QLabel()
        lbl_pix.setAlignment(Qt.AlignCenter)
        lbl_pix.setPixmap(pix)
        lbl_pix.setStyleSheet("background-color: #05070b; border: 1px solid #1e293b; border-radius: 4px; padding: 4px;")
        layout.addWidget(lbl_pix)

        cat_row = QHBoxLayout()
        cat_row.addWidget(QLabel("Category:"))
        self.combo_category = QComboBox()
        self.combo_category.addItems(["Bug", "UI Polish", "Feature Idea", "Calculation"])
        cat_row.addWidget(self.combo_category, 1)
        layout.addLayout(cat_row)

        layout.addWidget(QLabel("Comment for Developer Review:"))
        self.edit_comment = QPlainTextEdit()
        self.edit_comment.setPlaceholderText("Describe what looks wrong or what should be improved...")
        layout.addWidget(self.edit_comment, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton("Save Bug Report")
        btn_save.setObjectName("saveBtn")
        btn_save.clicked.connect(self.accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_save)
        layout.addLayout(btn_row)


def run_bug_finder_workflow(window) -> Path | None:
    """Capture Studio window, let user snip a region, enter a comment, and save."""
    full_img = window.capture_window_image()
    snip_dlg = _SnipOverlayDialog(full_img, parent=window)
    if snip_dlg.exec() != QDialog.Accepted:
        return None

    rpt_dlg = BugReportDialog(full_img, snip_dlg.selected_rect, parent=window)
    if rpt_dlg.exec() != QDialog.Accepted:
        return None

    out_root = Path(window._bug_reports_root())
    active_tab = window._tabs.tabText(window._tabs.currentIndex()) if hasattr(window, "_tabs") else ""
    saved_dir = save_bug_report(
        out_root,
        full_image=full_img,
        snip_rect=snip_dlg.selected_rect,
        comment=rpt_dlg.edit_comment.toPlainText(),
        category=rpt_dlg.combo_category.currentText(),
        active_tab=active_tab,
        state_dict=window.state.to_recipe_dict(),
    )
    QMessageBox.information(
        window,
        "Bug Report Saved",
        f"Saved snip & comment to:\n{saved_dir}",
    )
    return saved_dir
