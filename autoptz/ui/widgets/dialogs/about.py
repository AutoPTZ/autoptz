"""AboutDialog — app identity, version, author, inference EP, and profile links."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QCoreApplication, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from autoptz import version as _version
from autoptz.ui import theme as T
from autoptz.ui.branding import logo_pixmap

GITHUB_URL = "https://github.com/AutoPTZ/autoptz"
LINKEDIN_URL = "https://www.linkedin.com/in/stevenson-chittumuri/"
VERSION = _version()


class AboutDialog(QDialog):
    """About AutoPTZ."""

    def __init__(self, client: Any = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._client = client
        self.setWindowTitle(QCoreApplication.translate("AboutDialog", "About AutoPTZ"))
        self.setModal(True)
        self.setMinimumWidth(360)

        col = QVBoxLayout(self)
        col.setContentsMargins(24, 24, 24, 24)
        col.setSpacing(8)

        mark = QLabel()
        mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mark.setFixedSize(72, 72)
        pixmap = logo_pixmap(72)
        if not pixmap.isNull():
            mark.setPixmap(pixmap)
        else:
            # Fallback if the asset is unavailable (e.g. partial build).
            mark.setText("AP")
            mark.setStyleSheet(
                f"background: {T.ACCENT_FALLBACK}; color: white; border-radius: 16px;"
                f" font-size: 32px; font-weight: 700;"
            )
        col.addWidget(mark, 0, Qt.AlignmentFlag.AlignHCenter)

        name = QLabel("AutoPTZ")
        name.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        name.setStyleSheet("font-size: 22px; font-weight: 700;")
        col.addWidget(name)
        sub = QLabel(QCoreApplication.translate("AboutDialog", "AI-driven PTZ camera tracking"))
        sub.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        sub.setStyleSheet(f"color: {T.CURRENT.subtext};")
        col.addWidget(sub)
        col.addSpacing(8)

        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.addRow(QCoreApplication.translate("AboutDialog", "Version"), QLabel(VERSION))
        form.addRow(
            QCoreApplication.translate("AboutDialog", "Author"),
            QLabel("Stevenson Chittumuri"),
        )
        form.addRow("Publisher", QLabel("Prince Labs LLC"))
        ep = QCoreApplication.translate("AboutDialog", "Engine stopped")
        try:
            if client and client.engineRunning:
                ep = (client.engineEp or "—").replace("ExecutionProvider", "")
        except Exception:  # noqa: BLE001
            pass
        form.addRow(QCoreApplication.translate("AboutDialog", "Inference EP"), QLabel(ep))
        link = QLabel(f'<a href="{GITHUB_URL}" style="color:{T.ACCENT_FALLBACK}">{GITHUB_URL}</a>')
        link.setOpenExternalLinks(False)
        link.linkActivated.connect(lambda u: QDesktopServices.openUrl(QUrl(u)))
        form.addRow(QCoreApplication.translate("AboutDialog", "GitHub"), link)
        linkedin = QLabel(
            f'<a href="{LINKEDIN_URL}" style="color:{T.ACCENT_FALLBACK}">{LINKEDIN_URL}</a>'
        )
        linkedin.setOpenExternalLinks(False)
        linkedin.linkActivated.connect(lambda u: QDesktopServices.openUrl(QUrl(u)))
        form.addRow(QCoreApplication.translate("AboutDialog", "LinkedIn"), linkedin)
        col.addLayout(form)

        col.addSpacing(8)
        close = QPushButton(QCoreApplication.translate("AboutDialog", "Close"))
        close.setProperty("accent", True)
        close.clicked.connect(self.accept)
        col.addWidget(close, 0, Qt.AlignmentFlag.AlignHCenter)
