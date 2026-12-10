"""UpdateDialog — offer the OS-specific release update."""

from __future__ import annotations

import sys
from collections.abc import Callable

from PySide6.QtCore import QCoreApplication, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from autoptz.ui import theme as T
from autoptz.ui.branding import logo_pixmap
from autoptz.update.checker import UpdateInfo


class UpdateDialog(QDialog):
    """Shows the new version + release notes and starts the updater."""

    def __init__(
        self,
        info: UpdateInfo,
        current_version: str,
        on_skip: Callable[[str], None] | None = None,
        on_install: Callable[[UpdateInfo], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._info = info
        self._on_skip = on_skip
        self._on_install = on_install
        self.setWindowTitle(QCoreApplication.translate("UpdateDialog", "Update Available"))
        self.setModal(True)
        self.setMinimumWidth(460)

        col = QVBoxLayout(self)
        col.setContentsMargins(24, 24, 24, 24)
        col.setSpacing(10)

        header = QHBoxLayout()
        mark = QLabel()
        pm = logo_pixmap(48)
        if not pm.isNull():
            mark.setPixmap(pm)
        header.addWidget(mark, 0, Qt.AlignmentFlag.AlignTop)

        heading = QVBoxLayout()
        title = QLabel(
            QCoreApplication.translate("UpdateDialog", "AutoPTZ {version} is available").format(
                version=info.version
            )
        )
        title.setStyleSheet("font-size: 18px; font-weight: 700;")
        heading.addWidget(title)
        sub_text = QCoreApplication.translate("UpdateDialog", "You have {version}.").format(
            version=current_version
        )
        if info.is_prerelease:
            sub_text += QCoreApplication.translate("UpdateDialog", " (pre-release)")
        sub = QLabel(sub_text)
        sub.setStyleSheet(f"color: {T.CURRENT.subtext};")
        heading.addWidget(sub)
        header.addLayout(heading, 1)
        col.addLayout(header)

        if info.body.strip():
            notes = QTextBrowser()
            notes.setOpenExternalLinks(True)
            try:
                notes.setMarkdown(info.body)
            except Exception:  # noqa: BLE001 — fall back to plain text
                notes.setPlainText(info.body)
            notes.setMinimumHeight(180)
            col.addWidget(notes)

        buttons = QHBoxLayout()
        skip = QPushButton(QCoreApplication.translate("UpdateDialog", "Skip This Version"))
        skip.clicked.connect(self._skip)
        buttons.addWidget(skip)
        buttons.addStretch(1)
        later = QPushButton(QCoreApplication.translate("UpdateDialog", "Later"))
        later.clicked.connect(self.reject)
        buttons.addWidget(later)
        has_asset = info.asset_for_platform() is not None
        download = QPushButton(
            QCoreApplication.translate("UpdateDialog", "Download & Install")
            if has_asset
            else QCoreApplication.translate("UpdateDialog", "Open Releases Page")
        )
        download.setProperty("accent", True)
        if has_asset:
            download.setToolTip(
                QCoreApplication.translate(
                    "UpdateDialog",
                    "Download the update with a progress bar, then install it and "
                    "restart AutoPTZ — no setup wizard.",
                )
                if sys.platform == "win32"
                else QCoreApplication.translate(
                    "UpdateDialog",
                    "Download the update with a progress bar, then install it and restart AutoPTZ.",
                )
            )
        else:
            download.setToolTip(
                QCoreApplication.translate(
                    "UpdateDialog", "Open the release page because this OS has no matching asset."
                )
            )
        download.clicked.connect(self._download)
        buttons.addWidget(download)
        col.addLayout(buttons)

    def _download(self) -> None:
        if self._info.asset_for_platform() and self._on_install is not None:
            self._on_install(self._info)
            self.accept()
            return
        QDesktopServices.openUrl(QUrl(self._info.html_url))
        self.accept()

    def _skip(self) -> None:
        if self._on_skip is not None:
            self._on_skip(self._info.version)
        self.reject()
