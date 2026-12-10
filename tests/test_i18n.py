"""UI translation support: language resolution, catalogue completeness, runtime lookup."""

from __future__ import annotations

import ast
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from autoptz.ui import i18n

ROOT = Path(__file__).resolve().parents[1]
UI_DIR = ROOT / "autoptz" / "ui"
TS_PT_BR = i18n.TRANSLATIONS_DIR / "autoptz_pt_BR.ts"


def _messages(ts: Path) -> list[tuple[str, str, ET.Element]]:
    out = []
    for ctx in ET.parse(ts).getroot().iter("context"):
        name = ctx.findtext("name") or ""
        for msg in ctx.iter("message"):
            out.append((name, msg.findtext("source") or "", msg))
    return out


# ── language resolution ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("preference", "system", "expected"),
    [
        ("system", "pt_BR", "pt_BR"),
        ("system", "pt_PT", "pt_BR"),  # same language, other region → shipped variant
        ("system", "pt-BR", "pt_BR"),
        ("system", "en_US", "en"),
        ("system", "de_DE", "en"),  # no catalogue → English source text
        (None, "pt_BR", "pt_BR"),  # unset preference behaves like "system"
        ("pt_BR", "en_US", "pt_BR"),  # an explicit choice wins over the OS locale
        ("en", "pt_BR", "en"),
        ("xx_YY", "pt_BR", "en"),
    ],
)
def test_resolve_language(preference: str | None, system: str, expected: str) -> None:
    assert i18n.resolve_language(preference, system_locale=system) == expected


def test_every_offered_language_has_a_compiled_catalogue() -> None:
    for code, _name in i18n.LANGUAGES:
        if code != i18n.SOURCE_LANGUAGE:
            assert i18n.catalogue_path(code).is_file(), f"run tools/i18n.py release ({code})"


def test_preference_round_trips_through_the_config_store(tmp_path: Path) -> None:
    from autoptz.config.store import ConfigStore

    store = ConfigStore(db_path=tmp_path / "cfg.db", debounce_s=0)
    assert i18n.stored_preference(store) == i18n.SYSTEM
    i18n.save_preference(store, "pt_BR")
    assert i18n.stored_preference(store) == "pt_BR"
    assert i18n.stored_preference(None) == i18n.SYSTEM


# ── catalogue integrity ───────────────────────────────────────────────────────


def test_pt_br_catalogue_is_fully_translated() -> None:
    unfinished = []
    for ctx, source, msg in _messages(TS_PT_BR):
        tr = msg.find("translation")
        text = (tr.text or "").strip() if tr is not None else ""
        if tr is None or tr.get("type") == "unfinished" or not text:
            unfinished.append(f"{ctx}: {source[:60]}")
    assert not unfinished, f"{len(unfinished)} untranslated, e.g. {unfinished[:5]}"


def test_translations_keep_the_format_placeholders() -> None:
    placeholder = re.compile(r"\{[^{}]*\}")
    for ctx, source, msg in _messages(TS_PT_BR):
        translated = msg.findtext("translation") or ""
        assert sorted(placeholder.findall(source)) == sorted(placeholder.findall(translated)), (
            f"{ctx}: {source[:60]!r} → {translated[:60]!r}"
        )


def _translate_literals() -> set[tuple[str, str]]:
    """Every ``QCoreApplication.translate("Ctx", "literal")`` / ``QT_TRANSLATE_NOOP`` in the UI."""
    found: set[tuple[str, str]] = set()
    for path in UI_DIR.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and len(node.args) >= 2):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name not in {"translate", "QT_TRANSLATE_NOOP"}:
                continue
            ctx, text = node.args[0], node.args[1]
            if (
                isinstance(ctx, ast.Constant)
                and isinstance(ctx.value, str)
                and isinstance(text, ast.Constant)
                and isinstance(text.value, str)
            ):
                found.add((ctx.value, text.value))
    return found


def test_catalogue_covers_every_marked_string() -> None:
    """Fails when a string was marked for translation but ``tools/i18n.py update`` was not run."""
    in_catalogue = {(ctx, source) for ctx, source, _ in _messages(TS_PT_BR)}
    missing = sorted(_translate_literals() - in_catalogue)
    assert not missing, f"run `python tools/i18n.py update` — missing e.g. {missing[:5]}"


# ── runtime lookup ────────────────────────────────────────────────────────────


@pytest.fixture
def qt_core():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def test_pt_br_translator_translates_ui_strings(qt_core) -> None:
    from PySide6.QtCore import QCoreApplication, QTranslator

    translator = QTranslator()
    assert translator.load(str(i18n.catalogue_path("pt_BR")))
    qt_core.installTranslator(translator)
    try:
        assert QCoreApplication.translate("MainWindow", "&Engine") == "&Motor"
        assert (
            QCoreApplication.translate("CameraTile", "Source: {resolution}").format(
                resolution="1080p"
            )
            == "Fonte: 1080p"
        )
        # Unknown text falls back to the English source.
        assert QCoreApplication.translate("MainWindow", "not in catalogue") == "not in catalogue"
    finally:
        qt_core.removeTranslator(translator)


def test_install_translators_english_is_a_noop(qt_core) -> None:
    from PySide6.QtCore import QCoreApplication

    assert i18n.install_translators(qt_core, "en") == "en"
    assert QCoreApplication.translate("MainWindow", "&Engine") == "&Engine"
