"""User-interface translation support (Qt ``QTranslator``).

Source strings in the UI are written in English and wrapped with
``QCoreApplication.translate("Context", "English text")`` (or ``QT_TRANSLATE_NOOP`` for
module-level constants).  At startup :func:`install_translators` loads the compiled
catalogue (``translations/autoptz_<lang>.qm``) for the chosen language; if there is no
catalogue — English, or a language we do not ship — the English source text is shown.

The chosen language is stored in the config store under the ``language`` setting:

* ``"system"`` (default) — follow the operating-system locale;
* ``"en"`` — English;
* ``"pt_BR"`` — Brazilian Portuguese.

Strings are translated when widgets are built, so a language change takes effect the
next time AutoPTZ starts (the View → Language menu says so).

Maintaining translations::

    python tools/i18n.py update    # re-extract strings into the .ts files
    python tools/i18n.py release   # compile .ts -> .qm
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

TRANSLATIONS_DIR = Path(__file__).resolve().parent / "translations"
SETTING_KEY = "language"
SYSTEM = "system"
SOURCE_LANGUAGE = "en"

#: Languages offered in View → Language: (code, native name).  ``system`` is added by the UI.
LANGUAGES: tuple[tuple[str, str], ...] = (
    ("en", "English"),
    ("pt_BR", "Português (Brasil)"),
)

# Keep QTranslator objects alive for the lifetime of the process.
_installed: list[Any] = []


def supported_codes() -> list[str]:
    return [code for code, _name in LANGUAGES]


def resolve_language(preference: str | None, system_locale: str | None = None) -> str:
    """Map a stored preference (``system``/``en``/``pt_BR``/…) to a shipped language code.

    ``system_locale`` is a Qt-style locale name such as ``pt_BR`` or ``pt_PT``; when omitted
    the operating-system locale is queried.  Anything we do not ship resolves to English.
    """
    pref = (preference or SYSTEM).strip().replace("-", "_")
    if pref.lower() == SYSTEM:
        if system_locale is None:
            try:
                from PySide6.QtCore import QLocale  # noqa: PLC0415

                system_locale = QLocale.system().name()
            except Exception:  # noqa: BLE001
                system_locale = SOURCE_LANGUAGE
        pref = system_locale.replace("-", "_") or SOURCE_LANGUAGE
    for code in supported_codes():
        if pref.lower() == code.lower():
            return code
    # Same language, different region (pt_PT → pt_BR): use the shipped variant.
    base = pref.split("_", 1)[0].lower()
    for code in supported_codes():
        if code.split("_", 1)[0].lower() == base:
            return code
    return SOURCE_LANGUAGE


def catalogue_path(language: str) -> Path:
    return TRANSLATIONS_DIR / f"autoptz_{language}.qm"


def install_translators(app: Any, preference: str | None) -> str:
    """Install the AutoPTZ (and Qt's own) translators on ``app``.

    Returns the language code that ended up active.  Never raises: on any failure the UI
    simply stays in English.
    """
    language = resolve_language(preference)
    if language == SOURCE_LANGUAGE:
        return language
    try:
        from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator  # noqa: PLC0415

        QLocale.setDefault(QLocale(language))

        # Qt's built-in strings ("OK", "Cancel", "Yes", "No", file dialogs, …).
        qt_translator = QTranslator(app)
        for qt_dir in _qt_translation_dirs(QLibraryInfo):
            if any(
                qt_translator.load(f"{name}_{code}", qt_dir)
                for name in ("qtbase", "qt")
                for code in (language, language.split("_", 1)[0])
            ):
                app.installTranslator(qt_translator)
                _installed.append(qt_translator)
                break

        path = catalogue_path(language)
        translator = QTranslator(app)
        if path.is_file() and translator.load(str(path)):
            app.installTranslator(translator)
            _installed.append(translator)
        else:
            log.warning("No translation catalogue for %s at %s", language, path)
            return SOURCE_LANGUAGE
    except Exception:  # noqa: BLE001 — translation must never block launch
        log.exception("Could not install translators for %s", language)
        return SOURCE_LANGUAGE
    return language


def _qt_translation_dirs(qlibraryinfo: Any) -> list[str]:
    """Where Qt's own ``qtbase_<lang>.qm`` may live (normal install, then a frozen app)."""
    dirs = [qlibraryinfo.path(qlibraryinfo.LibraryPath.TranslationsPath)]
    try:
        import PySide6  # noqa: PLC0415

        dirs.append(str(Path(PySide6.__file__).resolve().parent / "Qt" / "translations"))
    except Exception:  # noqa: BLE001
        pass
    return [d for d in dirs if d and Path(d).is_dir()]


def stored_preference(store: Any) -> str:
    """Read the saved language preference from a ``ConfigStore`` (``system`` if unset)."""
    try:
        value = store.get_setting(SETTING_KEY, SYSTEM) if store is not None else SYSTEM
    except Exception:  # noqa: BLE001
        return SYSTEM
    return value if isinstance(value, str) and value else SYSTEM


def save_preference(store: Any, preference: str) -> None:
    if store is not None:
        store.set_setting(SETTING_KEY, preference)
