# Translations (UI language)

AutoPTZ's interface is translated with Qt's standard machinery (`QTranslator`). Source
strings in the code are written in English; compiled catalogues turn them into other
languages at startup. Shipped languages:

| Code    | Language            |
| ------- | ------------------- |
| `en`    | English (source)    |
| `pt_BR` | Português (Brasil)  |

## Choosing the language

**View → Language** offers *System default* (follows the operating-system locale) and each
shipped language. The choice is saved in the config store (`language` setting) and takes
effect the next time AutoPTZ starts, because strings are translated while the UI is built.

## How it works

* `autoptz/ui/i18n.py` — language resolution and translator installation. `run()` in
  `autoptz/ui/app.py` installs the translators *before* any widget is built.
* UI text is wrapped in `QCoreApplication.translate("Context", "English text")`. Text that
  contains values uses named `str.format` placeholders, e.g.
  `QCoreApplication.translate("MainWindow", "Downloading AutoPTZ {version}…").format(version=v)`.
  Keep the placeholders unchanged in translations.
* Tables and constants defined at import time (before the translator exists) are marked with
  `QT_TRANSLATE_NOOP("Context", "text")` and translated where they are shown.
* Strings that originate in the engine package (experimental flag names/descriptions) are
  listed in the generated `autoptz/ui/translations/dynamic_strings.py` so they reach the
  catalogue. Technical identifiers (log levels, backend keys such as `botsort`, `visca_ip`)
  are intentionally not translated.
* Catalogues live in `autoptz/ui/translations/`: `autoptz_<lang>.ts` (editable source,
  committed) and `autoptz_<lang>.qm` (compiled, loaded at runtime, committed so running from
  source works without extra steps).

## Maintaining translations

Requires PySide6 (it provides `pyside6-lupdate` / `pyside6-lrelease`).

```bash
python tools/i18n.py update    # re-extract strings from the source into the .ts files
# ... edit autoptz/ui/translations/autoptz_pt_BR.ts (Qt Linguist, or any text editor) ...
python tools/i18n.py release   # compile .ts -> .qm
python tools/i18n.py check     # list strings that are still untranslated
```

Whenever you add or change a user-visible string: wrap it, run `update`, translate the new
entries, run `release`, and commit the `.ts` and `.qm` files. `tests/test_i18n.py` fails if a
marked string is missing from the catalogue, if a translation is unfinished, or if a
translation drops a `{placeholder}`.

## Adding a language

1. Add `("xx_YY", "Native name")` to `LANGUAGES` in `autoptz/ui/i18n.py` and `"xx_YY"` to `LANGS`
   in `tools/i18n.py`.
2. `python tools/i18n.py update` creates `autoptz/ui/translations/autoptz_xx_YY.ts`.
3. Translate it, then `python tools/i18n.py release`.
4. If the language is not Portuguese, also extend the Qt bundle patterns in
   `packaging/autoptz.spec` (`Qt/translations/qtbase_*.qm`) so Qt's own buttons are translated
   in installers.

## Not translated

Log messages, exception text, and the model catalogue rows reported by the engine (model
names/descriptions) remain in English.

## Translated documentation

Brazilian Portuguese versions of the README, CONTRIBUTING and the installation, configuration,
performance, building, architecture, flags and troubleshooting guides live in
[`README.pt-BR.md`](../README.pt-BR.md), [`CONTRIBUTING.pt-BR.md`](../CONTRIBUTING.pt-BR.md) and
`docs/pt-BR/`. They are plain Markdown translations of the English pages (the English version
wins on any discrepancy); update them when the English originals change. Internal planning and
research notes (`MASTER-PLAN.md`, `docs/engineering/`, `docs/release/`, `docs/research/`,
`docs/review/`) are English only.
