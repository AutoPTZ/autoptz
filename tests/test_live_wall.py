"""Interactive previews must never silently time out."""

from PySide6.QtWidgets import QMainWindow, QPushButton

from tools.bench import live_wall


def test_interactive_wall_stays_open_by_default(qapp):
    window = QMainWindow()
    args = live_wall.parse_args(["--cameras", "5", "--preview"])
    live_wall.configure_timeout(window, args.seconds)
    assert not window.statusBar().findChildren(QPushButton)
    assert args.seconds == 0


def test_keep_open_cancels_a_timed_wall(qapp):
    window = QMainWindow()
    window.show()
    live_wall.configure_timeout(window, 1)
    qapp.processEvents()
    button = window.statusBar().findChild(QPushButton)
    assert button and button.isVisible() and "1s" in button.text()
    button.click()
    from PySide6.QtTest import QTest

    QTest.qWait(1100)
    assert window.isVisible()
    assert not window.statusBar().findChildren(QPushButton)
    window.close()


def test_unattended_wall_still_closes_at_deadline(qapp, wait_until):
    window = QMainWindow()
    window.show()
    args = live_wall.parse_args(["--seconds", "1"])
    live_wall.configure_timeout(window, args.seconds)
    wait_until(lambda: not window.isVisible(), timeout=2, pump_qt=True)


def test_demo_webcam_sharing_is_explicit():
    assert not live_wall.parse_args([]).webcams
    assert live_wall.parse_args(["--webcams"]).webcams


def test_minimized_soak_keeps_sharing_opt_in():
    args = live_wall.parse_args(["--minimized", "--cameras", "5"])
    assert args.minimized and not args.webcams


def test_guide_wall_uses_only_three_local_previews():
    import pytest

    args = live_wall.parse_args(["--guides"])
    assert args.cameras == 3
    for flag in ("--obs", "--webcams", "--compare"):
        with pytest.raises(SystemExit):
            live_wall.parse_args(["--guides", flag])
