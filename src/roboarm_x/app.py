from __future__ import annotations

import sys


def main() -> int:
    try:
        from PySide6.QtGui import QFont, QSurfaceFormat
        from PySide6.QtWidgets import QApplication, QMessageBox
    except ImportError:
        print("PySide6 is missing. Install project dependencies using the README instructions.")
        return 1

    # Configure OpenGL 4.1 Core Profile + 4x MSAA before creating QApplication (required on macOS)
    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.OpenGL)
    fmt.setVersion(4, 1)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setSamples(4)
    fmt.setDepthBufferSize(24)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)

    from roboarm_x.gui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setFont(QFont("Times New Roman", 12))
    app.setApplicationName("ROBOARM X")
    app.setOrganizationName("ROBOARM X")
    try:
        window = MainWindow()
    except Exception as exc:
        QMessageBox.critical(None, "ROBOARM X could not start", str(exc))
        return 1
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
