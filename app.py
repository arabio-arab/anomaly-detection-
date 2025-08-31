# ...existing code...
import sys
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFont
from gui import MainWindow

def main():
    app = QApplication(sys.argv)
    # Increase global font size (adjust family/name/pointSize as needed)
    app.setFont(QFont("Segoe UI", 11))          # example: 11 pt
    # or use stylesheet for more control:
    # app.setStyleSheet("QWidget { font-size: 10pt; }")
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()