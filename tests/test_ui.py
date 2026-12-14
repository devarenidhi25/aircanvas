import unittest

import cv2

from ui import UIManager


class TestUIManager(unittest.TestCase):
    def setUp(self):
        self.ui = UIManager(width=1280, height=720)

    def test_mouse_press_selects_toolbar_button_once(self):
        save_button = next(button for button in self.ui.buttons if button["name"] == "Save")
        x, y, width, height = save_button["box"]

        self.ui.handle_mouse_event(cv2.EVENT_LBUTTONDOWN, x + width // 2, y + height // 2)
        self.assertEqual(self.ui.consume_mouse_click()["name"], "Save")
        self.assertIsNone(self.ui.consume_mouse_click())

    def test_mouse_press_outside_toolbar_is_ignored(self):
        self.ui.handle_mouse_event(cv2.EVENT_LBUTTONDOWN, 600, 200)
        self.assertIsNone(self.ui.consume_mouse_click())


if __name__ == "__main__":
    unittest.main()
