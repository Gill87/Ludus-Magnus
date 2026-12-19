import unittest

from continue_training import improving


class ContinueTrainingTests(unittest.TestCase):
    def test_loss_and_legality_must_both_pass(self):
        previous = {"validation_loss": 5.2, "legal": 46, "positions": 100}
        self.assertTrue(improving(previous, {"validation_loss": 5.1, "legal": 47, "positions": 100}))
        self.assertFalse(improving(previous, {"validation_loss": 5.1, "legal": 45, "positions": 100}))
        self.assertFalse(improving(previous, {"validation_loss": 5.3, "legal": 47, "positions": 100}))
        self.assertFalse(improving(previous, {"validation_loss": 5.195, "legal": 47, "positions": 100}))


if __name__ == "__main__":
    unittest.main()
