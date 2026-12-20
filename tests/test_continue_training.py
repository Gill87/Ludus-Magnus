import unittest

from ludus_magnus.training.continue_training import goal_reached, improving


class ContinueTrainingTests(unittest.TestCase):
    def test_goal_requires_both_unfiltered_metrics(self):
        self.assertTrue(goal_reached({"positions": 100, "legal": 95, "correct": 80}))
        self.assertFalse(goal_reached({"positions": 100, "legal": 94, "correct": 80}))
        self.assertFalse(goal_reached({"positions": 100, "legal": 95, "correct": 79}))
        self.assertFalse(goal_reached({"positions": 0, "legal": 0, "correct": 0}))

    def test_loss_and_legality_must_both_pass(self):
        previous = {"validation_loss": 5.2, "legal": 46, "positions": 100}
        self.assertTrue(improving(previous, {"validation_loss": 5.1, "legal": 47, "positions": 100}))
        self.assertFalse(improving(previous, {"validation_loss": 5.1, "legal": 45, "positions": 100}))
        self.assertFalse(improving(previous, {"validation_loss": 5.3, "legal": 47, "positions": 100}))
        self.assertFalse(improving(previous, {"validation_loss": 5.195, "legal": 47, "positions": 100}))


if __name__ == "__main__":
    unittest.main()
