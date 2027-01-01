import unittest

from eval import scorer_e


class LongBenchETest(unittest.TestCase):
    def setUp(self):
        self.predictions = ["1", "0", "3", "4"]
        self.answers = [["1"], ["2"], ["3"], ["4"]]

    def score(self, lengths):
        return scorer_e("passage_count", self.predictions, self.answers, lengths, None)

    def test_missing_length_cannot_shift_the_following_predictions(self):
        with self.assertRaisesRegex(
            ValueError, "4 predictions, 4 answer lists, and 3 lengths"
        ):
            self.score([3999, 4000, 8000])

    def test_missing_answer_list(self):
        self.answers.pop()
        with self.assertRaisesRegex(ValueError, "3 answer lists"):
            self.score([3999, 3999, 4000, 8000])

    def test_aligned_lengths_at_bucket_boundaries(self):
        self.assertEqual(
            self.score([3999, 3999, 4000, 8000]),
            {"0-4k": 50.0, "4-8k": 100.0, "8k+": 100.0},
        )
