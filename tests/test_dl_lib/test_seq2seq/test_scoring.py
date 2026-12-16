# import math
# import unittest
#
# import torch
#
# from dl_lib.seq2seq.data import EOS_ID, make_reversal_split
# from dl_lib.seq2seq.model import EncoderDecoder
# from dl_lib.seq2seq.scoring import (
#     exact_match,
#     exact_match_by_band,
#     score_exact_match,
# )
#
# D = 3  # token id of the digit 0
#
#
# def targets() -> torch.Tensor:
#     """Two targets: digits 1 2 then eos, and digit 1 then eos followed by padding."""
#     return torch.tensor([[D + 1, D + 2, EOS_ID, 0], [D + 1, EOS_ID, 0, 0]])
#
#
# class TestExactMatch(unittest.TestCase):
#     def test_when_every_digit_and_the_stop_are_right_then_it_is_exact(self) -> None:
#         # Arrange
#         generated = targets().clone()
#         expected = [True, True]
#
#         # Act
#         actual = exact_match(generated, targets()).tolist()
#
#         # Assert
#         self.assertEqual(expected, actual)
#
#     def test_when_a_digit_is_wrong_then_it_is_not_exact(self) -> None:
#         # Arrange
#         generated = torch.tensor([[D + 1, D + 9, EOS_ID, 0], [D + 1, EOS_ID, 0, 0]])
#         expected = [False, True]
#
#         # Act
#         actual = exact_match(generated, targets()).tolist()
#
#         # Assert
#         self.assertEqual(expected, actual)
#
#     def test_when_the_stop_comes_early_then_it_is_not_exact(self) -> None:
#         # Arrange
#         generated = torch.tensor([[D + 1, EOS_ID, EOS_ID, 0], [D + 1, EOS_ID, 0, 0]])
#         expected = [False, True]
#
#         # Act
#         actual = exact_match(generated, targets()).tolist()
#
#         # Assert
#         self.assertEqual(expected, actual)
#
#     def test_when_the_stop_comes_late_then_it_is_not_exact(self) -> None:
#         # Arrange
#         generated = torch.tensor([[D + 1, D + 2, EOS_ID, 0], [D + 1, D + 5, EOS_ID, 0]])
#         expected = [True, False]
#
#         # Act
#         actual = exact_match(generated, targets()).tolist()
#
#         # Assert
#         self.assertEqual(expected, actual)
#
#     def test_when_the_stop_is_missing_then_it_is_not_exact(self) -> None:
#         # Arrange
#         generated = torch.tensor(
#             [[D + 1, D + 2, D + 3, D + 3], [D + 1, D + 2, D + 3, D + 3]]
#         )
#         expected = [False, False]
#
#         # Act
#         actual = exact_match(generated, targets()).tolist()
#
#         # Assert
#         self.assertEqual(expected, actual)
#
#     def test_when_only_the_tokens_after_the_target_stop_differ_then_it_is_exact(
#         self,
#     ) -> None:
#         # Arrange
#         generated = torch.tensor([[D + 1, D + 2, EOS_ID, 7], [D + 1, EOS_ID, 9, 9]])
#         expected = [True, True]
#
#         # Act
#         actual = exact_match(generated, targets()).tolist()
#
#         # Assert
#         self.assertEqual(expected, actual)
#
#
# class TestScoreExactMatch(unittest.TestCase):
#     def test_when_called_then_there_is_one_result_per_sequence_whatever_the_batch_size(
#         self,
#     ) -> None:
#         # Arrange
#         split = make_reversal_split([(1, 2, 3, 4), (5, 6, 7, 8, 9), (0, 0, 0, 0)])
#         model = EncoderDecoder(hidden_size=8, seed=0)
#         expected = score_exact_match(model, split, batch_size=3).tolist()
#
#         # Act
#         actual = score_exact_match(model, split, batch_size=2).tolist()
#
#         # Assert
#         self.assertEqual(expected, actual)
#         self.assertEqual(3, len(actual))
#
#
# class TestExactMatchByBand(unittest.TestCase):
#     def test_when_called_then_each_band_gets_the_fraction_of_its_own_hits(self) -> None:
#         # Arrange
#         hits = torch.tensor([True, False, True, True, False])
#         lengths = torch.tensor([4, 8, 9, 16, 20])
#         expected = [0.5, 1.0, 0.0]
#
#         # Act
#         actual = exact_match_by_band(hits, lengths, ((4, 8), (9, 16), (17, 24)))
#
#         # Assert
#         self.assertEqual(expected, actual)
#
#     def test_when_a_band_has_no_sequence_then_its_value_is_nan(self) -> None:
#         # Arrange
#         hits = torch.tensor([True])
#         lengths = torch.tensor([5])
#
#         # Act
#         actual = exact_match_by_band(hits, lengths, ((4, 8), (9, 16)))
#
#         # Assert
#         self.assertTrue(math.isnan(actual[1]))
