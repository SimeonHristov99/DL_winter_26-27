# import unittest
#
# import torch
#
# from dl_lib.seq2seq.data import (
#     BOS_ID,
#     DIGIT_OFFSET,
#     EOS_ID,
#     MAX_LENGTH,
#     PAD_ID,
#     format_tokens,
#     make_digit_strings,
#     make_reversal_split,
#     make_reversal_splits,
# )
#
#
# class TestMakeDigitStrings(unittest.TestCase):
#     def test_when_called_then_the_strings_are_distinct(self) -> None:
#         # Arrange
#         expected = 500
#
#         # Act
#         strings = make_digit_strings(expected, seed=0, min_length=2, max_length=3)
#
#         # Assert
#         actual = len(set(strings))
#         self.assertEqual(expected, actual)
#
#     def test_when_called_then_every_length_is_within_the_bounds(self) -> None:
#         # Arrange / Act
#         strings = make_digit_strings(200, seed=0, min_length=4, max_length=6)
#
#         # Assert
#         lengths = {len(digits) for digits in strings}
#         self.assertTrue(lengths <= {4, 5, 6})
#
#     def test_when_called_then_every_entry_is_a_digit(self) -> None:
#         # Arrange / Act
#         strings = make_digit_strings(100, seed=0)
#
#         # Assert
#         digits = {digit for string in strings for digit in string}
#         self.assertTrue(digits <= set(range(10)))
#
#     def test_when_the_seed_is_the_same_then_the_strings_are_the_same(self) -> None:
#         # Arrange
#         expected = make_digit_strings(50, seed=3)
#
#         # Act
#         actual = make_digit_strings(50, seed=3)
#
#         # Assert
#         self.assertEqual(expected, actual)
#
#     def test_when_the_seed_differs_then_the_strings_differ(self) -> None:
#         # Arrange
#         first = make_digit_strings(50, seed=3)
#
#         # Act
#         second = make_digit_strings(50, seed=4)
#
#         # Assert
#         self.assertNotEqual(first, second)
#
#
# class TestMakeReversalSplit(unittest.TestCase):
#     def test_when_called_then_the_decoder_input_is_bos_then_the_reversed_digits(
#         self,
#     ) -> None:
#         # Arrange
#         expected = [BOS_ID, *[DIGIT_OFFSET + d for d in (4, 0, 7, 2, 0)]]
#
#         # Act
#         split = make_reversal_split([(0, 2, 7, 0, 4)])
#
#         # Assert
#         actual = split.decoder_inputs[0, :6].tolist()
#         self.assertEqual(expected, actual)
#
#     def test_when_called_then_the_target_is_the_reversed_digits_then_eos(self) -> None:
#         # Arrange
#         expected = [*[DIGIT_OFFSET + d for d in (4, 0, 7, 2, 0)], EOS_ID]
#
#         # Act
#         split = make_reversal_split([(0, 2, 7, 0, 4)])
#
#         # Assert
#         actual = split.targets[0, :6].tolist()
#         self.assertEqual(expected, actual)
#
#     def test_when_called_then_the_source_keeps_leading_zeros_and_repeated_digits(
#         self,
#     ) -> None:
#         # Arrange
#         expected = [DIGIT_OFFSET, DIGIT_OFFSET, DIGIT_OFFSET + 5, DIGIT_OFFSET + 5]
#
#         # Act
#         split = make_reversal_split([(0, 0, 5, 5)])
#
#         # Assert
#         actual = split.sources[0, :4].tolist()
#         self.assertEqual(expected, actual)
#
#     def test_when_called_then_everything_after_the_true_length_is_padding(self) -> None:
#         # Arrange
#         expected = PAD_ID
#
#         # Act
#         split = make_reversal_split([(1, 2, 3, 4)])
#
#         # Assert
#         actual = torch.cat(
#             [split.sources[0, 4:], split.decoder_inputs[0, 5:], split.targets[0, 5:]]
#         )
#         self.assertTrue(bool((actual == expected).all()))
#
#     def test_when_called_then_the_shapes_follow_the_longest_allowed_string(
#         self,
#     ) -> None:
#         # Arrange
#         expected = [(2, MAX_LENGTH), (2,), (2, MAX_LENGTH + 1), (2, MAX_LENGTH + 1)]
#
#         # Act
#         split = make_reversal_split([(1, 2, 3, 4), (5, 6, 7, 8, 9)])
#
#         # Assert
#         actual = [tuple(tensor.shape) for tensor in split]
#         self.assertEqual(expected, actual)
#
#     def test_when_called_then_the_lengths_are_the_string_lengths(self) -> None:
#         # Arrange
#         expected = [4, 5]
#
#         # Act
#         split = make_reversal_split([(1, 2, 3, 4), (5, 6, 7, 8, 9)])
#
#         # Assert
#         actual = split.lengths.tolist()
#         self.assertEqual(expected, actual)
#
#
# class TestMakeReversalSplits(unittest.TestCase):
#     def test_when_called_then_each_split_has_its_size(self) -> None:
#         # Arrange
#         expected = [30, 10, 20]
#
#         # Act
#         splits = make_reversal_splits(expected, seed=0)
#
#         # Assert
#         actual = [len(split.lengths) for split in splits]
#         self.assertEqual(expected, actual)
#
#     def test_when_called_then_no_source_appears_in_two_splits(self) -> None:
#         # Arrange / Act
#         splits = make_reversal_splits([200, 100, 100], seed=0)
#
#         # Assert
#         keys = [
#             {
#                 tuple(row[:length])
#                 for row, length in zip(split.sources.tolist(), split.lengths.tolist())
#             }
#             for split in splits
#         ]
#         self.assertEqual(
#             0, len(keys[0] & keys[1]) + len(keys[0] & keys[2]) + len(keys[1] & keys[2])
#         )
#
#
# class TestFormatTokens(unittest.TestCase):
#     def test_when_called_then_digits_and_special_tokens_are_written_out(self) -> None:
#         # Arrange
#         ids = [BOS_ID, DIGIT_OFFSET + 4, DIGIT_OFFSET, EOS_ID, PAD_ID]
#         expected = "<bos> 4 0 <eos> <pad>"
#
#         # Act
#         actual = format_tokens(ids)
#
#         # Assert
#         self.assertEqual(expected, actual)
