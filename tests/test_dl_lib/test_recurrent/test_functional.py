# import unittest
#
# import torch
#
# from dl_lib.recurrent.cells import ElmanCell, LstmCell
# from dl_lib.recurrent.functional import unroll
#
#
# class TestUnroll(unittest.TestCase):
#     def test_when_unrolled_then_one_hidden_state_per_step(self) -> None:
#         # Given
#         cell = ElmanCell(2, 4, seed=0)
#         inputs = torch.randn(3, 7, 2)
#         expected_count = 7
#
#         # When
#         actual_count = len(unroll(cell, inputs))
#
#         # Then
#         self.assertEqual(actual_count, expected_count)
#
#     def test_when_unrolled_then_each_hidden_state_has_one_row_per_sequence(
#         self,
#     ) -> None:
#         # Given
#         cell = ElmanCell(2, 4, seed=0)
#         inputs = torch.randn(3, 7, 2)
#         expected_shape = (3, 4)
#
#         # When
#         actual_shape = tuple(unroll(cell, inputs)[0].shape)
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_unrolled_then_first_state_is_the_cell_applied_to_the_first_step(
#         self,
#     ) -> None:
#         # Given
#         cell = ElmanCell(2, 4, seed=0)
#         inputs = torch.randn(3, 5, 2)
#         expected_state = cell(inputs[:, 0])
#
#         # When
#         actual_state = unroll(cell, inputs)[0]
#
#         # Then
#         self.assertTrue(torch.equal(actual_state, expected_state))
#
#     def test_when_unrolling_an_lstm_cell_then_returns_hidden_vectors_not_state_pairs(
#         self,
#     ) -> None:
#         # Given
#         cell = LstmCell(2, 4, seed=0)
#         inputs = torch.randn(3, 5, 2)
#         expected_are_tensors = True
#
#         # When
#         hidden_states = unroll(cell, inputs)
#         actual_are_tensors = all(
#             isinstance(hidden, torch.Tensor) for hidden in hidden_states
#         )
#
#         # Then
#         self.assertEqual(actual_are_tensors, expected_are_tensors)
