# import unittest
#
# import torch
#
# from dl_lib.recurrent.cells import ElmanCell, GruCell, LstmCell
# from dl_lib.recurrent.functional import unroll
# from dl_lib.recurrent.rnn import RNN
#
# LARGE_INPUT_SCALE = 100
#
#
# class TestRNNInit(unittest.TestCase):
#     def test_when_stacked_then_the_hidden_size_is_that_of_the_top_layer(self) -> None:
#         # Given
#         rnn = RNN([ElmanCell(2, 4, seed=0), ElmanCell(4, 3, seed=1)])
#         expected_size = 3
#
#         # When
#         actual_size = rnn.hidden_size
#
#         # Then
#         self.assertEqual(actual_size, expected_size)
#
#     def test_when_stacked_then_the_cells_are_kept_bottom_first(self) -> None:
#         # Given
#         bottom, top = ElmanCell(2, 4, seed=0), ElmanCell(4, 3, seed=1)
#         expected_identities = [id(bottom), id(top)]
#
#         # When
#         actual_identities = [id(cell) for cell in RNN([bottom, top]).cells]
#
#         # Then
#         self.assertEqual(actual_identities, expected_identities)
#
#     def test_when_constructed_then_the_weights_of_every_layer_are_on_the_cpu(
#         self,
#     ) -> None:
#         # Given
#         rnn = RNN([ElmanCell(2, 4, seed=0), ElmanCell(4, 3, seed=1)])
#         expected_device_types = {"cpu"}
#
#         # When
#         actual_device_types = {
#             parameter.device.type for parameter in rnn.collect_parameters()
#         }
#
#         # Then
#         self.assertEqual(actual_device_types, expected_device_types)
#
#
# class TestRNNCall(unittest.TestCase):
#     def test_when_called_then_the_outputs_have_one_row_per_step_with_the_width_of_the_top_layer(
#         self,
#     ) -> None:
#         # Given
#         rnn = RNN([ElmanCell(2, 4, seed=0), ElmanCell(4, 3, seed=1)])
#         inputs = torch.randn(5, 7, 2)
#         expected_shape = (5, 7, 3)
#
#         # When
#         outputs, _ = rnn(inputs)
#         actual_shape = tuple(outputs.shape)
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_called_then_the_top_layer_reads_the_hidden_states_of_the_layer_below(
#         self,
#     ) -> None:
#         # Given
#         bottom, top = ElmanCell(2, 4, seed=0), ElmanCell(4, 3, seed=1)
#         inputs = torch.randn(5, 6, 2)
#         below = torch.stack(unroll(bottom, inputs), dim=1)
#         expected_outputs = torch.stack(unroll(top, below), dim=1)
#
#         # When
#         actual_outputs, _ = RNN([bottom, top])(inputs)
#
#         # Then
#         self.assertTrue(torch.equal(actual_outputs, expected_outputs))
#
#     def test_when_given_one_layer_then_the_outputs_equal_the_unrolled_cell(
#         self,
#     ) -> None:
#         # Given
#         cell = ElmanCell(2, 4, seed=0)
#         inputs = torch.randn(5, 6, 2)
#         expected_outputs = torch.stack(unroll(cell, inputs), dim=1)
#
#         # When
#         actual_outputs, _ = RNN([cell])(inputs)
#
#         # Then
#         self.assertTrue(torch.equal(actual_outputs, expected_outputs))
#
#     def test_when_called_then_it_returns_one_final_state_per_layer(self) -> None:
#         # Given
#         rnn = RNN([GruCell(2, 4, seed=0), GruCell(4, 3, seed=1)])
#         expected_count = 2
#
#         # When
#         _, final_states = rnn(torch.randn(5, 6, 2))
#         actual_count = len(final_states)
#
#         # Then
#         self.assertEqual(actual_count, expected_count)
#
#     def test_when_called_then_the_top_final_state_is_the_last_output(self) -> None:
#         # Given
#         top_cell = GruCell(4, 3, seed=1)
#         rnn = RNN([GruCell(2, 4, seed=0), top_cell])
#
#         # When
#         outputs, final_states = rnn(torch.randn(5, 6, 2))
#         top_state = final_states[-1]
#         assert isinstance(top_state, torch.Tensor)
#         actual_hidden = top_cell.extract_hidden(top_state)
#         expected_hidden = outputs[:, -1]
#
#         # Then
#         self.assertTrue(torch.equal(actual_hidden, expected_hidden))
#
#     def test_when_stacking_lstm_layers_then_each_final_state_holds_hidden_and_cell_vectors(
#         self,
#     ) -> None:
#         # Given
#         rnn = RNN([LstmCell(2, 4, seed=0), LstmCell(4, 3, seed=1)])
#         expected_shapes = [((5, 4), (5, 4)), ((5, 3), (5, 3))]
#
#         # When
#         _, final_states = rnn(torch.randn(5, 6, 2))
#         actual_shapes = [tuple(tuple(part.shape) for part in s) for s in final_states]
#
#         # Then
#         self.assertEqual(actual_shapes, expected_shapes)
#
#     def test_when_stacking_lstm_layers_then_the_top_output_is_the_hidden_part_of_its_final_state(
#         self,
#     ) -> None:
#         # Given
#         rnn = RNN([LstmCell(2, 4, seed=0), LstmCell(4, 3, seed=1)])
#
#         # When
#         outputs, final_states = rnn(torch.randn(5, 6, 2))
#         actual_hidden = final_states[-1][0]
#
#         # Then
#         self.assertTrue(torch.equal(actual_hidden, outputs[:, -1]))
#
#     def test_when_mixing_cell_types_then_the_outputs_have_the_width_of_the_top_layer(
#         self,
#     ) -> None:
#         # Given
#         rnn = RNN([LstmCell(2, 4, seed=0), GruCell(4, 3, seed=1)])
#         expected_shape = (5, 6, 3)
#
#         # When
#         outputs, _ = rnn(torch.randn(5, 6, 2))
#         actual_shape = tuple(outputs.shape)
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_stacking_gru_layers_over_large_inputs_then_the_outputs_stay_finite(
#         self,
#     ) -> None:
#         # Given
#         rnn = RNN([GruCell(2, 4, seed=0), GruCell(4, 3, seed=1)])
#         inputs = torch.randn(5, 6, 2) * LARGE_INPUT_SCALE
#         expected_is_finite = True
#
#         # When
#         outputs, _ = rnn(inputs)
#         actual_is_finite = bool(torch.isfinite(outputs).all())
#
#         # Then
#         self.assertEqual(actual_is_finite, expected_is_finite)
#
#     def test_when_stacking_lstm_layers_over_large_inputs_then_the_outputs_stay_finite(
#         self,
#     ) -> None:
#         # Given
#         rnn = RNN([LstmCell(2, 4, seed=0), LstmCell(4, 3, seed=1)])
#         inputs = torch.randn(5, 6, 2) * LARGE_INPUT_SCALE
#         expected_is_finite = True
#
#         # When
#         outputs, _ = rnn(inputs)
#         actual_is_finite = bool(torch.isfinite(outputs).all())
#
#         # Then
#         self.assertEqual(actual_is_finite, expected_is_finite)
#
#     def test_when_backpropagating_through_stacked_gated_layers_then_every_parameter_has_a_gradient(
#         self,
#     ) -> None:
#         # Given
#         rnn = RNN([LstmCell(2, 4, seed=0), GruCell(4, 3, seed=1)])
#         outputs, _ = rnn(torch.randn(5, 6, 2))
#         expected_has_gradients = True
#
#         # When
#         outputs.sum().backward()
#         actual_has_gradients = all(
#             parameter.grad is not None for parameter in rnn.collect_parameters()
#         )
#
#         # Then
#         self.assertEqual(actual_has_gradients, expected_has_gradients)
#
#
# class TestRNNCollectParameters(unittest.TestCase):
#     def test_when_collecting_then_it_lists_every_layer_bottom_first(self) -> None:
#         # Given
#         bottom, top = ElmanCell(2, 4, seed=0), ElmanCell(4, 3, seed=1)
#         expected_identities = [
#             id(parameter)
#             for parameter in bottom.collect_parameters() + top.collect_parameters()
#         ]
#
#         # When
#         actual_identities = [
#             id(parameter) for parameter in RNN([bottom, top]).collect_parameters()
#         ]
#
#         # Then
#         self.assertEqual(actual_identities, expected_identities)
#
#
# class TestRNNTo(unittest.TestCase):
#     def test_when_moved_then_it_returns_the_same_stack(self) -> None:
#         # Given
#         rnn = RNN([ElmanCell(2, 4, seed=0), ElmanCell(4, 3, seed=1)])
#         expected_rnn = rnn
#
#         # When
#         actual_rnn = rnn.to(torch.device("cpu"))
#
#         # Then
#         self.assertIs(actual_rnn, expected_rnn)
#
#     def test_when_moved_then_every_weight_is_a_trainable_leaf(self) -> None:
#         # Given
#         rnn = RNN([ElmanCell(2, 4, seed=0), ElmanCell(4, 3, seed=1)])
#         expected_are_trainable_leaves = True
#
#         # When
#         rnn.to(torch.device("cpu"))
#         actual_are_trainable_leaves = all(
#             parameter.is_leaf and parameter.requires_grad
#             for parameter in rnn.collect_parameters()
#         )
#
#         # Then
#         self.assertEqual(actual_are_trainable_leaves, expected_are_trainable_leaves)
#
#     def test_when_moved_then_the_upper_layers_keep_their_values(self) -> None:
#         # Given
#         rnn = RNN([ElmanCell(2, 4, seed=0), ElmanCell(4, 3, seed=1)])
#         expected_weight = rnn.cells[1].weight_ih.detach().clone()
#
#         # When
#         rnn.to(torch.device("cpu"))
#         actual_weight = rnn.cells[1].weight_ih
#
#         # Then
#         self.assertTrue(torch.equal(actual_weight, expected_weight))
