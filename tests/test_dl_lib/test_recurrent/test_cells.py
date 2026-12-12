# import math
# import unittest
# from collections.abc import Callable
#
# import torch
#
# from dl_lib.recurrent.cells import (
#     ElmanCell,
#     GruCell,
#     LstmCell,
#     RecurrentCell,
#     draw_uniform_weights,
# )
#
# INPUT, HIDDEN, BATCH, STEPS = 3, 5, 4, 6
# GATES = {ElmanCell: 1, LstmCell: 4, GruCell: 3}
# LARGE_INPUT_SCALE = 100
# SATURATING_BIAS = 50.0
# SATURATION_TOLERANCE = 1e-4
# REFERENCE_TOLERANCE = 1e-6
#
#
# def _make_inputs(seed: int = 0) -> torch.Tensor:
#     """Draw a seeded batch of sequences.
#
#     :param int seed: The seed of the draw.
#     :return torch.Tensor: A tensor of shape `(BATCH, STEPS, INPUT)`.
#     """
#     return torch.randn(
#         BATCH, STEPS, INPUT, generator=torch.Generator().manual_seed(seed)
#     )
#
#
# def _run_cell(cell: RecurrentCell, inputs: torch.Tensor) -> torch.Tensor:
#     """Step a cell over every time step and stack the hidden vectors.
#
#     :param RecurrentCell cell: The cell under test.
#     :param torch.Tensor inputs: Sequences of shape `(batch, steps, input)`.
#     :return torch.Tensor: The hidden vectors, shape `(steps, batch, hidden)`.
#     """
#     state = None
#     outputs = []
#     for step in range(inputs.shape[1]):
#         state = cell(inputs[:, step], state)
#         outputs.append(cell.extract_hidden(state))
#     return torch.stack(outputs)
#
#
# def _copy_weights_into_reference(
#     cell: RecurrentCell, reference_class: Callable[[int, int], torch.nn.RNNCellBase]
# ) -> torch.nn.RNNCellBase:
#     """Build a `torch.nn` cell that holds the same weights as `cell`.
#
#     :param RecurrentCell cell: The cell whose weights are copied.
#     :param Callable reference_class: The `torch.nn` cell class to build.
#     :return torch.nn.RNNCellBase: The reference cell.
#     """
#     reference = reference_class(INPUT, HIDDEN)
#     with torch.no_grad():
#         reference.weight_ih.copy_(cell.weight_ih)
#         reference.weight_hh.copy_(cell.weight_hh)
#         reference.bias_ih.copy_(cell.bias_ih)
#         reference.bias_hh.copy_(cell.bias_hh)
#     return reference
#
#
# def _run_reference(
#     reference: torch.nn.RNNCellBase, inputs: torch.Tensor, is_lstm: bool
# ) -> torch.Tensor:
#     """Step a `torch.nn` cell over every time step and stack the hidden vectors.
#
#     :param torch.nn.RNNCellBase reference: The reference cell.
#     :param torch.Tensor inputs: Sequences of shape `(batch, steps, input)`.
#     :param bool is_lstm: Whether the state is an `(h, c)` pair.
#     :return torch.Tensor: The hidden vectors, shape `(steps, batch, hidden)`.
#     """
#     state = None
#     outputs = []
#     for step in range(inputs.shape[1]):
#         state = reference(inputs[:, step], state)
#         outputs.append(state[0] if is_lstm else state)
#     return torch.stack(outputs)
#
#
# def _collect_weight_shapes(
#     cell_class: type[RecurrentCell],
# ) -> list[tuple[int, ...]]:
#     """List the shapes of a freshly built cell's weights in `collect_parameters` order.
#
#     :param type cell_class: The cell class to build.
#     :return list[tuple[int, ...]]: One shape per weight.
#     """
#     return [
#         tuple(weight.shape)
#         for weight in cell_class(INPUT, HIDDEN, seed=0).collect_parameters()
#     ]
#
#
# def _build_expected_weight_shapes(gates: int) -> list[tuple[int, ...]]:
#     """Give the weight shapes of a cell whose weights stack `gates` gates.
#
#     :param int gates: How many gates are stacked along the first axis.
#     :return list[tuple[int, ...]]: The shapes of `weight_ih`, `weight_hh`, `bias_ih` and `bias_hh`.
#     """
#     return [
#         (gates * HIDDEN, INPUT),
#         (gates * HIDDEN, HIDDEN),
#         (gates * HIDDEN,),
#         (gates * HIDDEN,),
#     ]
#
#
# def _are_trainable_leaves(weights: list[torch.Tensor]) -> bool:
#     """Tell whether every weight is a leaf that requires a gradient.
#
#     :param list[torch.Tensor] weights: The weights to check.
#     :return bool: `True` when all of them are trainable leaves.
#     """
#     return all(weight.requires_grad and weight.is_leaf for weight in weights)
#
#
# def _gradients_match(
#     actual_gradients: list[torch.Tensor | None],
#     expected_gradients: list[torch.Tensor | None],
# ) -> bool:
#     """Tell whether two lists of gradients are all present and numerically equal.
#
#     :param list[torch.Tensor | None] actual_gradients: The gradients under test.
#     :param list[torch.Tensor | None] expected_gradients: The reference gradients.
#     :return bool: `True` when every pair is present and close.
#     """
#     return all(
#         actual is not None
#         and expected is not None
#         and torch.allclose(actual, expected, atol=1e-5)
#         for actual, expected in zip(actual_gradients, expected_gradients, strict=True)
#     )
#
#
# def _backpropagate_cell_and_reference(
#     cell: RecurrentCell,
#     reference_class: Callable[[int, int], torch.nn.RNNCellBase],
#     is_lstm: bool,
# ) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None]]:
#     """Backpropagate the same squared-hidden loss through a cell and its `torch.nn` twin.
#
#     :param RecurrentCell cell: The cell under test.
#     :param Callable reference_class: The `torch.nn` cell class that holds the same weights.
#     :param bool is_lstm: Whether the state is an `(h, c)` pair.
#     :return tuple[list[torch.Tensor | None], list[torch.Tensor | None]]: The cell's weight gradients and the reference's.
#     """
#     reference = _copy_weights_into_reference(cell, reference_class)
#     inputs = _make_inputs()
#     _run_reference(reference, inputs, is_lstm=is_lstm).square().sum().backward()
#     _run_cell(cell, inputs).square().sum().backward()
#     return (
#         [weight.grad for weight in cell.collect_parameters()],
#         [weight.grad for weight in reference.parameters()],
#     )
#
#
# def _are_states_equal(
#     actual_state: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
#     expected_state: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
# ) -> bool:
#     """Tell whether two cell states hold exactly the same values.
#
#     :param torch.Tensor | tuple[torch.Tensor, torch.Tensor] actual_state: The state under test.
#     :param torch.Tensor | tuple[torch.Tensor, torch.Tensor] expected_state: The reference state.
#     :return bool: `True` when every tensor of the states is equal.
#     """
#     if isinstance(actual_state, torch.Tensor) and isinstance(
#         expected_state, torch.Tensor
#     ):
#         return torch.equal(actual_state, expected_state)
#     return all(
#         torch.equal(actual, expected)
#         for actual, expected in zip(actual_state, expected_state, strict=True)
#     )
#
#
# def _list_identities(weights: list[torch.Tensor]) -> list[int]:
#     """Give the object identity of every tensor, to compare order without comparing values.
#
#     :param list[torch.Tensor] weights: The tensors to identify.
#     :return list[int]: One identity per tensor, in order.
#     """
#     return [id(weight) for weight in weights]
#
#
# class TestDrawUniformWeights(unittest.TestCase):
#     def test_when_the_weights_are_drawn_then_every_entry_is_within_the_inverse_sqrt_hidden_bound(
#         self,
#     ) -> None:
#         # Given
#         expected_bound = 1.0 / math.sqrt(HIDDEN)
#         generator = torch.Generator().manual_seed(0)
#
#         # When
#         weights = draw_uniform_weights((50, 50), HIDDEN, generator)
#         actual_largest_entry = float(weights.abs().max())
#
#         # Then
#         self.assertLessEqual(actual_largest_entry, expected_bound)
#
#     def test_when_the_weights_are_drawn_then_both_signs_appear(self) -> None:
#         # Given
#         generator = torch.Generator().manual_seed(0)
#         expected_has_both_signs = True
#
#         # When
#         weights = draw_uniform_weights((50, 50), HIDDEN, generator)
#         actual_has_both_signs = bool((weights < 0).any() and (weights > 0).any())
#
#         # Then
#         self.assertEqual(actual_has_both_signs, expected_has_both_signs)
#
#
# class TestRecurrentCellInit(unittest.TestCase):
#     def test_when_an_elman_cell_is_constructed_then_each_weight_has_gate_stacked_shape(
#         self,
#     ) -> None:
#         # Given
#         expected_shapes = _build_expected_weight_shapes(GATES[ElmanCell])
#
#         # When
#         actual_shapes = _collect_weight_shapes(ElmanCell)
#
#         # Then
#         self.assertEqual(actual_shapes, expected_shapes)
#
#     def test_when_an_lstm_cell_is_constructed_then_each_weight_has_gate_stacked_shape(
#         self,
#     ) -> None:
#         # Given
#         expected_shapes = _build_expected_weight_shapes(GATES[LstmCell])
#
#         # When
#         actual_shapes = _collect_weight_shapes(LstmCell)
#
#         # Then
#         self.assertEqual(actual_shapes, expected_shapes)
#
#     def test_when_a_gru_cell_is_constructed_then_each_weight_has_gate_stacked_shape(
#         self,
#     ) -> None:
#         # Given
#         expected_shapes = _build_expected_weight_shapes(GATES[GruCell])
#
#         # When
#         actual_shapes = _collect_weight_shapes(GruCell)
#
#         # Then
#         self.assertEqual(actual_shapes, expected_shapes)
#
#     def test_when_an_elman_cell_is_constructed_then_every_weight_is_a_trainable_leaf(
#         self,
#     ) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         expected_are_trainable_leaves = True
#
#         # When
#         actual_are_trainable_leaves = _are_trainable_leaves(cell.collect_parameters())
#
#         # Then
#         self.assertEqual(actual_are_trainable_leaves, expected_are_trainable_leaves)
#
#     def test_when_an_lstm_cell_is_constructed_then_every_weight_is_a_trainable_leaf(
#         self,
#     ) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=0)
#         expected_are_trainable_leaves = True
#
#         # When
#         actual_are_trainable_leaves = _are_trainable_leaves(cell.collect_parameters())
#
#         # Then
#         self.assertEqual(actual_are_trainable_leaves, expected_are_trainable_leaves)
#
#     def test_when_a_gru_cell_is_constructed_then_every_weight_is_a_trainable_leaf(
#         self,
#     ) -> None:
#         # Given
#         cell = GruCell(INPUT, HIDDEN, seed=0)
#         expected_are_trainable_leaves = True
#
#         # When
#         actual_are_trainable_leaves = _are_trainable_leaves(cell.collect_parameters())
#
#         # Then
#         self.assertEqual(actual_are_trainable_leaves, expected_are_trainable_leaves)
#
#     def test_when_the_seed_is_the_same_then_weights_are_equal(self) -> None:
#         # Given
#         expected_weight = ElmanCell(INPUT, HIDDEN, seed=1).weight_hh
#
#         # When
#         actual_weight = ElmanCell(INPUT, HIDDEN, seed=1).weight_hh
#
#         # Then
#         self.assertTrue(torch.equal(actual_weight, expected_weight))
#
#     def test_when_the_seeds_differ_then_weights_differ(self) -> None:
#         # Given
#         first_weight = ElmanCell(INPUT, HIDDEN, seed=1).weight_hh
#         expected_are_equal = False
#
#         # When
#         second_weight = ElmanCell(INPUT, HIDDEN, seed=2).weight_hh
#         actual_are_equal = torch.equal(first_weight, second_weight)
#
#         # Then
#         self.assertEqual(actual_are_equal, expected_are_equal)
#
#     def test_when_an_elman_cell_is_constructed_then_every_weight_is_within_the_inverse_sqrt_hidden_bound(
#         self,
#     ) -> None:
#         # Given
#         expected_bound = 1.0 / math.sqrt(HIDDEN)
#
#         # When
#         weights = ElmanCell(INPUT, HIDDEN, seed=0).collect_parameters()
#         actual_largest_entry = max(
#             float(weight.detach().abs().max()) for weight in weights
#         )
#
#         # Then
#         self.assertLessEqual(actual_largest_entry, expected_bound)
#
#     def test_when_a_cell_is_constructed_then_its_weights_are_on_the_cpu(self) -> None:
#         # Given
#         expected_device_types = {"cpu"}
#
#         # When
#         weights = ElmanCell(INPUT, HIDDEN, seed=0).collect_parameters()
#         actual_device_types = {weight.device.type for weight in weights}
#
#         # Then
#         self.assertEqual(actual_device_types, expected_device_types)
#
#
# class TestRecurrentCellMakeTrainable(unittest.TestCase):
#     def test_when_the_weights_were_detached_then_every_weight_becomes_a_leaf_requiring_grad(
#         self,
#     ) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         for weight in cell.collect_parameters():
#             weight.requires_grad_(False)
#         expected_are_trainable_leaves = True
#
#         # When
#         cell._make_trainable()
#         actual_are_trainable_leaves = _are_trainable_leaves(cell.collect_parameters())
#
#         # Then
#         self.assertEqual(actual_are_trainable_leaves, expected_are_trainable_leaves)
#
#     def test_when_called_then_the_weight_values_are_unchanged(self) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         expected_weight = cell.weight_hh.detach().clone()
#
#         # When
#         cell._make_trainable()
#         actual_weight = cell.weight_hh
#
#         # Then
#         self.assertTrue(torch.equal(actual_weight, expected_weight))
#
#
# class TestRecurrentCellCollectParameters(unittest.TestCase):
#     def test_when_called_on_an_elman_cell_then_weights_come_in_the_documented_order(
#         self,
#     ) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         expected_identities = _list_identities(
#             [cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh]
#         )
#
#         # When
#         actual_identities = _list_identities(cell.collect_parameters())
#
#         # Then
#         self.assertEqual(actual_identities, expected_identities)
#
#     def test_when_called_on_an_lstm_cell_then_weights_come_in_the_documented_order(
#         self,
#     ) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=0)
#         expected_identities = _list_identities(
#             [cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh]
#         )
#
#         # When
#         actual_identities = _list_identities(cell.collect_parameters())
#
#         # Then
#         self.assertEqual(actual_identities, expected_identities)
#
#     def test_when_called_on_a_gru_cell_then_weights_come_in_the_documented_order(
#         self,
#     ) -> None:
#         # Given
#         cell = GruCell(INPUT, HIDDEN, seed=0)
#         expected_identities = _list_identities(
#             [cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh]
#         )
#
#         # When
#         actual_identities = _list_identities(cell.collect_parameters())
#
#         # Then
#         self.assertEqual(actual_identities, expected_identities)
#
#
# class TestRecurrentCellTo(unittest.TestCase):
#     def test_when_moved_then_it_returns_the_same_cell(self) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         expected_cell = cell
#
#         # When
#         actual_cell = cell.to(torch.device("cpu"))
#
#         # Then
#         self.assertIs(actual_cell, expected_cell)
#
#     def test_when_an_elman_cell_is_moved_then_every_weight_is_a_trainable_leaf(
#         self,
#     ) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         expected_are_trainable_leaves = True
#
#         # When
#         cell.to(torch.device("cpu"))
#         actual_are_trainable_leaves = _are_trainable_leaves(cell.collect_parameters())
#
#         # Then
#         self.assertEqual(actual_are_trainable_leaves, expected_are_trainable_leaves)
#
#     def test_when_an_lstm_cell_is_moved_then_every_weight_is_a_trainable_leaf(
#         self,
#     ) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=0)
#         expected_are_trainable_leaves = True
#
#         # When
#         cell.to(torch.device("cpu"))
#         actual_are_trainable_leaves = _are_trainable_leaves(cell.collect_parameters())
#
#         # Then
#         self.assertEqual(actual_are_trainable_leaves, expected_are_trainable_leaves)
#
#     def test_when_a_gru_cell_is_moved_then_every_weight_is_a_trainable_leaf(
#         self,
#     ) -> None:
#         # Given
#         cell = GruCell(INPUT, HIDDEN, seed=0)
#         expected_are_trainable_leaves = True
#
#         # When
#         cell.to(torch.device("cpu"))
#         actual_are_trainable_leaves = _are_trainable_leaves(cell.collect_parameters())
#
#         # Then
#         self.assertEqual(actual_are_trainable_leaves, expected_are_trainable_leaves)
#
#     def test_when_moved_then_the_weight_values_are_unchanged(self) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         expected_weight = cell.weight_ih.detach().clone()
#
#         # When
#         cell.to(torch.device("cpu"))
#         actual_weight = cell.weight_ih
#
#         # Then
#         self.assertTrue(torch.equal(actual_weight, expected_weight))
#
#
# class TestRecurrentCellCall(unittest.TestCase):
#     def test_when_an_elman_cell_is_called_then_it_returns_what_forward_returns(
#         self,
#     ) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         step_input = _make_inputs()[:, 0]
#         expected_state = cell.forward(step_input)
#
#         # When
#         actual_state = cell(step_input)
#
#         # Then
#         self.assertTrue(_are_states_equal(actual_state, expected_state))
#
#     def test_when_an_lstm_cell_is_called_then_it_returns_what_forward_returns(
#         self,
#     ) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=0)
#         step_input = _make_inputs()[:, 0]
#         expected_state = cell.forward(step_input)
#
#         # When
#         actual_state = cell(step_input)
#
#         # Then
#         self.assertTrue(_are_states_equal(actual_state, expected_state))
#
#     def test_when_a_gru_cell_is_called_then_it_returns_what_forward_returns(
#         self,
#     ) -> None:
#         # Given
#         cell = GruCell(INPUT, HIDDEN, seed=0)
#         step_input = _make_inputs()[:, 0]
#         expected_state = cell.forward(step_input)
#
#         # When
#         actual_state = cell(step_input)
#
#         # Then
#         self.assertTrue(_are_states_equal(actual_state, expected_state))
#
#     def test_when_a_state_is_given_then_it_is_passed_on_to_forward(self) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         step_input = _make_inputs()[:, 0]
#         previous_state = torch.randn(BATCH, HIDDEN)
#         expected_state = cell.forward(step_input, previous_state)
#
#         # When
#         actual_state = cell(step_input, previous_state)
#
#         # Then
#         self.assertTrue(_are_states_equal(actual_state, expected_state))
#
#
# class TestRecurrentCellProject(unittest.TestCase):
#     def test_when_called_then_the_input_projection_is_the_gate_stacked_affine_map(
#         self,
#     ) -> None:
#         # Given
#         cell = GruCell(INPUT, HIDDEN, seed=0)
#         step_input = _make_inputs()[:, 0]
#         hidden = torch.randn(BATCH, HIDDEN)
#         expected_projection = step_input @ cell.weight_ih.T + cell.bias_ih
#
#         # When
#         actual_projection, _ = cell._project(step_input, hidden)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_projection, expected_projection))
#
#     def test_when_called_then_the_hidden_projection_is_the_gate_stacked_affine_map(
#         self,
#     ) -> None:
#         # Given
#         cell = GruCell(INPUT, HIDDEN, seed=0)
#         step_input = _make_inputs()[:, 0]
#         hidden = torch.randn(BATCH, HIDDEN)
#         expected_projection = hidden @ cell.weight_hh.T + cell.bias_hh
#
#         # When
#         _, actual_projection = cell._project(step_input, hidden)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_projection, expected_projection))
#
#     def test_when_called_then_the_input_projection_has_one_column_per_stacked_gate(
#         self,
#     ) -> None:
#         # Given
#         cell = GruCell(INPUT, HIDDEN, seed=0)
#         step_input = _make_inputs()[:, 0]
#         hidden = torch.randn(BATCH, HIDDEN)
#         expected_shape = (BATCH, GATES[GruCell] * HIDDEN)
#
#         # When
#         actual_projection, _ = cell._project(step_input, hidden)
#
#         # Then
#         self.assertEqual(tuple(actual_projection.shape), expected_shape)
#
#
# class TestRecurrentCellZeros(unittest.TestCase):
#     def test_when_called_then_the_shape_is_batch_by_hidden(self) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         step_input = torch.ones(BATCH, INPUT)
#         expected_shape = (BATCH, HIDDEN)
#
#         # When
#         actual_shape = tuple(cell._zeros(step_input).shape)
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_called_then_every_entry_is_zero(self) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         step_input = torch.ones(BATCH, INPUT)
#         expected_hidden = torch.zeros(BATCH, HIDDEN)
#
#         # When
#         actual_hidden = cell._zeros(step_input)
#
#         # Then
#         self.assertTrue(torch.equal(actual_hidden, expected_hidden))
#
#     def test_when_the_input_is_float64_then_the_dtype_is_float64(self) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         step_input = torch.zeros(BATCH, INPUT, dtype=torch.float64)
#         expected_dtype = torch.float64
#
#         # When
#         actual_dtype = cell._zeros(step_input).dtype
#
#         # Then
#         self.assertEqual(actual_dtype, expected_dtype)
#
#
# # `RecurrentCell.create_initial_state`, `extract_hidden` and `forward` are abstract
# # methods with no body; each concrete cell's version is tested in its own class below.
#
#
# class TestHiddenStateCellCreateInitialState(unittest.TestCase):
#     def test_when_called_then_the_shape_is_batch_by_hidden(self) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         step_input = torch.zeros(BATCH, INPUT)
#         expected_shape = (BATCH, HIDDEN)
#
#         # When
#         actual_shape = tuple(cell.create_initial_state(step_input).shape)
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_called_then_every_entry_is_zero(self) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         step_input = torch.ones(BATCH, INPUT)
#         expected_hidden = torch.zeros(BATCH, HIDDEN)
#
#         # When
#         actual_hidden = cell.create_initial_state(step_input)
#
#         # Then
#         self.assertTrue(torch.equal(actual_hidden, expected_hidden))
#
#
# class TestHiddenStateCellExtractHidden(unittest.TestCase):
#     def test_when_called_then_it_returns_the_state_itself(self) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         expected_hidden = torch.randn(BATCH, HIDDEN)
#
#         # When
#         actual_hidden = cell.extract_hidden(expected_hidden)
#
#         # Then
#         self.assertIs(actual_hidden, expected_hidden)
#
#
# class TestElmanCellForward(unittest.TestCase):
#     def test_when_stepped_then_the_new_state_is_tanh_of_the_two_projections(
#         self,
#     ) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         step_input = _make_inputs()[:, 0]
#         hidden = torch.randn(BATCH, HIDDEN)
#         expected_state = torch.tanh(
#             step_input @ cell.weight_ih.T
#             + cell.bias_ih
#             + hidden @ cell.weight_hh.T
#             + cell.bias_hh
#         )
#
#         # When
#         actual_state = cell(step_input, hidden)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_state, expected_state))
#
#     def test_when_no_state_is_given_then_it_equals_a_step_from_the_zero_state(
#         self,
#     ) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         step_input = _make_inputs()[:, 0]
#         expected_state = cell(step_input, cell.create_initial_state(step_input))
#
#         # When
#         actual_state = cell(step_input)
#
#         # Then
#         self.assertTrue(torch.equal(actual_state, expected_state))
#
#     def test_when_stepped_then_the_hidden_state_stays_within_minus_one_and_one(
#         self,
#     ) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#         expected_is_bounded = True
#
#         # When
#         hidden_vectors = _run_cell(cell, _make_inputs() * LARGE_INPUT_SCALE)
#         actual_is_bounded = bool(((hidden_vectors >= -1) & (hidden_vectors <= 1)).all())
#
#         # Then
#         self.assertEqual(actual_is_bounded, expected_is_bounded)
#
#     def test_when_backpropagated_then_the_gradients_match_torch_nn_rnn_cell(
#         self,
#     ) -> None:
#         # Given
#         cell = ElmanCell(INPUT, HIDDEN, seed=0)
#
#         # When
#         actual_gradients, expected_gradients = _backpropagate_cell_and_reference(
#             cell, torch.nn.RNNCell, is_lstm=False
#         )
#
#         # Then
#         self.assertTrue(_gradients_match(actual_gradients, expected_gradients))
#
#
# class TestGruCellForward(unittest.TestCase):
#     def test_when_stepped_over_large_inputs_then_the_hidden_vectors_stay_finite(
#         self,
#     ) -> None:
#         # Given
#         cell = GruCell(INPUT, HIDDEN, seed=0)
#         expected_is_finite = True
#
#         # When
#         hidden_vectors = _run_cell(cell, _make_inputs() * LARGE_INPUT_SCALE)
#         actual_is_finite = bool(torch.isfinite(hidden_vectors).all())
#
#         # Then
#         self.assertEqual(actual_is_finite, expected_is_finite)
#
#     def test_when_stepped_over_large_inputs_then_the_hidden_state_stays_within_minus_one_and_one(
#         self,
#     ) -> None:
#         # Given
#         cell = GruCell(INPUT, HIDDEN, seed=0)
#         expected_is_bounded = True
#
#         # When
#         hidden_vectors = _run_cell(cell, _make_inputs() * LARGE_INPUT_SCALE)
#         actual_is_bounded = bool(((hidden_vectors >= -1) & (hidden_vectors <= 1)).all())
#
#         # Then
#         self.assertEqual(actual_is_bounded, expected_is_bounded)
#
#     def test_when_the_reset_gate_is_closed_then_the_candidate_ignores_the_hidden_vector(
#         self,
#     ) -> None:
#         # Given
#         # a huge negative reset bias forces r ~ 0, and a huge negative update bias forces z ~ 0
#         cell = GruCell(INPUT, HIDDEN, seed=0)
#         with torch.no_grad():
#             cell.bias_ih[:HIDDEN] = -SATURATING_BIAS
#             cell.bias_ih[HIDDEN : 2 * HIDDEN] = -SATURATING_BIAS
#         step_input = torch.randn(BATCH, INPUT)
#         hidden = torch.randn(BATCH, HIDDEN)
#         x_candidate = (
#             step_input @ cell.weight_ih[2 * HIDDEN :].T + cell.bias_ih[2 * HIDDEN :]
#         )
#         expected_state = torch.tanh(x_candidate)
#
#         # When
#         actual_state = cell(step_input, hidden)
#
#         # Then
#         self.assertTrue(
#             torch.allclose(actual_state, expected_state, atol=SATURATION_TOLERANCE)
#         )
#
#     def test_when_the_update_gate_is_open_then_the_hidden_vector_is_kept(self) -> None:
#         # Given
#         # a huge positive update bias forces z ~ 1, so h' ~ h
#         cell = GruCell(INPUT, HIDDEN, seed=0)
#         with torch.no_grad():
#             cell.bias_ih[HIDDEN : 2 * HIDDEN] = SATURATING_BIAS
#         step_input = torch.randn(BATCH, INPUT)
#         expected_state = torch.randn(BATCH, HIDDEN)
#
#         # When
#         actual_state = cell(step_input, expected_state)
#
#         # Then
#         self.assertTrue(
#             torch.allclose(actual_state, expected_state, atol=SATURATION_TOLERANCE)
#         )
#
#     def test_when_no_state_is_given_then_it_equals_a_step_from_the_zero_state(
#         self,
#     ) -> None:
#         # Given
#         cell = GruCell(INPUT, HIDDEN, seed=0)
#         step_input = _make_inputs()[:, 0]
#         expected_state = cell(step_input, cell.create_initial_state(step_input))
#
#         # When
#         actual_state = cell(step_input)
#
#         # Then
#         self.assertTrue(torch.equal(actual_state, expected_state))
#
#     def test_when_stepped_then_it_matches_torch_nn_gru_cell_over_all_steps(
#         self,
#     ) -> None:
#         # Given
#         cell = GruCell(INPUT, HIDDEN, seed=0)
#         reference = _copy_weights_into_reference(cell, torch.nn.GRUCell)
#         inputs = _make_inputs()
#         expected_states = _run_reference(reference, inputs, is_lstm=False)
#
#         # When
#         actual_states = _run_cell(cell, inputs)
#
#         # Then
#         self.assertTrue(
#             torch.allclose(actual_states, expected_states, atol=REFERENCE_TOLERANCE)
#         )
#
#     def test_when_backpropagated_then_every_weight_gradient_matches_torch_nn(
#         self,
#     ) -> None:
#         # Given
#         cell = GruCell(INPUT, HIDDEN, seed=0)
#
#         # When
#         actual_gradients, expected_gradients = _backpropagate_cell_and_reference(
#             cell, torch.nn.GRUCell, is_lstm=False
#         )
#
#         # Then
#         self.assertTrue(_gradients_match(actual_gradients, expected_gradients))
#
#
# class TestLstmCellInit(unittest.TestCase):
#     def test_when_a_forget_bias_is_given_then_only_the_forget_gate_bias_is_set(
#         self,
#     ) -> None:
#         # Given
#         forget_bias = 1.0
#         plain_bias = LstmCell(INPUT, HIDDEN, seed=1).bias_ih
#         expected_bias = plain_bias.clone()
#         expected_bias[HIDDEN : 2 * HIDDEN] = forget_bias
#
#         # When
#         actual_bias = LstmCell(INPUT, HIDDEN, seed=1, forget_bias=forget_bias).bias_ih
#
#         # Then
#         self.assertTrue(torch.allclose(actual_bias, expected_bias))
#
#     def test_when_a_forget_bias_is_given_then_bias_ih_stays_a_trainable_leaf(
#         self,
#     ) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=1, forget_bias=1.0)
#         expected_is_trainable_leaf = True
#
#         # When
#         actual_is_trainable_leaf = _are_trainable_leaves([cell.bias_ih])
#
#         # Then
#         self.assertEqual(actual_is_trainable_leaf, expected_is_trainable_leaf)
#
#
# class TestLstmCellCreateInitialState(unittest.TestCase):
#     def test_when_called_then_the_hidden_vector_has_batch_by_hidden_shape(
#         self,
#     ) -> None:
#         # Given
#         step_input = torch.zeros(BATCH, INPUT)
#         expected_shape = (BATCH, HIDDEN)
#
#         # When
#         hidden, _ = LstmCell(INPUT, HIDDEN, seed=0).create_initial_state(step_input)
#         actual_shape = tuple(hidden.shape)
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_called_then_the_cell_vector_has_batch_by_hidden_shape(self) -> None:
#         # Given
#         step_input = torch.zeros(BATCH, INPUT)
#         expected_shape = (BATCH, HIDDEN)
#
#         # When
#         _, cell_state = LstmCell(INPUT, HIDDEN, seed=0).create_initial_state(step_input)
#         actual_shape = tuple(cell_state.shape)
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_called_then_both_vectors_are_zero(self) -> None:
#         # Given
#         step_input = torch.zeros(BATCH, INPUT)
#         expected_total = 0.0
#
#         # When
#         hidden, cell_state = LstmCell(INPUT, HIDDEN, seed=0).create_initial_state(
#             step_input
#         )
#         actual_total = float(hidden.abs().sum() + cell_state.abs().sum())
#
#         # Then
#         self.assertEqual(actual_total, expected_total)
#
#     def test_when_called_then_the_hidden_and_cell_vectors_do_not_share_memory(
#         self,
#     ) -> None:
#         # Given
#         step_input = torch.zeros(BATCH, INPUT)
#         expected_share_memory = False
#
#         # When
#         hidden, cell_state = LstmCell(INPUT, HIDDEN, seed=0).create_initial_state(
#             step_input
#         )
#         actual_share_memory = hidden.data_ptr() == cell_state.data_ptr()
#
#         # Then
#         self.assertEqual(actual_share_memory, expected_share_memory)
#
#
# class TestLstmCellExtractHidden(unittest.TestCase):
#     def test_when_called_then_it_returns_the_first_element_of_the_pair(self) -> None:
#         # Given
#         expected_hidden = torch.randn(BATCH, HIDDEN)
#         state = (expected_hidden, torch.randn(BATCH, HIDDEN))
#
#         # When
#         actual_hidden = LstmCell(INPUT, HIDDEN, seed=0).extract_hidden(state)
#
#         # Then
#         self.assertIs(actual_hidden, expected_hidden)
#
#
# class TestLstmCellForward(unittest.TestCase):
#     def test_when_stepped_over_large_inputs_then_the_hidden_and_cell_vectors_stay_finite(
#         self,
#     ) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=0)
#         inputs = _make_inputs() * LARGE_INPUT_SCALE
#         expected_is_finite = True
#
#         # When
#         state = None
#         for step in range(inputs.shape[1]):
#             state = cell(inputs[:, step], state)
#         assert state is not None
#         actual_is_finite = all(bool(torch.isfinite(vector).all()) for vector in state)
#
#         # Then
#         self.assertEqual(actual_is_finite, expected_is_finite)
#
#     def test_when_stepped_over_large_inputs_then_the_hidden_state_stays_within_minus_one_and_one(
#         self,
#     ) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=0)
#         expected_is_bounded = True
#
#         # When
#         hidden_vectors = _run_cell(cell, _make_inputs() * LARGE_INPUT_SCALE)
#         actual_is_bounded = bool(((hidden_vectors >= -1) & (hidden_vectors <= 1)).all())
#
#         # Then
#         self.assertEqual(actual_is_bounded, expected_is_bounded)
#
#     def test_when_stepped_from_zeros_then_the_cell_vector_is_input_gate_times_candidate(
#         self,
#     ) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=0)
#         step_input = _make_inputs()[:, 0]
#         input_rows = slice(0, HIDDEN)
#         candidate_rows = slice(2 * HIDDEN, 3 * HIDDEN)
#
#         def pre_activation(rows: slice) -> torch.Tensor:
#             return (
#                 step_input @ cell.weight_ih[rows].T
#                 + cell.bias_ih[rows]
#                 + cell.bias_hh[rows]
#             )
#
#         expected_cell = torch.sigmoid(pre_activation(input_rows)) * torch.tanh(
#             pre_activation(candidate_rows)
#         )
#
#         # When
#         _, actual_cell = cell(step_input)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_cell, expected_cell, atol=1e-6))
#
#     def test_when_stepped_then_the_hidden_vector_has_batch_by_hidden_shape(
#         self,
#     ) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=0)
#         expected_shape = (BATCH, HIDDEN)
#
#         # When
#         hidden, _ = cell(_make_inputs()[:, 0])
#         actual_shape = tuple(hidden.shape)
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_stepped_then_the_cell_vector_has_batch_by_hidden_shape(self) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=0)
#         expected_shape = (BATCH, HIDDEN)
#
#         # When
#         _, cell_state = cell(_make_inputs()[:, 0])
#         actual_shape = tuple(cell_state.shape)
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_no_state_is_given_then_it_equals_a_step_from_the_zero_state(
#         self,
#     ) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=0)
#         step_input = _make_inputs()[:, 0]
#         expected_state = cell(step_input, cell.create_initial_state(step_input))
#
#         # When
#         actual_state = cell(step_input)
#
#         # Then
#         self.assertTrue(_are_states_equal(actual_state, expected_state))
#
#     def test_when_stepped_then_it_matches_torch_nn_lstm_cell_over_all_steps(
#         self,
#     ) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=0)
#         reference = _copy_weights_into_reference(cell, torch.nn.LSTMCell)
#         inputs = _make_inputs()
#         expected_states = _run_reference(reference, inputs, is_lstm=True)
#
#         # When
#         actual_states = _run_cell(cell, inputs)
#
#         # Then
#         self.assertTrue(
#             torch.allclose(actual_states, expected_states, atol=REFERENCE_TOLERANCE)
#         )
#
#     def test_when_backpropagated_then_every_weight_gradient_matches_torch_nn(
#         self,
#     ) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=0)
#
#         # When
#         actual_gradients, expected_gradients = _backpropagate_cell_and_reference(
#             cell, torch.nn.LSTMCell, is_lstm=True
#         )
#
#         # Then
#         self.assertTrue(_gradients_match(actual_gradients, expected_gradients))
#
#
# class TestLstmCellSplitGates(unittest.TestCase):
#     def test_when_called_then_four_slices_are_returned(self) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=0)
#         step_input = _make_inputs()[:, 0]
#         hidden = torch.randn(BATCH, HIDDEN)
#         expected_count = GATES[LstmCell]
#
#         # When
#         actual_count = len(cell._split_gates(step_input, hidden))
#
#         # Then
#         self.assertEqual(actual_count, expected_count)
#
#     def test_when_called_then_every_slice_has_batch_by_hidden_shape(self) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=0)
#         step_input = _make_inputs()[:, 0]
#         hidden = torch.randn(BATCH, HIDDEN)
#         expected_shapes = {(BATCH, HIDDEN)}
#
#         # When
#         slices = cell._split_gates(step_input, hidden)
#         actual_shapes = {tuple(gate_slice.shape) for gate_slice in slices}
#
#         # Then
#         self.assertEqual(actual_shapes, expected_shapes)
#
#     def test_when_called_then_the_second_slice_is_the_forget_gate_pre_activation(
#         self,
#     ) -> None:
#         # Given
#         cell = LstmCell(INPUT, HIDDEN, seed=0)
#         step_input = _make_inputs()[:, 0]
#         hidden = torch.randn(BATCH, HIDDEN)
#         rows = slice(HIDDEN, 2 * HIDDEN)
#         expected_forget = (
#             step_input @ cell.weight_ih[rows].T
#             + cell.bias_ih[rows]
#             + hidden @ cell.weight_hh[rows].T
#             + cell.bias_hh[rows]
#         )
#
#         # When
#         actual_forget = cell._split_gates(step_input, hidden)[1]
#
#         # Then
#         self.assertTrue(torch.allclose(actual_forget, expected_forget, atol=1e-6))
