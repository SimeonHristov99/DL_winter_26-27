# import math
# import unittest
#
# import torch
#
# from dl_lib.optim.optimizers.adam import Adam
# from dl_lib.recurrent.cells import ElmanCell, GruCell, LstmCell, RecurrentCell
# from dl_lib.recurrent.classifier import SequenceClassifier
# from dl_lib.recurrent.functional import unroll
#
# HIDDEN = 5
# CLASSES = 2
#
#
# def _make_model(
#     cell_class: type[RecurrentCell] = ElmanCell,
# ) -> SequenceClassifier:
#     """Build a small seeded classifier with two classes.
#
#     :param type[RecurrentCell] cell_class: The recurrent cell class to read out.
#     :return SequenceClassifier: The model under test.
#     """
#     return SequenceClassifier(cell_class(2, HIDDEN, seed=0), CLASSES, seed=0)
#
#
# def _backpropagate_one_batch(model: SequenceClassifier) -> list[torch.Tensor | None]:
#     """Backpropagate the loss of a fixed batch and return every parameter gradient.
#
#     :param SequenceClassifier model: The model to backpropagate through.
#     :return list[torch.Tensor | None]: One gradient per entry of `model.collect_parameters()`.
#     """
#     inputs = torch.randn(4, 6, 2, generator=torch.Generator().manual_seed(0))
#     labels = torch.tensor([0, 1, 0, 1])
#     model(inputs, labels)["loss"].backward()
#     return [weight.grad for weight in model.collect_parameters()]
#
#
# def _train_and_measure_loss_drop(model: SequenceClassifier) -> tuple[float, float]:
#     """Train on a fixed batch for 30 Adam steps.
#
#     :param SequenceClassifier model: The model to train.
#     :return tuple[float, float]: The loss before training and the loss after it.
#     """
#     optimizer = Adam(model.collect_parameters(), lr=0.02)
#     inputs = torch.randn(8, 6, 2, generator=torch.Generator().manual_seed(0))
#     labels = torch.tensor([0, 1] * 4)
#     loss_before = model(inputs, labels)["loss"].item()
#     for _ in range(30):
#         optimizer.zero_grad()
#         model(inputs, labels)["loss"].backward()
#         optimizer.step()
#     return loss_before, model(inputs, labels)["loss"].item()
#
#
# def _are_all_present(gradients: list[torch.Tensor | None]) -> bool:
#     """Tell whether every gradient exists.
#
#     :param list[torch.Tensor | None] gradients: The gradients to check.
#     :return bool: `True` when none of them is `None`.
#     """
#     return all(gradient is not None for gradient in gradients)
#
#
# def _are_all_finite(gradients: list[torch.Tensor | None]) -> bool:
#     """Tell whether every existing gradient holds only finite numbers.
#
#     :param list[torch.Tensor | None] gradients: The gradients to check.
#     :return bool: `True` when no entry is `nan` or infinite.
#     """
#     return all(
#         bool(torch.isfinite(gradient).all())
#         for gradient in gradients
#         if gradient is not None
#     )
#
#
# def _make_stacked_model(
#     cell_class: type[RecurrentCell] = GruCell,
# ) -> SequenceClassifier:
#     """Build a small seeded two-layer classifier with two classes.
#
#     :param type[RecurrentCell] cell_class: The cell class of both layers.
#     :return SequenceClassifier: The model under test; the layers have hidden sizes 5 and 3.
#     """
#     return SequenceClassifier(
#         cell_class(2, HIDDEN, seed=0),
#         CLASSES,
#         seed=0,
#         upper_cells=[cell_class(HIDDEN, 3, seed=1)],
#     )
#
#
# class TestSequenceClassifierInit(unittest.TestCase):
#     def test_when_constructed_then_the_head_weight_maps_hidden_to_classes(self) -> None:
#         # Given
#         expected_shape = (CLASSES, HIDDEN)
#
#         # When
#         actual_shape = tuple(_make_model().weight.shape)
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_constructed_then_the_head_bias_has_one_entry_per_class(self) -> None:
#         # Given
#         expected_shape = (CLASSES,)
#
#         # When
#         actual_shape = tuple(_make_model().bias.shape)
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_constructed_then_the_head_weight_is_within_the_inverse_sqrt_hidden_bound(
#         self,
#     ) -> None:
#         # Given
#         expected_bound = 1.0 / math.sqrt(HIDDEN)
#
#         # When
#         actual_largest_entry = float(_make_model().weight.detach().abs().max())
#
#         # Then
#         self.assertLessEqual(actual_largest_entry, expected_bound)
#
#     def test_when_constructed_then_the_head_bias_starts_at_zero(self) -> None:
#         # Given
#         expected_bias = torch.zeros(CLASSES)
#
#         # When
#         actual_bias = _make_model().bias
#
#         # Then
#         self.assertTrue(torch.equal(actual_bias, expected_bias))
#
#     def test_when_constructed_then_the_head_weight_is_a_trainable_leaf(self) -> None:
#         # Given
#         expected_is_trainable_leaf = True
#
#         # When
#         weight = _make_model().weight
#         actual_is_trainable_leaf = weight.requires_grad and weight.is_leaf
#
#         # Then
#         self.assertEqual(actual_is_trainable_leaf, expected_is_trainable_leaf)
#
#     def test_when_constructed_then_the_head_bias_is_a_trainable_leaf(self) -> None:
#         # Given
#         expected_is_trainable_leaf = True
#
#         # When
#         bias = _make_model().bias
#         actual_is_trainable_leaf = bias.requires_grad and bias.is_leaf
#
#         # Then
#         self.assertEqual(actual_is_trainable_leaf, expected_is_trainable_leaf)
#
#     def test_when_the_seed_is_the_same_then_the_head_weights_are_equal(self) -> None:
#         # Given
#         expected_weight = _make_model().weight
#
#         # When
#         actual_weight = _make_model().weight
#
#         # Then
#         self.assertTrue(torch.equal(actual_weight, expected_weight))
#
#     def test_when_stacked_then_the_head_weight_maps_the_top_layer_to_classes(
#         self,
#     ) -> None:
#         # Given
#         expected_shape = (CLASSES, 3)
#
#         # When
#         actual_shape = tuple(_make_stacked_model().weight.shape)
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_constructed_then_every_weight_is_on_the_cpu(self) -> None:
#         # Given
#         expected_device_types = {"cpu"}
#
#         # When
#         actual_device_types = {
#             weight.device.type for weight in _make_stacked_model().collect_parameters()
#         }
#
#         # Then
#         self.assertEqual(actual_device_types, expected_device_types)
#
#
# class TestSequenceClassifierLogitsFrom(unittest.TestCase):
#     def test_when_called_then_the_logits_have_one_row_per_hidden_vector_and_one_column_per_class(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model()
#         last_hidden = torch.randn(4, HIDDEN)
#         expected_shape = (4, CLASSES)
#
#         # When
#         actual_shape = tuple(model.logits_from(last_hidden).shape)
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_called_then_the_logits_are_the_affine_map_of_the_hidden_vectors(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model()
#         model.bias = torch.tensor([0.5, -0.5])
#         last_hidden = torch.randn(4, HIDDEN)
#         expected_logits = last_hidden @ model.weight.T + model.bias
#
#         # When
#         actual_logits = model.logits_from(last_hidden)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_logits, expected_logits))
#
#
# class TestSequenceClassifierCall(unittest.TestCase):
#     def test_when_there_are_no_labels_then_only_logits_are_returned(self) -> None:
#         # Given
#         inputs = torch.randn(4, 6, 2)
#         expected_keys = ["logits"]
#
#         # When
#         actual_keys = list(_make_model()(inputs))
#
#         # Then
#         self.assertEqual(actual_keys, expected_keys)
#
#     def test_when_there_are_no_labels_then_the_logits_have_one_row_per_sequence_and_one_column_per_class(
#         self,
#     ) -> None:
#         # Given
#         inputs = torch.randn(4, 6, 2)
#         expected_shape = (4, CLASSES)
#
#         # When
#         actual_shape = tuple(_make_model()(inputs)["logits"].shape)
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_called_then_the_logits_come_from_the_last_hidden_vector(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model()
#         inputs = torch.randn(4, 6, 2)
#         last_hidden = unroll(model.cell, inputs)[-1]
#         expected_logits = model.logits_from(last_hidden)
#
#         # When
#         actual_logits = model(inputs)["logits"]
#
#         # Then
#         self.assertTrue(torch.allclose(actual_logits, expected_logits))
#
#     def test_when_called_then_the_logits_are_finite(self) -> None:
#         # Given
#         inputs = torch.randn(4, 6, 2)
#         expected_is_finite = True
#
#         # When
#         logits = _make_model()(inputs)["logits"]
#         actual_is_finite = bool(torch.isfinite(logits).all())
#
#         # Then
#         self.assertEqual(actual_is_finite, expected_is_finite)
#
#     def test_when_stacked_then_the_logits_are_finite(self) -> None:
#         # Given
#         inputs = torch.randn(4, 6, 2)
#         expected_is_finite = True
#
#         # When
#         logits = _make_stacked_model()(inputs)["logits"]
#         actual_is_finite = bool(torch.isfinite(logits).all())
#
#         # Then
#         self.assertEqual(actual_is_finite, expected_is_finite)
#
#     def test_when_labels_are_given_then_the_loss_is_a_scalar(self) -> None:
#         # Given
#         inputs = torch.randn(4, 6, 2)
#         labels = torch.tensor([0, 1, 0, 1])
#         expected_dimensions = 0
#
#         # When
#         actual_dimensions = _make_model()(inputs, labels)["loss"].ndim
#
#         # Then
#         self.assertEqual(actual_dimensions, expected_dimensions)
#
#     def test_when_labels_are_given_then_the_loss_is_finite(self) -> None:
#         # Given
#         inputs = torch.randn(4, 6, 2)
#         labels = torch.tensor([0, 1, 0, 1])
#         expected_is_finite = True
#
#         # When
#         loss = _make_model()(inputs, labels)["loss"]
#         actual_is_finite = bool(torch.isfinite(loss))
#
#         # Then
#         self.assertEqual(actual_is_finite, expected_is_finite)
#
#     def test_when_backpropagated_through_an_elman_cell_then_every_parameter_gets_a_gradient(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model(ElmanCell)
#         expected_all_present = True
#
#         # When
#         actual_all_present = _are_all_present(_backpropagate_one_batch(model))
#
#         # Then
#         self.assertEqual(actual_all_present, expected_all_present)
#
#     def test_when_backpropagated_through_an_lstm_cell_then_every_parameter_gets_a_gradient(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model(LstmCell)
#         expected_all_present = True
#
#         # When
#         actual_all_present = _are_all_present(_backpropagate_one_batch(model))
#
#         # Then
#         self.assertEqual(actual_all_present, expected_all_present)
#
#     def test_when_backpropagated_through_a_gru_cell_then_every_parameter_gets_a_gradient(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model(GruCell)
#         expected_all_present = True
#
#         # When
#         actual_all_present = _are_all_present(_backpropagate_one_batch(model))
#
#         # Then
#         self.assertEqual(actual_all_present, expected_all_present)
#
#     def test_when_backpropagated_through_stacked_gru_layers_then_every_parameter_gets_a_gradient(
#         self,
#     ) -> None:
#         # Given
#         model = _make_stacked_model(GruCell)
#         expected_all_present = True
#
#         # When
#         actual_all_present = _are_all_present(_backpropagate_one_batch(model))
#
#         # Then
#         self.assertEqual(actual_all_present, expected_all_present)
#
#     def test_when_backpropagated_through_stacked_lstm_layers_then_every_parameter_gets_a_gradient(
#         self,
#     ) -> None:
#         # Given
#         model = _make_stacked_model(LstmCell)
#         expected_all_present = True
#
#         # When
#         actual_all_present = _are_all_present(_backpropagate_one_batch(model))
#
#         # Then
#         self.assertEqual(actual_all_present, expected_all_present)
#
#     def test_when_backpropagated_through_an_elman_cell_then_the_gradients_are_finite(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model(ElmanCell)
#         expected_all_finite = True
#
#         # When
#         actual_all_finite = _are_all_finite(_backpropagate_one_batch(model))
#
#         # Then
#         self.assertEqual(actual_all_finite, expected_all_finite)
#
#     def test_when_backpropagated_through_an_lstm_cell_then_the_gradients_are_finite(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model(LstmCell)
#         expected_all_finite = True
#
#         # When
#         actual_all_finite = _are_all_finite(_backpropagate_one_batch(model))
#
#         # Then
#         self.assertEqual(actual_all_finite, expected_all_finite)
#
#     def test_when_backpropagated_through_a_gru_cell_then_the_gradients_are_finite(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model(GruCell)
#         expected_all_finite = True
#
#         # When
#         actual_all_finite = _are_all_finite(_backpropagate_one_batch(model))
#
#         # Then
#         self.assertEqual(actual_all_finite, expected_all_finite)
#
#     def test_when_backpropagated_through_stacked_gru_layers_then_the_gradients_are_finite(
#         self,
#     ) -> None:
#         # Given
#         model = _make_stacked_model(GruCell)
#         expected_all_finite = True
#
#         # When
#         actual_all_finite = _are_all_finite(_backpropagate_one_batch(model))
#
#         # Then
#         self.assertEqual(actual_all_finite, expected_all_finite)
#
#     def test_when_backpropagated_through_stacked_lstm_layers_then_the_gradients_are_finite(
#         self,
#     ) -> None:
#         # Given
#         model = _make_stacked_model(LstmCell)
#         expected_all_finite = True
#
#         # When
#         actual_all_finite = _are_all_finite(_backpropagate_one_batch(model))
#
#         # Then
#         self.assertEqual(actual_all_finite, expected_all_finite)
#
#     def test_when_backpropagated_then_the_gradients_are_not_all_zero(self) -> None:
#         # Given
#         model = _make_model(ElmanCell)
#         expected_floor = 0
#
#         # When
#         gradients = _backpropagate_one_batch(model)
#         actual_total_magnitude = sum(
#             float(gradient.abs().sum())
#             for gradient in gradients
#             if gradient is not None
#         )
#
#         # Then
#         self.assertGreater(actual_total_magnitude, expected_floor)
#
#     def test_when_trained_a_few_steps_with_an_elman_cell_then_the_loss_decreases(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model(ElmanCell)
#
#         # When
#         loss_before, actual_loss = _train_and_measure_loss_drop(model)
#
#         # Then
#         self.assertLess(actual_loss, loss_before)
#
#     def test_when_trained_a_few_steps_with_an_lstm_cell_then_the_loss_decreases(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model(LstmCell)
#
#         # When
#         loss_before, actual_loss = _train_and_measure_loss_drop(model)
#
#         # Then
#         self.assertLess(actual_loss, loss_before)
#
#     def test_when_trained_a_few_steps_with_a_gru_cell_then_the_loss_decreases(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model(GruCell)
#
#         # When
#         loss_before, actual_loss = _train_and_measure_loss_drop(model)
#
#         # Then
#         self.assertLess(actual_loss, loss_before)
#
#     def test_when_trained_a_few_steps_with_stacked_layers_then_the_loss_decreases(
#         self,
#     ) -> None:
#         # Given
#         model = _make_stacked_model()
#
#         # When
#         loss_before, actual_loss = _train_and_measure_loss_drop(model)
#
#         # Then
#         self.assertLess(actual_loss, loss_before)
#
#
# class TestSequenceClassifierCollectParameters(unittest.TestCase):
#     def test_when_called_then_the_cell_weights_come_first_and_the_head_weight_and_bias_follow(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model()
#         expected_identities = [
#             id(weight)
#             for weight in model.cell.collect_parameters() + [model.weight, model.bias]
#         ]
#
#         # When
#         actual_identities = [id(weight) for weight in model.collect_parameters()]
#
#         # Then
#         self.assertEqual(actual_identities, expected_identities)
#
#     def test_when_stacked_then_every_layer_comes_before_the_head(self) -> None:
#         # Given
#         model = _make_stacked_model()
#         expected_identities = [
#             id(weight)
#             for layer in model.layers
#             for weight in layer.collect_parameters()
#         ] + [id(model.weight), id(model.bias)]
#
#         # When
#         actual_identities = [id(weight) for weight in model.collect_parameters()]
#
#         # Then
#         self.assertEqual(actual_identities, expected_identities)
#
#
# class TestSequenceClassifierTo(unittest.TestCase):
#     def test_when_moved_then_it_returns_the_same_model(self) -> None:
#         # Given
#         model = _make_model()
#         expected_model = model
#
#         # When
#         actual_model = model.to(torch.device("cpu"))
#
#         # Then
#         self.assertIs(actual_model, expected_model)
#
#     def test_when_moved_then_every_parameter_is_a_trainable_leaf(self) -> None:
#         # Given
#         model = _make_model()
#         expected_are_trainable_leaves = True
#
#         # When
#         model.to(torch.device("cpu"))
#         actual_are_trainable_leaves = all(
#             weight.requires_grad and weight.is_leaf
#             for weight in model.collect_parameters()
#         )
#
#         # Then
#         self.assertEqual(actual_are_trainable_leaves, expected_are_trainable_leaves)
#
#     def test_when_moved_then_the_head_values_are_unchanged(self) -> None:
#         # Given
#         model = _make_model()
#         expected_weight = model.weight.detach().clone()
#
#         # When
#         model.to(torch.device("cpu"))
#         actual_weight = model.weight
#
#         # Then
#         self.assertTrue(torch.equal(actual_weight, expected_weight))
#
#     def test_when_stacked_and_moved_then_the_upper_layer_weights_are_unchanged(
#         self,
#     ) -> None:
#         # Given
#         model = _make_stacked_model()
#         expected_weights = [
#             weight.detach().clone() for weight in model.layers[1].collect_parameters()
#         ]
#
#         # When
#         model.to(torch.device("cpu"))
#         actual_weights = model.layers[1].collect_parameters()
#
#         # Then
#         self.assertTrue(
#             all(
#                 torch.equal(actual, expected)
#                 for actual, expected in zip(
#                     actual_weights, expected_weights, strict=True
#                 )
#             )
#         )
