# import itertools
# import unittest
#
# import torch
#
# from dl_lib.metrics.functional import calculate_macro_f1
# from dl_lib.optim.optimizers.adam import Adam
# from dl_lib.recurrent.cells import ElmanCell
# from dl_lib.recurrent.classifier import SequenceClassifier
# from dl_lib.recurrent.training import (
#     _evaluate,
#     iterate_batches,
#     predict_classes,
#     train_classifier,
# )
#
#
# class _RecordingClassifier(SequenceClassifier):
#     """A classifier that remembers the inputs and labels of every batch it is scored on."""
#
#     def __init__(self, cell_seed: int) -> None:
#         """Build a two-class Elman classifier.
#
#         :param int cell_seed: The seed of the cell weights.
#         """
#         super().__init__(ElmanCell(2, 8, seed=cell_seed), 2, seed=cell_seed)
#         self.seen_labels: list[list[int]] = []
#         self.seen_first_values: list[list[float]] = []
#
#     def __call__(
#         self, x: torch.Tensor, labels: torch.Tensor | None = None
#     ) -> dict[str, torch.Tensor]:
#         """Classify `x`, recording `labels` and the first value of every sequence first.
#
#         :param torch.Tensor x: Sequences of shape `(batch, steps, features)`.
#         :param torch.Tensor | None labels: Integer labels, or `None`.
#         :return dict[str, torch.Tensor]: The logits and, with labels, the loss.
#         """
#         if labels is not None:
#             self.seen_labels.append(labels.tolist())
#             self.seen_first_values.append(x[:, 0, 0].tolist())
#         return super().__call__(x, labels)
#
#
# def _make_model() -> SequenceClassifier:
#     """Build a small seeded two-class classifier.
#
#     :return SequenceClassifier: The model under test.
#     """
#     return SequenceClassifier(ElmanCell(2, 8, seed=0), 2, seed=0)
#
#
# def _make_toy_split(
#     count: int, steps: int, seed: int = 0
# ) -> tuple[torch.Tensor, torch.Tensor]:
#     """Build sequences whose label is the sign of the first value of feature 0.
#
#     :param int count: The number of sequences.
#     :param int steps: The sequence length.
#     :param int seed: The seed of the draw.
#     :return tuple[torch.Tensor, torch.Tensor]: The inputs `(count, steps, 2)` and the labels `(count,)`.
#     """
#     inputs = torch.randn(count, steps, 2, generator=torch.Generator().manual_seed(seed))
#     return inputs, (inputs[:, 0, 0] > 0).long()
#
#
# def _take_batches(
#     inputs: torch.Tensor, labels: torch.Tensor, batch_size: int, count: int, seed: int
# ) -> list[tuple[torch.Tensor, torch.Tensor]]:
#     """Draw the first `count` batches of `iterate_batches` from a seeded generator.
#
#     :param torch.Tensor inputs: Examples of shape `(n, ...)`.
#     :param torch.Tensor labels: Labels of shape `(n,)`.
#     :param int batch_size: The number of examples per batch.
#     :param int count: The number of batches to draw.
#     :param int seed: The seed of the shuffle.
#     :return list[tuple[torch.Tensor, torch.Tensor]]: The `(batch_inputs, batch_labels)` pairs.
#     """
#     generator = torch.Generator().manual_seed(seed)
#     return list(
#         itertools.islice(iterate_batches(inputs, labels, batch_size, generator), count)
#     )
#
#
# class TestPredictClasses(unittest.TestCase):
#     def test_when_called_then_it_returns_the_class_with_the_highest_logit(self) -> None:
#         # Given
#         model = _make_model()
#         inputs = torch.randn(10, 3, 2)
#         expected_classes = model(inputs)["logits"].argmax(dim=1)
#
#         # When
#         actual_classes = predict_classes(model, inputs)
#
#         # Then
#         self.assertTrue(torch.equal(actual_classes, expected_classes))
#
#     def test_when_one_class_has_a_huge_bias_then_every_sequence_gets_that_class(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model()
#         with torch.no_grad():
#             model.bias[1] = 1e6
#         expected_classes = [1] * 5
#
#         # When
#         actual_classes = predict_classes(model, torch.randn(5, 3, 2)).tolist()
#
#         # Then
#         self.assertEqual(actual_classes, expected_classes)
#
#     def test_when_called_then_no_autograd_graph_is_kept(self) -> None:
#         # Given
#         model = _make_model()
#         inputs = torch.randn(5, 3, 2)
#         expected_requires_grad = False
#
#         # When
#         actual_requires_grad = predict_classes(model, inputs).requires_grad
#
#         # Then
#         self.assertEqual(actual_requires_grad, expected_requires_grad)
#
#
# class TestIterateBatches(unittest.TestCase):
#     def test_when_the_last_batch_of_a_pass_would_be_incomplete_then_every_batch_is_full(
#         self,
#     ) -> None:
#         # Given
#         inputs, labels = _make_toy_split(100, 3)
#         expected_sizes = [32] * 6
#
#         # When
#         batches = _take_batches(inputs, labels, batch_size=32, count=6, seed=0)
#         actual_sizes = [len(batch_labels) for _, batch_labels in batches]
#
#         # Then
#         self.assertEqual(actual_sizes, expected_sizes)
#
#     def test_when_a_pass_over_the_data_ends_then_the_next_pass_uses_a_new_order(
#         self,
#     ) -> None:
#         # Given
#         inputs, labels = _make_toy_split(100, 3)
#
#         # When
#         batches = _take_batches(inputs, labels, batch_size=32, count=6, seed=0)
#         first_pass = [batch_inputs[:, 0, 0].tolist() for batch_inputs, _ in batches[:3]]
#         second_pass = [
#             batch_inputs[:, 0, 0].tolist() for batch_inputs, _ in batches[3:]
#         ]
#
#         # Then
#         self.assertNotEqual(first_pass, second_pass)
#
#     def test_when_a_pass_runs_then_no_example_is_drawn_twice(self) -> None:
#         # Given
#         inputs = torch.arange(100.0).reshape(100, 1, 1)
#         labels = torch.zeros(100, dtype=torch.long)
#         expected_count = 96
#
#         # When
#         batches = _take_batches(inputs, labels, batch_size=32, count=3, seed=0)
#         drawn = torch.cat([batch_inputs.flatten() for batch_inputs, _ in batches])
#         actual_count = len(drawn.unique())
#
#         # Then
#         self.assertEqual(actual_count, expected_count)
#
#     def test_when_batches_are_drawn_then_every_label_stays_with_its_example(
#         self,
#     ) -> None:
#         # Given
#         inputs = torch.arange(100.0).reshape(100, 1, 1)
#         labels = torch.arange(100)
#         expected_all_paired = True
#
#         # When
#         batches = _take_batches(inputs, labels, batch_size=32, count=3, seed=0)
#         actual_all_paired = all(
#             torch.equal(batch_inputs.flatten().long(), batch_labels)
#             for batch_inputs, batch_labels in batches
#         )
#
#         # Then
#         self.assertEqual(actual_all_paired, expected_all_paired)
#
#     def test_when_the_seed_is_the_same_then_the_batches_are_equal(self) -> None:
#         # Given
#         inputs, labels = _make_toy_split(100, 3)
#         expected_batches = _take_batches(inputs, labels, 32, 4, seed=5)
#
#         # When
#         actual_batches = _take_batches(inputs, labels, 32, 4, seed=5)
#
#         # Then
#         self.assertTrue(
#             all(
#                 torch.equal(actual[0], expected[0])
#                 for actual, expected in zip(
#                     actual_batches, expected_batches, strict=True
#                 )
#             )
#         )
#
#
# class TestEvaluate(unittest.TestCase):
#     def test_when_called_then_the_loss_is_the_cross_entropy_on_the_whole_set(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model()
#         inputs, labels = _make_toy_split(32, 3)
#         with torch.no_grad():
#             expected_loss = model(inputs, labels)["loss"].item()
#
#         # When
#         actual_loss, _ = _evaluate(model, (inputs, labels))
#
#         # Then
#         self.assertEqual(actual_loss, expected_loss)
#
#     def test_when_called_then_the_score_is_the_macro_f1_of_the_predictions(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model()
#         inputs, labels = _make_toy_split(32, 3)
#         expected_score = calculate_macro_f1(
#             labels, predict_classes(model, inputs), model.n_classes
#         )
#
#         # When
#         _, actual_score = _evaluate(model, (inputs, labels))
#
#         # Then
#         self.assertEqual(actual_score, expected_score)
#
#     def test_when_called_then_no_gradient_is_left_on_the_weights(self) -> None:
#         # Given
#         model = _make_model()
#         expected_gradient = None
#
#         # When
#         _evaluate(model, _make_toy_split(32, 3))
#         actual_gradient = model.weight.grad
#
#         # Then
#         self.assertEqual(actual_gradient, expected_gradient)
#
#
# class TestTrainClassifier(unittest.TestCase):
#     def test_when_trained_then_it_records_one_loss_per_step(self) -> None:
#         # Given
#         model = _make_model()
#         data = _make_toy_split(128, 4)
#         expected_count = 5
#
#         # When
#         history = train_classifier(
#             model,
#             Adam(model.collect_parameters(), lr=0.01),
#             data,
#             steps=5,
#             batch_size=32,
#         )
#         actual_count = len(history["loss"])
#
#         # Then
#         self.assertEqual(actual_count, expected_count)
#
#     def test_when_trained_on_short_sequences_then_the_loss_decreases(self) -> None:
#         # Given
#         model = _make_model()
#         data = _make_toy_split(256, 3)
#
#         # When
#         history = train_classifier(
#             model,
#             Adam(model.collect_parameters(), lr=0.02),
#             data,
#             steps=60,
#             batch_size=64,
#         )
#         loss_at_start = sum(history["loss"][:10])
#         actual_final_loss = sum(history["loss"][-10:])
#
#         # Then
#         self.assertLess(actual_final_loss, loss_at_start)
#
#     def test_when_no_batch_size_is_given_then_every_batch_has_64_examples(
#         self,
#     ) -> None:
#         # Given
#         model = _RecordingClassifier(cell_seed=0)
#         data = _make_toy_split(128, 3)
#         expected_size = 64
#
#         # When
#         train_classifier(model, Adam(model.collect_parameters()), data, steps=1)
#         actual_size = len(model.seen_labels[0])
#
#         # Then
#         self.assertEqual(actual_size, expected_size)
#
#     def test_when_the_seed_is_the_same_then_the_run_is_reproducible(self) -> None:
#         # Given
#         data = _make_toy_split(128, 4)
#         first_model = _make_model()
#         second_model = _make_model()
#         expected_history = train_classifier(
#             first_model,
#             Adam(first_model.collect_parameters(), lr=0.01),
#             data,
#             steps=5,
#             batch_size=32,
#             seed=1,
#         )
#
#         # When
#         actual_history = train_classifier(
#             second_model,
#             Adam(second_model.collect_parameters(), lr=0.01),
#             data,
#             steps=5,
#             batch_size=32,
#             seed=1,
#         )
#
#         # Then
#         self.assertEqual(actual_history["loss"], expected_history["loss"])
#
#     def test_when_no_seed_is_given_then_the_batch_order_is_that_of_seed_zero(
#         self,
#     ) -> None:
#         # Given
#         data = _make_toy_split(128, 4)
#         explicit_model = _RecordingClassifier(cell_seed=0)
#         default_model = _RecordingClassifier(cell_seed=0)
#         train_classifier(
#             explicit_model,
#             Adam(explicit_model.collect_parameters()),
#             data,
#             steps=4,
#             batch_size=32,
#             seed=0,
#         )
#
#         # When
#         train_classifier(
#             default_model,
#             Adam(default_model.collect_parameters()),
#             data,
#             steps=4,
#             batch_size=32,
#         )
#
#         # Then
#         self.assertEqual(default_model.seen_labels, explicit_model.seen_labels)
#
#     def test_when_the_seed_is_the_same_then_different_models_see_the_same_batches(
#         self,
#     ) -> None:
#         # Given
#         data = _make_toy_split(128, 4)
#         first_model = _RecordingClassifier(cell_seed=0)
#         second_model = _RecordingClassifier(cell_seed=1)
#
#         # When
#         for model in (first_model, second_model):
#             train_classifier(
#                 model,
#                 Adam(model.collect_parameters()),
#                 data,
#                 steps=6,
#                 batch_size=32,
#                 seed=2,
#             )
#
#         # Then
#         self.assertEqual(second_model.seen_labels, first_model.seen_labels)
#
#     def test_when_eval_every_is_given_then_validation_runs_at_that_interval(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model()
#         expected_steps = [3, 6]
#
#         # When
#         history = train_classifier(
#             model,
#             Adam(model.collect_parameters()),
#             _make_toy_split(128, 3),
#             steps=6,
#             batch_size=32,
#             validation_data=_make_toy_split(16, 3, 1),
#             eval_every=3,
#         )
#         actual_steps = history["validation_step"]
#
#         # Then
#         self.assertEqual(actual_steps, expected_steps)
#
#     def test_when_eval_every_is_given_then_the_recorded_train_loss_is_the_cross_entropy_on_the_whole_training_set(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model()
#         train_inputs, train_labels = _make_toy_split(128, 3)
#
#         # When
#         history = train_classifier(
#             model,
#             Adam(model.collect_parameters()),
#             (train_inputs, train_labels),
#             steps=3,
#             batch_size=32,
#             validation_data=_make_toy_split(16, 3, 1),
#             eval_every=3,
#         )
#         with torch.no_grad():
#             expected_losses = [model(train_inputs, train_labels)["loss"].item()]
#         actual_losses = history["train_loss_at_validation"]
#
#         # Then
#         self.assertEqual(actual_losses, expected_losses)
#
#     def test_when_eval_every_is_given_then_the_recorded_loss_is_the_validation_cross_entropy(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model()
#         validation_inputs, validation_labels = _make_toy_split(16, 3, 1)
#
#         # When
#         history = train_classifier(
#             model,
#             Adam(model.collect_parameters()),
#             _make_toy_split(128, 3),
#             steps=3,
#             batch_size=32,
#             validation_data=(validation_inputs, validation_labels),
#             eval_every=3,
#         )
#         with torch.no_grad():
#             expected_losses = [
#                 model(validation_inputs, validation_labels)["loss"].item()
#             ]
#         actual_losses = history["validation_loss"]
#
#         # Then
#         self.assertEqual(actual_losses, expected_losses)
#
#     def test_when_eval_every_is_given_then_the_recorded_f1_is_the_validation_macro_f1(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model()
#         validation_inputs, validation_labels = _make_toy_split(16, 3, 1)
#
#         # When
#         history = train_classifier(
#             model,
#             Adam(model.collect_parameters()),
#             _make_toy_split(128, 3),
#             steps=3,
#             batch_size=32,
#             validation_data=(validation_inputs, validation_labels),
#             eval_every=3,
#         )
#         expected_scores = [
#             calculate_macro_f1(
#                 validation_labels,
#                 predict_classes(model, validation_inputs),
#                 model.n_classes,
#             )
#         ]
#         actual_scores = history["validation_f1"]
#
#         # Then
#         self.assertEqual(actual_scores, expected_scores)
#
#     def test_when_eval_every_is_given_then_one_validation_f1_is_recorded_per_evaluation(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model()
#         expected_count = 2
#
#         # When
#         history = train_classifier(
#             model,
#             Adam(model.collect_parameters()),
#             _make_toy_split(128, 3),
#             steps=6,
#             batch_size=32,
#             validation_data=_make_toy_split(16, 3, 1),
#             eval_every=3,
#         )
#         actual_count = len(history["validation_f1"])
#
#         # Then
#         self.assertEqual(actual_count, expected_count)
#
#     def test_when_there_is_no_validation_data_then_no_validation_is_recorded(
#         self,
#     ) -> None:
#         # Given
#         model = _make_model()
#         expected_steps: list[int] = []
#
#         # When
#         history = train_classifier(
#             model,
#             Adam(model.collect_parameters()),
#             _make_toy_split(64, 3),
#             steps=4,
#             batch_size=32,
#             eval_every=2,
#         )
#         actual_steps = history["validation_step"]
#
#         # Then
#         self.assertEqual(actual_steps, expected_steps)
#
#     def test_when_eval_every_is_zero_then_no_validation_is_recorded(self) -> None:
#         # Given
#         model = _make_model()
#         expected_steps: list[int] = []
#
#         # When
#         history = train_classifier(
#             model,
#             Adam(model.collect_parameters()),
#             _make_toy_split(64, 3),
#             steps=4,
#             batch_size=32,
#             validation_data=_make_toy_split(16, 3, 1),
#             eval_every=0,
#         )
#         actual_steps = history["validation_step"]
#
#         # Then
#         self.assertEqual(actual_steps, expected_steps)
