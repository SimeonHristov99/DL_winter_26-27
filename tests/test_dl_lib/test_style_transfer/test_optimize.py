# import unittest
# from collections.abc import Callable
# from functools import partial
#
# import torch
#
# from dl_lib.style_transfer.optimize import (
#     _evaluate_loss_and_gradient,
#     optimize_image,
# )
#
#
# class CountingSquareLoss:
#     """A loss function that counts how many times it has been evaluated.
#
#     The loss is the mean of the squared pixels, so it is minimized by a black image.
#     """
#
#     def __init__(self) -> None:
#         """Start with zero evaluations."""
#         self.call_count = 0
#
#     def __call__(self, image: torch.Tensor) -> torch.Tensor:
#         """Count the call and return the mean of the squared pixels.
#
#         :param torch.Tensor image: The image being scored.
#         :return torch.Tensor: The scalar mean of the squared pixels.
#         """
#         self.call_count += 1
#         return torch.mean(image**2)
#
#
# def _compute_mse(image: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
#     """Score `image` by its mean squared error to `target`.
#
#     :param torch.Tensor image: The image being scored.
#     :param torch.Tensor target: The image to match.
#     :return torch.Tensor: The scalar mean squared error.
#     """
#     return torch.mean((image - target) ** 2)
#
#
# def _build_mse_loss_fn(target: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
#     """Build a loss function: the mean squared error between an image and `target`.
#
#     :param torch.Tensor target: The image to match.
#     :return Callable[[torch.Tensor], torch.Tensor]: A function scoring an image against
#         `target`.
#     """
#     return partial(_compute_mse, target=target)
#
#
# class TestEvaluateLossAndGradient(unittest.TestCase):
#     def test_when_called_then_it_returns_the_loss_value(self) -> None:
#         # Given
#         generated = torch.full((3, 2, 2), 2.0, requires_grad=True)
#         optimizer = torch.optim.SGD([generated], lr=0.1)
#         expected_loss = 4.0
#
#         # When
#         actual_loss = _evaluate_loss_and_gradient(
#             generated, optimizer, _build_mse_loss_fn(torch.zeros(3, 2, 2)), []
#         )
#
#         # Then
#         self.assertAlmostEqual(actual_loss, expected_loss)
#
#     def test_when_called_then_it_appends_the_loss_to_the_history(self) -> None:
#         # Given
#         generated = torch.full((3, 2, 2), 2.0, requires_grad=True)
#         optimizer = torch.optim.SGD([generated], lr=0.1)
#         actual_loss_history: list[float] = []
#         expected_loss_history = [4.0]
#
#         # When
#         _evaluate_loss_and_gradient(
#             generated,
#             optimizer,
#             _build_mse_loss_fn(torch.zeros(3, 2, 2)),
#             actual_loss_history,
#         )
#
#         # Then
#         self.assertEqual(actual_loss_history, expected_loss_history)
#
#     def test_when_called_twice_then_the_gradient_is_replaced_not_accumulated(
#         self,
#     ) -> None:
#         # Given
#         generated = torch.full((3, 2, 2), 2.0, requires_grad=True)
#         optimizer = torch.optim.SGD([generated], lr=0.1)
#         loss_fn = _build_mse_loss_fn(torch.zeros(3, 2, 2))
#         expected_gradient = torch.full((3, 2, 2), 2 * 2.0 / 12)
#
#         # When
#         _evaluate_loss_and_gradient(generated, optimizer, loss_fn, [])
#         _evaluate_loss_and_gradient(generated, optimizer, loss_fn, [])
#         actual_gradient = generated.grad
#         if actual_gradient is None:
#             self.fail("the generated image received no gradient")
#
#         # Then
#         self.assertTrue(torch.allclose(actual_gradient, expected_gradient))
#
#
# class TestOptimizeImage(unittest.TestCase):
#     def test_when_optimized_then_the_loss_decreases(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         target = torch.rand(3, 8, 8)
#         start = torch.zeros(3, 8, 8)
#
#         # When
#         _, actual_loss_history = optimize_image(
#             start,
#             _build_mse_loss_fn(target),
#             num_steps=50,
#             optimizer_kwargs={"lr": 0.1},
#         )
#         loss_before = actual_loss_history[0]
#         actual_last_loss = actual_loss_history[-1]
#
#         # Then
#         self.assertLess(actual_last_loss, loss_before)
#
#     def test_when_optimized_then_the_result_is_closer_to_the_target_than_the_start(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         target = torch.rand(3, 8, 8)
#         start = torch.zeros(3, 8, 8)
#         expected_start_distance = _compute_mse(start, target).item()
#
#         # When
#         actual_result, _ = optimize_image(
#             start,
#             _build_mse_loss_fn(target),
#             num_steps=50,
#             optimizer_kwargs={"lr": 0.1},
#         )
#         actual_distance = _compute_mse(actual_result, target).item()
#
#         # Then
#         self.assertLess(actual_distance, expected_start_distance)
#
#     def test_when_optimized_then_the_result_scores_below_the_last_recorded_loss(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         target = torch.rand(3, 8, 8)
#         start = torch.zeros(3, 8, 8)
#         loss_fn = _build_mse_loss_fn(target)
#
#         # When
#         actual_result, actual_loss_history = optimize_image(
#             start,
#             loss_fn,
#             num_steps=1,
#             optimizer_cls=torch.optim.SGD,
#             optimizer_kwargs={"lr": 0.5},
#         )
#         actual_result_loss = loss_fn(actual_result).item()
#         last_recorded_loss = actual_loss_history[-1]
#
#         # Then
#         self.assertLess(actual_result_loss, last_recorded_loss)
#
#     def test_when_optimized_then_the_result_is_finite(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         target = torch.rand(3, 8, 8)
#         start = torch.rand(3, 8, 8)
#         expected_is_finite = True
#
#         # When
#         actual_result, _ = optimize_image(
#             start, _build_mse_loss_fn(target), num_steps=5
#         )
#         actual_is_finite = bool(torch.isfinite(actual_result).all())
#
#         # Then
#         self.assertEqual(actual_is_finite, expected_is_finite)
#
#     def test_when_optimized_then_the_result_does_not_require_grad(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         target = torch.rand(3, 8, 8)
#         start = torch.rand(3, 8, 8)
#         expected_requires_grad = False
#
#         # When
#         actual_result, _ = optimize_image(
#             start, _build_mse_loss_fn(target), num_steps=5
#         )
#         actual_requires_grad = actual_result.requires_grad
#
#         # Then
#         self.assertEqual(actual_requires_grad, expected_requires_grad)
#
#     def test_when_optimized_then_the_caller_supplied_tensor_is_unmodified(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         target = torch.rand(3, 8, 8)
#         start = torch.zeros(3, 8, 8)
#         expected_start = start.clone()
#
#         # When
#         optimize_image(start, _build_mse_loss_fn(target), num_steps=5)
#         actual_start = start
#
#         # Then
#         self.assertTrue(torch.equal(actual_start, expected_start))
#
#     def test_when_using_default_adam_then_the_loss_history_has_one_entry_per_step(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         target = torch.rand(3, 4, 4)
#         start = torch.zeros(3, 4, 4)
#         expected_length = 7
#
#         # When
#         _, actual_loss_history = optimize_image(
#             start, _build_mse_loss_fn(target), num_steps=expected_length
#         )
#         actual_length = len(actual_loss_history)
#
#         # Then
#         self.assertEqual(actual_length, expected_length)
#
#     def test_when_the_number_of_steps_is_omitted_then_the_loss_history_has_300_entries(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         target = torch.rand(3, 4, 4)
#         start = torch.zeros(3, 4, 4)
#         expected_length = 300
#
#         # When
#         _, actual_loss_history = optimize_image(start, _build_mse_loss_fn(target))
#         actual_length = len(actual_loss_history)
#
#         # Then
#         self.assertEqual(actual_length, expected_length)
#
#     def test_when_the_optimizer_is_sgd_then_the_loss_decreases(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         target = torch.rand(3, 8, 8)
#         start = torch.zeros(3, 8, 8)
#
#         # When
#         _, actual_loss_history = optimize_image(
#             start,
#             _build_mse_loss_fn(target),
#             num_steps=50,
#             optimizer_cls=torch.optim.SGD,
#             optimizer_kwargs={"lr": 0.5},
#         )
#         loss_before = actual_loss_history[0]
#         actual_last_loss = actual_loss_history[-1]
#
#         # Then
#         self.assertLess(actual_last_loss, loss_before)
#
#     def test_when_using_default_adam_then_closure_evaluations_equal_step_calls(
#         self,
#     ) -> None:
#         # Given
#         loss_fn = CountingSquareLoss()
#         expected_call_count = 6
#
#         # When
#         optimize_image(torch.ones(3, 4, 4), loss_fn, num_steps=expected_call_count)
#         actual_call_count = loss_fn.call_count
#
#         # Then
#         self.assertEqual(actual_call_count, expected_call_count)
#
#     def test_when_optimized_then_the_result_has_the_input_shape(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         start = torch.zeros(3, 6, 4)
#         target = torch.rand(3, 6, 4)
#         expected_shape = start.shape
#
#         # When
#         actual_result, _ = optimize_image(
#             start, _build_mse_loss_fn(target), num_steps=3
#         )
#         actual_shape = actual_result.shape
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_optimized_then_the_result_has_the_input_dtype(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         start = torch.zeros(3, 6, 4)
#         target = torch.rand(3, 6, 4)
#         expected_dtype = start.dtype
#
#         # When
#         actual_result, _ = optimize_image(
#             start, _build_mse_loss_fn(target), num_steps=3
#         )
#         actual_dtype = actual_result.dtype
#
#         # Then
#         self.assertEqual(actual_dtype, expected_dtype)
#
#     def test_when_the_optimizer_kwargs_differ_then_the_results_differ(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         target = torch.rand(3, 8, 8)
#         start = torch.zeros(3, 8, 8)
#         loss_fn = _build_mse_loss_fn(target)
#         expected_results_are_close = False
#
#         # When
#         slow_result, _ = optimize_image(
#             start, loss_fn, num_steps=5, optimizer_kwargs={"lr": 0.001}
#         )
#         fast_result, _ = optimize_image(
#             start, loss_fn, num_steps=5, optimizer_kwargs={"lr": 0.1}
#         )
#         actual_results_are_close = torch.allclose(slow_result, fast_result)
#
#         # Then
#         self.assertEqual(actual_results_are_close, expected_results_are_close)
