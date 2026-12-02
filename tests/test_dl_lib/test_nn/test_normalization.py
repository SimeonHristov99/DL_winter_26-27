# import unittest

# import torch
# from dl_lib.nn.normalization import BatchNorm1d, LayerNorm
# from dl_lib.nn.normalization import BatchNorm2d, GroupNorm2d


# def _make_input():
#     return torch.tensor(
#         [
#             [1.0, 10.0, -2.0],
#             [3.0, 14.0, 4.0],
#             [5.0, 18.0, 1.0],
#             [2.0, 12.0, 8.0],
#         ]
#     )


# def _make_nearly_constant_input():
#     return torch.tensor(
#         [
#             [1.00, 1.00, 1.00],
#             [1.01, 1.02, 1.03],
#             [1.04, 1.01, 1.02],
#             [1.02, 1.03, 1.01],
#         ]
#     )


# def _make_batchnorm_pair():
#     ours = BatchNorm1d(num_features=3)
#     reference = torch.nn.BatchNorm1d(num_features=3)

#     with torch.no_grad():
#         ours.gamma.copy_(torch.tensor([2.0, -0.5, 0.25]))
#         ours.beta.copy_(torch.tensor([1.0, 3.0, -2.0]))
#         ours.running_mean.copy_(torch.tensor([2.0, 8.0, -1.0]))
#         ours.running_var.copy_(torch.tensor([4.0, 9.0, 2.0]))
#         reference.weight.copy_(ours.gamma)
#         reference.bias.copy_(ours.beta)
#         reference.running_mean.copy_(ours.running_mean)
#         reference.running_var.copy_(ours.running_var)

#     return ours, reference


# def _make_layernorm_pair():
#     ours = LayerNorm(normalized_shape=3)
#     reference = torch.nn.LayerNorm(normalized_shape=3)

#     with torch.no_grad():
#         ours.gamma.copy_(torch.tensor([2.0, -0.5, 0.25]))
#         ours.beta.copy_(torch.tensor([1.0, 3.0, -2.0]))
#         reference.weight.copy_(ours.gamma)
#         reference.bias.copy_(ours.beta)

#     return ours, reference


# def _make_backward_inputs():
#     x = _make_input().requires_grad_()
#     reference_x = x.detach().clone().requires_grad_()
#     upstream = torch.tensor(
#         [
#             [0.2, -1.0, 3.0],
#             [1.5, 0.3, -0.7],
#             [-2.0, 0.8, 1.2],
#             [0.4, -0.6, 2.1],
#         ]
#     )
#     return x, reference_x, upstream


# def _assert_gradients_match(test_case, ours, reference, x, reference_x):
#     test_case.assertIsNotNone(x.grad)
#     test_case.assertIsNotNone(ours.gamma.grad)
#     test_case.assertIsNotNone(ours.beta.grad)

#     torch.testing.assert_close(x.grad, reference_x.grad, atol=1e-5, rtol=1e-4)
#     torch.testing.assert_close(
#         ours.gamma.grad, reference.weight.grad, atol=1e-5, rtol=1e-4
#     )
#     torch.testing.assert_close(
#         ours.beta.grad, reference.bias.grad, atol=1e-5, rtol=1e-4
#     )


# def _make_batches_with_fixed_example():
#     fixed = torch.tensor([[1.0, 3.0, 8.0]])
#     batch_a = torch.cat([fixed, torch.tensor([[2.0, 4.0, 6.0]])])
#     batch_b = torch.cat(
#         [
#             fixed,
#             torch.tensor(
#                 [
#                     [100.0, -50.0, 20.0],
#                     [-30.0, 80.0, 200.0],
#                 ]
#             ),
#         ]
#     )
#     return fixed, batch_a, batch_b


# class TestBatchNorm1dInit(unittest.TestCase):
#     def test_when_constructed_then_gamma_is_ones_and_beta_is_zeros(self):
#         # Arrange
#         num_features = 5

#         # Act
#         batch_norm = BatchNorm1d(num_features)

#         # Assert
#         self.assertTrue(torch.equal(batch_norm.gamma, torch.ones(num_features)))
#         self.assertTrue(torch.equal(batch_norm.beta, torch.zeros(num_features)))

#     def test_when_constructed_then_running_mean_is_zeros_and_running_var_is_ones(
#         self,
#     ):
#         # Arrange
#         num_features = 5

#         # Act
#         batch_norm = BatchNorm1d(num_features)

#         # Assert
#         self.assertTrue(torch.equal(batch_norm.running_mean, torch.zeros(num_features)))
#         self.assertTrue(torch.equal(batch_norm.running_var, torch.ones(num_features)))

#     def test_when_eps_and_momentum_not_given_then_default_to_1e_minus_5_and_0_1(
#         self,
#     ):
#         # Arrange
#         expected_eps = 1e-5
#         expected_momentum = 0.1

#         # Act
#         batch_norm = BatchNorm1d(num_features=3)

#         # Assert
#         self.assertEqual(batch_norm.eps, expected_eps)
#         self.assertEqual(batch_norm.momentum, expected_momentum)


# class TestBatchNorm1dForward(unittest.TestCase):
#     def test_when_training_then_output_is_zero_mean_and_unit_variance_per_feature(
#         self,
#     ):
#         # Arrange
#         torch.manual_seed(0)
#         batch_norm = BatchNorm1d(num_features=4)
#         x = torch.randn(32, 4) * 5.0 + 3.0

#         # Act
#         actual = batch_norm(x)

#         # Assert
#         self.assertTrue(torch.allclose(actual.mean(dim=0), torch.zeros(4), atol=1e-5))
#         self.assertTrue(
#             torch.allclose(
#                 actual.var(dim=0, unbiased=False),
#                 torch.ones(4),
#                 atol=1e-4,
#             )
#         )

#     def test_when_evaluating_then_uses_stored_running_statistics(self):
#         # Arrange
#         batch_norm = BatchNorm1d(num_features=3)
#         with torch.no_grad():
#             batch_norm.running_mean.copy_(torch.tensor([1.0, 2.0, 3.0]))
#             batch_norm.running_var.copy_(torch.tensor([4.0, 9.0, 16.0]))
#         batch_norm.eval()
#         x = torch.tensor([[3.0, 8.0, -1.0]])
#         expected = (x - batch_norm.running_mean) / torch.sqrt(
#             batch_norm.running_var + batch_norm.eps
#         )

#         # Act
#         actual = batch_norm(x)

#         # Assert
#         torch.testing.assert_close(actual, expected)

#     def test_when_training_then_updates_running_statistics_using_unbiased_variance(
#         self,
#     ):
#         # Arrange
#         batch_norm = BatchNorm1d(num_features=2, momentum=0.1)
#         x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
#         expected_mean = 0.9 * torch.zeros(2) + 0.1 * x.mean(dim=0)
#         expected_var = 0.9 * torch.ones(2) + 0.1 * x.var(dim=0, unbiased=True)

#         # Act
#         batch_norm(x)

#         # Assert
#         torch.testing.assert_close(batch_norm.running_mean, expected_mean)
#         torch.testing.assert_close(batch_norm.running_var, expected_var)

#     def test_when_given_same_weights_then_matches_torch_nn_batchnorm1d(self):
#         # Arrange
#         torch.manual_seed(0)
#         x = torch.randn(16, 4)
#         ours = BatchNorm1d(num_features=4)
#         reference = torch.nn.BatchNorm1d(num_features=4)

#         # Act
#         actual = ours(x)
#         expected = reference(x)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

#     def test_when_evaluating_then_matches_torch_nn_batchnorm1d(self):
#         # Arrange
#         torch.manual_seed(0)
#         x_train = torch.randn(16, 4)
#         x_eval = torch.randn(8, 4)
#         ours = BatchNorm1d(num_features=4)
#         reference = torch.nn.BatchNorm1d(num_features=4)
#         ours(x_train)
#         reference(x_train)
#         ours.eval()
#         reference.eval()

#         # Act
#         actual = ours(x_eval)
#         expected = reference(x_eval)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

#     def test_when_training_with_nondefault_gamma_and_beta_then_matches_torch(
#         self,
#     ):
#         # Arrange
#         ours, reference = _make_batchnorm_pair()
#         x = _make_input()
#         ours.train()
#         reference.train()

#         # Act
#         actual = ours(x)
#         expected = reference(x)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

#     def test_when_evaluating_with_nondefault_gamma_and_beta_then_matches_torch(
#         self,
#     ):
#         # Arrange
#         ours, reference = _make_batchnorm_pair()
#         x = _make_input()
#         ours.eval()
#         reference.eval()

#         # Act
#         actual = ours(x)
#         expected = reference(x)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

#     def test_when_training_on_multiple_batches_then_running_statistics_accumulate(
#         self,
#     ):
#         # Arrange
#         momentum = 0.25
#         batch_norm = BatchNorm1d(num_features=2, momentum=momentum)
#         batches = [
#             torch.tensor([[1.0, 2.0], [3.0, 6.0], [5.0, 4.0]]),
#             torch.tensor([[-4.0, 10.0], [0.0, 14.0], [2.0, 18.0]]),
#             torch.tensor([[8.0, -3.0], [12.0, 1.0], [16.0, 5.0]]),
#         ]
#         expected_mean = torch.zeros(2)
#         expected_var = torch.ones(2)

#         for batch in batches:
#             expected_mean = (1 - momentum) * expected_mean + momentum * batch.mean(
#                 dim=0
#             )
#             expected_var = (1 - momentum) * expected_var + momentum * batch.var(
#                 dim=0, unbiased=True
#             )

#         # Act
#         for batch in batches:
#             batch_norm(batch)

#         # Assert
#         torch.testing.assert_close(batch_norm.running_mean, expected_mean)
#         torch.testing.assert_close(batch_norm.running_var, expected_var)

#     def test_when_evaluating_multiple_batches_then_statistics_and_parameters_are_unchanged(
#         self,
#     ):
#         # Arrange
#         batch_norm, _ = _make_batchnorm_pair()
#         batch_norm(_make_input())
#         expected_mean = batch_norm.running_mean.clone()
#         expected_var = batch_norm.running_var.clone()
#         expected_gamma = batch_norm.gamma.detach().clone()
#         expected_beta = batch_norm.beta.detach().clone()
#         batch_norm.eval()

#         # Act
#         batch_norm(torch.tensor([[100.0, -20.0, 5.0], [200.0, -40.0, 8.0]]))
#         batch_norm(torch.tensor([[-500.0, 300.0, -10.0]]))

#         # Assert
#         self.assertTrue(torch.equal(batch_norm.running_mean, expected_mean))
#         self.assertTrue(torch.equal(batch_norm.running_var, expected_var))
#         self.assertTrue(torch.equal(batch_norm.gamma, expected_gamma))
#         self.assertTrue(torch.equal(batch_norm.beta, expected_beta))

#     def test_when_input_is_constant_then_output_is_finite_and_zero(self):
#         # Arrange
#         batch_norm = BatchNorm1d(num_features=3)
#         x = torch.full((4, 3), 2.0)
#         expected = torch.zeros_like(x)

#         # Act
#         actual = batch_norm(x)

#         # Assert
#         self.assertTrue(torch.isfinite(actual).all().item())
#         torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)

#     def test_when_eps_is_custom_then_uses_it_inside_square_root(self):
#         # Arrange
#         eps = 0.25
#         batch_norm = BatchNorm1d(num_features=3, eps=eps)
#         x = _make_nearly_constant_input()
#         mean = x.mean(dim=0, keepdim=True)
#         variance = x.var(dim=0, unbiased=False, keepdim=True)
#         expected = (x - mean) / torch.sqrt(variance + eps)

#         # Act
#         actual = batch_norm(x)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

#     def test_when_backpropagating_during_training_then_gradients_match_torch(
#         self,
#     ):
#         # Arrange
#         ours, reference = _make_batchnorm_pair()
#         x, reference_x, upstream = _make_backward_inputs()
#         ours.train()
#         reference.train()

#         # Act
#         ours(x).backward(upstream)
#         reference(reference_x).backward(upstream)

#         # Assert
#         _assert_gradients_match(self, ours, reference, x, reference_x)

#     def test_when_backpropagating_during_evaluation_then_gradients_match_torch(
#         self,
#     ):
#         # Arrange
#         ours, reference = _make_batchnorm_pair()
#         x, reference_x, upstream = _make_backward_inputs()
#         ours.eval()
#         reference.eval()

#         # Act
#         ours(x).backward(upstream)
#         reference(reference_x).backward(upstream)

#         # Assert
#         _assert_gradients_match(self, ours, reference, x, reference_x)

#     def test_when_training_with_differentiable_inputs_then_running_statistics_do_not_track_gradients(
#         self,
#     ):
#         # Arrange
#         batch_norm = BatchNorm1d(num_features=2)
#         x = torch.tensor(
#             [[1.0, 2.0], [3.0, 8.0], [5.0, 4.0]],
#             requires_grad=True,
#         )

#         # Act
#         batch_norm(x)
#         batch_norm(x * 2.0)

#         # Assert
#         self.assertFalse(batch_norm.running_mean.requires_grad)
#         self.assertFalse(batch_norm.running_var.requires_grad)
#         self.assertIsNone(batch_norm.running_mean.grad_fn)
#         self.assertIsNone(batch_norm.running_var.grad_fn)

#     def test_when_evaluating_and_batchmates_change_then_fixed_example_output_is_unchanged(
#         self,
#     ):
#         # Arrange
#         batch_norm = BatchNorm1d(num_features=3)
#         batch_norm(_make_input())
#         batch_norm.eval()
#         fixed, batch_a, batch_b = _make_batches_with_fixed_example()

#         # Act
#         alone = batch_norm(fixed)[0]
#         with_batch_a = batch_norm(batch_a)[0]
#         with_batch_b = batch_norm(batch_b)[0]

#         # Assert
#         torch.testing.assert_close(alone, with_batch_a)
#         torch.testing.assert_close(alone, with_batch_b)


# class TestBatchNorm1dParameters(unittest.TestCase):
#     def test_when_called_then_returns_gamma_and_beta(self):
#         # Arrange
#         batch_norm = BatchNorm1d(num_features=3)
#         expected = [batch_norm.gamma, batch_norm.beta]

#         # Act
#         actual = batch_norm.parameters()

#         # Assert
#         self.assertEqual(actual, expected)

#     def test_when_gamma_and_beta_are_updated_then_returns_their_current_values(
#         self,
#     ):
#         # Arrange
#         batch_norm = BatchNorm1d(num_features=2)
#         with torch.no_grad():
#             batch_norm.gamma += 1.0
#             batch_norm.beta += 1.0
#         expected = [batch_norm.gamma, batch_norm.beta]

#         # Act
#         actual = batch_norm.parameters()

#         # Assert
#         self.assertEqual(actual, expected)


# class TestLayerNormInit(unittest.TestCase):
#     def test_when_constructed_then_gamma_is_ones_and_beta_is_zeros(self):
#         # Arrange
#         normalized_shape = 6

#         # Act
#         layer_norm = LayerNorm(normalized_shape)

#         # Assert
#         self.assertTrue(torch.equal(layer_norm.gamma, torch.ones(normalized_shape)))
#         self.assertTrue(torch.equal(layer_norm.beta, torch.zeros(normalized_shape)))

#     def test_when_eps_not_given_then_defaults_to_1e_minus_5(self):
#         # Arrange
#         normalized_shape = 4
#         expected = 1e-5

#         # Act
#         actual = LayerNorm(normalized_shape).eps

#         # Assert
#         self.assertEqual(actual, expected)


# class TestLayerNormForward(unittest.TestCase):
#     def test_when_called_then_output_is_zero_mean_and_unit_variance_per_sample(
#         self,
#     ):
#         # Arrange
#         torch.manual_seed(0)
#         layer_norm = LayerNorm(normalized_shape=8)
#         x = torch.randn(4, 8) * 3.0 + 1.0

#         # Act
#         actual = layer_norm(x)

#         # Assert
#         self.assertTrue(torch.allclose(actual.mean(dim=-1), torch.zeros(4), atol=1e-5))
#         self.assertTrue(
#             torch.allclose(
#                 actual.var(dim=-1, unbiased=False),
#                 torch.ones(4),
#                 atol=1e-4,
#             )
#         )

#     def test_when_training_or_evaluating_then_behavior_is_identical(self):
#         # Arrange
#         torch.manual_seed(0)
#         layer_norm = LayerNorm(normalized_shape=6)
#         x = torch.randn(2, 6)
#         layer_norm.train()
#         expected = layer_norm(x)
#         layer_norm.eval()

#         # Act
#         actual = layer_norm(x)

#         # Assert
#         self.assertTrue(torch.equal(actual, expected))

#     def test_when_given_same_weights_then_matches_torch_nn_layernorm(self):
#         # Arrange
#         torch.manual_seed(0)
#         x = torch.randn(4, 5)
#         ours = LayerNorm(normalized_shape=5)
#         reference = torch.nn.LayerNorm(normalized_shape=5)

#         # Act
#         actual = ours(x)
#         expected = reference(x)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

#     def test_when_input_has_an_extra_leading_dimension_then_still_matches_torch_nn_layernorm(
#         self,
#     ):
#         # Arrange
#         torch.manual_seed(1)
#         x = torch.randn(2, 3, 6)
#         ours = LayerNorm(normalized_shape=6)
#         reference = torch.nn.LayerNorm(normalized_shape=6)

#         # Act
#         actual = ours(x)
#         expected = reference(x)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

#     def test_when_training_with_nondefault_gamma_and_beta_then_matches_torch(
#         self,
#     ):
#         # Arrange
#         ours, reference = _make_layernorm_pair()
#         x = _make_input()
#         ours.train()
#         reference.train()

#         # Act
#         actual = ours(x)
#         expected = reference(x)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

#     def test_when_evaluating_with_nondefault_gamma_and_beta_then_matches_torch(
#         self,
#     ):
#         # Arrange
#         ours, reference = _make_layernorm_pair()
#         x = _make_input()
#         ours.eval()
#         reference.eval()

#         # Act
#         actual = ours(x)
#         expected = reference(x)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

#     def test_when_input_is_constant_then_output_is_finite_and_zero(self):
#         # Arrange
#         layer_norm = LayerNorm(normalized_shape=3)
#         x = torch.full((4, 3), 2.0)
#         expected = torch.zeros_like(x)

#         # Act
#         actual = layer_norm(x)

#         # Assert
#         self.assertTrue(torch.isfinite(actual).all().item())
#         torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)

#     def test_when_eps_is_custom_then_uses_it_inside_square_root(self):
#         # Arrange
#         eps = 0.25
#         layer_norm = LayerNorm(normalized_shape=3, eps=eps)
#         x = _make_nearly_constant_input()
#         mean = x.mean(dim=-1, keepdim=True)
#         variance = x.var(dim=-1, unbiased=False, keepdim=True)
#         expected = (x - mean) / torch.sqrt(variance + eps)

#         # Act
#         actual = layer_norm(x)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

#     def test_when_backpropagating_during_training_then_gradients_match_torch(
#         self,
#     ):
#         # Arrange
#         ours, reference = _make_layernorm_pair()
#         x, reference_x, upstream = _make_backward_inputs()
#         ours.train()
#         reference.train()

#         # Act
#         ours(x).backward(upstream)
#         reference(reference_x).backward(upstream)

#         # Assert
#         _assert_gradients_match(self, ours, reference, x, reference_x)

#     def test_when_backpropagating_during_evaluation_then_gradients_match_torch(
#         self,
#     ):
#         # Arrange
#         ours, reference = _make_layernorm_pair()
#         x, reference_x, upstream = _make_backward_inputs()
#         ours.eval()
#         reference.eval()

#         # Act
#         ours(x).backward(upstream)
#         reference(reference_x).backward(upstream)

#         # Assert
#         _assert_gradients_match(self, ours, reference, x, reference_x)

#     def test_when_training_and_batchmates_change_then_fixed_example_output_is_unchanged(
#         self,
#     ):
#         # Arrange
#         layer_norm = LayerNorm(normalized_shape=3)
#         fixed, batch_a, batch_b = _make_batches_with_fixed_example()
#         layer_norm.train()

#         # Act
#         alone = layer_norm(fixed)[0]
#         with_batch_a = layer_norm(batch_a)[0]
#         with_batch_b = layer_norm(batch_b)[0]

#         # Assert
#         torch.testing.assert_close(alone, with_batch_a)
#         torch.testing.assert_close(alone, with_batch_b)

#     def test_when_evaluating_and_batchmates_change_then_fixed_example_output_is_unchanged(
#         self,
#     ):
#         # Arrange
#         layer_norm = LayerNorm(normalized_shape=3)
#         fixed, batch_a, batch_b = _make_batches_with_fixed_example()
#         layer_norm.eval()

#         # Act
#         alone = layer_norm(fixed)[0]
#         with_batch_a = layer_norm(batch_a)[0]
#         with_batch_b = layer_norm(batch_b)[0]

#         # Assert
#         torch.testing.assert_close(alone, with_batch_a)
#         torch.testing.assert_close(alone, with_batch_b)


# class TestLayerNormParameters(unittest.TestCase):
#     def test_when_called_then_returns_gamma_and_beta(self):
#         # Arrange
#         layer_norm = LayerNorm(normalized_shape=4)
#         expected = [layer_norm.gamma, layer_norm.beta]

#         # Act
#         actual = layer_norm.parameters()

#         # Assert
#         self.assertEqual(actual, expected)

#     def test_when_gamma_and_beta_are_updated_then_returns_their_current_values(
#         self,
#     ):
#         # Arrange
#         layer_norm = LayerNorm(normalized_shape=4)
#         with torch.no_grad():
#             layer_norm.gamma += 1.0
#             layer_norm.beta += 1.0
#         expected = [layer_norm.gamma, layer_norm.beta]

#         # Act
#         actual = layer_norm.parameters()

#         # Assert
#         self.assertEqual(actual, expected)


# class TestGroupNorm2dInit(unittest.TestCase):
#     def test_when_constructed_then_gamma_and_beta_have_correct_shape_and_requires_grad(
#         self,
#     ):
#         # Arrange
#         num_groups = 2
#         num_channels = 8

#         # Act
#         group_norm = GroupNorm2d(num_groups=num_groups, num_channels=num_channels)
#         if group_norm.gamma is None:
#             self.fail("gamma should not be None")
#         if group_norm.beta is None:
#             self.fail("beta should not be None")

#         # Assert
#         self.assertEqual(group_norm.gamma.shape, (1, num_channels, 1, 1))
#         self.assertEqual(group_norm.beta.shape, (1, num_channels, 1, 1))
#         self.assertTrue(group_norm.gamma.requires_grad)
#         self.assertTrue(group_norm.beta.requires_grad)

#     def test_when_constructed_then_gamma_is_ones_and_beta_is_zeros(self):
#         # Arrange
#         num_groups = 2
#         num_channels = 8

#         # Act
#         group_norm = GroupNorm2d(num_groups=num_groups, num_channels=num_channels)
#         if group_norm.gamma is None:
#             self.fail("gamma should not be None")
#         if group_norm.beta is None:
#             self.fail("beta should not be None")

#         # Assert
#         self.assertTrue(
#             torch.equal(group_norm.gamma, torch.ones(1, num_channels, 1, 1))
#         )
#         self.assertTrue(
#             torch.equal(group_norm.beta, torch.zeros(1, num_channels, 1, 1))
#         )

#     def test_when_eps_not_given_then_defaults_to_1e_minus_5(self):
#         # Arrange
#         expected_eps = 1e-5

#         # Act
#         group_norm = GroupNorm2d(num_groups=2, num_channels=8)

#         # Assert
#         self.assertEqual(group_norm.eps, expected_eps)


# class TestGroupNorm2dForward(unittest.TestCase):
#     def test_when_given_same_weights_then_matches_torch_nn_groupnorm(self):
#         # Arrange
#         torch.manual_seed(0)
#         num_groups = 2
#         num_channels = 8
#         x = torch.randn(4, num_channels, 16, 16)

#         ours = GroupNorm2d(num_groups=num_groups, num_channels=num_channels)
#         reference = torch.nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)
#         if ours.gamma is None:
#             self.fail("gamma should not be None")
#         if ours.beta is None:
#             self.fail("beta should not be None")

#         # Copy weights
#         with torch.no_grad():
#             reference.weight.copy_(ours.gamma.squeeze())
#             reference.bias.copy_(ours.beta.squeeze())

#         # Act
#         actual = ours(x)
#         expected = reference(x)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

#     def test_when_num_groups_is_one_then_matches_torch_nn_groupnorm(self):
#         # Arrange
#         torch.manual_seed(0)
#         num_channels = 8
#         x = torch.randn(4, num_channels, 16, 16)

#         ours = GroupNorm2d(num_groups=1, num_channels=num_channels)
#         reference = torch.nn.GroupNorm(num_groups=1, num_channels=num_channels)
#         if ours.gamma is None:
#             self.fail("gamma should not be None")
#         if ours.beta is None:
#             self.fail("beta should not be None")

#         # Copy weights
#         with torch.no_grad():
#             reference.weight.copy_(ours.gamma.squeeze())
#             reference.bias.copy_(ours.beta.squeeze())

#         # Act
#         actual = ours(x)
#         expected = reference(x)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

#     def test_when_num_groups_equals_num_channels_then_matches_torch_nn_instance_norm2d(
#         self,
#     ):
#         # Arrange
#         torch.manual_seed(0)
#         num_channels = 8
#         x = torch.randn(4, num_channels, 16, 16)

#         ours = GroupNorm2d(num_groups=num_channels, num_channels=num_channels)
#         reference = torch.nn.InstanceNorm2d(num_channels, affine=False)

#         # Act
#         actual = ours(x)
#         expected = reference(x)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

#     def test_when_unbatched_input_then_works_correctly(self):
#         # Arrange
#         torch.manual_seed(0)
#         num_groups = 2
#         num_channels = 8
#         x_unbatched = torch.randn(num_channels, 16, 16)

#         ours = GroupNorm2d(num_groups=num_groups, num_channels=num_channels)

#         # Act
#         actual = ours(x_unbatched)

#         # Assert
#         self.assertEqual(actual.shape, (num_channels, 16, 16))


# class TestGroupNorm2dGradients(unittest.TestCase):
#     def test_when_forward_and_backward_then_gamma_and_beta_have_gradients(self):
#         # Arrange
#         torch.manual_seed(0)
#         num_groups = 2
#         num_channels = 8
#         x = torch.randn(4, num_channels, 16, 16, requires_grad=True)

#         group_norm = GroupNorm2d(num_groups=num_groups, num_channels=num_channels)
#         if group_norm.gamma is None:
#             self.fail("gamma should not be None")
#         if group_norm.beta is None:
#             self.fail("beta should not be None")

#         # Act
#         output = group_norm(x)
#         loss = output.sum()
#         loss.backward()

#         # Assert
#         self.assertIsNotNone(group_norm.gamma.grad)
#         self.assertIsNotNone(group_norm.beta.grad)
#         self.assertTrue((group_norm.gamma.grad != 0).any())
#         self.assertTrue((group_norm.beta.grad != 0).any())


# class TestGroupNorm2dParameters(unittest.TestCase):
#     def test_when_called_then_returns_gamma_and_beta(self):
#         # Arrange
#         group_norm = GroupNorm2d(num_groups=2, num_channels=8)
#         expected = [group_norm.gamma, group_norm.beta]

#         # Act
#         actual = group_norm.parameters()

#         # Assert
#         self.assertEqual(actual, expected)


# class TestGroupNorm2dAffineDisabled(unittest.TestCase):
#     def test_when_affine_is_false_then_gamma_and_beta_are_none(self):
#         # Arrange & Act
#         group_norm = GroupNorm2d(num_groups=2, num_channels=8, affine=False)

#         # Assert
#         self.assertIsNone(group_norm.gamma)
#         self.assertIsNone(group_norm.beta)

#     def test_when_affine_is_false_then_parameters_returns_empty_list(self):
#         # Arrange
#         group_norm = GroupNorm2d(num_groups=2, num_channels=8, affine=False)

#         # Act
#         actual = group_norm.parameters()

#         # Assert
#         self.assertEqual(actual, [])

#     def test_when_affine_is_false_then_forward_output_is_unscaled_and_unshifted(self):
#         # Arrange
#         torch.manual_seed(0)
#         num_groups = 2
#         num_channels = 8
#         x = torch.randn(4, num_channels, 16, 16)

#         affine_group_norm = GroupNorm2d(
#             num_groups=num_groups, num_channels=num_channels, affine=True
#         )
#         no_affine_group_norm = GroupNorm2d(
#             num_groups=num_groups, num_channels=num_channels, affine=False
#         )

#         # Act
#         affine_output = affine_group_norm(x)
#         no_affine_output = no_affine_group_norm(x)

#         # Assert
#         # Default gamma=1/beta=0 makes the affine transform an identity, so both
#         # outputs must agree exactly: affine=False skips the transform entirely.
#         torch.testing.assert_close(no_affine_output, affine_output)

#     def test_when_num_groups_is_one_and_affine_is_false_then_matches_torch_nn_layer_norm(
#         self,
#     ):
#         # Arrange
#         torch.manual_seed(0)
#         num_channels = 8
#         height, width = 16, 16
#         x = torch.randn(4, num_channels, height, width)
#         eps = 1e-5

#         ours = GroupNorm2d(
#             num_groups=1, num_channels=num_channels, eps=eps, affine=False
#         )
#         reference = torch.nn.LayerNorm(
#             normalized_shape=[num_channels, height, width],
#             eps=eps,
#             elementwise_affine=False,
#         )

#         # Act
#         actual = ours(x)
#         expected = reference(x)

#         # Assert
#         # GroupNorm2d(num_groups=1)'s whole-(C, H, W) reduction statistics match
#         # LayerNorm's over the same shape exactly, once both sides' own default
#         # affine transform - which differ in granularity (per-channel vs
#         # per-element) - is disabled.
#         torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


# class TestBatchNorm2dInit(unittest.TestCase):
#     def test_when_constructed_then_gamma_and_beta_have_correct_shape_and_requires_grad(
#         self,
#     ):
#         # Arrange
#         num_channels = 8

#         # Act
#         batch_norm = BatchNorm2d(num_features=num_channels)

#         # Assert
#         self.assertEqual(batch_norm.gamma.shape, (1, num_channels, 1, 1))
#         self.assertEqual(batch_norm.beta.shape, (1, num_channels, 1, 1))
#         self.assertTrue(batch_norm.gamma.requires_grad)
#         self.assertTrue(batch_norm.beta.requires_grad)

#     def test_when_constructed_then_gamma_is_ones_and_beta_is_zeros(self):
#         # Arrange
#         num_channels = 8

#         # Act
#         batch_norm = BatchNorm2d(num_features=num_channels)

#         # Assert
#         self.assertTrue(
#             torch.equal(batch_norm.gamma, torch.ones(1, num_channels, 1, 1))
#         )
#         self.assertTrue(
#             torch.equal(batch_norm.beta, torch.zeros(1, num_channels, 1, 1))
#         )

#     def test_when_constructed_then_running_mean_and_var_have_correct_shape_and_initial_values(
#         self,
#     ):
#         # Arrange
#         num_channels = 8

#         # Act
#         batch_norm = BatchNorm2d(num_features=num_channels)

#         # Assert
#         self.assertEqual(batch_norm.running_mean.shape, (num_channels,))
#         self.assertEqual(batch_norm.running_var.shape, (num_channels,))
#         self.assertTrue(torch.equal(batch_norm.running_mean, torch.zeros(num_channels)))
#         self.assertTrue(torch.equal(batch_norm.running_var, torch.ones(num_channels)))

#     def test_when_eps_and_momentum_not_given_then_default_to_1e_minus_5_and_0_1(self):
#         # Arrange
#         expected_eps = 1e-5
#         expected_momentum = 0.1

#         # Act
#         batch_norm = BatchNorm2d(num_features=8)

#         # Assert
#         self.assertEqual(batch_norm.eps, expected_eps)
#         self.assertEqual(batch_norm.momentum, expected_momentum)


# class TestBatchNorm2dForward(unittest.TestCase):
#     def test_when_training_then_given_same_weights_matches_torch_nn_batchnorm2d(self):
#         # Arrange
#         torch.manual_seed(0)
#         num_channels = 8
#         x = torch.randn(4, num_channels, 16, 16)

#         ours = BatchNorm2d(num_features=num_channels)
#         reference = torch.nn.BatchNorm2d(num_features=num_channels)

#         # Copy weights and running stats
#         if reference.running_mean is None:
#             self.fail("running_mean should not be None")
#         if reference.running_var is None:
#             self.fail("running_var should not be None")
#         with torch.no_grad():
#             reference.weight.copy_(ours.gamma.squeeze())
#             reference.bias.copy_(ours.beta.squeeze())
#             reference.running_mean.copy_(ours.running_mean)
#             reference.running_var.copy_(ours.running_var)

#         ours.train()
#         reference.train()

#         # Act
#         actual = ours(x)
#         expected = reference(x)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

#     def test_when_unbatched_input_then_works_correctly(self):
#         # Arrange
#         torch.manual_seed(0)
#         num_channels = 8
#         x_unbatched = torch.randn(num_channels, 16, 16)

#         batch_norm = BatchNorm2d(num_features=num_channels)

#         # Act
#         actual = batch_norm(x_unbatched)

#         # Assert
#         self.assertEqual(actual.shape, (num_channels, 16, 16))


# class TestBatchNorm2dEvalMode(unittest.TestCase):
#     def test_when_evaluating_then_uses_running_stats_not_batch_stats(self):
#         # Arrange
#         torch.manual_seed(0)
#         num_channels = 4
#         batch_norm = BatchNorm2d(num_features=num_channels)

#         # Set custom running stats (not what the batch would compute)
#         with torch.no_grad():
#             batch_norm.running_mean.fill_(2.0)
#             batch_norm.running_var.fill_(4.0)

#         batch_norm.eval()
#         x = torch.randn(4, num_channels, 8, 8)

#         # Manually compute expected output using running stats
#         # Normalize with running_mean and running_var
#         mean = batch_norm.running_mean.view(1, num_channels, 1, 1)
#         var = batch_norm.running_var.view(1, num_channels, 1, 1)
#         x_normalized = (x - mean) / torch.sqrt(var + batch_norm.eps)
#         expected = batch_norm.gamma * x_normalized + batch_norm.beta

#         # Act
#         actual = batch_norm(x)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

#     def test_when_evaluating_then_matches_torch_nn_batchnorm2d_eval_mode(self):
#         # Arrange
#         torch.manual_seed(0)
#         num_channels = 8
#         x_train = torch.randn(4, num_channels, 16, 16)
#         x_eval = torch.randn(2, num_channels, 16, 16)

#         ours = BatchNorm2d(num_features=num_channels)
#         reference = torch.nn.BatchNorm2d(num_features=num_channels)

#         # Copy weights and stats
#         with torch.no_grad():
#             reference.weight.copy_(ours.gamma.squeeze())
#             reference.bias.copy_(ours.beta.squeeze())

#         # Train forward on training data to update running stats
#         ours.train()
#         reference.train()
#         ours(x_train)
#         reference(x_train)

#         # Switch to eval mode
#         ours.eval()
#         reference.eval()

#         # Sync running stats for eval
#         if reference.running_mean is None:
#             self.fail("running_mean should not be None")
#         if reference.running_var is None:
#             self.fail("running_var should not be None")
#         with torch.no_grad():
#             reference.running_mean.copy_(ours.running_mean)
#             reference.running_var.copy_(ours.running_var)

#         # Act
#         actual = ours(x_eval)
#         expected = reference(x_eval)

#         # Assert
#         torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

#     def test_when_eval_mode_then_training_mode_produces_different_output(self):
#         # Arrange
#         torch.manual_seed(0)
#         num_channels = 4
#         x = torch.randn(4, num_channels, 8, 8)

#         batch_norm = BatchNorm2d(num_features=num_channels)

#         # Train mode: uses batch statistics
#         batch_norm.train()
#         output_train = batch_norm(x)

#         # Eval mode: uses running statistics (which were updated by train pass)
#         batch_norm.eval()
#         output_eval = batch_norm(x)

#         # Assert they are different (proving different paths were taken)
#         self.assertFalse(torch.allclose(output_train, output_eval))


# class TestBatchNorm2dRunningStats(unittest.TestCase):
#     def test_when_training_then_running_stats_updated_with_momentum(self):
#         # Arrange
#         batch_norm = BatchNorm2d(num_features=2, momentum=0.1)
#         x = torch.arange(16.0).view(2, 2, 2, 2)  # (N=2, C=2, H=2, W=2)

#         # Compute batch mean and var over (N, H, W) per channel
#         batch_mean = x.mean(dim=(0, 2, 3))  # Reduce over (N, H, W), keep C
#         batch_var_unbiased = x.var(
#             dim=(0, 2, 3), unbiased=True
#         )  # For running var update

#         expected_mean = (1 - 0.1) * torch.zeros(2) + 0.1 * batch_mean
#         expected_var = (1 - 0.1) * torch.ones(2) + 0.1 * batch_var_unbiased

#         # Act
#         batch_norm.train()
#         batch_norm(x)

#         # Assert
#         torch.testing.assert_close(
#             batch_norm.running_mean, expected_mean, atol=1e-5, rtol=1e-5
#         )
#         torch.testing.assert_close(
#             batch_norm.running_var, expected_var, atol=1e-5, rtol=1e-5
#         )

#     def test_when_multiple_training_passes_then_running_stats_accumulate(self):
#         # Arrange
#         momentum = 0.25
#         batch_norm = BatchNorm2d(num_features=2, momentum=momentum)

#         batches = [
#             torch.randn(2, 2, 4, 4),
#             torch.randn(2, 2, 4, 4),
#             torch.randn(2, 2, 4, 4),
#         ]

#         expected_mean = torch.zeros(2)
#         expected_var = torch.ones(2)

#         for batch in batches:
#             batch_mean = batch.mean(dim=(0, 2, 3))
#             batch_var_unbiased = batch.var(dim=(0, 2, 3), unbiased=True)
#             expected_mean = (1 - momentum) * expected_mean + momentum * batch_mean
#             expected_var = (1 - momentum) * expected_var + momentum * batch_var_unbiased

#         # Act
#         batch_norm.train()
#         for batch in batches:
#             batch_norm(batch)

#         # Assert
#         torch.testing.assert_close(
#             batch_norm.running_mean, expected_mean, atol=1e-5, rtol=1e-5
#         )
#         torch.testing.assert_close(
#             batch_norm.running_var, expected_var, atol=1e-5, rtol=1e-5
#         )

#     def test_when_eval_mode_then_running_stats_unchanged(self):
#         # Arrange
#         batch_norm = BatchNorm2d(num_features=2, momentum=0.1)
#         batch_norm.train()
#         x_train = torch.randn(2, 2, 4, 4)
#         batch_norm(x_train)

#         expected_mean = batch_norm.running_mean.clone()
#         expected_var = batch_norm.running_var.clone()

#         batch_norm.eval()
#         x_eval = torch.randn(2, 2, 4, 4)

#         # Act
#         batch_norm(x_eval)

#         # Assert
#         torch.testing.assert_close(batch_norm.running_mean, expected_mean)
#         torch.testing.assert_close(batch_norm.running_var, expected_var)


# class TestBatchNorm2dGradients(unittest.TestCase):
#     def test_when_forward_and_backward_then_gamma_and_beta_have_gradients(self):
#         # Arrange
#         torch.manual_seed(0)
#         num_channels = 4
#         x = torch.randn(2, num_channels, 8, 8, requires_grad=True)

#         batch_norm = BatchNorm2d(num_features=num_channels)

#         # Act
#         output = batch_norm(x)
#         loss = output.sum()
#         loss.backward()

#         # Assert
#         self.assertIsNotNone(batch_norm.gamma.grad)
#         self.assertIsNotNone(batch_norm.beta.grad)
#         self.assertTrue((batch_norm.gamma.grad != 0).any())
#         self.assertTrue((batch_norm.beta.grad != 0).any())

#     def test_when_running_stats_updated_then_does_not_require_grad(self):
#         # Arrange
#         torch.manual_seed(0)
#         num_channels = 4
#         x = torch.randn(2, num_channels, 8, 8, requires_grad=True)

#         batch_norm = BatchNorm2d(num_features=num_channels)

#         # Act
#         batch_norm.train()
#         output = batch_norm(x)
#         loss = output.sum()
#         loss.backward()

#         # Assert
#         self.assertFalse(batch_norm.running_mean.requires_grad)
#         self.assertFalse(batch_norm.running_var.requires_grad)
#         self.assertIsNone(batch_norm.running_mean.grad_fn)
#         self.assertIsNone(batch_norm.running_var.grad_fn)


# class TestBatchNorm2dParameters(unittest.TestCase):
#     def test_when_called_then_returns_gamma_and_beta_only(self):
#         # Arrange
#         batch_norm = BatchNorm2d(num_features=8)
#         expected = [batch_norm.gamma, batch_norm.beta]

#         # Act
#         actual = batch_norm.parameters()

#         # Assert
#         self.assertEqual(actual, expected)
#         self.assertEqual(len(actual), 2)


# class TestGroupNorm2dLayerNormReadingsDisagree(unittest.TestCase):
#     def test_when_num_groups_is_one_then_whole_chw_reading_disagrees_with_per_pixel_channel_reading(
#         self,
#     ):
#         # Arrange
#         torch.manual_seed(0)
#         num_channels = 4
#         x = torch.randn(2, num_channels, 3, 3)
#         whole_chw_norm = GroupNorm2d(num_groups=1, num_channels=num_channels)

#         # Act
#         whole_chw_output = whole_chw_norm(x)
#         per_pixel_mean = x.mean(dim=1, keepdim=True)
#         per_pixel_var = x.var(dim=1, unbiased=False, keepdim=True)
#         per_pixel_output = (x - per_pixel_mean) / torch.sqrt(
#             per_pixel_var + whole_chw_norm.eps
#         )

#         # Assert
#         self.assertFalse(torch.allclose(whole_chw_output, per_pixel_output, atol=1e-4))
