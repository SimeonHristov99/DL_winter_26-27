# import unittest
#
# import torch
#
# from dl_lib.style_transfer.functional import (
#     _calculate_mean_squared_error,
#     calculate_content_loss,
#     calculate_gram_matrix,
#     calculate_style_grams,
#     calculate_style_loss,
#     calculate_style_loss_terms,
#     extract_image_features,
# )
#
#
# class _BatchShapeExtractor:
#     """Stand-in extractor that reports the shape of the batch it receives."""
#
#     def __call__(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
#         """Return the batch as layer `a`.
#
#         :param torch.Tensor batch: A `(1, 3, H, W)` batch.
#         :return dict[str, torch.Tensor]: The batch under layer `a`.
#         """
#         return {"a": batch}
#
#
# class TestExtractImageFeatures(unittest.TestCase):
#     def test_when_called_then_the_extractor_receives_a_batch_of_one(self) -> None:
#         # Given
#         image = torch.rand(3, 4, 5)
#         expected_shape = torch.Size([1, 3, 4, 5])
#
#         # When
#         actual_shape = extract_image_features(_BatchShapeExtractor(), image)["a"].shape
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_called_then_it_returns_the_extractors_activations(self) -> None:
#         # Given
#         image = torch.rand(3, 4, 5)
#         expected_activation = image.unsqueeze(0)
#
#         # When
#         actual_activation = extract_image_features(_BatchShapeExtractor(), image)["a"]
#
#         # Then
#         self.assertTrue(torch.equal(actual_activation, expected_activation))
#
#
# class TestCalculateGramMatrix(unittest.TestCase):
#     def test_when_called_then_it_returns_n_by_c_by_c(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         features = torch.rand(2, 5, 7, 7)
#         expected_shape = torch.Size([2, 5, 5])
#
#         # When
#         actual_shape = calculate_gram_matrix(features).shape
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_called_then_each_image_gram_is_symmetric(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         features = torch.rand(3, 4, 6, 6)
#
#         # When
#         actual_gram = calculate_gram_matrix(features)
#         expected_gram = actual_gram.transpose(1, 2)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_gram, expected_gram))
#
#     def test_when_hand_calculated_then_it_matches_known_values(self) -> None:
#         # Given: two channels, 1x2 spatial, chosen so the dot products are easy to check
#         # by hand
#         features = torch.tensor([[[[1.0, 2.0]], [[3.0, 4.0]]]])  # (1, 2, 1, 2)
#         normalizer = 2 * 1 * 2  # c * h * w
#         expected_gram = torch.tensor([[[5.0, 11.0], [11.0, 25.0]]]) / normalizer
#
#         # When
#         actual_gram = calculate_gram_matrix(features)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_gram, expected_gram))
#
#     def test_when_spatial_positions_are_permuted_identically_then_the_gram_is_unchanged(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         features = torch.rand(1, 4, 5, 5)
#         permutation = torch.randperm(25)
#         permuted = features.reshape(1, 4, 25)[:, :, permutation].reshape(1, 4, 5, 5)
#         expected_gram = calculate_gram_matrix(features)
#
#         # When
#         actual_gram = calculate_gram_matrix(permuted)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_gram, expected_gram, atol=1e-6))
#
#     def test_when_two_images_are_batched_then_each_gram_equals_its_solo_gram(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         features = torch.rand(2, 4, 5, 5)
#         expected_gram = torch.cat(
#             [calculate_gram_matrix(features[index : index + 1]) for index in range(2)]
#         )
#
#         # When
#         actual_gram = calculate_gram_matrix(features)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_gram, expected_gram))
#
#
# class TestCalculateStyleGrams(unittest.TestCase):
#     def test_when_layers_are_named_then_the_result_has_those_layers_in_order(
#         self,
#     ) -> None:
#         # Given
#         features = {"a": torch.rand(1, 2, 3, 3), "b": torch.rand(1, 4, 2, 2)}
#         expected_names = ["b", "a"]
#
#         # When
#         actual_names = list(calculate_style_grams(features, ["b", "a"]))
#
#         # Then
#         self.assertEqual(actual_names, expected_names)
#
#     def test_when_layers_are_named_then_each_value_is_that_layers_gram_matrix(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         features = {"a": torch.rand(1, 2, 3, 3), "b": torch.rand(1, 4, 2, 2)}
#         expected_values = torch.cat(
#             [calculate_gram_matrix(features[name]).flatten() for name in ["a", "b"]]
#         )
#
#         # When
#         actual_grams = calculate_style_grams(features, ["a", "b"])
#         actual_values = torch.cat([gram.flatten() for gram in actual_grams.values()])
#
#         # Then
#         self.assertTrue(torch.equal(actual_values, expected_values))
#
#     def test_when_a_layer_is_not_named_then_it_is_left_out(self) -> None:
#         # Given
#         features = {"a": torch.rand(1, 2, 3, 3), "b": torch.rand(1, 4, 2, 2)}
#         expected_names = ["a"]
#
#         # When
#         actual_names = list(calculate_style_grams(features, ["a"]))
#
#         # Then
#         self.assertEqual(actual_names, expected_names)
#
#     def test_when_a_named_layer_is_missing_then_key_error_is_raised(self) -> None:
#         # Given
#         features = {"a": torch.rand(1, 2, 3, 3)}
#
#         expected_error = KeyError
#
#         # When
#         with self.assertRaises(KeyError) as context:
#             calculate_style_grams(features, ["absent"])
#         actual_error = type(context.exception)
#
#         # Then
#         self.assertIs(actual_error, expected_error)
#
#
# class TestCalculateMeanSquaredError(unittest.TestCase):
#     def test_when_the_tensors_are_identical_then_the_error_is_zero(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         features = torch.rand(1, 3, 4, 4)
#         expected_error = 0.0
#
#         # When
#         actual_error = _calculate_mean_squared_error(features, features)
#
#         # Then
#         self.assertAlmostEqual(float(actual_error), expected_error)
#
#     def test_when_the_tensors_differ_then_the_error_is_the_mean_squared_difference(
#         self,
#     ) -> None:
#         # Given
#         generated = torch.tensor([1.0, 2.0, 3.0, 4.0])
#         target = torch.tensor([0.0, 0.0, 0.0, 0.0])
#         expected_error = 7.5  # (1 + 4 + 9 + 16) / 4
#
#         # When
#         actual_error = _calculate_mean_squared_error(generated, target)
#
#         # Then
#         self.assertAlmostEqual(float(actual_error), expected_error)
#
#     def test_when_called_then_the_error_is_a_scalar(self) -> None:
#         # Given
#         generated = torch.rand(2, 3, 4, 4)
#         target = torch.rand(2, 3, 4, 4)
#         expected_shape = torch.Size([])
#
#         # When
#         actual_shape = _calculate_mean_squared_error(generated, target).shape
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_the_shapes_cannot_broadcast_then_a_runtime_error_is_raised(
#         self,
#     ) -> None:
#         # Given
#         generated = torch.zeros(2, 3)
#         target = torch.zeros(4, 5)
#         expected_error = RuntimeError
#
#         # When
#         with self.assertRaises(RuntimeError) as context:
#             _calculate_mean_squared_error(generated, target)
#         actual_error = type(context.exception)
#
#         # Then
#         self.assertIs(actual_error, expected_error)
#
#
# class TestCalculateContentLoss(unittest.TestCase):
#     def test_when_features_are_identical_then_the_loss_is_zero(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         features = torch.rand(1, 8, 4, 4)
#         expected_loss = 0.0
#
#         # When
#         actual_loss = calculate_content_loss(features, features)
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=6)
#
#     def test_when_features_differ_then_the_loss_is_positive(self) -> None:
#         # Given
#         generated = torch.zeros(1, 8, 4, 4)
#         target = torch.ones(1, 8, 4, 4)
#         expected_minimum = 0.0
#
#         # When
#         actual_loss = calculate_content_loss(generated, target)
#         actual_loss_value = float(actual_loss)
#
#         # Then
#         self.assertGreater(actual_loss_value, expected_minimum)
#
#     def test_when_features_differ_by_a_known_amount_then_the_loss_is_the_mean_square(
#         self,
#     ) -> None:
#         # Given
#         generated = torch.tensor([[[[0.0, 1.0], [2.0, 3.0]]]])
#         target = torch.tensor([[[[1.0, 1.0], [0.0, 3.0]]]])
#         expected_loss = (1.0 + 0.0 + 4.0 + 0.0) / 4
#
#         # When
#         actual_loss = calculate_content_loss(generated, target)
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=6)
#
#     def test_when_backpropagated_then_the_gradient_reaches_the_generated_features(
#         self,
#     ) -> None:
#         # Given
#         generated = torch.zeros(1, 2, 2, 2, requires_grad=True)
#         target = torch.ones(1, 2, 2, 2)
#         expected_has_gradient = True
#
#         # When
#         calculate_content_loss(generated, target).backward()
#         actual_generated_grad = generated.grad
#         actual_has_gradient = actual_generated_grad is not None
#
#         # Then
#         self.assertEqual(actual_has_gradient, expected_has_gradient)
#
#
# class TestCalculateStyleLossTerms(unittest.TestCase):
#     def test_when_called_then_there_is_one_term_per_weighted_layer_in_order(
#         self,
#     ) -> None:
#         # Given
#         features = {"a": torch.rand(1, 2, 3, 3), "b": torch.rand(1, 2, 3, 3)}
#         grams = {
#             name: calculate_gram_matrix(feature) for name, feature in features.items()
#         }
#         expected_names = ["b", "a"]
#
#         # When
#         actual_terms = calculate_style_loss_terms(features, grams, {"b": 1.0, "a": 1.0})
#         actual_names = list(actual_terms)
#
#         # Then
#         self.assertEqual(actual_names, expected_names)
#
#     def test_when_a_layer_is_weighted_then_its_term_is_the_weighted_gram_mse(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         features = {"a": torch.rand(1, 2, 3, 3)}
#         grams = {"a": torch.zeros(1, 2, 2)}
#         weight = 0.25
#         expected_term = weight * float(
#             torch.mean(calculate_gram_matrix(features["a"]) ** 2)
#         )
#
#         # When
#         actual_terms = calculate_style_loss_terms(features, grams, {"a": weight})
#
#         # Then
#         self.assertAlmostEqual(float(actual_terms["a"]), expected_term, places=6)
#
#     def test_when_a_generated_layer_is_absent_from_the_weights_then_it_has_no_term(
#         self,
#     ) -> None:
#         # Given
#         features = {"a": torch.rand(1, 2, 3, 3), "b": torch.rand(1, 2, 3, 3)}
#         grams = {"a": torch.zeros(1, 2, 2), "b": torch.zeros(1, 2, 2)}
#         expected_names = ["a"]
#
#         # When
#         actual_terms = calculate_style_loss_terms(features, grams, {"a": 1.0})
#         actual_names = list(actual_terms)
#
#         # Then
#         self.assertEqual(actual_names, expected_names)
#
#
# class TestCalculateStyleLoss(unittest.TestCase):
#     def test_when_generated_grams_match_the_targets_then_the_loss_is_zero(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         features = {
#             "conv1_1": torch.rand(1, 4, 5, 5),
#             "conv2_1": torch.rand(1, 6, 3, 3),
#         }
#         target_grams = {
#             name: calculate_gram_matrix(value) for name, value in features.items()
#         }
#         layer_weights = {"conv1_1": 1.0, "conv2_1": 1.0}
#         expected_loss = 0.0
#
#         # When
#         actual_loss = calculate_style_loss(features, target_grams, layer_weights)
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=5)
#
#     def test_when_a_layer_has_zero_weight_then_its_mismatch_adds_nothing(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         matching = torch.rand(1, 4, 5, 5)
#         generated_features = {"a": matching, "b": torch.zeros(1, 4, 5, 5)}
#         target_grams = {
#             "a": calculate_gram_matrix(matching),
#             "b": calculate_gram_matrix(torch.ones(1, 4, 5, 5)),
#         }
#         layer_weights = {"a": 1.0, "b": 0.0}
#         expected_loss = 0.0
#
#         # When
#         actual_loss = calculate_style_loss(
#             generated_features, target_grams, layer_weights
#         )
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=5)
#
#     def test_when_every_layer_has_a_weight_then_each_mismatch_is_scaled_by_its_weight(
#         self,
#     ) -> None:
#         # Given: a constant activation c has a 1x1 Gram of c * c, so the mismatch is
#         # known by hand
#         generated_features = {
#             "a": torch.full((1, 1, 2, 2), 2.0),
#             "b": torch.zeros(1, 1, 2, 2),
#         }
#         target_grams = {"a": torch.zeros(1, 1, 1), "b": torch.full((1, 1, 1), 3.0)}
#         layer_weights = {"a": 0.5, "b": 2.0}
#         expected_loss = 0.5 * 4.0**2 + 2.0 * 3.0**2
#
#         # When
#         actual_loss = calculate_style_loss(
#             generated_features, target_grams, layer_weights
#         )
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=4)
#
#     def test_when_a_generated_layer_is_absent_from_the_weights_then_it_is_ignored(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         features = torch.rand(1, 4, 5, 5)
#         generated_features = {"a": features, "extra": torch.rand(1, 4, 5, 5)}
#         target_grams = {"a": calculate_gram_matrix(features)}
#         layer_weights = {"a": 1.0}
#         expected_loss = 0.0
#
#         # When
#         actual_loss = calculate_style_loss(
#             generated_features, target_grams, layer_weights
#         )
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=5)
#
#     def test_when_grams_have_several_channels_then_the_loss_is_the_mean_over_entries(
#         self,
#     ) -> None:
#         # Given: the Gram of [[1, 2]], [[3, 4]] is [[5, 11], [11, 25]] / 4 against an
#         # all-zero target
#         features = {"a": torch.tensor([[[[1.0, 2.0]], [[3.0, 4.0]]]])}
#         target_grams = {"a": torch.zeros(1, 2, 2)}
#         layer_weights = {"a": 1.0}
#         expected_loss = (1.25**2 + 2.75**2 + 2.75**2 + 6.25**2) / 4
#
#         # When
#         actual_loss = calculate_style_loss(features, target_grams, layer_weights)
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=4)
#
#     def test_when_backpropagated_then_the_gradient_reaches_the_generated_features(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         features = {"a": torch.rand(1, 2, 3, 3, requires_grad=True)}
#         target_grams = {"a": torch.rand(1, 2, 2)}
#         expected_has_gradient = True
#
#         # When
#         calculate_style_loss(features, target_grams, {"a": 1.0}).backward()
#         actual_generated_grad = features["a"].grad
#         actual_has_gradient = actual_generated_grad is not None
#
#         # Then
#         self.assertEqual(actual_has_gradient, expected_has_gradient)
#
#     def test_when_called_then_the_result_is_a_zero_dimensional_tensor(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         features = {"a": torch.rand(1, 2, 3, 3), "b": torch.rand(1, 2, 3, 3)}
#         target_grams = {name: torch.rand(1, 2, 2) for name in features}
#         layer_weights = {"a": 1.0, "b": 1.0}
#         expected_dim = 0
#
#         # When
#         actual_dim = calculate_style_loss(features, target_grams, layer_weights).dim()
#
#         # Then
#         self.assertEqual(actual_dim, expected_dim)
