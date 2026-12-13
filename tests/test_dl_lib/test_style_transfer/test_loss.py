# import unittest
#
# import torch
#
# from dl_lib.style_transfer.functional import (
#     calculate_content_loss,
#     calculate_gram_matrix,
#     calculate_style_loss,
# )
# from dl_lib.style_transfer.loss import (
#     StyleTargets,
#     StyleTransferLoss,
#     StyleTransferObjective,
#     build_style_grams,
#     make_style_transfer_loss,
# )
#
#
# class _IdentityExtractor:
#     """Stand-in for a VGG extractor.
#
#     It exposes the batch itself as layer `a` and its channel mean as layer `b`.
#     """
#
#     def __init__(self) -> None:
#         """Start with no recorded calls."""
#         self.call_count = 0
#         self.batches: list[torch.Tensor] = []
#
#     def __call__(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
#         """Record the call and return the two fake activations.
#
#         :param torch.Tensor batch: A `(1, 3, H, W)` batch.
#         :return dict[str, torch.Tensor]: Layer `a` (the batch) and layer `b` (its
#             channel mean).
#         """
#         self.call_count += 1
#         self.batches.append(batch)
#         return {"a": batch, "b": batch.mean(dim=1, keepdim=True)}
#
#
# class TestStyleTransferObjectivePostInit(unittest.TestCase):
#     def test_when_every_weight_is_zero_or_more_then_the_objective_is_built(
#         self,
#     ) -> None:
#         # Given
#         expected_style_weight = 0.0
#
#         # When
#         objective = StyleTransferObjective("c", {"s": 0.0}, 0.0, 0.0)
#         actual_style_weight = objective.style_weight
#
#         # Then
#         self.assertEqual(actual_style_weight, expected_style_weight)
#
#     def test_when_no_style_layer_is_named_then_it_raises_a_value_error(self) -> None:
#         # Given
#         expected_message = "style_layer_weights must name at least one layer"
#
#         # When
#         with self.assertRaises(ValueError) as context:
#             StyleTransferObjective("c", {}, 1.0, 1.0)
#         actual_message = str(context.exception)
#
#         # Then
#         self.assertEqual(actual_message, expected_message)
#
#     def test_when_the_content_weight_is_negative_then_it_raises_a_value_error(
#         self,
#     ) -> None:
#         # Given
#         expected_message = "weights must be non-negative, got: content_weight"
#
#         # When
#         with self.assertRaises(ValueError) as context:
#             StyleTransferObjective("c", {"s": 1.0}, -1.0, 1.0)
#         actual_message = str(context.exception)
#
#         # Then
#         self.assertEqual(actual_message, expected_message)
#
#     def test_when_the_style_weight_is_negative_then_it_raises_a_value_error(
#         self,
#     ) -> None:
#         # Given
#         expected_message = "weights must be non-negative, got: style_weight"
#
#         # When
#         with self.assertRaises(ValueError) as context:
#             StyleTransferObjective("c", {"s": 1.0}, 1.0, -1.0)
#         actual_message = str(context.exception)
#
#         # Then
#         self.assertEqual(actual_message, expected_message)
#
#     def test_when_a_style_layer_weight_is_negative_then_the_message_names_the_layer(
#         self,
#     ) -> None:
#         # Given
#         expected_message = (
#             "weights must be non-negative, got: style_layer_weights['s2']"
#         )
#
#         # When
#         with self.assertRaises(ValueError) as context:
#             StyleTransferObjective("c", {"s1": 0.5, "s2": -0.5}, 1.0, 1.0)
#         actual_message = str(context.exception)
#
#         # Then
#         self.assertEqual(actual_message, expected_message)
#
#
# class TestStyleTransferObjectiveStyleLayers(unittest.TestCase):
#     def test_when_called_then_it_lists_the_style_layers_in_weight_order(self) -> None:
#         # Given
#         objective = StyleTransferObjective("c", {"s2": 0.5, "s1": 0.5}, 1.0, 1.0)
#         expected_layers = ("s2", "s1")
#
#         # When
#         actual_layers = objective.style_layers
#
#         # Then
#         self.assertEqual(actual_layers, expected_layers)
#
#     def test_when_the_content_layer_is_not_a_style_layer_then_it_is_not_listed(
#         self,
#     ) -> None:
#         # Given
#         objective = StyleTransferObjective("c", {"s": 1.0}, 1.0, 1.0)
#         expected_layers = ("s",)
#
#         # When
#         actual_layers = objective.style_layers
#
#         # Then
#         self.assertEqual(actual_layers, expected_layers)
#
#
# class TestStyleTransferObjectiveCombine(unittest.TestCase):
#     def test_when_both_weights_are_set_then_each_loss_is_scaled_by_its_own_weight(
#         self,
#     ) -> None:
#         # Given
#         objective = StyleTransferObjective("c", {"s": 1.0}, 2.0, 3.0)
#         expected_value = 2.0 * 10.0 + 3.0 * 100.0
#
#         # When
#         actual_value = objective.combine(torch.tensor(10.0), torch.tensor(100.0)).item()
#
#         # Then
#         self.assertAlmostEqual(actual_value, expected_value)
#
#     def test_when_a_weight_is_zero_then_its_loss_does_not_contribute(self) -> None:
#         # Given
#         objective = StyleTransferObjective("c", {"s": 1.0}, 1.0, 0.0)
#         expected_value = 7.0
#
#         # When
#         actual_value = objective.combine(torch.tensor(7.0), torch.tensor(100.0)).item()
#
#         # Then
#         self.assertAlmostEqual(actual_value, expected_value)
#
#
# class TestBuildStyleGrams(unittest.TestCase):
#     def test_when_called_then_the_grams_are_named_after_the_style_layers(self) -> None:
#         # Given
#         features = {"a": torch.rand(1, 3, 4, 4), "b": torch.rand(1, 2, 4, 4)}
#         expected_names = ["b", "a"]
#
#         # When
#         actual_names = list(build_style_grams(features, ["b", "a"]))
#
#         # Then
#         self.assertEqual(actual_names, expected_names)
#
#     def test_when_called_then_each_gram_is_the_layers_gram_matrix(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         features = {"a": torch.rand(1, 3, 4, 4), "b": torch.rand(1, 2, 4, 4)}
#         expected_gram = calculate_gram_matrix(features["b"])
#
#         # When
#         actual_gram = build_style_grams(features, ["b"])["b"]
#
#         # Then
#         self.assertTrue(torch.equal(actual_gram, expected_gram))
#
#     def test_when_a_layer_is_not_a_style_layer_then_it_gets_no_gram(self) -> None:
#         # Given
#         features = {"a": torch.rand(1, 3, 4, 4), "b": torch.rand(1, 2, 4, 4)}
#         expected_layer_is_listed = False
#
#         # When
#         actual_layer_is_listed = "a" in build_style_grams(features, ["b"])
#
#         # Then
#         self.assertEqual(actual_layer_is_listed, expected_layer_is_listed)
#
#     def test_when_the_features_need_gradients_then_the_grams_do_not(self) -> None:
#         # Given
#         features = {"a": torch.rand(1, 3, 4, 4, requires_grad=True)}
#         expected_requires_grad = False
#
#         # When
#         actual_requires_grad = build_style_grams(features, ["a"])["a"].requires_grad
#
#         # Then
#         self.assertEqual(actual_requires_grad, expected_requires_grad)
#
#
# class TestStyleTargetsBuild(unittest.TestCase):
#     def test_when_called_then_the_content_activation_is_the_content_layer_activation(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         content, style = torch.rand(3, 6, 6), torch.rand(3, 6, 6)
#         objective = StyleTransferObjective("a", {"b": 1.0}, 1.0, 1.0)
#         expected_activation = content.unsqueeze(0)
#
#         # When
#         targets = StyleTargets.build(_IdentityExtractor(), content, style, objective)
#         actual_activation = targets.content_activation
#
#         # Then
#         self.assertTrue(torch.equal(actual_activation, expected_activation))
#
#     def test_when_called_then_the_style_grams_are_named_after_the_style_layers(
#         self,
#     ) -> None:
#         # Given
#         content, style = torch.rand(3, 6, 6), torch.rand(3, 6, 6)
#         objective = StyleTransferObjective("a", {"a": 0.5, "b": 0.5}, 1.0, 1.0)
#         expected_names = ["a", "b"]
#
#         # When
#         targets = StyleTargets.build(_IdentityExtractor(), content, style, objective)
#         actual_names = list(targets.style_grams)
#
#         # Then
#         self.assertEqual(actual_names, expected_names)
#
#     def test_when_called_then_each_style_gram_is_the_style_images_gram_matrix(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         content, style = torch.rand(3, 6, 6), torch.rand(3, 6, 6)
#         objective = StyleTransferObjective("a", {"a": 0.5, "b": 0.5}, 1.0, 1.0)
#         style_features = _IdentityExtractor()(style.unsqueeze(0))
#         expected_values = torch.cat(
#             [
#                 calculate_gram_matrix(style_features[layer_name]).flatten()
#                 for layer_name in ["a", "b"]
#             ]
#         )
#
#         # When
#         targets = StyleTargets.build(_IdentityExtractor(), content, style, objective)
#         actual_values = torch.cat(
#             [gram.flatten() for gram in targets.style_grams.values()]
#         )
#
#         # Then
#         self.assertTrue(torch.equal(actual_values, expected_values))
#
#     def test_when_called_then_the_extractor_runs_once_per_image(self) -> None:
#         # Given
#         content, style = torch.rand(3, 6, 6), torch.rand(3, 6, 6)
#         objective = StyleTransferObjective("a", {"b": 1.0}, 1.0, 1.0)
#         extractor = _IdentityExtractor()
#         expected_call_count = 2
#
#         # When
#         StyleTargets.build(extractor, content, style, objective)
#         actual_call_count = extractor.call_count
#
#         # Then
#         self.assertEqual(actual_call_count, expected_call_count)
#
#     def test_when_the_extractor_output_needs_gradients_then_the_targets_do_not(
#         self,
#     ) -> None:
#         # Given
#         content = torch.rand(3, 6, 6, requires_grad=True)
#         style = torch.rand(3, 6, 6, requires_grad=True)
#         objective = StyleTransferObjective("a", {"a": 1.0}, 1.0, 1.0)
#         expected_requires_grad = [False, False]
#
#         # When
#         targets = StyleTargets.build(_IdentityExtractor(), content, style, objective)
#         actual_requires_grad = [
#             targets.content_activation.requires_grad,
#             targets.style_grams["a"].requires_grad,
#         ]
#
#         # Then
#         self.assertEqual(actual_requires_grad, expected_requires_grad)
#
#
# class TestStyleTransferLossInit(unittest.TestCase):
#     def test_when_built_then_it_keeps_the_targets(self) -> None:
#         # Given
#         extractor = _IdentityExtractor()
#         targets = StyleTargets(torch.zeros(1, 3, 2, 2), {"a": torch.zeros(1, 3, 3)})
#         objective = StyleTransferObjective("a", {"a": 1.0}, 1.0, 1.0)
#         expected_targets = targets
#
#         # When
#         loss = StyleTransferLoss(extractor, targets, objective)
#         actual_targets = loss.targets
#
#         # Then
#         self.assertIs(actual_targets, expected_targets)
#
#     def test_when_built_then_it_keeps_the_objective(self) -> None:
#         # Given
#         extractor = _IdentityExtractor()
#         targets = StyleTargets(torch.zeros(1, 3, 2, 2), {"a": torch.zeros(1, 3, 3)})
#         objective = StyleTransferObjective("a", {"a": 1.0}, 1.0, 1.0)
#         expected_objective = objective
#
#         # When
#         loss = StyleTransferLoss(extractor, targets, objective)
#         actual_objective = loss.objective
#
#         # Then
#         self.assertIs(actual_objective, expected_objective)
#
#     def test_when_built_then_the_extractor_is_not_run(self) -> None:
#         # Given
#         extractor = _IdentityExtractor()
#         targets = StyleTargets(torch.zeros(1, 3, 2, 2), {"a": torch.zeros(1, 3, 3)})
#         objective = StyleTransferObjective("a", {"a": 1.0}, 1.0, 1.0)
#         expected_call_count = 0
#
#         # When
#         StyleTransferLoss(extractor, targets, objective)
#         actual_call_count = extractor.call_count
#
#         # Then
#         self.assertEqual(actual_call_count, expected_call_count)
#
#
# class TestStyleTransferLossCall(unittest.TestCase):
#     def test_when_the_image_matches_both_targets_then_the_loss_is_zero(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         image = torch.rand(3, 6, 6)
#         extractor = _IdentityExtractor()
#         features = extractor(image.unsqueeze(0))
#         expected_loss = 0.0
#
#         # When
#         loss = StyleTransferLoss(
#             extractor,
#             StyleTargets(features["a"], {"a": calculate_gram_matrix(features["a"])}),
#             StyleTransferObjective("a", {"a": 1.0}, 1.0, 1.0),
#         )
#         actual_loss = loss(image)
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=5)
#
#     def test_when_only_the_content_weight_is_set_then_the_loss_is_the_content_loss(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         image, content = torch.rand(3, 6, 6), torch.rand(3, 6, 6)
#         extractor = _IdentityExtractor()
#         target_content = extractor(content.unsqueeze(0))["a"]
#         generated_features = extractor(image.unsqueeze(0))
#         expected_loss = float(
#             calculate_content_loss(generated_features["a"], target_content)
#         )
#
#         # When
#         loss = StyleTransferLoss(
#             extractor,
#             StyleTargets(target_content, {"a": torch.zeros(1, 3, 3)}),
#             StyleTransferObjective("a", {"a": 1.0}, 1.0, 0.0),
#         )
#         actual_loss = loss(image)
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=5)
#
#     def test_when_only_the_style_weight_is_set_then_the_loss_is_the_style_loss(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         image, style = torch.rand(3, 6, 6), torch.rand(3, 6, 6)
#         extractor = _IdentityExtractor()
#         style_features = extractor(style.unsqueeze(0))
#         target_grams = {"a": calculate_gram_matrix(style_features["a"])}
#         generated_features = extractor(image.unsqueeze(0))
#         expected_loss = float(
#             calculate_style_loss(generated_features, target_grams, {"a": 1.0})
#         )
#
#         # When
#         loss = StyleTransferLoss(
#             extractor,
#             StyleTargets(torch.zeros(1, 3, 6, 6), target_grams),
#             StyleTransferObjective("a", {"a": 1.0}, 0.0, 1.0),
#         )
#         actual_loss = loss(image)
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=5)
#
#     def test_when_both_weights_are_one_then_the_loss_is_content_plus_style(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         image, content, style = (
#             torch.rand(3, 6, 6),
#             torch.rand(3, 6, 6),
#             torch.rand(3, 6, 6),
#         )
#         extractor = _IdentityExtractor()
#         target_content = extractor(content.unsqueeze(0))["a"]
#         target_grams = {"a": calculate_gram_matrix(extractor(style.unsqueeze(0))["a"])}
#         generated_features = extractor(image.unsqueeze(0))
#         expected_loss = float(
#             calculate_content_loss(generated_features["a"], target_content)
#             + calculate_style_loss(generated_features, target_grams, {"a": 1.0})
#         )
#
#         # When
#         loss = StyleTransferLoss(
#             extractor,
#             StyleTargets(target_content, target_grams),
#             StyleTransferObjective("a", {"a": 1.0}, 1.0, 1.0),
#         )
#         actual_loss = loss(image)
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=5)
#
#
# class TestStyleTransferLossScore(unittest.TestCase):
#     def test_when_scored_then_the_content_loss_is_the_raw_content_mse(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         content = torch.rand(3, 6, 6)
#         style = torch.rand(3, 6, 6)
#         image = torch.rand(3, 6, 6)
#         extractor = _IdentityExtractor()
#         objective = StyleTransferObjective("a", {"a": 1.0}, 7.0, 11.0)
#         loss = make_style_transfer_loss(extractor, content, style, objective)
#         expected_content_loss = float(calculate_content_loss(image, content))
#
#         # When
#         actual_content_loss, _ = loss.score(image)
#
#         # Then
#         self.assertAlmostEqual(
#             float(actual_content_loss), expected_content_loss, places=5
#         )
#
#     def test_when_scored_then_the_style_loss_is_the_raw_layer_weighted_style_loss(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         content = torch.rand(3, 6, 6)
#         style = torch.rand(3, 6, 6)
#         image = torch.rand(3, 6, 6)
#         extractor = _IdentityExtractor()
#         layer_weights = {"a": 2.0, "b": 3.0}
#         objective = StyleTransferObjective("a", layer_weights, 7.0, 11.0)
#         loss = make_style_transfer_loss(extractor, content, style, objective)
#         style_features = extractor(style.unsqueeze(0))
#         target_grams = {
#             name: calculate_gram_matrix(style_features[name]) for name in layer_weights
#         }
#         generated_features = extractor(image.unsqueeze(0))
#         expected_style_loss = float(
#             calculate_style_loss(generated_features, target_grams, layer_weights)
#         )
#
#         # When
#         _, actual_style_loss = loss.score(image)
#
#         # Then
#         self.assertAlmostEqual(float(actual_style_loss), expected_style_loss, places=5)
#
#     def test_when_backpropagated_then_the_gradient_reaches_the_image(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         image = torch.rand(3, 6, 6, requires_grad=True)
#         loss = make_style_transfer_loss(
#             _IdentityExtractor(),
#             torch.rand(3, 6, 6),
#             torch.rand(3, 6, 6),
#             StyleTransferObjective("a", {"a": 1.0}, 1.0, 1.0),
#         )
#         expected_has_gradient = True
#
#         # When
#         content_loss, style_loss = loss.score(image)
#         (content_loss + style_loss).backward()
#         actual_image_grad = image.grad
#         actual_has_gradient = actual_image_grad is not None
#
#         # Then
#         self.assertEqual(actual_has_gradient, expected_has_gradient)
#
#
# class TestMakeStyleTransferLoss(unittest.TestCase):
#     def test_when_the_image_is_both_content_and_style_then_the_loss_is_zero(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         image = torch.rand(3, 6, 6)
#         loss_fn = make_style_transfer_loss(
#             _IdentityExtractor(),
#             image,
#             image,
#             StyleTransferObjective("a", {"a": 1.0}, 1.0, 1.0),
#         )
#         expected_loss = 0.0
#
#         # When
#         actual_loss = loss_fn(image)
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=5)
#
#     def test_when_only_content_is_weighted_then_the_loss_is_the_weighted_content_mse(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         content, style, image = (
#             torch.rand(3, 6, 6),
#             torch.rand(3, 6, 6),
#             torch.rand(3, 6, 6),
#         )
#         content_weight = 2.0
#         loss_fn = make_style_transfer_loss(
#             _IdentityExtractor(),
#             content,
#             style,
#             StyleTransferObjective("a", {"a": 1.0}, content_weight, 0.0),
#         )
#         expected_loss = content_weight * float(calculate_content_loss(image, content))
#
#         # When
#         actual_loss = loss_fn(image)
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=5)
#
#     def test_when_built_then_the_loss_is_content_plus_style(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         content, style, image = (
#             torch.rand(3, 6, 6),
#             torch.rand(3, 6, 6),
#             torch.rand(3, 6, 6),
#         )
#         extractor = _IdentityExtractor()
#         loss_fn = make_style_transfer_loss(
#             extractor,
#             content,
#             style,
#             StyleTransferObjective("a", {"a": 1.0}, 1.0, 1.0),
#         )
#         target_grams = {"a": calculate_gram_matrix(extractor(style.unsqueeze(0))["a"])}
#         generated_features = extractor(image.unsqueeze(0))
#         expected_loss = float(
#             calculate_content_loss(generated_features["a"], content.unsqueeze(0))
#             + calculate_style_loss(generated_features, target_grams, {"a": 1.0})
#         )
#
#         # When
#         actual_loss = loss_fn(image)
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=5)
#
#     def test_when_built_then_the_content_image_is_extracted_once(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         extractor = _IdentityExtractor()
#         content, style = torch.rand(3, 6, 6), torch.rand(3, 6, 6)
#         expected_call_count = 1
#
#         # When
#         make_style_transfer_loss(
#             extractor,
#             content,
#             style,
#             StyleTransferObjective("a", {"a": 1.0}, 1.0, 1.0),
#         )
#         actual_call_count = sum(
#             torch.equal(batch, content.unsqueeze(0)) for batch in extractor.batches
#         )
#
#         # Then
#         self.assertEqual(actual_call_count, expected_call_count)
#
#     def test_when_built_then_the_style_image_is_extracted_once(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         extractor = _IdentityExtractor()
#         content, style = torch.rand(3, 6, 6), torch.rand(3, 6, 6)
#         expected_call_count = 1
#
#         # When
#         make_style_transfer_loss(
#             extractor,
#             content,
#             style,
#             StyleTransferObjective("a", {"a": 1.0}, 1.0, 1.0),
#         )
#         actual_call_count = sum(
#             torch.equal(batch, style.unsqueeze(0)) for batch in extractor.batches
#         )
#
#         # Then
#         self.assertEqual(actual_call_count, expected_call_count)
#
#     def test_when_the_loss_is_called_twice_then_only_the_image_is_extracted_each_time(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         extractor = _IdentityExtractor()
#         image = torch.rand(3, 6, 6)
#         loss_fn = make_style_transfer_loss(
#             extractor,
#             image,
#             image,
#             StyleTransferObjective("a", {"a": 1.0}, 1.0, 1.0),
#         )
#         calls_after_building = extractor.call_count
#         expected_new_calls = 2
#
#         # When
#         loss_fn(image)
#         loss_fn(image)
#         actual_new_calls = extractor.call_count - calls_after_building
#
#         # Then
#         self.assertEqual(actual_new_calls, expected_new_calls)
#
#     def test_when_backpropagated_then_the_gradient_reaches_the_image(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         image = torch.rand(3, 6, 6, requires_grad=True)
#         loss_fn = make_style_transfer_loss(
#             _IdentityExtractor(),
#             torch.rand(3, 6, 6),
#             torch.rand(3, 6, 6),
#             StyleTransferObjective("a", {"a": 1.0}, 1.0, 1.0),
#         )
#         expected_has_gradient = True
#
#         # When
#         loss_fn(image).backward()
#         actual_image_grad = image.grad
#         actual_has_gradient = actual_image_grad is not None
#
#         # Then
#         self.assertEqual(actual_has_gradient, expected_has_gradient)
#
#     def test_when_backpropagated_then_the_gradient_does_not_reach_the_content(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         content = torch.rand(3, 6, 6, requires_grad=True)
#         image = torch.rand(3, 6, 6, requires_grad=True)
#         loss_fn = make_style_transfer_loss(
#             _IdentityExtractor(),
#             content,
#             torch.rand(3, 6, 6),
#             StyleTransferObjective("a", {"a": 1.0}, 1.0, 1.0),
#         )
#         expected_has_gradient = False
#
#         # When
#         loss_fn(image).backward()
#         actual_content_grad = content.grad
#         actual_has_gradient = actual_content_grad is not None
#
#         # Then
#         self.assertEqual(actual_has_gradient, expected_has_gradient)
#
#     def test_when_only_style_is_weighted_then_the_loss_is_the_style_layer_style_loss(
#         self,
#     ) -> None:
#         # Given: layer `b` is the channel mean of layer `a`, so the style layer differs
#         # from the content layer
#         torch.manual_seed(0)
#         content, style, image = (
#             torch.rand(3, 6, 6),
#             torch.rand(3, 6, 6),
#             torch.rand(3, 6, 6),
#         )
#         extractor = _IdentityExtractor()
#         loss_fn = make_style_transfer_loss(
#             extractor,
#             content,
#             style,
#             StyleTransferObjective("a", {"b": 1.0}, 0.0, 1.0),
#         )
#         style_features = extractor(style.unsqueeze(0))
#         generated_features = extractor(image.unsqueeze(0))
#         expected_loss = float(
#             calculate_style_loss(
#                 generated_features,
#                 {"b": calculate_gram_matrix(style_features["b"])},
#                 {"b": 1.0},
#             )
#         )
#
#         # When
#         actual_loss = loss_fn(image)
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=5)
#
#     def test_when_several_style_layers_are_weighted_then_each_adds_its_weighted_term(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         content, style, image = (
#             torch.rand(3, 6, 6),
#             torch.rand(3, 6, 6),
#             torch.rand(3, 6, 6),
#         )
#         extractor = _IdentityExtractor()
#         layer_weights = {"a": 0.5, "b": 2.0}
#         loss_fn = make_style_transfer_loss(
#             extractor,
#             content,
#             style,
#             StyleTransferObjective("a", layer_weights, 0.0, 1.0),
#         )
#         style_features = extractor(style.unsqueeze(0))
#         generated_features = extractor(image.unsqueeze(0))
#         target_grams = {
#             name: calculate_gram_matrix(style_features[name]) for name in layer_weights
#         }
#         expected_loss = float(
#             calculate_style_loss(generated_features, target_grams, layer_weights)
#         )
#
#         # When
#         actual_loss = loss_fn(image)
#
#         # Then
#         self.assertAlmostEqual(float(actual_loss), expected_loss, places=5)
#
#     def test_when_backpropagated_then_the_gradient_does_not_reach_the_style(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         style = torch.rand(3, 6, 6, requires_grad=True)
#         image = torch.rand(3, 6, 6, requires_grad=True)
#         loss_fn = make_style_transfer_loss(
#             _IdentityExtractor(),
#             torch.rand(3, 6, 6),
#             style,
#             StyleTransferObjective("a", {"a": 1.0}, 1.0, 1.0),
#         )
#         expected_has_gradient = False
#
#         # When
#         loss_fn(image).backward()
#         actual_style_grad = style.grad
#         actual_has_gradient = actual_style_grad is not None
#
#         # Then
#         self.assertEqual(actual_has_gradient, expected_has_gradient)
