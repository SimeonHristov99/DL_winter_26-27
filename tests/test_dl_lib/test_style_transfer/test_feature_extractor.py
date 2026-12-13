# import inspect
# import unittest
# from typing import cast
#
# import torch
# import torchvision
# from torch import nn
#
# from dl_lib.style_transfer.feature_extractor import VggFeatureExtractor
# from dl_lib.style_transfer.image import IMAGENET_MEAN, normalize_for_vgg
#
# CONV1_1 = "conv1_1"
# INPUT_SIZE = 32
# SMALL_INPUT_SIZE = 16
# RGB_CHANNELS = 3
#
#
# def _build_batch(size: int) -> torch.Tensor:
#     """Build a random single-image batch.
#
#     :param int size: The height and width of the image.
#     :return torch.Tensor: A `(1, 3, size, size)` batch.
#     """
#     return torch.rand(1, RGB_CHANNELS, size, size)
#
#
# class _CallRecorder:
#     """A forward hook that counts how many times its layer ran."""
#
#     def __init__(self) -> None:
#         """Start with no recorded calls."""
#         self.call_count = 0
#
#     def __call__(
#         self, module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
#     ) -> None:
#         """Count one forward call of the hooked layer.
#
#         :param nn.Module module: The hooked layer.
#         :param tuple[torch.Tensor, ...] inputs: The layer's inputs.
#         :param torch.Tensor output: The layer's output.
#         """
#         self.call_count += 1
#
#
# class TestInit(unittest.TestCase):
#     def test_when_a_layer_name_is_unknown_then_raises_value_error(self) -> None:
#         # Given
#         unknown_layers = ("not_a_real_layer",)
#         expected_error = ValueError
#
#         # When
#         with self.assertRaises(ValueError) as context:
#             VggFeatureExtractor(layers=unknown_layers, weights=None)
#         actual_error = type(context.exception)
#
#         # Then
#         self.assertIs(actual_error, expected_error)
#
#     def test_when_a_layer_name_is_unknown_then_the_error_message_lists_it(self) -> None:
#         # Given
#         unknown_layers = ("not_a_real_layer",)
#         expected_message = "not_a_real_layer"
#
#         # When
#         with self.assertRaises(ValueError) as context:
#             VggFeatureExtractor(layers=unknown_layers, weights=None)
#         actual_message = str(context.exception)
#
#         # Then
#         self.assertIn(expected_message, actual_message)
#
#     def test_when_only_some_of_the_names_are_unknown_then_the_error_message_lists_only_those(
#         self,
#     ) -> None:
#         # Given
#         mixed_layers = (CONV1_1, "not_a_real_layer")
#         expected_message = "['not_a_real_layer']"
#
#         # When
#         with self.assertRaises(ValueError) as context:
#             VggFeatureExtractor(layers=mixed_layers, weights=None)
#         actual_message = str(context.exception)
#
#         # Then
#         self.assertIn(expected_message, actual_message)
#
#     def test_when_the_layers_are_given_as_a_list_then_they_are_stored_as_a_tuple(
#         self,
#     ) -> None:
#         # Given
#         layers_as_list = [CONV1_1, "conv2_1"]
#         expected_layers = (CONV1_1, "conv2_1")
#
#         # When
#         extractor = VggFeatureExtractor(
#             layers=cast(tuple[str, ...], layers_as_list), weights=None
#         )
#         actual_layers = extractor.layers
#
#         # Then
#         self.assertEqual(actual_layers, expected_layers)
#
#     def test_when_constructed_then_backbone_parameters_are_frozen(self) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=(CONV1_1,), weights=None)
#         parameter_count = len(list(extractor.features.parameters()))
#         expected_flags = [False] * parameter_count
#
#         # When
#         actual_flags = [
#             parameter.requires_grad for parameter in extractor.features.parameters()
#         ]
#
#         # Then
#         self.assertEqual(actual_flags, expected_flags)
#
#     def test_when_constructed_then_backbone_starts_in_eval_mode(self) -> None:
#         # Given
#         layers = (CONV1_1,)
#         expected_training_flag = False
#
#         # When
#         extractor = VggFeatureExtractor(layers=layers, weights=None)
#         actual_training_flag = extractor.features.training
#
#         # Then
#         self.assertEqual(actual_training_flag, expected_training_flag)
#
#     def test_when_the_weights_are_omitted_then_the_default_is_the_imagenet_pretrained_set(
#         self,
#     ) -> None:
#         # Given
#         expected_default = torchvision.models.VGG19_Weights.IMAGENET1K_V1
#
#         # When
#         actual_default = (
#             inspect.signature(VggFeatureExtractor).parameters["weights"].default
#         )
#
#         # Then
#         self.assertIs(actual_default, expected_default)
#
#     def test_when_constructed_then_the_backbone_has_no_max_pool(
#         self,
#     ) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=(CONV1_1,), weights=None)
#         expected_max_pool_count = 0
#
#         # When
#         actual_max_pool_count = sum(
#             isinstance(layer, nn.MaxPool2d) for layer in extractor.features
#         )
#
#         # Then
#         self.assertEqual(actual_max_pool_count, expected_max_pool_count)
#
#     def test_when_constructed_then_the_five_pools_are_2x2_average_pools(
#         self,
#     ) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=(CONV1_1,), weights=None)
#         expected_pools = [(2, 2)] * 5
#
#         # When
#         actual_pools = [
#             (layer.kernel_size, layer.stride)
#             for layer in extractor.features
#             if isinstance(layer, nn.AvgPool2d)
#         ]
#
#         # Then
#         self.assertEqual(actual_pools, expected_pools)
#
#     def test_when_constructed_then_layer_names_and_spatial_sizes_are_unchanged(
#         self,
#     ) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=(CONV1_1, "conv3_1"), weights=None)
#         expected_sizes = [
#             torch.Size([INPUT_SIZE, INPUT_SIZE]),
#             torch.Size([INPUT_SIZE // 4, INPUT_SIZE // 4]),
#         ]
#
#         # When
#         actual_activations = extractor(_build_batch(INPUT_SIZE))
#         actual_sizes = [
#             actual_activations[name].shape[-2:] for name in (CONV1_1, "conv3_1")
#         ]
#
#         # Then
#         self.assertEqual(actual_sizes, expected_sizes)
#
#
# class TestParameters(unittest.TestCase):
#     def test_when_constructed_then_it_returns_an_empty_list(self) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=(CONV1_1,), weights=None)
#         expected_parameters: list[nn.Parameter] = []
#
#         # When
#         actual_parameters = extractor.parameters()
#
#         # Then
#         self.assertEqual(actual_parameters, expected_parameters)
#
#     def test_when_a_backbone_parameter_is_unfrozen_then_parameters_includes_it(
#         self,
#     ) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=(CONV1_1,), weights=None)
#         first_backbone_parameter = next(extractor.features.parameters())
#         first_backbone_parameter.requires_grad_(True)
#         expected_included = True
#
#         # When
#         actual_parameters = extractor.parameters()
#         actual_included = any(
#             parameter is first_backbone_parameter for parameter in actual_parameters
#         )
#
#         # Then
#         self.assertEqual(actual_included, expected_included)
#
#
# class TestNameLayers(unittest.TestCase):
#     def test_when_given_the_vgg19_features_then_names_all_sixteen_convs_in_order(
#         self,
#     ) -> None:
#         # Given
#         backbone = cast(nn.Sequential, torchvision.models.vgg19(weights=None).features)
#         expected_names = [
#             "conv1_1", "conv1_2", "conv2_1", "conv2_2", "conv3_1", "conv3_2",
#             "conv3_3", "conv3_4", "conv4_1", "conv4_2", "conv4_3", "conv4_4",
#             "conv5_1", "conv5_2", "conv5_3", "conv5_4",
#         ]  # fmt: skip
#
#         # When
#         actual_names = list(VggFeatureExtractor._name_layers(backbone).values())
#
#         # Then
#         self.assertEqual(actual_names, expected_names)
#
#     def test_when_given_the_vgg19_features_then_keys_are_the_flat_conv_indices(
#         self,
#     ) -> None:
#         # Given
#         backbone = cast(nn.Sequential, torchvision.models.vgg19(weights=None).features)
#         expected_names_by_index = {0: CONV1_1, 5: "conv2_1", 21: "conv4_2"}
#
#         # When
#         actual_names_by_index = VggFeatureExtractor._name_layers(backbone)
#         actual_names = [
#             actual_names_by_index[index] for index in expected_names_by_index
#         ]
#
#         # Then
#         self.assertEqual(actual_names, list(expected_names_by_index.values()))
#
#     def test_when_a_layer_is_a_relu_then_it_is_never_named(self) -> None:
#         # Given
#         backbone = cast(nn.Sequential, torchvision.models.vgg19(weights=None).features)
#         relu_index = 1
#         expected_is_named = False
#
#         # When
#         actual_names_by_index = VggFeatureExtractor._name_layers(backbone)
#         actual_is_named = relu_index in actual_names_by_index
#
#         # Then
#         self.assertEqual(actual_is_named, expected_is_named)
#
#     def test_when_a_maxpool_is_passed_then_the_conv_counter_resets_for_the_next_block(
#         self,
#     ) -> None:
#         # Given
#         backbone = nn.Sequential(
#             nn.Conv2d(3, 4, 3), nn.MaxPool2d(2), nn.Conv2d(4, 4, 3)
#         )
#
#         expected_names_by_index = {0: "conv1_1", 2: "conv2_1"}
#
#         # When
#         actual_names_by_index = VggFeatureExtractor._name_layers(backbone)
#
#         # Then
#         self.assertEqual(actual_names_by_index, expected_names_by_index)
#
#
# class TestCall(unittest.TestCase):
#     def test_when_called_then_it_equals_forward(self) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=(CONV1_1,), weights=None)
#         input_batch = _build_batch(SMALL_INPUT_SIZE)
#         expected_activation = extractor.forward(input_batch)[CONV1_1]
#
#         # When
#         actual_activation = extractor(input_batch)[CONV1_1]
#
#         # Then
#         self.assertTrue(torch.equal(actual_activation, expected_activation))
#
#     def test_when_called_then_it_returns_a_dict(self) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=(CONV1_1,), weights=None)
#         expected_type = dict
#
#         # When
#         actual_activations = extractor(_build_batch(SMALL_INPUT_SIZE))
#         actual_type = type(actual_activations)
#
#         # Then
#         self.assertIs(actual_type, expected_type)
#
#     def test_when_called_then_the_dict_is_keyed_by_the_requested_layers(self) -> None:
#         # Given
#         expected_names = {CONV1_1, "conv2_1"}
#         extractor = VggFeatureExtractor(layers=tuple(expected_names), weights=None)
#
#         # When
#         actual_activations = extractor(_build_batch(SMALL_INPUT_SIZE))
#
#         # Then
#         self.assertEqual(set(actual_activations), expected_names)
#
#
# class TestForward(unittest.TestCase):
#     def test_when_called_then_it_returns_exactly_the_requested_layer_names(
#         self,
#     ) -> None:
#         # Given
#         layers = (CONV1_1, "conv3_2", "conv4_2")
#         extractor = VggFeatureExtractor(layers=layers, weights=None)
#         expected_names = set(layers)
#
#         # When
#         actual_activations = extractor(_build_batch(INPUT_SIZE))
#         actual_names = set(actual_activations.keys())
#
#         # Then
#         self.assertEqual(actual_names, expected_names)
#
#     def test_when_called_then_every_activation_is_finite(self) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=(CONV1_1, "conv5_1"), weights=None)
#         expected_flags = [True, True]
#
#         # When
#         actual_activations = extractor(_build_batch(INPUT_SIZE))
#         actual_flags = [
#             bool(torch.isfinite(activation).all().item())
#             for activation in actual_activations.values()
#         ]
#
#         # Then
#         self.assertEqual(actual_flags, expected_flags)
#
#     def test_when_layers_are_requested_then_the_channel_counts_follow_the_vgg19_blocks(
#         self,
#     ) -> None:
#         # Given
#         layers = (CONV1_1, "conv2_1", "conv3_1", "conv4_2", "conv5_1")
#         expected_channel_counts = [64, 128, 256, 512, 512]
#         extractor = VggFeatureExtractor(layers=layers, weights=None)
#
#         # When
#         actual_activations = extractor(_build_batch(INPUT_SIZE))
#         actual_channel_counts = [actual_activations[name].shape[1] for name in layers]
#
#         # Then
#         self.assertEqual(actual_channel_counts, expected_channel_counts)
#
#     def test_when_the_input_requires_grad_then_the_gradient_reaches_the_input(
#         self,
#     ) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=("conv2_1",), weights=None)
#         input_batch = _build_batch(INPUT_SIZE).requires_grad_(True)
#         expected_has_gradient = True
#
#         # When
#         extractor(input_batch)["conv2_1"].sum().backward()
#         actual_has_gradient = input_batch.grad is not None
#
#         # Then
#         self.assertEqual(actual_has_gradient, expected_has_gradient)
#
#     def test_when_the_input_requires_grad_then_the_input_gradient_is_finite(
#         self,
#     ) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=("conv2_1",), weights=None)
#         input_batch = _build_batch(INPUT_SIZE).requires_grad_(True)
#         expected_is_finite = True
#
#         # When
#         extractor(input_batch)["conv2_1"].sum().backward()
#         actual_is_finite = input_batch.grad is not None and bool(
#             torch.isfinite(input_batch.grad).all().item()
#         )
#
#         # Then
#         self.assertEqual(actual_is_finite, expected_is_finite)
#
#     def test_when_the_input_requires_grad_then_its_gradient_magnitude_is_above_zero(
#         self,
#     ) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=("conv2_1",), weights=None)
#         input_batch = _build_batch(INPUT_SIZE).requires_grad_(True)
#         expected_minimum_magnitude = 0.0
#
#         # When
#         extractor(input_batch)["conv2_1"].sum().backward()
#         actual_magnitude = (
#             0.0 if input_batch.grad is None else input_batch.grad.abs().sum().item()
#         )
#
#         # Then
#         self.assertGreater(actual_magnitude, expected_minimum_magnitude)
#
#     def test_when_the_input_requires_grad_then_no_backbone_parameter_gets_a_gradient(
#         self,
#     ) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=("conv2_1",), weights=None)
#         input_batch = _build_batch(INPUT_SIZE).requires_grad_(True)
#         expected_parameters_with_gradient = 0
#
#         # When
#         extractor(input_batch)["conv2_1"].sum().backward()
#         actual_parameters_with_gradient = sum(
#             parameter.grad is not None for parameter in extractor.features.parameters()
#         )
#
#         # Then
#         self.assertEqual(
#             actual_parameters_with_gradient, expected_parameters_with_gradient
#         )
#
#     def test_when_a_layer_is_requested_then_activation_is_raw_conv_output(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         extractor = VggFeatureExtractor(layers=(CONV1_1,), weights=None)
#         input_batch = torch.rand(1, RGB_CHANNELS, SMALL_INPUT_SIZE, SMALL_INPUT_SIZE)
#         expected_activation = extractor.features[0](normalize_for_vgg(input_batch))
#
#         # When
#         actual_activation = extractor(input_batch)[CONV1_1]
#
#         # Then
#         self.assertTrue(torch.equal(actual_activation, expected_activation))
#
#     def test_when_the_input_is_the_imagenet_mean_then_the_first_conv_returns_its_bias(
#         self,
#     ) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=(CONV1_1,), weights=None)
#         mean_image = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
#         input_batch = mean_image.expand(
#             1, RGB_CHANNELS, SMALL_INPUT_SIZE, SMALL_INPUT_SIZE
#         )
#         first_conv = cast(nn.Conv2d, extractor.features[0])
#         bias = cast(torch.Tensor, first_conv.bias).detach().view(1, -1, 1, 1)
#         expected_activation = bias.expand(1, -1, SMALL_INPUT_SIZE, SMALL_INPUT_SIZE)
#
#         # When
#         actual_activation = extractor(input_batch)[CONV1_1]
#
#         # Then
#         self.assertTrue(
#             torch.allclose(actual_activation, expected_activation, atol=1e-5)
#         )
#
#     def test_when_a_layer_is_requested_then_its_activation_is_taken_before_the_relu(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         extractor = VggFeatureExtractor(layers=(CONV1_1,), weights=None)
#         input_batch = torch.randn(1, RGB_CHANNELS, SMALL_INPUT_SIZE, SMALL_INPUT_SIZE)
#         expected_minimum = 0.0
#
#         # When
#         actual_activation = extractor(input_batch)[CONV1_1]
#         actual_minimum = actual_activation.min().item()
#
#         # Then
#         self.assertLess(actual_minimum, expected_minimum)
#
#     def test_when_the_last_requested_layer_is_computed_then_deeper_layers_are_not_run(
#         self,
#     ) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=(CONV1_1,), weights=None)
#         recorder = _CallRecorder()
#         extractor.features[2].register_forward_hook(recorder)  # conv1_2, after conv1_1
#         expected_call_count = 0
#
#         # When
#         extractor(_build_batch(SMALL_INPUT_SIZE))
#         actual_call_count = recorder.call_count
#
#         # Then
#         self.assertEqual(actual_call_count, expected_call_count)
#
#     def test_when_a_later_layer_is_requested_then_the_layers_before_it_are_run(
#         self,
#     ) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=("conv1_2",), weights=None)
#         recorder = _CallRecorder()
#         extractor.features[0].register_forward_hook(recorder)  # conv1_1
#         expected_call_count = 1
#
#         # When
#         extractor(_build_batch(SMALL_INPUT_SIZE))
#         actual_call_count = recorder.call_count
#
#         # Then
#         self.assertEqual(actual_call_count, expected_call_count)
#
#     def test_when_a_later_block_is_requested_then_its_spatial_size_is_smaller(
#         self,
#     ) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=(CONV1_1, "conv3_1"), weights=None)
#         expected_sizes = [
#             torch.Size([INPUT_SIZE, INPUT_SIZE]),
#             torch.Size([INPUT_SIZE // 4, INPUT_SIZE // 4]),
#         ]
#
#         # When
#         actual_activations = extractor(_build_batch(INPUT_SIZE))
#         actual_sizes = [
#             actual_activations[name].shape[-2:] for name in (CONV1_1, "conv3_1")
#         ]
#
#         # Then
#         self.assertEqual(actual_sizes, expected_sizes)
#
#
# class TestTo(unittest.TestCase):
#     def test_when_called_then_it_returns_the_extractor_itself(self) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=(CONV1_1,), weights=None)
#         expected_extractor = extractor
#
#         # When
#         actual_extractor = extractor.to(torch.device("cpu"))
#
#         # Then
#         self.assertIs(actual_extractor, expected_extractor)
#
#     def test_when_called_with_a_device_then_backbone_weights_move_to_it(self) -> None:
#         # Given
#         extractor = VggFeatureExtractor(layers=(CONV1_1,), weights=None)
#         expected_device_type = "meta"
#
#         # When
#         extractor.to(torch.device(expected_device_type))
#         actual_device_type = next(extractor.features.parameters()).device.type
#
#         # Then
#         self.assertEqual(actual_device_type, expected_device_type)
