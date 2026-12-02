# import unittest

# import torch

# from dl_lib.vision.conv import DepthwiseSeparableConv2d
# from dl_lib.vision.mobilenet import MobileNetV1Encoder, width_multiplier


# class TestWidthMultiplier(unittest.TestCase):
#     def test_when_alpha_is_1_then_the_channel_count_is_unchanged(self):
#         # Arrange
#         channels, alpha = 64, 1.0

#         # Act
#         actual = width_multiplier(channels, alpha)

#         # Assert
#         self.assertEqual(actual, 64)

#     def test_when_alpha_is_0_point_5_then_the_channel_count_is_halved(self):
#         # Arrange
#         channels, alpha = 64, 0.5

#         # Act
#         actual = width_multiplier(channels, alpha)

#         # Assert
#         self.assertEqual(actual, 32)

#     def test_when_scaling_rounds_to_a_fraction_then_the_result_is_rounded_to_the_nearest_integer(
#         self,
#     ):
#         # Arrange
#         channels, alpha = 10, 0.75

#         # Act
#         actual = width_multiplier(channels, alpha)

#         # Assert
#         self.assertEqual(actual, 8)

#     def test_when_scaling_would_round_to_0_then_the_result_is_clamped_to_1(self):
#         # Arrange
#         channels, alpha = 1, 0.1

#         # Act
#         actual = width_multiplier(channels, alpha)

#         # Assert
#         self.assertEqual(actual, 1)


# class TestMobileNetV1EncoderInit(unittest.TestCase):
#     def test_when_constructed_then_the_stem_is_a_plain_conv2d_not_depthwise_separable(
#         self,
#     ):
#         # Arrange & Act
#         encoder = MobileNetV1Encoder(in_channels=3, base_channels=8)

#         # Assert
#         self.assertIsInstance(encoder.stem[0], torch.nn.Conv2d)
#         self.assertNotIsInstance(encoder.stem[0], DepthwiseSeparableConv2d)

#     def test_when_constructed_then_every_stage_after_the_stem_uses_depthwise_separable_conv2d(
#         self,
#     ):
#         # Arrange & Act
#         encoder = MobileNetV1Encoder(in_channels=3, base_channels=8)

#         # Assert
#         for stage in (encoder.stage1, encoder.stage2, encoder.stage3, encoder.stage4):
#             self.assertIsInstance(stage[0], DepthwiseSeparableConv2d)

#     def test_when_constructed_then_each_stages_first_block_has_stride_2(self):
#         # Arrange & Act
#         encoder = MobileNetV1Encoder(in_channels=3, base_channels=8)

#         # Assert
#         for stage in (encoder.stage1, encoder.stage2, encoder.stage3, encoder.stage4):
#             self.assertEqual(stage[0].depthwise.stride, (2, 2))

#     def test_when_norm_is_none_then_no_normalization_layer_is_inserted(self):
#         # Arrange & Act
#         encoder = MobileNetV1Encoder(in_channels=3, base_channels=8, norm=None)

#         # Assert
#         self.assertFalse(
#             any(isinstance(layer, torch.nn.BatchNorm2d) for layer in encoder.stem)
#         )
#         self.assertFalse(
#             any(isinstance(layer, torch.nn.BatchNorm2d) for layer in encoder.stage1)
#         )

#     def test_when_norm_is_batch_norm_2d_then_the_stem_inserts_it_after_the_conv(self):
#         # Arrange & Act
#         encoder = MobileNetV1Encoder(
#             in_channels=3, base_channels=8, norm=torch.nn.BatchNorm2d
#         )

#         # Assert
#         self.assertIsInstance(encoder.stem[1], torch.nn.BatchNorm2d)

#     def test_when_norm_is_batch_norm_2d_then_each_stage_inserts_it_after_every_separable_block(
#         self,
#     ):
#         # Arrange & Act
#         encoder = MobileNetV1Encoder(
#             in_channels=3, base_channels=8, norm=torch.nn.BatchNorm2d
#         )

#         # Assert
#         for stage in (encoder.stage1, encoder.stage2, encoder.stage3, encoder.stage4):
#             norm_layers = [
#                 layer for layer in stage if isinstance(layer, torch.nn.BatchNorm2d)
#             ]
#             self.assertEqual(len(norm_layers), 2)


# class TestMobileNetV1EncoderForward(unittest.TestCase):
#     def test_when_called_then_returns_five_feature_maps_at_the_unets_own_channel_progression(
#         self,
#     ):
#         # Arrange
#         base_channels = 8
#         encoder = MobileNetV1Encoder(in_channels=3, base_channels=base_channels)
#         x = torch.randn(2, 3, 32, 32)

#         # Act
#         e1, e2, e3, e4, bottleneck = encoder(x)

#         # Assert
#         self.assertEqual(
#             [t.shape[1] for t in (e1, e2, e3, e4, bottleneck)],
#             [
#                 base_channels,
#                 2 * base_channels,
#                 4 * base_channels,
#                 8 * base_channels,
#                 16 * base_channels,
#             ],
#         )

#     def test_when_called_then_returns_five_feature_maps_at_the_unets_own_spatial_progression(
#         self,
#     ):
#         # Arrange
#         encoder = MobileNetV1Encoder(in_channels=3, base_channels=8)
#         x = torch.randn(2, 3, 32, 32)

#         # Act
#         e1, e2, e3, e4, bottleneck = encoder(x)

#         # Assert
#         self.assertEqual(
#             [t.shape[-1] for t in (e1, e2, e3, e4, bottleneck)], [32, 16, 8, 4, 2]
#         )


# class TestMobileNetV1EncoderParameters(unittest.TestCase):
#     def test_when_called_then_returns_every_parameter_from_every_named_sub_layer(self):
#         # Arrange
#         encoder = MobileNetV1Encoder(in_channels=3, base_channels=8)
#         expected = sum(len(list(layer.parameters())) for layer in encoder._layers())

#         # Act
#         actual = len(encoder.parameters())

#         # Assert
#         self.assertEqual(actual, expected)
#         self.assertGreater(actual, 0)


# class TestTrain(unittest.TestCase):
#     def test_when_called_after_eval_then_sets_every_sub_layer_to_training_mode(self):
#         # Arrange
#         encoder = MobileNetV1Encoder(in_channels=3, base_channels=8)
#         encoder.eval()

#         # Act
#         encoder.train()

#         # Assert
#         self.assertTrue(encoder.training)
#         self.assertTrue(all(layer.training for layer in encoder._layers()))

#     def test_when_called_then_returns_the_encoder_itself(self):
#         # Arrange
#         encoder = MobileNetV1Encoder(in_channels=3, base_channels=8)

#         # Act
#         actual = encoder.train()

#         # Assert
#         self.assertIs(actual, encoder)


# class TestEval(unittest.TestCase):
#     def test_when_called_then_sets_every_sub_layer_to_evaluation_mode(self):
#         # Arrange
#         encoder = MobileNetV1Encoder(in_channels=3, base_channels=8)

#         # Act
#         encoder.eval()

#         # Assert
#         self.assertFalse(encoder.training)
#         self.assertFalse(any(layer.training for layer in encoder._layers()))

#     def test_when_called_then_returns_the_encoder_itself(self):
#         # Arrange
#         encoder = MobileNetV1Encoder(in_channels=3, base_channels=8)

#         # Act
#         actual = encoder.eval()

#         # Assert
#         self.assertIs(actual, encoder)


# class TestTo(unittest.TestCase):
#     def test_when_called_with_cpu_then_every_parameter_stays_on_cpu(self):
#         # Arrange
#         encoder = MobileNetV1Encoder(in_channels=3, base_channels=8)
#         expected = torch.device("cpu")

#         # Act
#         encoder.to(expected)

#         # Assert
#         for param in encoder.parameters():
#             self.assertEqual(param.device, expected)

#     def test_when_called_then_returns_the_encoder_itself(self):
#         # Arrange
#         encoder = MobileNetV1Encoder(in_channels=3, base_channels=8)

#         # Act
#         actual = encoder.to(torch.device("cpu"))

#         # Assert
#         self.assertIs(actual, encoder)
