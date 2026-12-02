# import unittest

# import torch

# from dl_lib.vision.conv import DepthwiseSeparableConv2d
# from dl_lib.vision.mobilenet import MobileNetV1Encoder
# from dl_lib.vision.unet import UNet, derive_parameter_count


# class TestInit(unittest.TestCase):
#     def test_when_initialized_then_each_encoder_stage_doubles_channels_from_base_channels(
#         self,
#     ):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2, base_channels=8)

#         # Act
#         channel_counts = [
#             model.enc1[0].out_channels,
#             model.enc2[0].out_channels,
#             model.enc3[0].out_channels,
#             model.enc4[0].out_channels,
#             model.bottleneck[0].out_channels,
#         ]

#         # Assert
#         self.assertEqual(channel_counts, [8, 16, 32, 64, 128])

#     def test_when_use_skips_is_true_then_decoder_stages_accept_concatenated_channel_counts(
#         self,
#     ):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2, base_channels=8, use_skips=True)

#         # Act
#         in_channels = [
#             model.dec4[0].in_channels,
#             model.dec3[0].in_channels,
#             model.dec2[0].in_channels,
#             model.dec1[0].in_channels,
#         ]

#         # Assert
#         self.assertEqual(in_channels, [128, 64, 32, 16])

#     def test_when_use_skips_is_false_then_decoder_stages_accept_only_the_upsampled_channel_count(
#         self,
#     ):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2, base_channels=8, use_skips=False)

#         # Act
#         in_channels = [
#             model.dec4[0].in_channels,
#             model.dec3[0].in_channels,
#             model.dec2[0].in_channels,
#             model.dec1[0].in_channels,
#         ]

#         # Assert
#         self.assertEqual(in_channels, [64, 32, 16, 8])

#     def test_when_use_skips_is_one_stage_then_only_that_decoder_stage_accepts_concatenated_channels(
#         self,
#     ):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2, base_channels=8, use_skips=(1,))

#         # Act
#         in_channels = [
#             model.dec4[0].in_channels,
#             model.dec3[0].in_channels,
#             model.dec2[0].in_channels,
#             model.dec1[0].in_channels,
#         ]

#         # Assert
#         self.assertEqual(in_channels, [64, 32, 16, 16])

#     def test_when_norm_is_none_then_no_normalization_layer_is_inserted(self):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2, base_channels=8, norm=None)

#         # Act
#         has_norm_layer = any(
#             isinstance(layer, (torch.nn.BatchNorm2d, torch.nn.GroupNorm))
#             for layer in model.enc1
#         )

#         # Assert
#         self.assertFalse(has_norm_layer)

#     def test_when_norm_is_batch_norm_2d_then_each_encoder_stage_inserts_it_after_every_conv(
#         self,
#     ):
#         # Arrange
#         model = UNet(
#             in_channels=3, num_classes=2, base_channels=8, norm=torch.nn.BatchNorm2d
#         )

#         # Act
#         norm_layers = [
#             layer for layer in model.enc1 if isinstance(layer, torch.nn.BatchNorm2d)
#         ]

#         # Assert
#         self.assertEqual(len(norm_layers), 2)

#     def test_when_separable_is_false_then_each_encoder_stage_uses_a_plain_conv2d(self):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2, base_channels=8, separable=False)

#         # Act
#         first_conv = model.enc1[0]

#         # Assert
#         self.assertIsInstance(first_conv, torch.nn.Conv2d)
#         self.assertNotIsInstance(first_conv, DepthwiseSeparableConv2d)

#     def test_when_separable_is_true_then_each_encoder_stage_uses_depthwise_separable_conv2d(
#         self,
#     ):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2, base_channels=8, separable=True)

#         # Act
#         first_conv = model.enc1[0]

#         # Assert
#         self.assertIsInstance(first_conv, DepthwiseSeparableConv2d)

#     def test_when_transposed_up_is_false_then_up_stages_are_bilinear_upsample_sequences(
#         self,
#     ):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2, base_channels=8, transposed_up=False)

#         # Act
#         up4 = model.up4

#         # Assert
#         self.assertIsInstance(up4, torch.nn.Sequential)
#         self.assertIsInstance(up4[0], torch.nn.Upsample)

#     def test_when_transposed_up_is_true_then_up_stages_are_a_single_conv_transpose_2d(
#         self,
#     ):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2, base_channels=8, transposed_up=True)

#         # Act
#         up4 = model.up4

#         # Assert
#         self.assertIsInstance(up4, torch.nn.ConvTranspose2d)
#         self.assertEqual(up4.kernel_size, (2, 2))
#         self.assertEqual(up4.stride, (2, 2))

#     def test_when_initialized_then_final_conv_is_a_1x1_convolution_to_num_classes(self):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=7, base_channels=8)

#         # Act
#         final_conv = model.final_conv

#         # Assert
#         self.assertEqual(final_conv.out_channels, 7)
#         self.assertEqual(final_conv.kernel_size, (1, 1))


# class TestEncoderParameter(unittest.TestCase):
#     def test_when_encoder_is_none_then_the_model_builds_its_own_plain_encoder_stages(
#         self,
#     ):
#         # Arrange & Act
#         model = UNet(in_channels=3, num_classes=2, base_channels=8)

#         # Assert
#         self.assertIsInstance(model.enc1, torch.nn.Sequential)

#     def test_when_encoder_is_given_then_the_model_does_not_build_its_own_plain_encoder_stages(
#         self,
#     ):
#         # Arrange & Act
#         model = UNet(
#             in_channels=3,
#             num_classes=2,
#             base_channels=8,
#             encoder=MobileNetV1Encoder(in_channels=3, base_channels=8),
#         )

#         # Assert
#         self.assertFalse(hasattr(model, "enc1"))

#     def test_when_encoder_is_given_then_forward_still_returns_per_pixel_logits_with_same_spatial_resolution(
#         self,
#     ):
#         # Arrange
#         model = UNet(
#             in_channels=3,
#             num_classes=5,
#             base_channels=8,
#             encoder=MobileNetV1Encoder(in_channels=3, base_channels=8),
#         )
#         input_batch = torch.randn(2, 3, 64, 64)
#         expected_shape = torch.Size([2, 5, 64, 64])

#         # Act
#         actual_shape = model(input_batch).shape

#         # Assert
#         self.assertEqual(actual_shape, expected_shape)

#     def test_when_encoder_is_given_then_its_parameters_are_included_in_the_models_own_parameters(
#         self,
#     ):
#         # Arrange
#         encoder = MobileNetV1Encoder(in_channels=3, base_channels=8)
#         model = UNet(in_channels=3, num_classes=2, base_channels=8, encoder=encoder)
#         expected_ids = {id(p) for p in encoder.parameters()}

#         # Act
#         actual_ids = {id(p) for p in model.parameters()}

#         # Assert
#         self.assertTrue(expected_ids.issubset(actual_ids))


# class TestForward(unittest.TestCase):
#     def test_when_the_model_is_initialized_with_in_channels_3_and_num_classes_5_then_forward_returns_per_pixel_logits_with_same_spatial_resolution(
#         self,
#     ):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=5)
#         input_batch = torch.randn(2, 3, 64, 64)
#         expected_shape = torch.Size([2, 5, 64, 64])

#         # Act
#         actual_shape = model(input_batch).shape

#         # Assert
#         self.assertEqual(actual_shape, expected_shape)

#     def test_when_use_skips_is_false_then_output_spatial_resolution_still_matches_the_input(
#         self,
#     ):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=5, use_skips=False)
#         input_batch = torch.randn(2, 3, 64, 64)
#         expected_shape = torch.Size([2, 5, 64, 64])

#         # Act
#         actual_shape = model(input_batch).shape

#         # Assert
#         self.assertEqual(actual_shape, expected_shape)

#     def test_when_use_skips_is_one_stage_then_output_spatial_resolution_still_matches_the_input(
#         self,
#     ):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=5, use_skips=(1,))
#         input_batch = torch.randn(2, 3, 64, 64)
#         expected_shape = torch.Size([2, 5, 64, 64])

#         # Act
#         actual_shape = model(input_batch).shape

#         # Assert
#         self.assertEqual(actual_shape, expected_shape)

#     def test_when_padding_is_0_then_the_papers_own_572_input_shrinks_to_388(self):
#         # Arrange
#         model = UNet(in_channels=1, num_classes=2, base_channels=64, padding=0)
#         input_batch = torch.randn(1, 1, 572, 572)
#         expected_shape = torch.Size([1, 2, 388, 388])

#         # Act
#         actual_shape = model(input_batch).shape

#         # Assert
#         self.assertEqual(actual_shape, expected_shape)

#     def test_when_separable_is_true_then_output_spatial_resolution_still_matches_the_input(
#         self,
#     ):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=5, separable=True)
#         input_batch = torch.randn(2, 3, 64, 64)
#         expected_shape = torch.Size([2, 5, 64, 64])

#         # Act
#         actual_shape = model(input_batch).shape

#         # Assert
#         self.assertEqual(actual_shape, expected_shape)

#     def test_when_transposed_up_is_true_then_output_spatial_resolution_still_matches_the_input(
#         self,
#     ):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=5, transposed_up=True)
#         input_batch = torch.randn(2, 3, 64, 64)
#         expected_shape = torch.Size([2, 5, 64, 64])

#         # Act
#         actual_shape = model(input_batch).shape

#         # Assert
#         self.assertEqual(actual_shape, expected_shape)

#     def test_when_padding_is_0_and_transposed_up_is_true_then_the_papers_own_572_input_shrinks_to_388(
#         self,
#     ):
#         # Arrange
#         model = UNet(
#             in_channels=1,
#             num_classes=2,
#             base_channels=64,
#             padding=0,
#             transposed_up=True,
#         )
#         input_batch = torch.randn(1, 1, 572, 572)
#         expected_shape = torch.Size([1, 2, 388, 388])

#         # Act
#         actual_shape = model(input_batch).shape

#         # Assert
#         self.assertEqual(actual_shape, expected_shape)

#     def test_when_called_then_output_is_finite(self):
#         # Arrange
#         torch.manual_seed(0)
#         model = UNet(in_channels=3, num_classes=5)
#         input_batch = torch.randn(2, 3, 64, 64)

#         # Act
#         actual_output = model(input_batch)

#         # Assert
#         self.assertFalse(torch.isnan(actual_output).any())
#         self.assertTrue(torch.isfinite(actual_output).all())

#     def test_when_backward_is_called_then_every_parameter_gets_a_finite_gradient(self):
#         # Arrange
#         torch.manual_seed(0)
#         model = UNet(in_channels=3, num_classes=2)
#         x = torch.randn(2, 3, 32, 32)
#         y = torch.randint(0, 2, (2, 32, 32))
#         loss_fn = torch.nn.CrossEntropyLoss()

#         # Act
#         loss = loss_fn(model(x), y)
#         loss.backward()

#         # Assert
#         total_grad_magnitude = 0.0
#         for param in model.parameters():
#             self.assertIsNotNone(param.grad)
#             self.assertFalse(torch.isnan(param.grad).any())
#             total_grad_magnitude += param.grad.abs().sum().item()
#         self.assertGreater(total_grad_magnitude, 0.0)

#     def test_when_trained_for_a_few_steps_then_loss_decreases(self):
#         # Arrange
#         torch.manual_seed(0)
#         model = UNet(in_channels=3, num_classes=2)
#         x = torch.randn(4, 3, 32, 32)
#         y = torch.randint(0, 2, (4, 32, 32))
#         loss_fn = torch.nn.CrossEntropyLoss()
#         optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

#         initial_loss = loss_fn(model(x), y).item()

#         # Act
#         for _ in range(20):
#             optimizer.zero_grad()
#             loss = loss_fn(model(x), y)
#             loss.backward()
#             optimizer.step()
#         final_loss = loss_fn(model(x), y).item()

#         # Assert
#         self.assertFalse(torch.isnan(torch.tensor(final_loss)))
#         self.assertLess(final_loss, initial_loss)


# class TestParameters(unittest.TestCase):
#     def test_when_called_then_returns_every_parameter_from_every_named_sub_layer(self):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2)
#         expected = sum(len(list(layer.parameters())) for layer in model._layers())

#         # Act
#         actual = len(model.parameters())

#         # Assert
#         self.assertEqual(actual, expected)
#         self.assertGreater(actual, 0)

#     def test_when_separable_is_true_then_the_model_has_fewer_parameters_than_the_standard_version(
#         self,
#     ):
#         # Arrange
#         standard_model = UNet(
#             in_channels=3, num_classes=2, base_channels=8, separable=False
#         )
#         separable_model = UNet(
#             in_channels=3, num_classes=2, base_channels=8, separable=True
#         )

#         # Act
#         standard_count = sum(p.numel() for p in standard_model.parameters())
#         separable_count = sum(p.numel() for p in separable_model.parameters())

#         # Assert
#         self.assertLess(separable_count, standard_count)

#     def test_when_transposed_up_is_true_at_the_papers_own_width_then_parameter_count_matches_the_papers_own_count_within_a_tenth_of_a_percent(
#         self,
#     ):
#         # Arrange
#         model = UNet(
#             in_channels=1,
#             num_classes=2,
#             base_channels=64,
#             transposed_up=True,
#         )
#         paper_parameter_count = 31_030_000

#         # Act
#         actual = sum(p.numel() for p in model.parameters())

#         # Assert
#         self.assertAlmostEqual(actual / paper_parameter_count, 1.0, places=3)

#     def test_when_transposed_up_is_true_then_up_stage_has_fewer_parameters_than_the_bilinear_default(
#         self,
#     ):
#         # Arrange
#         bilinear_model = UNet(
#             in_channels=1, num_classes=2, base_channels=64, transposed_up=False
#         )
#         transposed_model = UNet(
#             in_channels=1, num_classes=2, base_channels=64, transposed_up=True
#         )

#         # Act
#         bilinear_count = sum(p.numel() for p in bilinear_model.parameters())
#         transposed_count = sum(p.numel() for p in transposed_model.parameters())

#         # Assert
#         self.assertLess(transposed_count, bilinear_count)


# class TestTrain(unittest.TestCase):
#     def test_when_called_after_eval_then_sets_every_sub_layer_to_training_mode(self):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2)
#         model.eval()

#         # Act
#         model.train()

#         # Assert
#         self.assertTrue(model.training)
#         self.assertTrue(all(layer.training for layer in model._layers()))

#     def test_when_called_then_returns_the_model_itself(self):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2)

#         # Act
#         actual = model.train()

#         # Assert
#         self.assertIs(actual, model)


# class TestEval(unittest.TestCase):
#     def test_when_called_then_sets_every_sub_layer_to_evaluation_mode(self):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2)

#         # Act
#         model.eval()

#         # Assert
#         self.assertFalse(model.training)
#         self.assertFalse(any(layer.training for layer in model._layers()))

#     def test_when_called_then_returns_the_model_itself(self):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2)

#         # Act
#         actual = model.eval()

#         # Assert
#         self.assertIs(actual, model)


# class TestTo(unittest.TestCase):
#     def test_when_called_with_cpu_then_every_parameter_stays_on_cpu(self):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2)
#         expected = torch.device("cpu")

#         # Act
#         model.to(expected)

#         # Assert
#         for param in model.parameters():
#             self.assertEqual(param.device, expected)

#     def test_when_called_then_returns_the_model_itself(self):
#         # Arrange
#         model = UNet(in_channels=3, num_classes=2)

#         # Act
#         actual = model.to(torch.device("cpu"))

#         # Assert
#         self.assertIs(actual, model)


# class TestDeriveParameterCount(unittest.TestCase):
#     def test_when_given_base_channels_one_then_matches_the_hand_derived_closed_form_sum(
#         self,
#     ):
#         # Arrange
#         base_channels, in_channels, num_classes = 1, 1, 1
#         expected = 7692

#         # Act
#         actual = derive_parameter_count(base_channels, in_channels, num_classes)

#         # Assert
#         self.assertEqual(actual, expected)

#     def test_when_given_a_transposed_up_model_then_matches_its_measured_parameter_count(
#         self,
#     ):
#         # Arrange
#         base_channels, in_channels, num_classes = 4, 3, 2
#         model = UNet(
#             in_channels=in_channels,
#             num_classes=num_classes,
#             base_channels=base_channels,
#             padding=0,
#             transposed_up=True,
#         )
#         expected = sum(param.numel() for param in model.parameters())

#         # Act
#         actual = derive_parameter_count(base_channels, in_channels, num_classes)

#         # Assert
#         self.assertEqual(actual, expected)
