# import os
# import tempfile
# import unittest
#
# import torch
# from PIL import Image
#
# from dl_lib.style_transfer.image import (
#     IMAGENET_MEAN,
#     IMAGENET_STD,
#     _build_imagenet_stats,
#     convert_to_hwc_numpy,
#     denormalize_for_display,
#     load_image,
#     normalize_for_vgg,
#     resize_to_match,
# )
#
#
# class TestLoadImage(unittest.TestCase):
#     def setUp(self) -> None:
#         """Give each test a temporary directory for its fixture image."""
#         temporary_directory = tempfile.TemporaryDirectory()
#         self.addCleanup(temporary_directory.cleanup)
#         self.tmp_dir = temporary_directory.name
#
#     def test_when_called_then_the_tensor_is_float32(self) -> None:
#         # Given
#         path = os.path.join(self.tmp_dir, "fixture.jpg")
#         Image.new("RGB", (100, 50), color=(10, 20, 30)).save(path)
#         expected_dtype = torch.float32
#
#         # When
#         actual_dtype = load_image(path, size=64).dtype
#
#         # Then
#         self.assertEqual(actual_dtype, expected_dtype)
#
#     def test_when_called_then_the_minimum_value_is_at_least_zero(self) -> None:
#         # Given
#         path = os.path.join(self.tmp_dir, "fixture.jpg")
#         Image.new("RGB", (100, 50), color=(10, 20, 30)).save(path)
#         expected_lower_bound = 0.0
#
#         # When
#         actual_image = load_image(path, size=64)
#
#         # Then
#         self.assertGreaterEqual(float(actual_image.min()), expected_lower_bound)
#
#     def test_when_called_then_the_maximum_value_is_at_most_one(self) -> None:
#         # Given
#         path = os.path.join(self.tmp_dir, "fixture.jpg")
#         Image.new("RGB", (100, 50), color=(10, 20, 30)).save(path)
#         expected_upper_bound = 1.0
#
#         # When
#         actual_image = load_image(path, size=64)
#
#         # Then
#         self.assertLessEqual(float(actual_image.max()), expected_upper_bound)
#
#     def test_when_called_then_the_longest_side_becomes_size_keeping_the_aspect_ratio(
#         self,
#     ) -> None:
#         # Given
#         path = os.path.join(self.tmp_dir, "fixture.jpg")
#         Image.new("RGB", (200, 100), color=(10, 20, 30)).save(path)
#         size = 64
#         expected_shape = torch.Size([3, 32, 64])
#
#         # When
#         actual_shape = load_image(path, size=size).shape
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_the_image_is_very_thin_then_the_short_side_stays_at_least_one_pixel(
#         self,
#     ) -> None:
#         # Given
#         path = os.path.join(self.tmp_dir, "fixture.png")
#         Image.new("RGB", (1000, 2), color=(10, 20, 30)).save(path)
#         expected_shape = torch.Size([3, 1, 64])
#
#         # When
#         actual_shape = load_image(path, size=64).shape
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_the_image_is_grayscale_then_it_is_converted_to_three_channels(
#         self,
#     ) -> None:
#         # Given
#         path = os.path.join(self.tmp_dir, "fixture.png")
#         Image.new("L", (8, 8), color=128).save(path)
#         expected_shape = torch.Size([3, 8, 8])
#
#         # When
#         actual_shape = load_image(path, size=8).shape
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_the_image_has_an_alpha_channel_then_it_is_converted_to_three_channels(
#         self,
#     ) -> None:
#         # Given
#         path = os.path.join(self.tmp_dir, "fixture.png")
#         Image.new("RGBA", (8, 8), color=(10, 20, 30, 40)).save(path)
#         expected_shape = torch.Size([3, 8, 8])
#
#         # When
#         actual_shape = load_image(path, size=8).shape
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_the_image_is_saturated_red_then_the_channels_are_one_zero_zero(
#         self,
#     ) -> None:
#         # Given
#         path = os.path.join(self.tmp_dir, "fixture.png")
#         Image.new("RGB", (8, 8), color=(255, 0, 0)).save(path)
#         expected_pixel = torch.tensor([1.0, 0.0, 0.0])
#
#         # When
#         actual_pixel = load_image(path, size=8)[:, 0, 0]
#
#         # Then
#         self.assertTrue(torch.allclose(actual_pixel, expected_pixel))
#
#     def test_when_the_short_side_scales_to_a_fraction_above_half_then_it_is_rounded_up(
#         self,
#     ) -> None:
#         # Given: 37 * 64 / 100 = 23.68, which rounds to 24 (flooring would give 23)
#         path = os.path.join(self.tmp_dir, "fixture.png")
#         Image.new("RGB", (100, 37), color=(10, 20, 30)).save(path)
#         expected_shape = torch.Size([3, 24, 64])
#
#         # When
#         actual_shape = load_image(path, size=64).shape
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#
# class TestBuildImagenetStats(unittest.TestCase):
#     def test_when_called_then_the_mean_is_a_column_tensor(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         image = torch.rand(3, 4, 4)
#         expected_shape = torch.Size([3, 1, 1])
#
#         # When
#         actual_mean, _ = _build_imagenet_stats(image)
#
#         # Then
#         self.assertEqual(actual_mean.shape, expected_shape)
#
#     def test_when_called_then_the_std_is_a_column_tensor(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         image = torch.rand(3, 4, 4)
#         expected_shape = torch.Size([3, 1, 1])
#
#         # When
#         _, actual_std = _build_imagenet_stats(image)
#
#         # Then
#         self.assertEqual(actual_std.shape, expected_shape)
#
#     def test_when_called_then_the_mean_holds_the_imagenet_channel_means(self) -> None:
#         # Given
#         image = torch.zeros(3, 4, 4)
#         expected_mean = torch.tensor(IMAGENET_MEAN)
#
#         # When
#         actual_mean, _ = _build_imagenet_stats(image)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_mean.flatten(), expected_mean))
#
#     def test_when_called_then_the_std_holds_the_imagenet_channel_stds(self) -> None:
#         # Given
#         image = torch.zeros(3, 4, 4)
#         expected_std = torch.tensor(IMAGENET_STD)
#
#         # When
#         _, actual_std = _build_imagenet_stats(image)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_std.flatten(), expected_std))
#
#     def test_when_called_then_the_statistics_live_on_the_images_device(self) -> None:
#         # Given
#         image = torch.empty(3, 4, 4, device="meta")
#         expected_devices = [image.device, image.device]
#
#         # When
#         actual_mean, actual_std = _build_imagenet_stats(image)
#         actual_devices = [actual_mean.device, actual_std.device]
#
#         # Then
#         self.assertEqual(actual_devices, expected_devices)
#
#
# class TestNormalizeForVgg(unittest.TestCase):
#     def test_when_called_then_it_preserves_the_shape(self) -> None:
#         # Given
#         torch.manual_seed(0)
#         image = torch.rand(3, 16, 16)
#         expected_shape = image.shape
#
#         # When
#         actual_shape = normalize_for_vgg(image).shape
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_the_input_is_the_channel_mean_then_it_normalizes_to_zero(
#         self,
#     ) -> None:
#         # Given
#         image = torch.tensor(IMAGENET_MEAN).view(3, 1, 1).expand(3, 2, 2)
#         expected_normalized = torch.zeros(3, 2, 2)
#
#         # When
#         actual_normalized = normalize_for_vgg(image)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_normalized, expected_normalized))
#
#     def test_when_the_input_is_one_std_above_the_mean_then_it_normalizes_to_one(
#         self,
#     ) -> None:
#         # Given
#         mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
#         std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
#         image = (mean + std).expand(3, 2, 2)
#         expected_normalized = torch.ones(3, 2, 2)
#
#         # When
#         actual_normalized = normalize_for_vgg(image)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_normalized, expected_normalized))
#
#     def test_when_the_input_is_a_batch_then_each_image_is_normalized_like_a_solo_image(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         batch = torch.rand(2, 3, 4, 4)
#         expected_batch = torch.stack([normalize_for_vgg(image) for image in batch])
#
#         # When
#         actual_batch = normalize_for_vgg(batch)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_batch, expected_batch))
#
#
# class TestDenormalizeForDisplay(unittest.TestCase):
#     def test_when_round_tripped_through_normalize_then_it_recovers_the_original(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         image = torch.rand(3, 16, 16)
#         expected_image = image
#
#         # When
#         actual_recovered = denormalize_for_display(normalize_for_vgg(image))
#
#         # Then
#         self.assertTrue(torch.allclose(actual_recovered, expected_image, atol=1e-5))
#
#     def test_when_the_input_is_out_of_range_then_no_output_is_below_zero(self) -> None:
#         # Given
#         image = torch.tensor([-10.0, 10.0]).view(1, 1, 2).expand(3, 1, 2)
#         expected_minimum = 0.0
#
#         # When
#         actual_minimum = float(denormalize_for_display(image).min())
#
#         # Then
#         self.assertEqual(actual_minimum, expected_minimum)
#
#     def test_when_the_input_is_out_of_range_then_no_output_is_above_one(self) -> None:
#         # Given
#         image = torch.tensor([-10.0, 10.0]).view(1, 1, 2).expand(3, 1, 2)
#         expected_maximum = 1.0
#
#         # When
#         actual_maximum = float(denormalize_for_display(image).max())
#
#         # Then
#         self.assertEqual(actual_maximum, expected_maximum)
#
#     def test_when_the_input_is_far_below_range_then_the_pixel_is_exactly_zero(
#         self,
#     ) -> None:
#         # Given
#         image = torch.full((3, 1, 1), -10.0)
#         expected_pixel = torch.zeros(3)
#
#         # When
#         actual_pixel = denormalize_for_display(image)[:, 0, 0]
#
#         # Then
#         self.assertTrue(torch.equal(actual_pixel, expected_pixel))
#
#     def test_when_the_input_is_far_above_range_then_the_pixel_is_exactly_one(
#         self,
#     ) -> None:
#         # Given
#         image = torch.full((3, 1, 1), 10.0)
#         expected_pixel = torch.ones(3)
#
#         # When
#         actual_pixel = denormalize_for_display(image)[:, 0, 0]
#
#         # Then
#         self.assertTrue(torch.equal(actual_pixel, expected_pixel))
#
#     def test_when_the_input_is_zero_then_each_channel_equals_its_imagenet_mean(
#         self,
#     ) -> None:
#         # Given
#         image = torch.zeros(3, 2, 2)
#         expected_mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1).expand(3, 2, 2)
#
#         # When
#         actual_image = denormalize_for_display(image)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_image, expected_mean))
#
#
# class TestResizeToMatch(unittest.TestCase):
#     def test_when_called_then_the_result_has_the_reference_height_and_width(
#         self,
#     ) -> None:
#         # Given
#         torch.manual_seed(0)
#         image = torch.rand(3, 4, 4)
#         reference = torch.zeros(3, 7, 9)
#         expected_shape = torch.Size([3, 7, 9])
#
#         # When
#         actual_shape = resize_to_match(image, reference).shape
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_upsampling_a_sharp_edge_then_no_value_falls_below_zero(self) -> None:
#         # Given: bicubic resampling undershoots next to a 0 -> 1 step
#         image = torch.zeros(3, 4, 4)
#         image[:, :, 2:] = 1.0
#         reference = torch.zeros(3, 16, 16)
#         expected_minimum = 0.0
#
#         # When
#         actual_minimum = float(resize_to_match(image, reference).min())
#
#         # Then
#         self.assertEqual(actual_minimum, expected_minimum)
#
#     def test_when_upsampling_a_sharp_edge_then_no_value_rises_above_one(self) -> None:
#         # Given: bicubic resampling overshoots next to a 0 -> 1 step
#         image = torch.zeros(3, 4, 4)
#         image[:, :, 2:] = 1.0
#         reference = torch.zeros(3, 16, 16)
#         expected_maximum = 1.0
#
#         # When
#         actual_maximum = float(resize_to_match(image, reference).max())
#
#         # Then
#         self.assertEqual(actual_maximum, expected_maximum)
#
#     def test_when_the_image_is_constant_then_the_resized_image_keeps_its_value(
#         self,
#     ) -> None:
#         # Given
#         image = torch.full((3, 4, 4), 0.25)
#         reference = torch.zeros(3, 8, 6)
#         expected_image = torch.full((3, 8, 6), 0.25)
#
#         # When
#         actual_image = resize_to_match(image, reference)
#
#         # Then
#         self.assertTrue(torch.allclose(actual_image, expected_image, atol=1e-6))
#
#
# class TestConvertToHwcNumpy(unittest.TestCase):
#     def test_when_called_then_the_channels_move_to_the_last_axis(self) -> None:
#         # Given
#         image = torch.rand(3, 4, 5)
#         expected_shape = (4, 5, 3)
#
#         # When
#         actual_shape = convert_to_hwc_numpy(image).shape
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_called_then_each_pixel_keeps_its_channel_values(self) -> None:
#         # Given
#         image = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4) / 24
#         expected_pixel = [
#             image[0, 1, 2].item(),
#             image[1, 1, 2].item(),
#             image[2, 1, 2].item(),
#         ]
#
#         # When
#         actual_pixel = convert_to_hwc_numpy(image)[1, 2].tolist()
#
#         # Then
#         self.assertEqual(actual_pixel, expected_pixel)
#
#     def test_when_the_image_requires_grad_then_it_converts_without_error(self) -> None:
#         # Given
#         image = torch.rand(3, 4, 5, requires_grad=True)
#         expected_shape = (4, 5, 3)
#
#         # When
#         actual_shape = convert_to_hwc_numpy(image).shape
#
#         # Then
#         self.assertEqual(actual_shape, expected_shape)
#
#     def test_when_values_leave_the_unit_range_then_they_are_clamped(self) -> None:
#         # Given
#         image = torch.tensor([-0.5, 0.5, 1.5]).view(3, 1, 1).expand(3, 1, 1)
#         expected_pixel = [0.0, 0.5, 1.0]
#
#         # When
#         actual_pixel = convert_to_hwc_numpy(image)[0, 0].tolist()
#
#         # Then
#         self.assertEqual(actual_pixel, expected_pixel)
