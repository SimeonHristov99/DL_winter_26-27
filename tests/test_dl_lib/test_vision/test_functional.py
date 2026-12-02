# import unittest
#
# import torch
#
# from dl_lib.vision.functional import load_fashion_mnist_loaders
# from dl_lib.vision.functional import (
#     compute_boundary_weight_map,
#     compute_receptive_field,
#     compute_transposed_conv2d,
#     compute_unet_paper_boundary_weight_map,
#     load_oxford_pet_segmentation,
#     make_overlay,
#     pixel_shuffle_upsample,
#     upsample_bilinear_conv,
#     upsample_nearest_conv,
#     weighted_cross_entropy_2d,
# )

#
#
# class TestLoadFashionMnistLoaders(unittest.TestCase):
#     def test_when_called_then_returns_ten_class_names(self):
#         # Arrange
#         expected_num_classes = 10
#
#         # Act
#         _, _, class_names = load_fashion_mnist_loaders(batch_size=4)
#
#         # Assert
#         self.assertEqual(len(class_names), expected_num_classes)
#
#     def test_when_called_then_a_train_batch_is_64x64x1(self):
#         # Arrange
#         batch_size = 4
#         expected = torch.Size([batch_size, 1, 64, 64])
#         train_loader, _, _ = load_fashion_mnist_loaders(batch_size=batch_size)
#
#         # Act
#         images, _ = next(iter(train_loader))
#
#         # Assert
#         self.assertEqual(images.shape, expected)
#
#     def test_when_called_then_a_test_batch_is_64x64x1(self):
#         # Arrange
#         batch_size = 4
#         expected = torch.Size([batch_size, 1, 64, 64])
#         _, test_loader, _ = load_fashion_mnist_loaders(batch_size=batch_size)
#
#         # Act
#         images, _ = next(iter(test_loader))
#
#         # Assert
#         self.assertEqual(images.shape, expected)
#
#     def test_when_called_then_train_and_test_are_the_standard_fashion_mnist_splits(self):
#         # Arrange
#         expected_train_size = 60000
#         expected_test_size = 10000
#
#         # Act
#         train_loader, test_loader, _ = load_fashion_mnist_loaders(batch_size=4)
#
#         # Assert
#         self.assertEqual(len(train_loader.dataset), expected_train_size)
#         self.assertEqual(len(test_loader.dataset), expected_test_size)
#
#     def test_when_called_then_class_names_match_the_datasets_label_order(self):
#         # Arrange
#         train_loader, _, class_names = load_fashion_mnist_loaders(batch_size=4)
#
#         # Act
#         expected = train_loader.dataset.classes
#
#         # Assert
#         self.assertEqual(class_names, expected)
#
#     def test_when_called_then_a_loaded_image_still_has_contrast(self):
#         # Arrange
#         min_std = 0.05
#         train_loader, _, _ = load_fashion_mnist_loaders(batch_size=4)
#
#         # Act
#         images, _ = next(iter(train_loader))
#         stds = images.std(dim=(1, 2, 3))
#
#         # Assert
#         self.assertTrue((stds > min_std).all())
#
#     def test_when_called_then_different_samples_in_a_batch_are_not_identical(self):
#         # Arrange
#         train_loader, _, _ = load_fashion_mnist_loaders(batch_size=4)
#
#         # Act
#         images, _ = next(iter(train_loader))
#
#         # Assert
#         self.assertFalse(torch.equal(images[0], images[1]))


import unittest

import torch

from dl_lib.vision.functional import load_cifar10_loaders


class TestLoadCifar10Loaders(unittest.TestCase):
    def test_when_called_then_returns_ten_class_names(self):
        # Arrange
        expected_num_classes = 10

        # Act
        _, _, _, class_names = load_cifar10_loaders(batch_size=4)

        # Assert
        self.assertEqual(len(class_names), expected_num_classes)

    def test_when_called_then_a_train_batch_is_64x64x3(self):
        # Arrange
        batch_size = 4
        expected = torch.Size([batch_size, 3, 64, 64])
        train_loader, _, _, _ = load_cifar10_loaders(batch_size=batch_size)

        # Act
        images, _ = next(iter(train_loader))

        # Assert
        self.assertEqual(images.shape, expected)

    def test_when_called_then_a_val_batch_is_64x64x3(self):
        # Arrange
        batch_size = 4
        expected = torch.Size([batch_size, 3, 64, 64])
        _, val_loader, _, _ = load_cifar10_loaders(batch_size=batch_size)

        # Act
        images, _ = next(iter(val_loader))

        # Assert
        self.assertEqual(images.shape, expected)

    def test_when_called_then_a_test_batch_is_64x64x3(self):
        # Arrange
        batch_size = 4
        expected = torch.Size([batch_size, 3, 64, 64])
        _, _, test_loader, _ = load_cifar10_loaders(batch_size=batch_size)

        # Act
        images, _ = next(iter(test_loader))

        # Assert
        self.assertEqual(images.shape, expected)

    def test_when_called_then_train_is_the_standard_cifar10_train_split(self):
        # Arrange
        expected_train_size = 50000

        # Act
        train_loader, _, _, _ = load_cifar10_loaders(batch_size=4)

        # Assert
        self.assertEqual(len(train_loader.dataset), expected_train_size)

    def test_when_called_then_val_and_test_evenly_split_the_official_test_data(self):
        # Arrange
        expected_val_size = 5000
        expected_test_size = 5000

        # Act
        _, val_loader, test_loader, _ = load_cifar10_loaders(batch_size=4)

        # Assert
        self.assertEqual(len(val_loader.dataset), expected_val_size)
        self.assertEqual(len(test_loader.dataset), expected_test_size)

    def test_when_called_then_val_and_test_are_disjoint(self):
        # Arrange
        _, val_loader, test_loader, _ = load_cifar10_loaders(batch_size=4)

        # Act
        val_indices = set(val_loader.dataset.indices)
        test_indices = set(test_loader.dataset.indices)

        # Assert
        self.assertEqual(len(val_indices & test_indices), 0)

    def test_when_called_then_class_names_match_the_datasets_label_order(self):
        # Arrange
        train_loader, _, _, class_names = load_cifar10_loaders(batch_size=4)

        # Act
        expected = train_loader.dataset.classes

        # Assert
        self.assertEqual(class_names, expected)

    def test_when_called_then_a_loaded_image_still_has_contrast(self):
        # Arrange
        min_std = 0.05
        train_loader, _, _, _ = load_cifar10_loaders(batch_size=4)

        # Act
        images, _ = next(iter(train_loader))
        stds = images.std(dim=(1, 2, 3))

        # Assert
        self.assertTrue((stds > min_std).all())

    def test_when_called_then_different_samples_in_a_batch_are_not_identical(self):
        # Arrange
        train_loader, _, _, _ = load_cifar10_loaders(batch_size=4)

        # Act
        images, _ = next(iter(train_loader))

        # Assert
        self.assertFalse(torch.equal(images[0], images[1]))


# SOLUTION SET-ASIDE
#
# import unittest
#
# import torch
#
# from dl_lib.vision.functional import load_clouds_loaders
#
#
# class TestLoadCloudsLoaders(unittest.TestCase):
#     def test_when_called_then_returns_seven_class_names(self):
#         # Arrange
#         expected_num_classes = 7
#
#         # Act
#         _, _, _, class_names = load_clouds_loaders(batch_size=4)
#
#         # Assert
#         self.assertEqual(len(class_names), expected_num_classes)
#
#     def test_when_called_then_a_train_batch_is_64x64x3(self):
#         # Arrange
#         batch_size = 4
#         expected = torch.Size([batch_size, 3, 64, 64])
#         train_loader, _, _, _ = load_clouds_loaders(batch_size=batch_size)
#
#         # Act
#         images, _ = next(iter(train_loader))
#
#         # Assert
#         self.assertEqual(images.shape, expected)
#
#     def test_when_called_then_a_val_batch_is_64x64x3(self):
#         # Arrange
#         batch_size = 4
#         expected = torch.Size([batch_size, 3, 64, 64])
#         _, val_loader, _, _ = load_clouds_loaders(batch_size=batch_size)
#
#         # Act
#         images, _ = next(iter(val_loader))
#
#         # Assert
#         self.assertEqual(images.shape, expected)
#
#     def test_when_called_then_a_test_batch_is_64x64x3(self):
#         # Arrange
#         batch_size = 4
#         expected = torch.Size([batch_size, 3, 64, 64])
#         _, _, test_loader, _ = load_clouds_loaders(batch_size=batch_size)
#
#         # Act
#         images, _ = next(iter(test_loader))
#
#         # Assert
#         self.assertEqual(images.shape, expected)
#
#     def test_when_called_then_train_is_the_standard_clouds_train_split(self):
#         # Arrange
#         expected_train_size = 474
#
#         # Act
#         train_loader, _, _, _ = load_clouds_loaders(batch_size=4)
#
#         # Assert
#         self.assertEqual(len(train_loader.dataset), expected_train_size)
#
#     def test_when_called_then_val_and_test_evenly_split_the_official_test_data(self):
#         # Arrange
#         expected_val_size = 243
#         expected_test_size = 243
#
#         # Act
#         _, val_loader, test_loader, _ = load_clouds_loaders(batch_size=4)
#
#         # Assert
#         self.assertEqual(len(val_loader.dataset), expected_val_size)
#         self.assertEqual(len(test_loader.dataset), expected_test_size)
#
#     def test_when_called_then_val_and_test_are_disjoint(self):
#         # Arrange
#         _, val_loader, test_loader, _ = load_clouds_loaders(batch_size=4)
#
#         # Act
#         val_indices = set(val_loader.dataset.indices)
#         test_indices = set(test_loader.dataset.indices)
#
#         # Assert
#         self.assertEqual(len(val_indices & test_indices), 0)
#
#     def test_when_called_then_class_names_match_the_datasets_label_order(self):
#         # Arrange
#         train_loader, _, _, class_names = load_clouds_loaders(batch_size=4)
#
#         # Act
#         expected = train_loader.dataset.classes
#
#         # Assert
#         self.assertEqual(class_names, expected)
#
#     def test_when_called_then_a_loaded_image_still_has_contrast(self):
#         # Arrange
#         min_std = 0.05
#         train_loader, _, _, _ = load_clouds_loaders(batch_size=4)
#
#         # Act
#         images, _ = next(iter(train_loader))
#         stds = images.std(dim=(1, 2, 3))
#
#         # Assert
#         self.assertTrue((stds > min_std).all())
#
#     def test_when_called_then_different_samples_in_a_batch_are_not_identical(self):
#         # Arrange
#         train_loader, _, _, _ = load_clouds_loaders(batch_size=4)
#
#         # Act
#         images, _ = next(iter(train_loader))
#
#         # Assert
#         self.assertFalse(torch.equal(images[0], images[1]))


# class TestLoadOxfordPetSegmentation(unittest.TestCase):
#     def test_when_called_then_images_are_floats_in_0_1_shaped_3x128x128(self):
#         # Arrange
#         num_images = 2

#         # Act
#         images, _ = load_oxford_pet_segmentation(split="train", num_images=num_images)

#         # Assert
#         self.assertEqual(tuple(images.shape), (num_images, 3, 128, 128))
#         self.assertEqual(images.dtype, torch.float32)
#         self.assertGreaterEqual(images.min().item(), 0.0)
#         self.assertLessEqual(images.max().item(), 1.0)

#     def test_when_called_then_masks_are_long_class_indices_shaped_128x128(self):
#         # Arrange
#         num_images = 2

#         # Act
#         _, masks = load_oxford_pet_segmentation(split="train", num_images=num_images)

#         # Assert
#         self.assertEqual(tuple(masks.shape), (num_images, 128, 128))
#         self.assertEqual(masks.dtype, torch.int64)
#         self.assertTrue(set(masks.unique().tolist()).issubset({0, 1, 2}))

#     def test_when_num_images_is_given_then_only_that_many_pairs_are_loaded(self):
#         # Arrange
#         num_images = 3

#         # Act
#         images, masks = load_oxford_pet_segmentation(
#             split="train", num_images=num_images
#         )

#         # Assert
#         self.assertEqual(images.shape[0], num_images)
#         self.assertEqual(masks.shape[0], num_images)

#     def test_when_split_is_val_then_reads_from_the_val_directory(self):
#         # Arrange
#         num_images = 2

#         # Act
#         images, masks = load_oxford_pet_segmentation(split="val", num_images=num_images)

#         # Assert
#         self.assertEqual(images.shape[0], num_images)
#         self.assertEqual(masks.shape[0], num_images)

#     def test_when_num_images_is_not_given_then_the_whole_split_is_loaded(self):
#         # Arrange & Act
#         images, masks = load_oxford_pet_segmentation(split="val")

#         # Assert
#         self.assertEqual(images.shape[0], 300)
#         self.assertEqual(masks.shape[0], 300)

#     def test_when_offset_is_given_then_skips_that_many_sorted_files_first(self):
#         # Arrange
#         num_images = 2

#         # Act
#         without_offset, _ = load_oxford_pet_segmentation(
#             split="val", num_images=num_images + 2
#         )
#         with_offset, _ = load_oxford_pet_segmentation(
#             split="val", num_images=num_images, offset=num_images
#         )

#         # Assert
#         self.assertTrue(torch.equal(with_offset, without_offset[num_images:]))


# class TestMakeOverlay(unittest.TestCase):
#     def test_when_alpha_is_zero_then_returns_image_unchanged(self):
#         # Arrange
#         image = torch.rand(3, 4, 4)
#         mask = torch.randint(0, 3, (4, 4))
#         alpha = 0.0

#         # Act
#         actual = make_overlay(image, mask, alpha=alpha)

#         # Assert
#         self.assertTrue(torch.equal(actual, image))

#     def test_when_alpha_is_one_then_returns_flat_class_color_map(self):
#         # Arrange
#         image = torch.rand(3, 4, 4)
#         mask = torch.zeros(4, 4, dtype=torch.long)
#         alpha = 1.0
#         expected_color = torch.tensor([0.9, 0.2, 0.2]).view(3, 1, 1).expand(3, 4, 4)

#         # Act
#         actual = make_overlay(image, mask, alpha=alpha)

#         # Assert
#         self.assertTrue(torch.allclose(actual, expected_color))

#     def test_when_called_then_output_shape_matches_image(self):
#         # Arrange
#         image = torch.rand(3, 4, 4)
#         mask = torch.randint(0, 3, (4, 4))

#         # Act
#         actual = make_overlay(image, mask)

#         # Assert
#         self.assertEqual(tuple(actual.shape), tuple(image.shape))

#     def test_when_default_alpha_then_blends_image_and_flat_color_map_evenly(self):
#         # Arrange
#         image = torch.rand(3, 4, 4)
#         mask = torch.zeros(4, 4, dtype=torch.long)
#         color = torch.tensor([0.9, 0.2, 0.2]).view(3, 1, 1).expand(3, 4, 4)
#         expected = 0.5 * image + 0.5 * color

#         # Act
#         actual = make_overlay(image, mask)

#         # Assert
#         self.assertTrue(torch.allclose(actual, expected))


# class TestComputeReceptiveField(unittest.TestCase):
#     def test_when_called_with_no_layers_then_returns_one(self):
#         # Arrange
#         expected = 1

#         # Act
#         actual = compute_receptive_field([])

#         # Assert
#         self.assertEqual(actual, expected)

#     def test_when_called_with_one_3x3_stride_1_layer_then_returns_three(self):
#         # Arrange
#         expected = 3

#         # Act
#         actual = compute_receptive_field([(3, 1)])

#         # Assert
#         self.assertEqual(actual, expected)

#     def test_when_called_with_two_stacked_3x3_stride_1_layers_then_matches_one_5x5_layer(
#         self,
#     ):
#         # Arrange
#         expected = compute_receptive_field([(5, 1)])

#         # Act
#         actual = compute_receptive_field([(3, 1), (3, 1)])

#         # Assert
#         self.assertEqual(actual, expected)

#     def test_when_called_with_three_stacked_3x3_stride_1_layers_then_matches_one_7x7_layer(
#         self,
#     ):
#         # Arrange
#         expected = compute_receptive_field([(7, 1)])

#         # Act
#         actual = compute_receptive_field([(3, 1), (3, 1), (3, 1)])

#         # Assert
#         self.assertEqual(actual, expected)

#     def test_when_called_with_a_stride_2_layer_then_a_later_layer_jumps_further(self):
#         # Arrange
#         expected_with_leading_stride_2 = 1 + (3 - 1) * 1 + (3 - 1) * 2
#         expected_with_trailing_stride_2 = 1 + (3 - 1) * 1 + (3 - 1) * 1

#         # Act
#         actual_with_leading_stride_2 = compute_receptive_field([(3, 2), (3, 1)])
#         actual_with_trailing_stride_2 = compute_receptive_field([(3, 1), (3, 2)])

#         # Assert
#         self.assertEqual(actual_with_leading_stride_2, expected_with_leading_stride_2)
#         self.assertEqual(actual_with_trailing_stride_2, expected_with_trailing_stride_2)


# # SOLUTION SET-ASIDE
# #
# # from dl_lib.vision.functional import format_model_report
# #
# #
# # class TestFormatModelReport(unittest.TestCase):
# #     def test_when_called_then_baseline_row_shows_the_word_baseline(self):
# #         # Arrange
# #         rows = [
# #             {"name": "baseline", "f1": 0.1, "comment": "most common class"},
# #             {"name": "vgg", "f1": 0.8, "comment": "trained for 3 epochs"},
# #         ]
# #
# #         # Act
# #         actual = format_model_report(rows, baseline_name="baseline", metric_key="f1")
# #
# #         # Assert
# #         self.assertIn("baseline", actual.splitlines()[1])
# #
# #     def test_when_called_then_non_baseline_row_shows_the_signed_percentage_change(self):
# #         # Arrange
# #         rows = [
# #             {"name": "baseline", "f1": 0.2},
# #             {"name": "vgg", "f1": 0.4},
# #         ]
# #         expected_change = "+100.0%"
# #
# #         # Act
# #         actual = format_model_report(rows, baseline_name="baseline", metric_key="f1")
# #
# #         # Assert
# #         self.assertIn(expected_change, actual)
# #
# #     def test_when_baseline_metric_is_zero_then_change_is_not_applicable(self):
# #         # Arrange
# #         rows = [
# #             {"name": "baseline", "f1": 0.0},
# #             {"name": "vgg", "f1": 0.4},
# #         ]
# #         expected_change = "n/a"
# #
# #         # Act
# #         actual = format_model_report(rows, baseline_name="baseline", metric_key="f1")
# #
# #         # Assert
# #         self.assertIn(expected_change, actual)
# #
# #     def test_when_higher_is_better_then_best_model_is_the_one_with_the_highest_metric(
# #         self,
# #     ):
# #         # Arrange
# #         rows = [
# #             {"name": "baseline", "f1": 0.2},
# #             {"name": "vgg", "f1": 0.4},
# #             {"name": "resnet20", "f1": 0.6},
# #         ]
# #         expected = "Best model: resnet20 (f1=0.6000)."
# #
# #         # Act
# #         actual = format_model_report(rows, baseline_name="baseline", metric_key="f1")
# #
# #         # Assert
# #         self.assertIn(expected, actual)
# #
# #     def test_when_higher_is_better_is_false_then_best_model_is_the_one_with_the_lowest_metric(
# #         self,
# #     ):
# #         # Arrange
# #         rows = [
# #             {"name": "baseline", "loss": 2.0},
# #             {"name": "vgg", "loss": 1.2},
# #             {"name": "resnet20", "loss": 0.8},
# #         ]
# #         expected = "Best model: resnet20 (loss=0.8000)."
# #
# #         # Act
# #         actual = format_model_report(
# #             rows, baseline_name="baseline", metric_key="loss", higher_is_better=False
# #         )
# #
# #         # Assert
# #         self.assertIn(expected, actual)
# #
# #     def test_when_called_then_rows_appear_in_the_order_they_were_given(self):
# #         # Arrange
# #         rows = [
# #             {"name": "resnet56", "f1": 0.5},
# #             {"name": "baseline", "f1": 0.1},
# #             {"name": "vgg", "f1": 0.3},
# #         ]
# #
# #         # Act
# #         actual = format_model_report(rows, baseline_name="baseline", metric_key="f1")
# #         body_lines = [
# #             line for line in actual.splitlines() if line and "Best model" not in line
# #         ][1:]
# #
# #         # Assert
# #         self.assertTrue(body_lines[0].startswith("resnet56"))
# #         self.assertTrue(body_lines[1].startswith("baseline"))
# #         self.assertTrue(body_lines[2].startswith("vgg"))


# class TestComputeTransposedConv2d(unittest.TestCase):
#     def test_when_given_3d_unbatched_input_and_weight_tensors_then_returns_values_matching_torch_implementation(
#         self,
#     ) -> None:
#         # Given: A 3D unbatched input and weight tensor
#         x = torch.randn(1, 2, 2)
#         weight = torch.randn(1, 1, 2, 2)
#         expected_shape = torch.Size([1, 3, 3])
#         expected_values = torch.nn.functional.conv_transpose2d(
#             x.unsqueeze(0), weight
#         ).squeeze(0)

#         # When: We call compute_transposed_conv2d
#         actual_values = compute_transposed_conv2d(x, weight)

#         # Then: It returns the correct shape and values match the torch implementation
#         self.assertEqual(actual_values.shape, expected_shape)
#         self.assertTrue(torch.allclose(actual_values, expected_values))

#     def test_when_stride_2_padding_0_then_output_shape_matches_formula(self) -> None:
#         # Given: Stride 2, padding 0, kernel_size 2
#         # Formula: (in - 1) * stride - 2 * padding + kernel_size + output_padding
#         # (2 - 1) * 2 - 0 + 2 + 0 = 4
#         x = torch.randn(2, 1, 2, 2)
#         weight = torch.randn(1, 1, 2, 2)

#         # When: We call compute_transposed_conv2d with stride=2
#         actual = compute_transposed_conv2d(
#             x, weight, stride=2, padding=0, output_padding=0
#         )

#         # Then: Output shape matches the formula
#         self.assertEqual(actual.shape, torch.Size([2, 1, 4, 4]))

#     def test_when_stride_2_padding_1_then_output_shape_matches_formula(self) -> None:
#         # Given: Stride 2, padding 1, kernel_size 2
#         # Formula: (in - 1) * stride - 2 * padding + kernel_size + output_padding
#         # (2 - 1) * 2 - 2 * 1 + 2 + 0 = 2
#         x = torch.randn(2, 1, 2, 2)
#         weight = torch.randn(1, 1, 2, 2)

#         # When: We call compute_transposed_conv2d with stride=2, padding=1
#         actual = compute_transposed_conv2d(
#             x, weight, stride=2, padding=1, output_padding=0
#         )

#         # Then: Output shape matches the formula
#         self.assertEqual(actual.shape, torch.Size([2, 1, 2, 2]))

#     def test_when_stride_2_padding_1_output_padding_1_then_output_shape_matches_formula(
#         self,
#     ) -> None:
#         # Given: Stride 2, padding 1, output_padding 1
#         # Formula: (in - 1) * stride - 2 * padding + kernel_size + output_padding
#         # (2 - 1) * 2 - 2 * 1 + 2 + 1 = 3
#         x = torch.randn(2, 1, 2, 2)
#         weight = torch.randn(1, 1, 2, 2)

#         # When: We call compute_transposed_conv2d with stride=2, padding=1, output_padding=1
#         actual = compute_transposed_conv2d(
#             x, weight, stride=2, padding=1, output_padding=1
#         )

#         # Then: Output shape matches the formula
#         self.assertEqual(actual.shape, torch.Size([2, 1, 3, 3]))

#     def test_when_numeric_values_with_stride_1_padding_0_then_matches_torch_implementation(
#         self,
#     ) -> None:
#         # Given: Default stride and padding
#         torch.manual_seed(42)
#         x = torch.randn(2, 1, 2, 2)
#         weight = torch.randn(1, 1, 2, 2)

#         # When: We call both compute_transposed_conv2d and torch.nn.functional.conv_transpose2d
#         actual = compute_transposed_conv2d(x, weight, stride=1, padding=0)
#         expected = torch.nn.functional.conv_transpose2d(x, weight, stride=1, padding=0)

#         # Then: Values match
#         self.assertTrue(torch.allclose(actual, expected, rtol=1e-5, atol=1e-6))

#     def test_when_numeric_values_with_stride_2_padding_0_then_matches_torch_implementation(
#         self,
#     ) -> None:
#         # Given: Classic 2x upsampling with stride=2, padding=0
#         torch.manual_seed(42)
#         x = torch.randn(2, 1, 2, 2)
#         weight = torch.randn(1, 1, 2, 2)

#         # When: We call both compute_transposed_conv2d and torch.nn.functional.conv_transpose2d
#         actual = compute_transposed_conv2d(x, weight, stride=2, padding=0)
#         expected = torch.nn.functional.conv_transpose2d(x, weight, stride=2, padding=0)

#         # Then: Values match
#         self.assertTrue(torch.allclose(actual, expected, rtol=1e-5, atol=1e-6))

#     def test_when_numeric_values_with_stride_2_padding_1_then_matches_torch_implementation(
#         self,
#     ) -> None:
#         # Given: Stride=2, padding=1
#         torch.manual_seed(42)
#         x = torch.randn(2, 1, 2, 2)
#         weight = torch.randn(1, 1, 2, 2)

#         # When: We call both compute_transposed_conv2d and torch.nn.functional.conv_transpose2d
#         actual = compute_transposed_conv2d(x, weight, stride=2, padding=1)
#         expected = torch.nn.functional.conv_transpose2d(x, weight, stride=2, padding=1)

#         # Then: Values match
#         self.assertTrue(torch.allclose(actual, expected, rtol=1e-5, atol=1e-6))

#     def test_when_numeric_values_with_stride_2_padding_1_output_padding_1_then_matches_torch_implementation(
#         self,
#     ) -> None:
#         # Given: Stride=2, padding=1, output_padding=1
#         torch.manual_seed(42)
#         x = torch.randn(2, 1, 2, 2)
#         weight = torch.randn(1, 1, 2, 2)

#         # When: We call both compute_transposed_conv2d and torch.nn.functional.conv_transpose2d
#         actual = compute_transposed_conv2d(
#             x, weight, stride=2, padding=1, output_padding=1
#         )
#         expected = torch.nn.functional.conv_transpose2d(
#             x, weight, stride=2, padding=1, output_padding=1
#         )

#         # Then: Values match
#         self.assertTrue(torch.allclose(actual, expected, rtol=1e-5, atol=1e-6))

#     def test_when_padding_increases_by_1_then_output_shrinks_by_2_per_dimension(
#         self,
#     ) -> None:
#         # Given: Two calls with padding differing by 1
#         torch.manual_seed(42)
#         x = torch.randn(2, 1, 3, 3)
#         weight = torch.randn(1, 1, 2, 2)

#         # When: We call compute_transposed_conv2d with padding=0 and padding=1
#         actual_p0 = compute_transposed_conv2d(x, weight, stride=1, padding=0)
#         actual_p1 = compute_transposed_conv2d(x, weight, stride=1, padding=1)

#         # Then: Each spatial dimension of p1 is 2 smaller than p0
#         self.assertEqual(actual_p0.shape[-2] - actual_p1.shape[-2], 2)
#         self.assertEqual(actual_p0.shape[-1] - actual_p1.shape[-1], 2)

#     def test_when_unbatched_input_then_matches_batched_with_batch_size_1(self) -> None:
#         # Given: Same data as unbatched 3D and batched 4D
#         torch.manual_seed(42)
#         x_unbatched = torch.randn(1, 2, 2)
#         x_batched = x_unbatched.unsqueeze(0)
#         weight = torch.randn(1, 1, 2, 2)

#         # When: We call compute_transposed_conv2d on both
#         actual_unbatched = compute_transposed_conv2d(x_unbatched, weight)
#         actual_batched = compute_transposed_conv2d(x_batched, weight)

#         # Then: Unbatched output matches batched[0]
#         self.assertTrue(torch.allclose(actual_unbatched, actual_batched[0]))
#         self.assertEqual(actual_unbatched.dim(), 3)
#         self.assertEqual(actual_batched.dim(), 4)

#     def test_when_bias_is_provided_then_matches_torch_implementation_with_bias(
#         self,
#     ) -> None:
#         # Given: Input, weight, and bias
#         torch.manual_seed(42)
#         x = torch.randn(2, 1, 2, 2)
#         weight = torch.randn(1, 1, 2, 2)
#         bias = torch.randn(1)

#         # When: We call both compute_transposed_conv2d and torch.nn.functional.conv_transpose2d with bias
#         actual = compute_transposed_conv2d(x, weight, bias=bias)
#         expected = torch.nn.functional.conv_transpose2d(x, weight, bias=bias)

#         # Then: Values match
#         self.assertTrue(torch.allclose(actual, expected, rtol=1e-5, atol=1e-6))

#     def test_when_bias_is_none_then_behaves_like_zero_bias(self) -> None:
#         # Given: Input and weight
#         torch.manual_seed(42)
#         x = torch.randn(2, 1, 2, 2)
#         weight = torch.randn(1, 1, 2, 2)

#         # When: We call compute_transposed_conv2d with and without bias
#         actual_no_bias = compute_transposed_conv2d(x, weight, bias=None)
#         actual_zero_bias = compute_transposed_conv2d(x, weight, bias=torch.zeros(1))

#         # Then: They produce the same output
#         self.assertTrue(torch.allclose(actual_no_bias, actual_zero_bias))

#     def test_when_x_and_weight_require_grad_then_gradients_flow(self) -> None:
#         # Given: Input and weight with requires_grad=True
#         x = torch.randn(2, 1, 2, 2, requires_grad=True)
#         weight = torch.randn(1, 1, 2, 2, requires_grad=True)

#         # When: We compute output and backprop
#         output = compute_transposed_conv2d(x, weight)
#         loss = output.sum()
#         loss.backward()

#         # Then: Gradients are computed and non-zero
#         self.assertIsNotNone(x.grad)
#         self.assertIsNotNone(weight.grad)
#         self.assertTrue((x.grad != 0).any())
#         self.assertTrue((weight.grad != 0).any())


# class TestUpsampleNearestConv(unittest.TestCase):
#     def test_when_scale_factor_2_then_output_doubles_spatial_size(self) -> None:
#         # Given: A 4x4 input and a 3x3 same-channel-count weight
#         x = torch.randn(2, 3, 4, 4)
#         weight = torch.randn(3, 3, 3, 3)

#         # When: We call upsample_nearest_conv with scale_factor=2
#         actual = upsample_nearest_conv(x, weight, scale_factor=2)

#         # Then: The spatial size doubles and the channel count matches the weight's out_channels
#         self.assertEqual(actual.shape, torch.Size([2, 3, 8, 8]))

#     def test_when_called_then_output_is_finite(self) -> None:
#         # Given: Random input and weight
#         torch.manual_seed(0)
#         x = torch.randn(2, 3, 4, 4)
#         weight = torch.randn(4, 3, 3, 3)

#         # When: We call upsample_nearest_conv
#         actual = upsample_nearest_conv(x, weight)

#         # Then: Every value is finite
#         self.assertTrue(torch.isfinite(actual).all())

#     def test_when_every_replicated_pixel_is_identical_then_nearest_upsampling_has_no_blend(
#         self,
#     ) -> None:
#         # Given: A 1x1 identity-ish weight so the convolution does not mix neighbors
#         x = torch.randn(1, 1, 2, 2)
#         weight = torch.ones(1, 1, 1, 1)

#         # When: We call upsample_nearest_conv with scale_factor=2
#         actual = upsample_nearest_conv(x, weight, scale_factor=2)

#         # Then: Each 2x2 block of the output is a constant replica of its source pixel
#         self.assertTrue(torch.allclose(actual[0, 0, 0, 0], actual[0, 0, 0, 1]))
#         self.assertTrue(torch.allclose(actual[0, 0, 0, 0], actual[0, 0, 1, 0]))
#         self.assertTrue(torch.allclose(actual[0, 0, 0, 0], actual[0, 0, 1, 1]))


# class TestUpsampleBilinearConv(unittest.TestCase):
#     def test_when_scale_factor_2_then_output_doubles_spatial_size(self) -> None:
#         # Given: A 4x4 input and a 3x3 same-channel-count weight
#         x = torch.randn(2, 3, 4, 4)
#         weight = torch.randn(3, 3, 3, 3)

#         # When: We call upsample_bilinear_conv with scale_factor=2
#         actual = upsample_bilinear_conv(x, weight, scale_factor=2)

#         # Then: The spatial size doubles and the channel count matches the weight's out_channels
#         self.assertEqual(actual.shape, torch.Size([2, 3, 8, 8]))

#     def test_when_called_then_output_is_finite(self) -> None:
#         # Given: Random input and weight
#         torch.manual_seed(0)
#         x = torch.randn(2, 3, 4, 4)
#         weight = torch.randn(4, 3, 3, 3)

#         # When: We call upsample_bilinear_conv
#         actual = upsample_bilinear_conv(x, weight)

#         # Then: Every value is finite
#         self.assertTrue(torch.isfinite(actual).all())

#     def test_when_input_is_constant_then_bilinear_interpolation_changes_nothing(
#         self,
#     ) -> None:
#         # Given: A constant input and a 1x1 identity weight
#         x = torch.full((1, 1, 4, 4), 3.0)
#         weight = torch.ones(1, 1, 1, 1)

#         # When: We call upsample_bilinear_conv with scale_factor=2
#         actual = upsample_bilinear_conv(x, weight, scale_factor=2)

#         # Then: Interpolating a constant surface stays constant
#         self.assertTrue(torch.allclose(actual, torch.full_like(actual, 3.0)))


# class TestPixelShuffleUpsample(unittest.TestCase):
#     def test_when_upscale_factor_2_then_spatial_size_doubles_and_channels_divide_by_4(
#         self,
#     ) -> None:
#         # Given: A 4x4 input and a weight sized for 2 out_channels at upscale_factor=2
#         x = torch.randn(2, 3, 4, 4)
#         weight = torch.randn(2 * 2**2, 3, 3, 3)

#         # When: We call pixel_shuffle_upsample with upscale_factor=2
#         actual = pixel_shuffle_upsample(x, weight, upscale_factor=2)

#         # Then: Spatial size doubles, channel count is the pre-shuffle count divided by 4
#         self.assertEqual(actual.shape, torch.Size([2, 2, 8, 8]))

#     def test_when_called_then_output_is_finite(self) -> None:
#         # Given: Random input and weight
#         torch.manual_seed(0)
#         x = torch.randn(2, 3, 4, 4)
#         weight = torch.randn(1 * 2**2, 3, 3, 3)

#         # When: We call pixel_shuffle_upsample
#         actual = pixel_shuffle_upsample(x, weight)

#         # Then: Every value is finite
#         self.assertTrue(torch.isfinite(actual).all())

#     def test_when_called_then_matches_conv2d_followed_by_pixel_shuffle(self) -> None:
#         # Given: Random input and weight
#         torch.manual_seed(0)
#         x = torch.randn(2, 3, 4, 4)
#         weight = torch.randn(1 * 3**2, 3, 3, 3)
#         expected = torch.nn.functional.pixel_shuffle(
#             torch.nn.functional.conv2d(x, weight, padding=1), 3
#         )

#         # When: We call pixel_shuffle_upsample with upscale_factor=3
#         actual = pixel_shuffle_upsample(x, weight, upscale_factor=3)

#         # Then: Values match the hand-composed reference
#         self.assertTrue(torch.allclose(actual, expected))


# class TestComputeBoundaryWeightMap(unittest.TestCase):
#     def test_when_called_then_output_has_same_shape_as_mask(self):
#         # Given
#         mask = torch.randint(0, 2, (6, 6))

#         # When
#         actual = compute_boundary_weight_map(mask)

#         # Then
#         self.assertEqual(actual.shape, mask.shape)

#     def test_when_pixel_is_near_a_class_boundary_then_its_weight_is_higher_than_a_far_pixel(
#         self,
#     ):
#         # Given: left half is class 0, right half is class 1
#         mask = torch.zeros(8, 8, dtype=torch.long)
#         mask[:, 4:] = 1
#         near_boundary = (4, 3)
#         far_from_boundary = (4, 0)

#         # When
#         weight_map = compute_boundary_weight_map(mask)

#         # Then
#         self.assertGreater(weight_map[near_boundary], weight_map[far_from_boundary])

#     def test_when_a_class_is_rare_then_its_pixels_get_a_higher_class_weight(self):
#         # Given: a single rare foreground pixel in a background-only mask, boundary term zeroed
#         mask = torch.zeros(8, 8, dtype=torch.long)
#         mask[0, 0] = 1

#         # When
#         weight_map = compute_boundary_weight_map(mask, w0=0.0)

#         # Then
#         self.assertGreater(weight_map[0, 0].item(), weight_map[7, 7].item())

#     def test_when_mask_has_a_single_class_then_every_pixel_gets_the_same_weight(self):
#         # Given: every pixel is the same class, so no pixel has a differently-labeled neighbor
#         mask = torch.zeros(4, 4, dtype=torch.long)

#         # When
#         weight_map = compute_boundary_weight_map(mask)

#         # Then: with no boundary to measure against, every pixel keeps the same fallback weight
#         self.assertTrue(
#             torch.allclose(weight_map, weight_map[0, 0] * torch.ones_like(weight_map))
#         )


# class TestComputeUnetPaperBoundaryWeightMap(unittest.TestCase):
#     def test_when_called_then_output_has_same_shape_as_mask(self):
#         # Given
#         instance_mask = torch.zeros(10, 10, dtype=torch.long)
#         instance_mask[2:8, 1:4] = 1
#         instance_mask[2:8, 6:9] = 2

#         # When
#         actual = compute_unet_paper_boundary_weight_map(instance_mask)

#         # Then
#         self.assertEqual(actual.shape, instance_mask.shape)

#     def test_when_two_instances_touch_then_the_gap_pixel_weight_is_higher_than_a_far_pixel(
#         self,
#     ):
#         # Given: two instances separated by a one-pixel background gap at column 5
#         instance_mask = torch.zeros(10, 10, dtype=torch.long)
#         instance_mask[2:8, 1:4] = 1
#         instance_mask[2:8, 6:9] = 2
#         gap_pixel = (4, 5)
#         far_pixel = (0, 0)

#         # When
#         weight_map = compute_unet_paper_boundary_weight_map(instance_mask)

#         # Then
#         self.assertGreater(weight_map[gap_pixel], weight_map[far_pixel])

#     def test_when_fewer_than_two_instances_then_falls_back_to_the_class_weight_alone(
#         self,
#     ):
#         # Given: a single instance, so there is no second instance to measure against
#         instance_mask = torch.zeros(4, 4, dtype=torch.long)
#         instance_mask[0, 0] = 1
#         foreground = (instance_mask > 0).long()
#         class_freq = (
#             torch.bincount(foreground.flatten(), minlength=2).float()
#             / foreground.numel()
#         )
#         expected = 1.0 / class_freq[foreground].clamp(min=1e-6)

#         # When
#         actual = compute_unet_paper_boundary_weight_map(instance_mask)

#         # Then
#         self.assertTrue(torch.allclose(actual, expected))

#     def test_when_no_instances_then_falls_back_to_the_class_weight_alone(self):
#         # Given: an all-background mask
#         instance_mask = torch.zeros(4, 4, dtype=torch.long)

#         # When
#         actual = compute_unet_paper_boundary_weight_map(instance_mask)

#         # Then: every pixel is background, so class weight is uniform and finite
#         self.assertTrue(torch.isfinite(actual).all())
#         self.assertTrue(torch.allclose(actual, actual[0, 0] * torch.ones_like(actual)))


# class TestWeightedCrossEntropy2d(unittest.TestCase):
#     def test_when_weight_map_is_uniform_then_matches_plain_cross_entropy_mean(self):
#         # Given
#         torch.manual_seed(0)
#         logits = torch.randn(2, 3, 4, 4)
#         target = torch.randint(0, 3, (2, 4, 4))
#         weight_map = torch.ones(2, 4, 4)
#         expected = torch.nn.functional.cross_entropy(logits, target)

#         # When
#         actual = weighted_cross_entropy_2d(logits, target, weight_map)

#         # Then
#         self.assertTrue(torch.allclose(actual, expected))

#     def test_when_called_then_matches_a_hand_computed_weighted_mean(self):
#         # Given
#         torch.manual_seed(0)
#         logits = torch.randn(2, 3, 4, 4)
#         target = torch.randint(0, 3, (2, 4, 4))
#         weight_map = torch.rand(2, 4, 4) + 0.1
#         per_pixel_loss = torch.nn.functional.cross_entropy(
#             logits, target, reduction="none"
#         )
#         expected = (per_pixel_loss * weight_map).sum() / weight_map.sum()

#         # When
#         actual = weighted_cross_entropy_2d(logits, target, weight_map)

#         # Then
#         self.assertTrue(torch.allclose(actual, expected))

#     def test_when_logits_require_grad_then_gradients_flow(self):
#         # Given
#         torch.manual_seed(0)
#         logits = torch.randn(2, 3, 4, 4, requires_grad=True)
#         target = torch.randint(0, 3, (2, 4, 4))
#         weight_map = torch.rand(2, 4, 4) + 0.1

#         # When
#         loss = weighted_cross_entropy_2d(logits, target, weight_map)
#         loss.backward()

#         # Then
#         self.assertIsNotNone(logits.grad)
#         self.assertTrue(torch.isfinite(logits.grad).all())
