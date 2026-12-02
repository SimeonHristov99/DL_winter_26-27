# import math
# import unittest

# import torch
# from torch import nn

# from dl_lib.nn.module import Module
# from dl_lib.vision import segmentation
# from dl_lib.vision.segmentation import (
#     FcnSegmenter,
#     compute_class_weights,
#     evaluate_segmenter,
#     merge_panoptic,
#     show_predictions,
#     train_segmenter,
# )


# class TestFcnSegmenterInit(unittest.TestCase):
#     def test_when_initialized_with_num_layers_3_then_layers_holds_3_convolutions_and_a_1x1_head(
#         self,
#     ):
#         # Arrange
#         model = FcnSegmenter(
#             in_channels=3, num_classes=2, hidden_channels=8, num_layers=3
#         )

#         # Act
#         conv_layers = [
#             layer for layer in model.layers if isinstance(layer, torch.nn.Conv2d)
#         ]

#         # Assert
#         self.assertEqual(len(conv_layers), 4)
#         self.assertEqual(conv_layers[-1].kernel_size, (1, 1))
#         self.assertEqual(conv_layers[-1].out_channels, 2)


# class TestFcnSegmenterForward(unittest.TestCase):
#     def test_when_called_then_output_has_same_spatial_resolution_as_the_input(self):
#         # Arrange
#         model = FcnSegmenter(in_channels=3, num_classes=4)
#         input_batch = torch.randn(2, 3, 16, 16)
#         expected_shape = torch.Size([2, 4, 16, 16])

#         # Act
#         actual_shape = model(input_batch).shape

#         # Assert
#         self.assertEqual(actual_shape, expected_shape)

#     def test_when_called_then_output_is_finite(self):
#         # Arrange
#         torch.manual_seed(0)
#         model = FcnSegmenter(in_channels=3, num_classes=4)
#         input_batch = torch.randn(2, 3, 16, 16)

#         # Act
#         actual_output = model(input_batch)

#         # Assert
#         self.assertTrue(torch.isfinite(actual_output).all())

#     def test_when_backward_is_called_then_every_parameter_gets_a_finite_gradient(self):
#         # Arrange
#         torch.manual_seed(0)
#         model = FcnSegmenter(in_channels=3, num_classes=2)
#         x = torch.randn(2, 3, 16, 16)
#         y = torch.randint(0, 2, (2, 16, 16))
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

#     def test_when_trained_on_four_fixed_images_then_it_overfits_to_near_zero_loss(self):
#         # Arrange
#         torch.manual_seed(0)
#         model = FcnSegmenter(
#             in_channels=3, num_classes=2, hidden_channels=16, num_layers=3
#         )
#         images = torch.randn(4, 3, 16, 16)
#         masks = torch.randint(0, 2, (4, 16, 16))

#         # Act
#         loss_history = train_segmenter(model, images, masks, num_epochs=200, lr=1e-2)

#         # Assert
#         self.assertLess(loss_history[-1], 0.05)


# class TestFcnSegmenterReceptiveField(unittest.TestCase):
#     def test_when_3_stacked_3x3_convolutions_then_receptive_field_is_7(self):
#         # Arrange
#         model = FcnSegmenter(in_channels=3, num_classes=2, num_layers=3)

#         # Act
#         actual = model.receptive_field()

#         # Assert
#         self.assertEqual(actual, 7)


# class TestFcnSegmenterEval(unittest.TestCase):
#     def test_when_called_then_switches_layers_into_evaluation_mode_and_returns_self(
#         self,
#     ):
#         # Arrange
#         model = FcnSegmenter(in_channels=3, num_classes=2)
#         model.train()

#         # Act
#         actual = model.eval()

#         # Assert
#         self.assertFalse(model.layers.training)
#         self.assertIs(actual, model)


# class TestFcnSegmenterTo(unittest.TestCase):
#     def test_when_called_with_cpu_then_returns_self(self):
#         # Arrange
#         model = FcnSegmenter(in_channels=3, num_classes=2)

#         # Act
#         actual = model.to(torch.device("cpu"))

#         # Assert
#         self.assertIs(actual, model)


# class TestComputeClassWeights(unittest.TestCase):
#     def test_when_called_then_weight_equals_inverse_pixel_count_per_class(self):
#         # Arrange
#         masks = torch.tensor([[0, 0, 0, 1]])

#         # Act
#         weights = compute_class_weights(masks)

#         # Assert
#         self.assertAlmostEqual(weights[0].item(), 1 / 3)
#         self.assertAlmostEqual(weights[1].item(), 1 / 1)

#     def test_when_one_class_has_more_pixels_then_it_gets_a_smaller_weight(self):
#         # Arrange
#         masks = torch.tensor([[0, 0, 0, 1]])

#         # Act
#         weights = compute_class_weights(masks)

#         # Assert
#         self.assertLess(weights[0].item(), weights[1].item())


# class TestMergePanoptic(unittest.TestCase):
#     def test_when_called_then_each_stuff_class_present_gets_one_segment_with_no_instance(
#         self,
#     ):
#         # Arrange
#         background, grass, pet = 0, 1, 2
#         semantic_map = torch.tensor(
#             [
#                 [background, background, grass, grass],
#                 [background, background, grass, grass],
#                 [pet, pet, grass, grass],
#                 [pet, pet, grass, grass],
#             ]
#         )
#         instance_map = torch.zeros(4, 4, dtype=torch.long)
#         instance_map[2:4, 0:2] = 1
#         stuff_classes = (background, grass)

#         # Act
#         segments = merge_panoptic(semantic_map, instance_map, stuff_classes)
#         stuff_segments = [s for s in segments if s["instance"] is None]

#         # Assert
#         self.assertEqual({s["class"] for s in stuff_segments}, {background, grass})
#         background_segment = next(s for s in stuff_segments if s["class"] == background)
#         self.assertTrue(
#             torch.equal(background_segment["mask"], semantic_map == background)
#         )

#     def test_when_called_then_each_distinct_instance_id_gets_its_own_segment(self):
#         # Arrange
#         background, grass, pet = 0, 1, 2
#         semantic_map = torch.tensor(
#             [
#                 [background, background, grass, grass],
#                 [background, background, grass, grass],
#                 [pet, pet, grass, grass],
#                 [pet, pet, grass, grass],
#             ]
#         )
#         instance_map = torch.zeros(4, 4, dtype=torch.long)
#         instance_map[2:4, 0:2] = 1
#         stuff_classes = (background, grass)

#         # Act
#         segments = merge_panoptic(semantic_map, instance_map, stuff_classes)
#         instance_segments = [s for s in segments if s["instance"] is not None]

#         # Assert
#         self.assertEqual(len(instance_segments), 1)
#         self.assertEqual(instance_segments[0]["class"], pet)
#         self.assertEqual(instance_segments[0]["instance"], 1)
#         self.assertTrue(torch.equal(instance_segments[0]["mask"], instance_map == 1))

#     def test_when_a_stuff_class_has_no_pixels_then_no_segment_is_created_for_it(self):
#         # Arrange
#         background, grass = 0, 1
#         semantic_map = torch.full((4, 4), background)
#         instance_map = torch.zeros(4, 4, dtype=torch.long)
#         stuff_classes = (background, grass)

#         # Act
#         segments = merge_panoptic(semantic_map, instance_map, stuff_classes)

#         # Assert
#         self.assertEqual({s["class"] for s in segments}, {background})


# class TestTrainSegmenter(unittest.TestCase):
#     def test_when_called_then_returns_one_loss_value_per_epoch(self):
#         # Arrange
#         torch.manual_seed(0)
#         model = FcnSegmenter(in_channels=3, num_classes=2)
#         images = torch.randn(2, 3, 16, 16)
#         masks = torch.randint(0, 2, (2, 16, 16))

#         # Act
#         loss_history = train_segmenter(model, images, masks, num_epochs=5)

#         # Assert
#         self.assertEqual(len(loss_history), 5)

#     def test_when_trained_for_several_epochs_then_final_loss_is_lower_than_initial_loss(
#         self,
#     ):
#         # Arrange
#         torch.manual_seed(0)
#         model = FcnSegmenter(in_channels=3, num_classes=2)
#         images = torch.randn(2, 3, 16, 16)
#         masks = torch.randint(0, 2, (2, 16, 16))

#         # Act
#         loss_history = train_segmenter(model, images, masks, num_epochs=50)

#         # Assert
#         self.assertLess(loss_history[-1], loss_history[0])

#     def test_when_loss_fn_is_none_then_first_epoch_loss_uses_class_weighted_cross_entropy(
#         self,
#     ):
#         # Arrange
#         torch.manual_seed(0)
#         images = torch.randn(2, 3, 16, 16)
#         masks = torch.zeros(2, 16, 16, dtype=torch.long)
#         masks[:, :2, :2] = 1  # a small minority-class region, like the pet in a trimap

#         torch.manual_seed(1)
#         model = FcnSegmenter(in_channels=3, num_classes=2)
#         torch.manual_seed(1)
#         reference_model = FcnSegmenter(in_channels=3, num_classes=2)
#         with torch.no_grad():
#             expected_loss = nn.CrossEntropyLoss(weight=compute_class_weights(masks))(
#                 reference_model(images), masks
#             ).item()
#             plain_loss = nn.CrossEntropyLoss()(reference_model(images), masks).item()

#         # Act
#         loss_history = train_segmenter(model, images, masks, num_epochs=1)

#         # Assert
#         self.assertAlmostEqual(loss_history[0], expected_loss, places=5)
#         self.assertNotAlmostEqual(loss_history[0], plain_loss, places=5)

#     def test_when_weight_decay_is_0_then_the_optimizer_applies_no_weight_decay(self):
#         # Arrange
#         torch.manual_seed(0)
#         model = FcnSegmenter(in_channels=3, num_classes=2)
#         images = torch.randn(2, 3, 16, 16)
#         masks = torch.randint(0, 2, (2, 16, 16))
#         captured_optimizers = []

#         def _capturing_adamw(*args, **kwargs):
#             optimizer = torch.optim.AdamW(*args, **kwargs)
#             captured_optimizers.append(optimizer)
#             return optimizer

#         # Act
#         train_segmenter(
#             model,
#             images,
#             masks,
#             num_epochs=1,
#             weight_decay=0.0,
#             optimizer_cls=_capturing_adamw,
#         )

#         # Assert
#         self.assertEqual(captured_optimizers[0].param_groups[0]["weight_decay"], 0.0)

#     def test_when_batch_size_given_then_returns_one_loss_value_per_epoch(self):
#         # Arrange
#         torch.manual_seed(0)
#         model = FcnSegmenter(in_channels=3, num_classes=2)
#         images = torch.randn(4, 3, 16, 16)
#         masks = torch.randint(0, 2, (4, 16, 16))

#         # Act
#         loss_history = train_segmenter(model, images, masks, num_epochs=5, batch_size=2)

#         # Assert
#         self.assertEqual(len(loss_history), 5)

#     def test_when_batch_size_smaller_than_dataset_then_each_epoch_performs_multiple_optimizer_steps(
#         self,
#     ):
#         # Arrange
#         torch.manual_seed(0)
#         model = FcnSegmenter(in_channels=3, num_classes=2)
#         images = torch.randn(5, 3, 16, 16)
#         masks = torch.randint(0, 2, (5, 16, 16))
#         step_calls = []

#         def _counting_adamw(*args, **kwargs):
#             optimizer = torch.optim.AdamW(*args, **kwargs)
#             original_step = optimizer.step

#             def _counted_step(*step_args, **step_kwargs):
#                 step_calls.append(1)
#                 return original_step(*step_args, **step_kwargs)

#             optimizer.step = _counted_step
#             return optimizer

#         # Act
#         train_segmenter(
#             model,
#             images,
#             masks,
#             num_epochs=1,
#             batch_size=2,
#             optimizer_cls=_counting_adamw,
#         )

#         # Assert
#         expected_steps = math.ceil(len(images) / 2)
#         self.assertEqual(len(step_calls), expected_steps)

#     def test_when_batch_size_given_then_loss_still_decreases_over_training(self):
#         # Arrange
#         torch.manual_seed(0)
#         model = FcnSegmenter(in_channels=3, num_classes=2)
#         images = torch.randn(4, 3, 16, 16)
#         masks = torch.randint(0, 2, (4, 16, 16))

#         # Act
#         loss_history = train_segmenter(
#             model, images, masks, num_epochs=50, batch_size=2
#         )

#         # Assert
#         self.assertLess(loss_history[-1], loss_history[0])

#     def test_when_batch_size_given_then_class_weights_are_computed_once_from_the_full_dataset(
#         self,
#     ):
#         # Arrange
#         torch.manual_seed(0)
#         model = FcnSegmenter(in_channels=3, num_classes=2)
#         images = torch.randn(4, 3, 16, 16)
#         masks = torch.zeros(4, 16, 16, dtype=torch.long)
#         masks[0, :2, :2] = (
#             1  # minority class confined to one image / one mini-batch chunk
#         )
#         call_count = 0
#         original_compute_class_weights = segmentation.compute_class_weights

#         def _counting_compute_class_weights(masks):
#             nonlocal call_count
#             call_count += 1
#             return original_compute_class_weights(masks)

#         segmentation.compute_class_weights = _counting_compute_class_weights
#         try:
#             # Act
#             train_segmenter(model, images, masks, num_epochs=3, batch_size=2)
#         finally:
#             segmentation.compute_class_weights = original_compute_class_weights

#         # Assert
#         self.assertEqual(call_count, 1)


# class TestEvaluateSegmenter(unittest.TestCase):
#     def test_when_predictions_match_the_masks_exactly_then_both_metrics_are_1(self):
#         # Arrange
#         class _AlwaysCorrect(Module):
#             def forward(self, x):
#                 return x

#             def eval(self):
#                 return self

#             def __call__(self, images):
#                 return masks_one_hot

#         masks = torch.tensor([[[0, 1], [1, 0]]])
#         masks_one_hot = (
#             torch.nn.functional.one_hot(masks, num_classes=2)
#             .permute(0, 3, 1, 2)
#             .float()
#         )
#         model = _AlwaysCorrect()

#         # Act
#         actual = evaluate_segmenter(
#             model, torch.randn(1, 3, 2, 2), masks, num_classes=2
#         )

#         # Assert
#         self.assertAlmostEqual(actual["pixel_accuracy"], 1.0)
#         self.assertAlmostEqual(actual["mean_iou"], 1.0)


# class TestShowPredictions(unittest.TestCase):
#     def test_when_called_with_four_examples_then_returns_a_figure_with_four_rows_of_three_axes(
#         self,
#     ):
#         # Arrange
#         images = torch.rand(4, 3, 8, 8)
#         masks = torch.randint(0, 2, (4, 8, 8))
#         predictions = torch.randint(0, 2, (4, 8, 8))

#         # Act
#         fig = show_predictions(images, masks, predictions, max_examples=4)

#         # Assert
#         self.assertEqual(len(fig.axes), 12)

#     def test_when_called_with_one_example_then_returns_a_figure_with_one_row_of_three_axes(
#         self,
#     ):
#         # Arrange
#         images = torch.rand(1, 3, 8, 8)
#         masks = torch.randint(0, 2, (1, 8, 8))
#         predictions = torch.randint(0, 2, (1, 8, 8))

#         # Act
#         fig = show_predictions(images, masks, predictions, max_examples=4)

#         # Assert
#         self.assertEqual(len(fig.axes), 3)
