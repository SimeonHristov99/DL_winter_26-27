# import unittest
# import math
# import torch
#
# import numpy as np
#
# from dl_lib.metrics import functional
#
#
# class TestApplyThreshold(unittest.TestCase):
#
#     def test_when_probabilities_straddle_threshold_then_splits_them(self):
#         # Arrange
#         probabilities = np.array([0.1, 0.8, 0.4, 0.7, 0.9])
#         threshold = 0.5
#         expected = np.array([0, 1, 0, 1, 1])
#
#         # Act
#         actual = functional.apply_threshold(probabilities, threshold)
#
#         # Assert
#         np.testing.assert_array_equal(actual, expected)
#
#     def test_when_threshold_rises_then_fewer_predictions_are_positive(self):
#         # Arrange
#         probabilities = np.array([0.1, 0.8, 0.4, 0.7, 0.9])
#
#         # Act
#         low_threshold_positives = functional.apply_threshold(probabilities, 0.1).sum()
#         high_threshold_positives = functional.apply_threshold(probabilities, 0.9).sum()
#
#         # Assert
#         self.assertGreater(low_threshold_positives, high_threshold_positives)
#
#
# class TestConfusionMatrix(unittest.TestCase):
#
#     def test_when_called_then_counts_each_quadrant(self):
#         # Arrange
#         y_true = np.array([1, 0, 1, 0, 1])
#         y_pred = np.array([1, 0, 0, 1, 1])
#         expected = {'tp': 2, 'tn': 1, 'fp': 1, 'fn': 1}
#
#         # Act
#         actual = functional.confusion_matrix(y_true, y_pred)
#
#         # Assert
#         self.assertEqual(actual, expected)
#
#
# class TestAccuracy(unittest.TestCase):
#
#     def test_when_called_then_matches_hand_calculation(self):
#         # Arrange
#         y_true = np.array([1, 0, 1, 0, 1])
#         y_pred = np.array([1, 0, 0, 1, 1])
#         expected = 3 / 5
#
#         # Act
#         actual = functional.accuracy(y_true, y_pred)
#
#         # Assert
#         self.assertAlmostEqual(actual, expected)
#
#     def test_when_dataset_is_imbalanced_and_all_predicted_negative_then_accuracy_is_still_high(
#             self):
#         # Arrange
#         y_true = np.array([0] * 990 + [1] * 10)
#         y_pred = np.zeros(1000, dtype=int)
#         expected = 0.99
#
#         # Act
#         actual = functional.accuracy(y_true, y_pred)
#
#         # Assert
#         self.assertAlmostEqual(actual, expected)
#
#
# class TestPrecision(unittest.TestCase):
#
#     def test_when_called_then_matches_hand_calculation(self):
#         # Arrange
#         y_true = np.array([1, 0, 1, 0, 1])
#         y_pred = np.array([1, 0, 0, 1, 1])
#         expected = 2 / 3
#
#         # Act
#         actual = functional.precision(y_true, y_pred)
#
#         # Assert
#         self.assertAlmostEqual(actual, expected)
#
#     def test_when_no_positive_predictions_then_returns_zero(self):
#         # Arrange
#         y_true = np.array([1, 0, 1])
#         y_pred = np.array([0, 0, 0])
#         expected = 0.0
#
#         # Act
#         actual = functional.precision(y_true, y_pred)
#
#         # Assert
#         self.assertEqual(actual, expected)
#
#
# class TestRecall(unittest.TestCase):
#
#     def test_when_called_then_matches_hand_calculation(self):
#         # Arrange
#         y_true = np.array([1, 0, 1, 0, 1])
#         y_pred = np.array([1, 0, 0, 1, 1])
#         expected = 2 / 3
#
#         # Act
#         actual = functional.recall(y_true, y_pred)
#
#         # Assert
#         self.assertAlmostEqual(actual, expected)
#
#     def test_when_no_actual_positives_then_returns_zero(self):
#         # Arrange
#         y_true = np.array([0, 0, 0])
#         y_pred = np.array([1, 0, 1])
#         expected = 0.0
#
#         # Act
#         actual = functional.recall(y_true, y_pred)
#
#         # Assert
#         self.assertEqual(actual, expected)
#
#
# class TestF1Score(unittest.TestCase):
#
#     def test_when_called_then_matches_harmonic_mean_of_precision_and_recall(self):
#         # Arrange
#         y_true = np.array([1, 0, 1, 0, 1])
#         y_pred = np.array([1, 0, 0, 1, 1])
#         p = functional.precision(y_true, y_pred)
#         r = functional.recall(y_true, y_pred)
#         expected = 2 * p * r / (p + r)
#
#         # Act
#         actual = functional.f1_score(y_true, y_pred)
#
#         # Assert
#         self.assertAlmostEqual(actual, expected)
#
#     def test_when_precision_and_recall_are_both_zero_then_returns_zero(self):
#         # Arrange
#         y_true = np.array([0, 0, 0])
#         y_pred = np.array([0, 0, 0])
#         expected = 0.0
#
#         # Act
#         actual = functional.f1_score(y_true, y_pred)
#
#         # Assert
#         self.assertEqual(actual, expected)


# class TestPixelAccuracy(unittest.TestCase):
#     def test_when_predictions_match_exactly_then_accuracy_is_1(self):
#         # Arrange
#         y_true = torch.tensor([[0, 0, 1], [1, 1, 0]])
#         y_pred = torch.tensor([[0, 0, 1], [1, 1, 0]])

#         # Act
#         actual = functional.pixel_accuracy(y_true, y_pred)

#         # Assert
#         self.assertAlmostEqual(actual, 1.0)

#     def test_when_background_dominates_and_predictor_always_predicts_background_then_accuracy_is_still_high(
#         self,
#     ):
#         # Arrange
#         y_true = torch.zeros(10, 10, dtype=torch.long)
#         y_true[0, :2] = 1
#         y_pred = torch.zeros(10, 10, dtype=torch.long)

#         # Act
#         actual = functional.pixel_accuracy(y_true, y_pred)

#         # Assert
#         self.assertAlmostEqual(actual, 98 / 100)


# class TestIou(unittest.TestCase):
#     def test_when_predictions_match_exactly_then_iou_is_1(self):
#         # Arrange
#         y_true = torch.tensor([[0, 1], [1, 0]])
#         y_pred = torch.tensor([[0, 1], [1, 0]])

#         # Act
#         actual = functional.iou(y_true, y_pred, class_index=1)

#         # Assert
#         self.assertAlmostEqual(actual, 1.0)

#     def test_when_class_never_predicted_then_iou_is_0(self):
#         # Arrange
#         y_true = torch.tensor([[0, 1], [1, 0]])
#         y_pred = torch.zeros(2, 2, dtype=torch.long)

#         # Act
#         actual = functional.iou(y_true, y_pred, class_index=1)

#         # Assert
#         self.assertAlmostEqual(actual, 0.0)

#     def test_when_class_absent_from_both_tensors_then_iou_is_nan(self):
#         # Arrange
#         y_true = torch.zeros(2, 2, dtype=torch.long)
#         y_pred = torch.zeros(2, 2, dtype=torch.long)

#         # Act
#         actual = functional.iou(y_true, y_pred, class_index=1)

#         # Assert
#         self.assertTrue(math.isnan(actual))


# class TestMeanIou(unittest.TestCase):
#     def test_when_predictions_match_exactly_then_mean_iou_is_1(self):
#         # Arrange
#         y_true = torch.tensor([[0, 1], [1, 0]])
#         y_pred = torch.tensor([[0, 1], [1, 0]])

#         # Act
#         actual = functional.mean_iou(y_true, y_pred, num_classes=2)

#         # Assert
#         self.assertAlmostEqual(actual, 1.0)

#     def test_when_background_dominates_and_predictor_always_predicts_background_then_mean_iou_is_lower_than_pixel_accuracy(
#         self,
#     ):
#         # Arrange
#         y_true = torch.zeros(10, 10, dtype=torch.long)
#         y_true[0, :2] = 1
#         y_pred = torch.zeros(10, 10, dtype=torch.long)

#         # Act
#         accuracy = functional.pixel_accuracy(y_true, y_pred)
#         mean_iou = functional.mean_iou(y_true, y_pred, num_classes=2)

#         # Assert
#         self.assertLess(mean_iou, accuracy)

#     def test_when_num_classes_is_0_then_mean_iou_is_nan(self):
#         # Arrange
#         y_true = torch.zeros(2, 2, dtype=torch.long)
#         y_pred = torch.zeros(2, 2, dtype=torch.long)

#         # Act
#         actual = functional.mean_iou(y_true, y_pred, num_classes=0)

#         # Assert
#         self.assertTrue(math.isnan(actual))


# class TestPanopticQuality(unittest.TestCase):
#     def test_when_predictions_match_exactly_then_pq_sq_rq_are_all_1(self):
#         # Arrange
#         class_a_mask = torch.zeros(4, 4, dtype=torch.bool)
#         class_a_mask[0:2, 0:2] = True
#         class_b_mask = torch.zeros(4, 4, dtype=torch.bool)
#         class_b_mask[2:4, 2:4] = True
#         gt_segments = [
#             {"class": 0, "mask": class_a_mask},
#             {"class": 1, "mask": class_b_mask},
#         ]
#         pred_segments = [
#             {"class": 0, "mask": class_a_mask},
#             {"class": 1, "mask": class_b_mask},
#         ]

#         # Act
#         actual = functional.panoptic_quality(gt_segments, pred_segments)

#         # Assert
#         self.assertAlmostEqual(actual["pq"], 1.0)
#         self.assertAlmostEqual(actual["sq"], 1.0)
#         self.assertAlmostEqual(actual["rq"], 1.0)

#     def test_when_one_class_has_no_matching_prediction_then_pq_averages_per_class_not_pooled(
#         self,
#     ):
#         # Arrange
#         class_a_mask = torch.zeros(4, 4, dtype=torch.bool)
#         class_a_mask[0:2, 0:2] = True
#         class_b_mask = torch.zeros(4, 4, dtype=torch.bool)
#         class_b_mask[2:4, 2:4] = True
#         gt_segments = [
#             {"class": 0, "mask": class_a_mask},
#             {"class": 1, "mask": class_b_mask},
#         ]
#         pred_segments = [{"class": 0, "mask": class_a_mask}]

#         # Act
#         actual = functional.panoptic_quality(gt_segments, pred_segments)

#         # Assert
#         self.assertAlmostEqual(actual["pq"], 0.5)
#         self.assertEqual(actual["per_class"][0]["pq"], 1.0)
#         self.assertEqual(actual["per_class"][1]["pq"], 0.0)

#     def test_when_matched_segment_partially_overlaps_then_sq_equals_its_iou(self):
#         # Arrange
#         gt_mask = torch.zeros(4, 4, dtype=torch.bool)
#         gt_mask[0, 0] = True
#         gt_mask[0, 1] = True
#         gt_mask[1, 0] = True
#         gt_mask[1, 1] = True
#         pred_mask = torch.zeros(4, 4, dtype=torch.bool)
#         pred_mask[0, 0] = True
#         pred_mask[0, 1] = True
#         pred_mask[1, 0] = True
#         pred_mask[1, 2] = True
#         gt_segments = [{"class": 0, "mask": gt_mask}]
#         pred_segments = [{"class": 0, "mask": pred_mask}]

#         # Act
#         actual = functional.panoptic_quality(gt_segments, pred_segments)

#         # Assert
#         self.assertAlmostEqual(actual["sq"], 0.6)
#         self.assertAlmostEqual(actual["rq"], 1.0)
#         self.assertAlmostEqual(actual["pq"], 0.6)
#
#
# class TestCalculateMacroF1(unittest.TestCase):
#     def test_when_predictions_match_labels_then_returns_one(self) -> None:
#         # Given
#         y_true = torch.tensor([0, 1, 2, 1])
#         expected_f1 = 1.0
#
#         # When
#         actual_f1 = functional.calculate_macro_f1(y_true, y_true, num_classes=3)
#
#         # Then
#         self.assertEqual(actual_f1, expected_f1)
#
#     def test_when_one_class_is_always_predicted_on_balanced_labels_then_returns_one_third(
#         self,
#     ) -> None:
#         # Given
#         y_true = torch.tensor([0, 1] * 5)
#         y_pred = torch.ones(10, dtype=torch.long)
#         expected_f1 = 1 / 3
#
#         # When
#         actual_f1 = functional.calculate_macro_f1(y_true, y_pred, num_classes=2)
#
#         # Then
#         self.assertAlmostEqual(actual_f1, expected_f1)
#
#     def test_when_a_class_is_in_neither_labels_nor_predictions_then_it_scores_zero(
#         self,
#     ) -> None:
#         # Given
#         y_true = torch.zeros(10, dtype=torch.long)
#         expected_f1 = 0.5
#
#         # When
#         actual_f1 = functional.calculate_macro_f1(y_true, y_true, num_classes=2)
#
#         # Then
#         self.assertAlmostEqual(actual_f1, expected_f1)
#
#     def test_when_classes_have_different_errors_then_returns_the_mean_of_the_hand_computed_class_scores(
#         self,
#     ) -> None:
#         # Given: class 0 has TP=1, FP=1, FN=1 (F1 = 2/4); class 1 has TP=2, FP=1, FN=0
#         # (F1 = 4/5); class 2 has TP=1, FP=0, FN=1 (F1 = 2/3)
#         y_true = torch.tensor([0, 0, 1, 1, 2, 2])
#         y_pred = torch.tensor([0, 1, 1, 1, 2, 0])
#         expected_f1 = (2 / 4 + 4 / 5 + 2 / 3) / 3
#
#         # When
#         actual_f1 = functional.calculate_macro_f1(y_true, y_pred, num_classes=3)
#
#         # Then
#         self.assertAlmostEqual(actual_f1, expected_f1)
#
