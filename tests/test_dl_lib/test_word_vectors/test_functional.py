# import math
# import unittest
#
# import torch
#
# from dl_lib.word_vectors.functional import (
#     make_negative_distribution,
#     most_similar,
#     negative_sampling_loss,
#     sample_negatives,
# )
#
#
# class TestMakeNegativeDistribution(unittest.TestCase):
#     def test_when_counts_are_given_then_probabilities_follow_the_three_quarter_power(
#         self,
#     ) -> None:
#         # Given
#         counts = [0, 0, 16, 1]
#         expected = torch.tensor([0.0, 0.0, 8 / 9, 1 / 9])
#
#         # When
#         actual = make_negative_distribution(counts)
#
#         # Then
#         torch.testing.assert_close(actual, expected)
#
#     def test_when_called_then_probabilities_sum_to_one(self) -> None:
#         # Given
#         counts = [0, 50, 100, 30, 7]
#
#         # When
#         actual = make_negative_distribution(counts)
#
#         # Then
#         self.assertAlmostEqual(actual.sum().item(), 1.0, places=6)
#
#     def test_when_called_then_padding_and_unknown_are_never_drawn(self) -> None:
#         # Given
#         counts = [0, 1000, 5, 5]
#
#         # When
#         actual = make_negative_distribution(counts)
#
#         # Then
#         self.assertEqual(actual[0].item(), 0.0)
#         self.assertEqual(actual[1].item(), 0.0)
#
#     def test_when_exponent_is_one_then_probabilities_equal_the_count_shares(
#         self,
#     ) -> None:
#         # Given
#         counts = [0, 0, 3, 1]
#         expected = torch.tensor([0.0, 0.0, 0.75, 0.25])
#
#         # When
#         actual = make_negative_distribution(counts, exponent=1.0)
#
#         # Then
#         torch.testing.assert_close(actual, expected)
#
#
# class TestSampleNegatives(unittest.TestCase):
#     def test_when_called_then_shape_is_batch_by_negatives(self) -> None:
#         # Given
#         distribution = torch.tensor([0.0, 0.5, 0.5])
#         generator = torch.Generator().manual_seed(0)
#         expected_shape = (4, 5)
#
#         # When
#         actual = sample_negatives(distribution, 4, 5, generator)
#
#         # Then
#         self.assertEqual(tuple(actual.shape), expected_shape)
#
#     def test_when_an_id_has_probability_zero_then_it_is_never_drawn(self) -> None:
#         # Given
#         distribution = torch.tensor([0.0, 0.0, 0.5, 0.5])
#         generator = torch.Generator().manual_seed(0)
#
#         # When
#         actual = sample_negatives(distribution, 200, 5, generator)
#
#         # Then
#         self.assertTrue(bool((actual >= 2).all()))
#
#     def test_when_many_draws_are_made_then_frequencies_follow_the_distribution(
#         self,
#     ) -> None:
#         # Given
#         distribution = torch.tensor([0.1, 0.2, 0.7])
#         generator = torch.Generator().manual_seed(0)
#
#         # When
#         draws = sample_negatives(distribution, 20000, 5, generator)
#         actual = torch.bincount(draws.flatten(), minlength=3) / draws.numel()
#
#         # Then
#         torch.testing.assert_close(actual, distribution, atol=0.01, rtol=0)
#
#     def test_when_the_same_seed_is_used_then_the_draws_repeat(self) -> None:
#         # Given
#         distribution = torch.tensor([0.25, 0.25, 0.5])
#
#         # When
#         first = sample_negatives(distribution, 8, 5, torch.Generator().manual_seed(3))
#         second = sample_negatives(distribution, 8, 5, torch.Generator().manual_seed(3))
#
#         # Then
#         self.assertTrue(torch.equal(first, second))
#
#
# class TestNegativeSamplingLoss(unittest.TestCase):
#     def test_when_all_vectors_are_zero_then_loss_is_one_plus_negatives_times_ln_two(
#         self,
#     ) -> None:
#         # Given
#         input_vectors = torch.zeros(3, 4)
#         target_vectors = torch.zeros(3, 4)
#         negative_vectors = torch.zeros(3, 5, 4)
#         expected = 6 * math.log(2)
#
#         # When
#         actual = negative_sampling_loss(
#             input_vectors, target_vectors, negative_vectors
#         ).item()
#
#         # Then
#         self.assertAlmostEqual(actual, expected, places=5)
#
#     def test_when_the_target_scores_high_and_negatives_low_then_loss_is_small(
#         self,
#     ) -> None:
#         # Given
#         input_vectors = torch.tensor([[10.0, 0.0]])
#         target_vectors = torch.tensor([[10.0, 0.0]])
#         negative_vectors = torch.tensor([[[-10.0, 0.0], [0.0, 5.0]]])
#
#         # When
#         actual = negative_sampling_loss(
#             input_vectors, target_vectors, negative_vectors
#         ).item()
#
#         # Then
#         self.assertLess(actual, 0.01 + math.log(2))
#         self.assertLess(actual, 0.7)
#
#     def test_when_negatives_are_summed_not_averaged_then_two_negatives_double_their_part(
#         self,
#     ) -> None:
#         # Given
#         input_vectors = torch.zeros(1, 2)
#         target_vectors = torch.zeros(1, 2)
#         one_negative = torch.zeros(1, 1, 2)
#         two_negatives = torch.zeros(1, 2, 2)
#         expected_difference = math.log(2)
#
#         # When
#         loss_one = negative_sampling_loss(input_vectors, target_vectors, one_negative)
#         loss_two = negative_sampling_loss(input_vectors, target_vectors, two_negatives)
#         actual_difference = (loss_two - loss_one).item()
#
#         # Then
#         self.assertAlmostEqual(actual_difference, expected_difference, places=5)
#
#     def test_when_the_batch_is_duplicated_then_the_loss_is_unchanged(self) -> None:
#         # Given
#         generator = torch.Generator().manual_seed(0)
#         input_vectors = torch.randn(2, 4, generator=generator)
#         target_vectors = torch.randn(2, 4, generator=generator)
#         negative_vectors = torch.randn(2, 3, 4, generator=generator)
#
#         # When
#         single = negative_sampling_loss(input_vectors, target_vectors, negative_vectors)
#         doubled = negative_sampling_loss(
#             input_vectors.repeat(2, 1),
#             target_vectors.repeat(2, 1),
#             negative_vectors.repeat(2, 1, 1),
#         )
#
#         # Then
#         torch.testing.assert_close(doubled, single)
#
#     def test_when_called_then_gradients_reach_all_three_inputs(self) -> None:
#         # Given
#         generator = torch.Generator().manual_seed(0)
#         input_vectors = torch.randn(2, 4, generator=generator, requires_grad=True)
#         target_vectors = torch.randn(2, 4, generator=generator, requires_grad=True)
#         negative_vectors = torch.randn(2, 3, 4, generator=generator, requires_grad=True)
#
#         # When
#         negative_sampling_loss(
#             input_vectors, target_vectors, negative_vectors
#         ).backward()
#
#         # Then
#         for tensor in (input_vectors, target_vectors, negative_vectors):
#             assert tensor.grad is not None
#             self.assertGreater(tensor.grad.abs().sum().item(), 0.0)
#
#
# class TestMostSimilar(unittest.TestCase):
#     def setUp(self) -> None:
#         self.embeddings = torch.tensor(
#             [
#                 [1.0, 0.0],
#                 [1.0, 0.0],
#                 [1.0, 0.0],
#                 [2.0, 0.1],
#                 [0.0, 1.0],
#                 [-1.0, 0.0],
#             ]
#         )
#
#     def test_when_called_then_neighbors_are_ordered_by_cosine_similarity(self) -> None:
#         # Given
#         expected_ids = [3, 4, 5]
#
#         # When
#         actual_ids = [
#             index for index, _ in most_similar(self.embeddings, 2, 3, exclude=(0, 1))
#         ]
#
#         # Then
#         self.assertEqual(actual_ids, expected_ids)
#
#     def test_when_vectors_differ_only_in_length_then_similarity_is_one(self) -> None:
#         # Given
#         embeddings = torch.tensor([[1.0, 1.0], [5.0, 5.0], [1.0, -1.0]])
#
#         # When
#         (_, actual_score), *_ = most_similar(embeddings, 0, 1, exclude=())
#
#         # Then
#         self.assertAlmostEqual(actual_score, 1.0, places=5)
#
#     def test_when_called_then_the_query_word_is_not_returned(self) -> None:
#         # Given
#         query_id = 3
#
#         # When
#         actual_ids = [index for index, _ in most_similar(self.embeddings, query_id, 5)]
#
#         # Then
#         self.assertNotIn(query_id, actual_ids)
#
#     def test_when_ids_are_excluded_then_they_are_not_returned(self) -> None:
#         # Given
#         exclude = (0, 1)
#
#         # When
#         actual_ids = [
#             index for index, _ in most_similar(self.embeddings, 3, 3, exclude=exclude)
#         ]
#
#         # Then
#         self.assertTrue(set(actual_ids).isdisjoint(exclude))
#
#     def test_when_default_exclusions_apply_then_padding_and_unknown_ids_are_skipped(
#         self,
#     ) -> None:
#         # Given
#         expected_ids = [2, 4, 5]
#
#         # When
#         actual_ids = [index for index, _ in most_similar(self.embeddings, 3, 3)]
#
#         # Then
#         self.assertEqual(actual_ids, expected_ids)
#
#     def test_when_called_then_the_input_embeddings_are_not_modified(self) -> None:
#         # Given
#         expected = self.embeddings.clone()
#
#         # When
#         most_similar(self.embeddings, 2, 3)
#
#         # Then
#         self.assertTrue(torch.equal(self.embeddings, expected))
#
#
# if __name__ == "__main__":
#     unittest.main()
