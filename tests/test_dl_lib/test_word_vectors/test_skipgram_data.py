# import unittest
#
# import torch
#
# from dl_lib.word_vectors.skipgram_data import make_cbow_examples, make_skipgram_pairs
#
#
# class TestMakeSkipgramPairs(unittest.TestCase):
#     def test_when_window_is_one_then_each_word_pairs_with_its_two_neighbors(
#         self,
#     ) -> None:
#         # Given
#         ids = [10, 11, 12]
#         window = 1
#         expected_pairs = {(10, 11), (11, 10), (11, 12), (12, 11)}
#
#         # When
#         pairs = make_skipgram_pairs(ids, window)
#         actual_pairs = {tuple(pair) for pair in pairs.tolist()}
#
#         # Then
#         self.assertEqual(actual_pairs, expected_pairs)
#         self.assertEqual(len(pairs), len(expected_pairs))
#
#     def test_when_window_is_two_then_words_two_apart_are_paired_but_not_three_apart(
#         self,
#     ) -> None:
#         # Given
#         ids = [0, 1, 2, 3]
#         window = 2
#         expected_pair_count = 10
#
#         # When
#         pairs = make_skipgram_pairs(ids, window)
#         actual_pairs = {tuple(pair) for pair in pairs.tolist()}
#
#         # Then
#         self.assertEqual(len(pairs), expected_pair_count)
#         self.assertIn((0, 2), actual_pairs)
#         self.assertIn((3, 1), actual_pairs)
#         self.assertNotIn((0, 3), actual_pairs)
#         self.assertNotIn((3, 0), actual_pairs)
#
#     def test_when_a_word_repeats_then_every_occurrence_makes_its_own_pairs(
#         self,
#     ) -> None:
#         # Given
#         ids = [5, 5, 5]
#         window = 1
#         expected_pair_count = 4
#
#         # When
#         pairs = make_skipgram_pairs(ids, window)
#
#         # Then
#         self.assertEqual(len(pairs), expected_pair_count)
#
#     def test_when_the_corpus_has_one_word_then_there_are_no_pairs(self) -> None:
#         # Given
#         ids = [7]
#         expected_shape = (0, 2)
#
#         # When
#         pairs = make_skipgram_pairs(ids, 5)
#
#         # Then
#         self.assertEqual(tuple(pairs.shape), expected_shape)
#
#     def test_when_window_exceeds_the_corpus_then_every_ordered_pair_appears_once(
#         self,
#     ) -> None:
#         # Given
#         ids = [0, 1, 2]
#         expected_pair_count = 6
#
#         # When
#         pairs = make_skipgram_pairs(ids, 10)
#
#         # Then
#         self.assertEqual(len(pairs), expected_pair_count)
#
#
# class TestMakeCbowExamples(unittest.TestCase):
#     def test_when_window_is_one_then_each_inner_word_has_its_two_neighbors_as_context(
#         self,
#     ) -> None:
#         # Given
#         ids = [10, 11, 12, 13]
#         window = 1
#         expected_contexts = [[10, 12], [11, 13]]
#         expected_centers = [11, 12]
#
#         # When
#         contexts, centers = make_cbow_examples(ids, window)
#
#         # Then
#         self.assertEqual(contexts.tolist(), expected_contexts)
#         self.assertEqual(centers.tolist(), expected_centers)
#
#     def test_when_window_is_two_then_each_context_holds_four_words_in_reading_order(
#         self,
#     ) -> None:
#         # Given
#         ids = [0, 1, 2, 3, 4, 5]
#         window = 2
#         expected_contexts = [[0, 1, 3, 4], [1, 2, 4, 5]]
#         expected_centers = [2, 3]
#
#         # When
#         contexts, centers = make_cbow_examples(ids, window)
#
#         # Then
#         self.assertEqual(contexts.tolist(), expected_contexts)
#         self.assertEqual(centers.tolist(), expected_centers)
#
#     def test_when_the_corpus_is_too_short_then_there_are_no_examples(self) -> None:
#         # Given
#         ids = [0, 1, 2, 3]
#         window = 2
#
#         # When
#         contexts, centers = make_cbow_examples(ids, window)
#
#         # Then
#         self.assertEqual(tuple(contexts.shape), (0, 4))
#         self.assertEqual(tuple(centers.shape), (0,))
#
#     def test_when_called_then_the_centers_are_a_slice_of_the_corpus(self) -> None:
#         # Given
#         ids = list(range(100, 120))
#         window = 5
#         expected_centers = torch.arange(105, 115)
#
#         # When
#         _, centers = make_cbow_examples(ids, window)
#
#         # Then
#         self.assertTrue(torch.equal(centers.long(), expected_centers))
#
#
# if __name__ == "__main__":
#     unittest.main()
