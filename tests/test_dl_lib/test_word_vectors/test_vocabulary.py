# import unittest
#
# from dl_lib.word_vectors.vocabulary import (
#     PAD_ID,
#     PAD_TOKEN,
#     UNK_ID,
#     UNK_TOKEN,
#     Vocabulary,
#     tokenize,
# )
#
#
# class TestTokenize(unittest.TestCase):
#     def test_when_text_has_capitals_and_punctuation_then_lowercase_words_remain(
#         self,
#     ) -> None:
#         # Given
#         text = "The King, the QUEEN."
#         expected_tokens = ["the", "king", "the", "queen"]
#
#         # When
#         actual_tokens = tokenize(text)
#
#         # Then
#         self.assertEqual(actual_tokens, expected_tokens)
#
#     def test_when_word_has_an_inner_apostrophe_then_it_stays_one_word(self) -> None:
#         # Given
#         text = "I don't know"
#         expected_tokens = ["i", "don't", "know"]
#
#         # When
#         actual_tokens = tokenize(text)
#
#         # Then
#         self.assertEqual(actual_tokens, expected_tokens)
#
#     def test_when_text_has_digits_then_they_are_dropped(self) -> None:
#         # Given
#         text = "In 2011 it sold 3 million copies"
#         expected_tokens = ["in", "it", "sold", "million", "copies"]
#
#         # When
#         actual_tokens = tokenize(text)
#
#         # Then
#         self.assertEqual(actual_tokens, expected_tokens)
#
#     def test_when_text_has_html_line_breaks_then_they_separate_words(self) -> None:
#         # Given
#         text = "good.<br /><br />Really good<br/>film"
#         expected_tokens = ["good", "really", "good", "film"]
#
#         # When
#         actual_tokens = tokenize(text)
#
#         # Then
#         self.assertEqual(actual_tokens, expected_tokens)
#
#     def test_when_text_has_a_wikitext_unknown_marker_then_it_is_one_token(self) -> None:
#         # Given
#         text = "the <unk> river"
#         expected_tokens = ["the", UNK_TOKEN, "river"]
#
#         # When
#         actual_tokens = tokenize(text)
#
#         # Then
#         self.assertEqual(actual_tokens, expected_tokens)
#
#     def test_when_text_has_wikitext_spacing_markers_then_only_words_remain(
#         self,
#     ) -> None:
#         # Given
#         text = "a role @-@ playing game , lit ."
#         expected_tokens = ["a", "role", "playing", "game", "lit"]
#
#         # When
#         actual_tokens = tokenize(text)
#
#         # Then
#         self.assertEqual(actual_tokens, expected_tokens)
#
#
# class TestInit(unittest.TestCase):
#     def test_when_built_then_padding_and_unknown_take_ids_zero_and_one(self) -> None:
#         # Given
#         tokens = ["a", "a", "b"]
#
#         # When
#         vocabulary = Vocabulary(tokens, min_count=1)
#
#         # Then
#         self.assertEqual(PAD_ID, 0)
#         self.assertEqual(UNK_ID, 1)
#         self.assertEqual(vocabulary.words[:2], [PAD_TOKEN, UNK_TOKEN])
#
#     def test_when_built_then_words_follow_in_order_of_falling_count(self) -> None:
#         # Given
#         tokens = ["b", "a", "a", "c", "c", "c"]
#         expected_words = [PAD_TOKEN, UNK_TOKEN, "c", "a", "b"]
#
#         # When
#         vocabulary = Vocabulary(tokens, min_count=1)
#
#         # Then
#         self.assertEqual(vocabulary.words, expected_words)
#
#     def test_when_counts_tie_then_the_word_seen_first_comes_first(self) -> None:
#         # Given
#         tokens = ["x", "y", "y", "x"]
#         expected_words = [PAD_TOKEN, UNK_TOKEN, "x", "y"]
#
#         # When
#         vocabulary = Vocabulary(tokens, min_count=1)
#
#         # Then
#         self.assertEqual(vocabulary.words, expected_words)
#
#     def test_when_word_count_equals_min_count_then_it_is_kept(self) -> None:
#         # Given
#         tokens = ["a"] * 3 + ["b"] * 2
#         min_count = 3
#
#         # When
#         vocabulary = Vocabulary(tokens, min_count=min_count)
#
#         # Then
#         self.assertIn("a", vocabulary.word_to_id)
#         self.assertNotIn("b", vocabulary.word_to_id)
#
#     def test_when_words_are_dropped_then_their_counts_go_to_the_unknown_id(
#         self,
#     ) -> None:
#         # Given
#         tokens = ["a"] * 3 + ["b"] * 2 + ["c"]
#         expected_counts = [0, 3, 3]
#
#         # When
#         vocabulary = Vocabulary(tokens, min_count=3)
#
#         # Then
#         self.assertEqual(vocabulary.counts, expected_counts)
#
#     def test_when_corpus_has_a_literal_unknown_marker_then_it_counts_as_unknown(
#         self,
#     ) -> None:
#         # Given
#         tokens = ["a", "a", UNK_TOKEN, UNK_TOKEN, UNK_TOKEN]
#         expected_counts = [0, 3, 2]
#
#         # When
#         vocabulary = Vocabulary(tokens, min_count=1)
#
#         # Then
#         self.assertEqual(vocabulary.counts, expected_counts)
#         self.assertEqual(vocabulary.words, [PAD_TOKEN, UNK_TOKEN, "a"])
#
#
# class TestLen(unittest.TestCase):
#     def test_when_built_then_length_counts_the_two_special_tokens_and_the_kept_words(
#         self,
#     ) -> None:
#         # Given
#         tokens = ["a", "a", "b", "c"]
#         expected_length = 3
#
#         # When
#         actual_length = len(Vocabulary(tokens, min_count=2))
#
#         # Then
#         self.assertEqual(actual_length, expected_length)
#
#     def test_when_every_word_is_dropped_then_only_the_two_special_tokens_remain(
#         self,
#     ) -> None:
#         # Given
#         tokens = ["a", "b", "c"]
#         expected_length = 2
#
#         # When
#         actual_length = len(Vocabulary(tokens, min_count=2))
#
#         # Then
#         self.assertEqual(actual_length, expected_length)
#
#
# class TestEncode(unittest.TestCase):
#     def test_when_words_are_known_then_ids_follow_the_vocabulary(self) -> None:
#         # Given
#         vocabulary = Vocabulary(["b", "a", "a"], min_count=1)
#         expected_ids = [2, 3, 2]
#
#         # When
#         actual_ids = vocabulary.encode(["a", "b", "a"])
#
#         # Then
#         self.assertEqual(actual_ids, expected_ids)
#
#     def test_when_a_word_is_unknown_then_it_maps_to_the_unknown_id(self) -> None:
#         # Given
#         vocabulary = Vocabulary(["a", "a"], min_count=1)
#         expected_ids = [2, UNK_ID]
#
#         # When
#         actual_ids = vocabulary.encode(["a", "zebra"])
#
#         # Then
#         self.assertEqual(actual_ids, expected_ids)
#
#     def test_when_unknown_words_are_dropped_then_they_leave_no_id(self) -> None:
#         # Given
#         vocabulary = Vocabulary(["a", "a"], min_count=1)
#         expected_ids = [2, 2]
#
#         # When
#         actual_ids = vocabulary.encode(["a", "zebra", "a"], drop_unknown=True)
#
#         # Then
#         self.assertEqual(actual_ids, expected_ids)
#
#
# class TestDecode(unittest.TestCase):
#     def test_when_ids_come_from_encode_then_decode_returns_the_words(self) -> None:
#         # Given
#         vocabulary = Vocabulary(["b", "a", "a"], min_count=1)
#         expected_words = ["a", "b", UNK_TOKEN]
#
#         # When
#         actual_words = vocabulary.decode(vocabulary.encode(["a", "b", "zebra"]))
#
#         # Then
#         self.assertEqual(actual_words, expected_words)
#
#     def test_when_ids_are_special_then_decode_returns_the_special_tokens(self) -> None:
#         # Given
#         vocabulary = Vocabulary(["a", "a"], min_count=1)
#         expected_words = [PAD_TOKEN, UNK_TOKEN]
#
#         # When
#         actual_words = vocabulary.decode([PAD_ID, UNK_ID])
#
#         # Then
#         self.assertEqual(actual_words, expected_words)
#
#     def test_when_ids_are_out_of_order_then_decode_keeps_their_order(self) -> None:
#         # Given
#         vocabulary = Vocabulary(["b", "a", "a"], min_count=1)
#         expected_words = ["b", "a", "b"]
#
#         # When
#         actual_words = vocabulary.decode([3, 2, 3])
#
#         # Then
#         self.assertEqual(actual_words, expected_words)
