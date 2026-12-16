# import os
# import tempfile
# import unittest
#
# import torch
#
# from dl_lib.word_vectors.reference import (
#     load_or_build_word_vectors,
#     save_word_vectors,
# )
#
# WORDS = ["<pad>", "<unk>", "the"]
#
#
# def make_vectors() -> torch.Tensor:
#     """Three word vectors of size 2, one per word of `WORDS`."""
#     return torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
#
#
# class TestSaveWordVectors(unittest.TestCase):
#     def test_when_called_then_the_file_holds_the_vectors_and_the_words(self) -> None:
#         # Arrange
#         expected_vectors = make_vectors()
#         with tempfile.TemporaryDirectory() as folder:
#             path = os.path.join(folder, "vectors.pt")
#
#             # Act
#             save_word_vectors(path, expected_vectors, WORDS)
#
#             # Assert
#             stored = torch.load(path)
#         self.assertTrue(torch.equal(expected_vectors, stored["vectors"]))
#         self.assertEqual(WORDS, stored["words"])
#
#     def test_when_the_folder_is_missing_then_it_is_created(self) -> None:
#         # Arrange
#         with tempfile.TemporaryDirectory() as folder:
#             path = os.path.join(folder, "nested", "vectors.pt")
#
#             # Act
#             save_word_vectors(path, make_vectors(), WORDS)
#
#             # Assert
#             self.assertTrue(os.path.exists(path))
#
#     def test_when_the_vectors_track_gradients_then_the_stored_vectors_do_not(
#         self,
#     ) -> None:
#         # Arrange
#         vectors = make_vectors().requires_grad_()
#         with tempfile.TemporaryDirectory() as folder:
#             path = os.path.join(folder, "vectors.pt")
#
#             # Act
#             save_word_vectors(path, vectors, WORDS)
#
#             # Assert
#             stored = torch.load(path)
#         self.assertFalse(stored["vectors"].requires_grad)
#
#
# class TestLoadOrBuildWordVectors(unittest.TestCase):
#     def test_when_the_file_exists_then_its_vectors_are_returned_without_building(
#         self,
#     ) -> None:
#         # Arrange
#         expected = make_vectors()
#         with tempfile.TemporaryDirectory() as folder:
#             path = os.path.join(folder, "vectors.pt")
#             save_word_vectors(path, expected, WORDS)
#
#             def build() -> torch.Tensor:
#                 raise AssertionError("build must not be called")
#
#             # Act
#             actual = load_or_build_word_vectors(path, build, WORDS)
#
#         # Assert
#         self.assertTrue(torch.equal(expected, actual))
#
#     def test_when_the_file_is_missing_then_the_built_vectors_are_returned(
#         self,
#     ) -> None:
#         # Arrange
#         expected = make_vectors()
#         with tempfile.TemporaryDirectory() as folder:
#             path = os.path.join(folder, "vectors.pt")
#
#             # Act
#             actual = load_or_build_word_vectors(path, lambda: expected, WORDS)
#
#         # Assert
#         self.assertTrue(torch.equal(expected, actual))
#
#     def test_when_the_file_is_missing_then_the_built_vectors_are_stored_for_the_next_call(
#         self,
#     ) -> None:
#         # Arrange
#         expected = make_vectors()
#         with tempfile.TemporaryDirectory() as folder:
#             path = os.path.join(folder, "nested", "vectors.pt")
#             load_or_build_word_vectors(path, lambda: expected, WORDS)
#
#             def build() -> torch.Tensor:
#                 raise AssertionError("build must not be called")
#
#             # Act
#             actual = load_or_build_word_vectors(path, build, WORDS)
#
#         # Assert
#         self.assertTrue(torch.equal(expected, actual))
#
#     def test_when_the_stored_words_are_in_another_order_then_it_raises_a_value_error(
#         self,
#     ) -> None:
#         # Arrange
#         with tempfile.TemporaryDirectory() as folder:
#             path = os.path.join(folder, "vectors.pt")
#             save_word_vectors(path, make_vectors(), ["<pad>", "the", "<unk>"])
#
#             # Act / Assert
#             with self.assertRaises(ValueError):
#                 load_or_build_word_vectors(path, make_vectors, WORDS)
#
#     def test_when_the_stored_words_are_fewer_than_the_vocabulary_then_it_raises_a_value_error(
#         self,
#     ) -> None:
#         # Arrange
#         with tempfile.TemporaryDirectory() as folder:
#             path = os.path.join(folder, "vectors.pt")
#             save_word_vectors(path, make_vectors(), WORDS)
#
#             # Act / Assert
#             with self.assertRaises(ValueError):
#                 load_or_build_word_vectors(path, make_vectors, [*WORDS, "of"])
#
#     def test_when_the_built_vectors_have_the_wrong_row_count_then_it_raises_and_stores_nothing(
#         self,
#     ) -> None:
#         # Arrange
#         with tempfile.TemporaryDirectory() as folder:
#             path = os.path.join(folder, "vectors.pt")
#
#             # Act / Assert
#             with self.assertRaises(ValueError):
#                 load_or_build_word_vectors(path, make_vectors, [*WORDS, "of"])
#             self.assertFalse(os.path.exists(path))
