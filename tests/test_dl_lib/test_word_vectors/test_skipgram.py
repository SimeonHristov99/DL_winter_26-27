# import math
# import unittest
#
# import torch
#
# from dl_lib.optim.optimizers.adam import Adam
# from dl_lib.word_vectors.skipgram import SkipGram
#
# VOCABULARY_SIZE = 12
# EMBEDDING_SIZE = 8
#
#
# def make_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#     generator = torch.Generator().manual_seed(0)
#     centers = torch.randint(2, VOCABULARY_SIZE, (6,), generator=generator)
#     contexts = torch.randint(2, VOCABULARY_SIZE, (6,), generator=generator)
#     negatives = torch.randint(2, VOCABULARY_SIZE, (6, 5), generator=generator)
#     return centers, contexts, negatives
#
#
# class TestInit(unittest.TestCase):
#     def test_when_built_then_the_center_table_has_one_row_per_word(self) -> None:
#         # Given
#         expected_shape = (VOCABULARY_SIZE, EMBEDDING_SIZE)
#
#         # When
#         model = SkipGram(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#
#         # Then
#         self.assertEqual(tuple(model.center_embeddings.weight.shape), expected_shape)
#
#     def test_when_built_then_center_vectors_are_small_and_not_all_equal(self) -> None:
#         # Given
#         bound = 0.5 / EMBEDDING_SIZE
#
#         # When
#         weight = SkipGram(
#             VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0
#         ).center_embeddings.weight
#
#         # Then
#         self.assertLessEqual(weight.abs().max().item(), bound)
#         self.assertGreater(weight.std().item(), 0.0)
#
#     def test_when_built_then_the_context_table_is_zero(self) -> None:
#         # Given
#         expected_shape = (VOCABULARY_SIZE, EMBEDDING_SIZE)
#
#         # When
#         weight = SkipGram(
#             VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0
#         ).context_embeddings.weight
#
#         # Then
#         self.assertEqual(tuple(weight.shape), expected_shape)
#         self.assertEqual(weight.abs().sum().item(), 0.0)
#
#     def test_when_the_same_seed_is_used_then_the_center_tables_match(self) -> None:
#         # Given
#         first = SkipGram(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=1)
#
#         # When
#         second = SkipGram(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=1)
#
#         # Then
#         self.assertTrue(
#             torch.equal(first.center_embeddings.weight, second.center_embeddings.weight)
#         )
#
#     def test_when_the_seeds_differ_then_the_center_tables_differ(self) -> None:
#         # Given
#         first = SkipGram(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=1)
#
#         # When
#         second = SkipGram(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=2)
#
#         # Then
#         self.assertFalse(
#             torch.equal(first.center_embeddings.weight, second.center_embeddings.weight)
#         )
#
#
# class TestForward(unittest.TestCase):
#     def test_when_untrained_then_loss_is_one_plus_five_times_ln_two(self) -> None:
#         # Given
#         model = SkipGram(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         centers, contexts, negatives = make_batch()
#         expected = 6 * math.log(2)
#
#         # When
#         actual = model(centers, contexts, negatives)["loss"].item()
#
#         # Then
#         self.assertAlmostEqual(actual, expected, places=5)
#
#     def test_when_called_then_the_loss_is_finite(self) -> None:
#         # Given
#         model = SkipGram(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         centers, contexts, negatives = make_batch()
#
#         # When
#         loss = model(centers, contexts, negatives)["loss"]
#
#         # Then
#         self.assertEqual(loss.dim(), 0)
#         self.assertTrue(bool(torch.isfinite(loss)))
#
#     def test_when_the_loss_is_back_propagated_then_every_parameter_gets_a_gradient(
#         self,
#     ) -> None:
#         # Given
#         model = SkipGram(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         centers, contexts, negatives = make_batch()
#         model.context_embeddings.weight.data.normal_(0, 0.1)
#
#         # When
#         model(centers, contexts, negatives)["loss"].backward()
#
#         # Then
#         total = 0.0
#         for parameter in model.parameters():
#             assert parameter.grad is not None
#             self.assertFalse(bool(torch.isnan(parameter.grad).any()))
#             total += parameter.grad.abs().sum().item()
#         self.assertGreater(total, 0.0)
#
#     def test_when_trained_on_a_small_batch_then_the_loss_falls(self) -> None:
#         # Given
#         model = SkipGram(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         optimizer = Adam(list(model.parameters()), lr=0.05)
#         centers, contexts, negatives = make_batch()
#         initial = model(centers, contexts, negatives)["loss"].item()
#
#         # When
#         for _ in range(20):
#             optimizer.zero_grad()
#             model(centers, contexts, negatives)["loss"].backward()
#             optimizer.step()
#         final = model(centers, contexts, negatives)["loss"].item()
#
#         # Then
#         self.assertFalse(math.isnan(final))
#         self.assertLess(final, initial)
#
#
# class TestGetEmbeddings(unittest.TestCase):
#     def test_when_called_then_the_center_table_comes_back_as_a_detached_copy(
#         self,
#     ) -> None:
#         # Given
#         model = SkipGram(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         expected = model.center_embeddings.weight.detach().clone()
#
#         # When
#         actual = model.get_embeddings()
#         actual += 1.0
#
#         # Then
#         self.assertFalse(actual.requires_grad)
#         self.assertTrue(torch.equal(model.center_embeddings.weight, expected))
#
#     def test_when_called_then_the_table_has_one_row_per_word_on_the_cpu(self) -> None:
#         # Given
#         model = SkipGram(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         expected_shape = (VOCABULARY_SIZE, EMBEDDING_SIZE)
#
#         # When
#         actual = model.get_embeddings()
#
#         # Then
#         self.assertEqual(tuple(actual.shape), expected_shape)
#         self.assertEqual(actual.device.type, "cpu")
#
#
# if __name__ == "__main__":
#     unittest.main()
