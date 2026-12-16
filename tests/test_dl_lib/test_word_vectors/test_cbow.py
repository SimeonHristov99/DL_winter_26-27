# import math
# import unittest
#
# import torch
#
# from dl_lib.optim.optimizers.adam import Adam
# from dl_lib.word_vectors.cbow import Cbow
#
# VOCABULARY_SIZE = 12
# EMBEDDING_SIZE = 8
# WINDOW_WORDS = 4
#
#
# def make_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#     generator = torch.Generator().manual_seed(0)
#     contexts = torch.randint(2, VOCABULARY_SIZE, (6, WINDOW_WORDS), generator=generator)
#     centers = torch.randint(2, VOCABULARY_SIZE, (6,), generator=generator)
#     negatives = torch.randint(2, VOCABULARY_SIZE, (6, 5), generator=generator)
#     return contexts, centers, negatives
#
#
# class TestInit(unittest.TestCase):
#     def test_when_built_then_the_context_table_has_one_row_per_word(self) -> None:
#         # Given
#         expected_shape = (VOCABULARY_SIZE, EMBEDDING_SIZE)
#
#         # When
#         model = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#
#         # Then
#         self.assertEqual(tuple(model.context_embeddings.weight.shape), expected_shape)
#
#     def test_when_built_then_context_vectors_are_small_and_not_all_equal(self) -> None:
#         # Given
#         bound = 0.5 / EMBEDDING_SIZE
#
#         # When
#         weight = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0).context_embeddings.weight
#
#         # Then
#         self.assertLessEqual(weight.abs().max().item(), bound)
#         self.assertGreater(weight.std().item(), 0.0)
#
#     def test_when_built_then_the_center_table_is_zero(self) -> None:
#         # Given
#         expected_shape = (VOCABULARY_SIZE, EMBEDDING_SIZE)
#
#         # When
#         weight = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0).center_embeddings.weight
#
#         # Then
#         self.assertEqual(tuple(weight.shape), expected_shape)
#         self.assertEqual(weight.abs().sum().item(), 0.0)
#
#     def test_when_the_same_seed_is_used_then_the_context_tables_match(self) -> None:
#         # Given
#         first = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=1)
#
#         # When
#         second = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=1)
#
#         # Then
#         self.assertTrue(
#             torch.equal(
#                 first.context_embeddings.weight, second.context_embeddings.weight
#             )
#         )
#
#     def test_when_the_seeds_differ_then_the_context_tables_differ(self) -> None:
#         # Given
#         first = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=1)
#
#         # When
#         second = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=2)
#
#         # Then
#         self.assertFalse(
#             torch.equal(
#                 first.context_embeddings.weight, second.context_embeddings.weight
#             )
#         )
#
#
# class TestForward(unittest.TestCase):
#     def test_when_untrained_then_loss_is_one_plus_five_times_ln_two(self) -> None:
#         # Given
#         model = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         contexts, centers, negatives = make_batch()
#         expected = 6 * math.log(2)
#
#         # When
#         actual = model(contexts, centers, negatives)["loss"].item()
#
#         # Then
#         self.assertAlmostEqual(actual, expected, places=5)
#
#     def test_when_called_then_the_context_vectors_are_averaged_not_summed(self) -> None:
#         # Given
#         model = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         model.context_embeddings.weight.data.fill_(1.0)
#         model.center_embeddings.weight.data[5] = 0.1
#         contexts = torch.full((1, WINDOW_WORDS), 3)
#         centers = torch.tensor([5])
#         negatives = torch.full((1, 5), 7)
#         score = EMBEDDING_SIZE * 0.1
#         expected = math.log1p(math.exp(-score)) + 5 * math.log(2)
#
#         # When
#         actual = model(contexts, centers, negatives)["loss"].item()
#
#         # Then
#         self.assertAlmostEqual(actual, expected, places=5)
#
#     def test_when_the_context_order_changes_then_the_loss_stays_the_same(self) -> None:
#         # Given
#         model = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         model.center_embeddings.weight.data.normal_(0, 0.1)
#         contexts, centers, negatives = make_batch()
#         expected = model(contexts, centers, negatives)["loss"].item()
#
#         # When
#         actual = model(contexts.flip(dims=[1]), centers, negatives)["loss"].item()
#
#         # Then
#         self.assertAlmostEqual(actual, expected, places=5)
#
#     def test_when_called_then_the_loss_is_finite(self) -> None:
#         # Given
#         model = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         contexts, centers, negatives = make_batch()
#
#         # When
#         loss = model(contexts, centers, negatives)["loss"]
#
#         # Then
#         self.assertEqual(loss.dim(), 0)
#         self.assertTrue(bool(torch.isfinite(loss)))
#
#     def test_when_the_loss_is_back_propagated_then_every_parameter_gets_a_gradient(
#         self,
#     ) -> None:
#         # Given
#         model = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         contexts, centers, negatives = make_batch()
#         model.center_embeddings.weight.data.normal_(0, 0.1)
#
#         # When
#         model(contexts, centers, negatives)["loss"].backward()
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
#         model = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         optimizer = Adam(list(model.parameters()), lr=0.05)
#         contexts, centers, negatives = make_batch()
#         initial = model(contexts, centers, negatives)["loss"].item()
#
#         # When
#         for _ in range(20):
#             optimizer.zero_grad()
#             model(contexts, centers, negatives)["loss"].backward()
#             optimizer.step()
#         final = model(contexts, centers, negatives)["loss"].item()
#
#         # Then
#         self.assertFalse(math.isnan(final))
#         self.assertLess(final, initial)
#
#
# class TestGetEmbeddings(unittest.TestCase):
#     def test_when_called_then_the_context_table_comes_back_as_a_detached_copy(
#         self,
#     ) -> None:
#         # Given
#         model = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         expected = model.context_embeddings.weight.detach().clone()
#
#         # When
#         actual = model.get_embeddings()
#         actual += 1.0
#
#         # Then
#         self.assertFalse(actual.requires_grad)
#         self.assertTrue(torch.equal(model.context_embeddings.weight, expected))
#
#     def test_when_called_then_the_table_has_one_row_per_word_on_the_cpu(self) -> None:
#         # Given
#         model = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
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
