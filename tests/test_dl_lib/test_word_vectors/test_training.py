# import unittest
#
# import torch
#
# from dl_lib.optim.optimizers.adam import Adam
# from dl_lib.word_vectors.cbow import Cbow
# from dl_lib.word_vectors.functional import make_negative_distribution
# from dl_lib.word_vectors.skipgram import SkipGram
# from dl_lib.word_vectors.training import train_word_vectors
#
# VOCABULARY_SIZE = 12
# EMBEDDING_SIZE = 8
#
#
# def make_skipgram_examples() -> tuple[torch.Tensor, torch.Tensor]:
#     centers = torch.tensor([2, 3, 4, 5, 6, 7], dtype=torch.int32)
#     contexts = torch.tensor([3, 2, 5, 4, 7, 6], dtype=torch.int32)
#     return centers, contexts
#
#
# def make_cbow_examples() -> tuple[torch.Tensor, torch.Tensor]:
#     contexts = torch.tensor(
#         [[2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8]], dtype=torch.int32
#     )
#     centers = torch.tensor([9, 10, 11, 2], dtype=torch.int32)
#     return contexts, centers
#
#
# class TestTrainWordVectors(unittest.TestCase):
#     def test_when_called_then_it_returns_one_loss_per_step(self) -> None:
#         # Given
#         model = SkipGram(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         optimizer = Adam(list(model.parameters()), lr=0.05)
#         distribution = make_negative_distribution([0, 0] + [10] * 10)
#         steps = 7
#
#         # When
#         losses = train_word_vectors(
#             model,
#             optimizer,
#             make_skipgram_examples(),
#             distribution,
#             steps,
#             batch_size=4,
#         )
#
#         # Then
#         self.assertEqual(len(losses), steps)
#
#     def test_when_called_then_the_loss_falls_below_its_starting_value(self) -> None:
#         # Given
#         model = SkipGram(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         optimizer = Adam(list(model.parameters()), lr=0.05)
#         distribution = make_negative_distribution([0, 0] + [10] * 10)
#
#         # When
#         losses = train_word_vectors(
#             model, optimizer, make_skipgram_examples(), distribution, 60, batch_size=4
#         )
#
#         # Then
#         self.assertLess(sum(losses[-5:]) / 5, losses[0])
#
#     def test_when_the_seed_is_the_same_then_the_losses_repeat(self) -> None:
#         # Given
#         distribution = make_negative_distribution([0, 0] + [10] * 10)
#
#         def run() -> list[float]:
#             model = SkipGram(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#             optimizer = Adam(list(model.parameters()), lr=0.05)
#             return train_word_vectors(
#                 model,
#                 optimizer,
#                 make_skipgram_examples(),
#                 distribution,
#                 5,
#                 batch_size=4,
#                 seed=9,
#             )
#
#         # When
#         first, second = run(), run()
#
#         # Then
#         self.assertEqual(first, second)
#
#     def test_when_given_context_windows_then_the_loss_falls_below_its_starting_value(
#         self,
#     ) -> None:
#         # Given
#         model = Cbow(VOCABULARY_SIZE, EMBEDDING_SIZE, seed=0)
#         optimizer = Adam(list(model.parameters()), lr=0.05)
#         distribution = make_negative_distribution([0, 0] + [10] * 10)
#
#         # When
#         losses = train_word_vectors(
#             model, optimizer, make_cbow_examples(), distribution, 60, batch_size=4
#         )
#
#         # Then
#         self.assertLess(sum(losses[-5:]) / 5, losses[0])
#
#
# if __name__ == "__main__":
#     unittest.main()
