# import unittest
#
# import torch
#
# from dl_lib.seq2seq.attention import AdditiveAttention, masked_softmax
#
# HIDDEN_SIZE = 4
#
#
# def make_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#     """A query per sequence, three sequences of different lengths, five steps each; the steps after the true length hold large values."""
#     generator = torch.Generator().manual_seed(0)
#     query = torch.randn(3, HIDDEN_SIZE, generator=generator)
#     states = torch.randn(3, 5, HIDDEN_SIZE, generator=generator)
#     lengths = torch.tensor([5, 2, 3])
#     for row, length in enumerate(lengths.tolist()):
#         states[row, length:] = 100.0
#     return query, states, lengths
#
#
# class TestMaskedSoftmax(unittest.TestCase):
#     def test_when_called_then_the_weights_of_the_real_steps_sum_to_one(self) -> None:
#         # Arrange
#         scores = torch.tensor([[0.5, -1.0, 2.0, 0.0, 1.0], [3.0, 1.0, 0.0, 0.0, 0.0]])
#         lengths = torch.tensor([5, 2])
#         expected = torch.ones(2)
#
#         # Act
#         weights = masked_softmax(scores, lengths)
#
#         # Assert
#         actual = weights.sum(dim=1)
#         self.assertTrue(torch.allclose(expected, actual, atol=1e-6))
#
#     def test_when_called_then_the_weights_after_the_true_length_are_exactly_zero(
#         self,
#     ) -> None:
#         # Arrange
#         scores = torch.tensor([[0.5, -1.0, 2.0, 9.0, 9.0], [3.0, 1.0, 9.0, 9.0, 9.0]])
#         lengths = torch.tensor([3, 2])
#         expected = torch.zeros(5)
#
#         # Act
#         weights = masked_softmax(scores, lengths)
#
#         # Assert
#         actual = torch.cat([weights[0, 3:], weights[1, 2:]])
#         self.assertTrue(torch.equal(expected, actual))
#
#     def test_when_the_scores_are_equal_then_the_real_steps_share_the_weight_evenly(
#         self,
#     ) -> None:
#         # Arrange
#         scores = torch.zeros(1, 5)
#         lengths = torch.tensor([4])
#         expected = torch.tensor([[0.25, 0.25, 0.25, 0.25, 0.0]])
#
#         # Act
#         actual = masked_softmax(scores, lengths)
#
#         # Assert
#         self.assertTrue(torch.allclose(expected, actual))
#
#
# class TestInit(unittest.TestCase):
#     def test_when_built_then_the_query_and_key_layers_map_hidden_to_hidden(
#         self,
#     ) -> None:
#         # Arrange
#         expected = (HIDDEN_SIZE, HIDDEN_SIZE)
#
#         # Act
#         attention = AdditiveAttention(HIDDEN_SIZE)
#
#         # Assert
#         self.assertEqual(expected, tuple(attention.query_layer.weight.shape))
#         self.assertEqual(expected, tuple(attention.key_layer.weight.shape))
#
#     def test_when_built_then_the_score_layer_maps_hidden_to_one_score(self) -> None:
#         # Arrange
#         expected = (1, HIDDEN_SIZE)
#
#         # Act
#         attention = AdditiveAttention(HIDDEN_SIZE)
#
#         # Assert
#         actual = tuple(attention.score_layer.weight.shape)
#         self.assertEqual(expected, actual)
#
#
# class TestForward(unittest.TestCase):
#     def test_when_called_then_the_context_has_one_vector_per_sequence(self) -> None:
#         # Arrange
#         query, states, lengths = make_inputs()
#         attention = AdditiveAttention(HIDDEN_SIZE)
#         expected = (3, HIDDEN_SIZE)
#
#         # Act
#         context, _ = attention(query, states, lengths)
#
#         # Assert
#         actual = tuple(context.shape)
#         self.assertEqual(expected, actual)
#
#     def test_when_called_then_the_weights_have_one_entry_per_source_step(self) -> None:
#         # Arrange
#         query, states, lengths = make_inputs()
#         attention = AdditiveAttention(HIDDEN_SIZE)
#         expected = (3, 5)
#
#         # Act
#         _, weights = attention(query, states, lengths)
#
#         # Assert
#         actual = tuple(weights.shape)
#         self.assertEqual(expected, actual)
#
#     def test_when_called_then_the_weights_sum_to_one_and_vanish_on_the_padding(
#         self,
#     ) -> None:
#         # Arrange
#         query, states, lengths = make_inputs()
#         attention = AdditiveAttention(HIDDEN_SIZE)
#         expected_sums = torch.ones(3)
#
#         # Act
#         _, weights = attention(query, states, lengths)
#
#         # Assert
#         self.assertTrue(torch.allclose(expected_sums, weights.sum(dim=1), atol=1e-6))
#         self.assertEqual(0.0, weights[1, 2:].abs().sum().item())
#
#     def test_when_called_then_the_context_is_the_weighted_sum_of_the_real_states(
#         self,
#     ) -> None:
#         # Arrange
#         query, states, lengths = make_inputs()
#         attention = AdditiveAttention(HIDDEN_SIZE)
#
#         # Act
#         context, weights = attention(query, states, lengths)
#
#         # Assert
#         expected = (weights.unsqueeze(-1) * states).sum(dim=1)
#         self.assertTrue(torch.allclose(expected, context))
#         self.assertLess(context.abs().max().item(), 10.0)
#
#     def test_when_called_then_every_scoring_layer_receives_a_gradient(self) -> None:
#         # Arrange
#         query, states, lengths = make_inputs()
#         attention = AdditiveAttention(HIDDEN_SIZE)
#         context, _ = attention(query, states, lengths)
#
#         # Act
#         context.sum().backward()
#
#         # Assert
#         for name, parameter in attention.named_parameters():
#             with self.subTest(name):
#                 assert parameter.grad is not None
#                 self.assertGreater(parameter.grad.abs().sum().item(), 0.0)
#
#     def test_when_the_queries_differ_then_the_weights_differ(self) -> None:
#         # Arrange
#         query, states, lengths = make_inputs()
#         attention = AdditiveAttention(HIDDEN_SIZE)
#
#         # Act
#         _, weights = attention(query, states, lengths)
#         _, other_weights = attention(query * -1.0, states, lengths)
#
#         # Assert
#         self.assertFalse(torch.allclose(weights, other_weights))
