# import unittest
#
# import torch
#
# from dl_lib.seq2seq.data import (
#     EOS_ID,
#     MAX_LENGTH,
#     PAD_ID,
#     VOCABULARY_SIZE,
#     make_reversal_split,
# )
# from dl_lib.seq2seq.model import EncoderDecoder
#
# HIDDEN_SIZE = 8
# STRINGS = [(1, 2, 3, 4), (5, 6, 7, 8, 9, 0)]
#
#
# def make_model(attention: bool = False, seed: int = 0) -> EncoderDecoder:
#     return EncoderDecoder(
#         embedding_size=6, hidden_size=HIDDEN_SIZE, attention=attention, seed=seed
#     )
#
#
# class TestInit(unittest.TestCase):
#     def test_when_the_seed_is_the_same_then_the_weights_are_the_same(self) -> None:
#         # Arrange
#         expected = make_model(seed=3).state_dict()
#
#         # Act
#         actual = make_model(seed=3).state_dict()
#
#         # Assert
#         for name, weight in expected.items():
#             with self.subTest(name):
#                 self.assertTrue(torch.equal(weight, actual[name]))
#
#     def test_when_attention_is_added_then_every_shared_weight_is_unchanged(
#         self,
#     ) -> None:
#         # Arrange
#         fixed = make_model(attention=False).state_dict()
#
#         # Act
#         attentive = make_model(attention=True).state_dict()
#
#         # Assert
#         for name, weight in fixed.items():
#             with self.subTest(name):
#                 self.assertTrue(torch.equal(weight, attentive[name]))
#
#     def test_when_attention_is_off_then_there_is_no_scorer(self) -> None:
#         # Arrange / Act
#         model = make_model(attention=False)
#
#         # Assert
#         self.assertIsNone(model.scorer)
#
#     def test_when_built_with_a_seed_then_the_global_random_state_is_untouched(
#         self,
#     ) -> None:
#         # Arrange
#         torch.manual_seed(5)
#         expected = torch.rand(1)
#         torch.manual_seed(5)
#
#         # Act
#         make_model(seed=1)
#
#         # Assert
#         actual = torch.rand(1)
#         self.assertTrue(torch.equal(expected, actual))
#
#     def test_when_built_without_a_seed_then_it_still_builds(self) -> None:
#         # Arrange / Act
#         model = EncoderDecoder(embedding_size=6, hidden_size=HIDDEN_SIZE)
#
#         # Assert
#         self.assertFalse(model.attention)
#
#
# class TestEncode(unittest.TestCase):
#     def test_when_called_then_the_final_state_is_the_state_at_the_last_real_step(
#         self,
#     ) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#         model = make_model()
#
#         # Act
#         states, final_state = model.encode(split.sources, split.lengths)
#
#         # Assert
#         self.assertTrue(torch.equal(states[0, 3], final_state[0]))
#         self.assertTrue(torch.equal(states[1, 5], final_state[1]))
#
#     def test_when_the_padding_is_wider_then_the_final_state_is_the_same(self) -> None:
#         # Arrange
#         narrow = make_reversal_split(STRINGS, max_length=8)
#         wide = make_reversal_split(STRINGS, max_length=MAX_LENGTH)
#         model = make_model()
#         expected = model.encode(narrow.sources, narrow.lengths)[1]
#
#         # Act
#         actual = model.encode(wide.sources, wide.lengths)[1]
#
#         # Assert
#         self.assertTrue(torch.allclose(expected, actual, atol=1e-6))
#
#
# class TestDecodeStep(unittest.TestCase):
#     def test_when_called_then_the_logits_have_one_vector_per_sequence(self) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#         model = make_model()
#         states, final_state = model.encode(split.sources, split.lengths)
#         expected = (2, VOCABULARY_SIZE)
#
#         # Act
#         logits, _, _ = model.decode_step(
#             split.decoder_inputs[:, 0], final_state, states, final_state, split.lengths
#         )
#
#         # Assert
#         actual = tuple(logits.shape)
#         self.assertEqual(expected, actual)
#
#     def test_when_called_then_the_new_state_has_one_vector_per_sequence(self) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#         model = make_model()
#         states, final_state = model.encode(split.sources, split.lengths)
#         expected = (2, HIDDEN_SIZE)
#
#         # Act
#         _, hidden, _ = model.decode_step(
#             split.decoder_inputs[:, 0], final_state, states, final_state, split.lengths
#         )
#
#         # Assert
#         actual = tuple(hidden.shape)
#         self.assertEqual(expected, actual)
#
#     def test_when_attention_is_off_then_there_are_no_weights(self) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#         model = make_model(attention=False)
#         states, final_state = model.encode(split.sources, split.lengths)
#
#         # Act
#         _, _, weights = model.decode_step(
#             split.decoder_inputs[:, 0], final_state, states, final_state, split.lengths
#         )
#
#         # Assert
#         self.assertIsNone(weights)
#
#     def test_when_attention_is_on_then_there_is_one_weight_per_source_step(
#         self,
#     ) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#         model = make_model(attention=True)
#         states, final_state = model.encode(split.sources, split.lengths)
#         expected = tuple(split.sources.shape)
#
#         # Act
#         _, _, weights = model.decode_step(
#             split.decoder_inputs[:, 0], final_state, states, final_state, split.lengths
#         )
#
#         # Assert
#         assert weights is not None
#         self.assertEqual(expected, tuple(weights.shape))
#
#
# class TestForward(unittest.TestCase):
#     def test_when_called_then_the_logits_have_one_vector_per_output_step(self) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#         model = make_model()
#         expected = (2, MAX_LENGTH + 1, VOCABULARY_SIZE)
#
#         # Act
#         output = model(split.sources, split.lengths, split.decoder_inputs)
#
#         # Assert
#         actual = tuple(output["logits"].shape)
#         self.assertEqual(expected, actual)
#
#     def test_when_no_targets_are_given_then_there_is_no_loss(self) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#
#         # Act
#         output = make_model()(split.sources, split.lengths, split.decoder_inputs)
#
#         # Assert
#         self.assertNotIn("loss", output)
#
#     def test_when_untrained_then_the_loss_is_near_the_log_of_the_vocabulary(
#         self,
#     ) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#         expected = torch.log(torch.tensor(float(VOCABULARY_SIZE))).item()
#
#         # Act
#         output = make_model()(
#             split.sources, split.lengths, split.decoder_inputs, split.targets
#         )
#
#         # Assert
#         self.assertAlmostEqual(expected, output["loss"].item(), delta=0.5)
#
#     def test_when_the_padding_is_wider_then_the_loss_is_the_same(self) -> None:
#         # Arrange
#         narrow = make_reversal_split(STRINGS, max_length=8)
#         wide = make_reversal_split(STRINGS, max_length=MAX_LENGTH)
#         model = make_model(attention=True)
#         expected = model(
#             narrow.sources, narrow.lengths, narrow.decoder_inputs, narrow.targets
#         )["loss"]
#
#         # Act
#         actual = model(wide.sources, wide.lengths, wide.decoder_inputs, wide.targets)[
#             "loss"
#         ]
#
#         # Assert
#         self.assertTrue(torch.allclose(expected, actual, atol=1e-5))
#
#     def test_when_attention_is_on_then_there_is_one_weight_row_per_output_step(
#         self,
#     ) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#         model = make_model(attention=True)
#         expected = (2, MAX_LENGTH + 1, MAX_LENGTH)
#
#         # Act
#         output = model(split.sources, split.lengths, split.decoder_inputs)
#
#         # Assert
#         actual = tuple(output["attention"].shape)
#         self.assertEqual(expected, actual)
#
#     def test_when_attention_is_off_then_there_are_no_weights(self) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#
#         # Act
#         output = make_model(attention=False)(
#             split.sources, split.lengths, split.decoder_inputs
#         )
#
#         # Assert
#         self.assertNotIn("attention", output)
#
#     def test_when_attention_is_on_then_the_weights_sum_to_one_on_the_real_steps(
#         self,
#     ) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#         model = make_model(attention=True)
#
#         # Act
#         weights = model(split.sources, split.lengths, split.decoder_inputs)["attention"]
#
#         # Assert
#         expected = torch.ones(2, MAX_LENGTH + 1)
#         self.assertTrue(torch.allclose(expected, weights.sum(dim=2), atol=1e-5))
#         self.assertEqual(0.0, weights[0, :, 4:].abs().sum().item())
#
#     def test_when_attention_is_on_then_the_weights_change_between_output_steps(
#         self,
#     ) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#         model = make_model(attention=True)
#
#         # Act
#         weights = model(split.sources, split.lengths, split.decoder_inputs)["attention"]
#
#         # Assert
#         self.assertFalse(torch.allclose(weights[0, 0], weights[0, 3]))
#
#     def test_when_the_loss_is_computed_then_the_attention_scorer_gets_a_gradient(
#         self,
#     ) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#         model = make_model(attention=True)
#         loss = model(split.sources, split.lengths, split.decoder_inputs, split.targets)[
#             "loss"
#         ]
#
#         # Act
#         loss.backward()
#
#         # Assert
#         assert model.scorer is not None
#         for name, parameter in model.scorer.named_parameters():
#             with self.subTest(name):
#                 assert parameter.grad is not None
#                 self.assertGreater(parameter.grad.abs().sum().item(), 0.0)
#
#
# class TestGenerate(unittest.TestCase):
#     def test_when_called_then_it_writes_the_requested_number_of_tokens(self) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#         expected = (2, 7)
#
#         # Act
#         output = make_model().generate(split.sources, split.lengths, max_steps=7)
#
#         # Assert
#         actual = tuple(output["tokens"].shape)
#         self.assertEqual(expected, actual)
#
#     def test_when_attention_is_on_then_it_also_returns_one_weight_row_per_token(
#         self,
#     ) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#         expected = (2, 7, MAX_LENGTH)
#
#         # Act
#         output = make_model(attention=True).generate(
#             split.sources, split.lengths, max_steps=7
#         )
#
#         # Assert
#         actual = tuple(output["attention"].shape)
#         self.assertEqual(expected, actual)
#
#     def test_when_attention_is_off_then_it_returns_no_weights(self) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#
#         # Act
#         output = make_model().generate(split.sources, split.lengths, max_steps=3)
#
#         # Assert
#         self.assertNotIn("attention", output)
#
#     def test_when_the_padding_is_wider_then_the_tokens_are_the_same(self) -> None:
#         # Arrange
#         narrow = make_reversal_split(STRINGS, max_length=8)
#         wide = make_reversal_split(STRINGS, max_length=MAX_LENGTH)
#         model = make_model(attention=True)
#         expected = model.generate(narrow.sources, narrow.lengths, max_steps=9)["tokens"]
#
#         # Act
#         actual = model.generate(wide.sources, wide.lengths, max_steps=9)["tokens"]
#
#         # Assert
#         self.assertTrue(torch.equal(expected, actual))
#
#     def test_when_a_sequence_writes_eos_then_every_later_position_is_padding(
#         self,
#     ) -> None:
#         # Arrange
#         split = make_reversal_split(STRINGS)
#         model = make_model()
#         with torch.no_grad():
#             model.output_layer.weight.zero_()
#             model.output_layer.bias.zero_()
#             model.output_layer.bias[EOS_ID] = 1.0
#         expected = torch.tensor([[EOS_ID, PAD_ID, PAD_ID, PAD_ID]] * 2)
#
#         # Act
#         actual = model.generate(split.sources, split.lengths, max_steps=4)["tokens"]
#
#         # Assert
#         self.assertTrue(torch.equal(expected, actual))
