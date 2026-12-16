# import unittest
#
# from dl_lib.optim.optimizers.adam import Adam
# from dl_lib.seq2seq.data import make_reversal_splits
# from dl_lib.seq2seq.model import EncoderDecoder
# from dl_lib.seq2seq.training import train_encoder_decoder
#
#
# def make_setup(attention: bool = False) -> tuple[EncoderDecoder, Adam]:
#     model = EncoderDecoder(
#         embedding_size=8, hidden_size=16, attention=attention, seed=0
#     )
#     return model, Adam(list(model.parameters()), lr=0.01)
#
#
# class TestTrainEncoderDecoder(unittest.TestCase):
#     def test_when_trained_on_one_small_batch_then_the_loss_falls(self) -> None:
#         # Arrange
#         (split,) = make_reversal_splits([8], seed=0)
#         model, optimizer = make_setup()
#
#         # Act
#         history = train_encoder_decoder(model, optimizer, split, steps=60, batch_size=8)
#
#         # Assert
#         self.assertLess(history["loss"][-1], history["loss"][0] / 2)
#
#     def test_when_called_then_it_records_a_loss_and_a_gradient_norm_per_step(
#         self,
#     ) -> None:
#         # Arrange
#         (split,) = make_reversal_splits([8], seed=0)
#         model, optimizer = make_setup()
#         expected = (5, 5)
#
#         # Act
#         history = train_encoder_decoder(model, optimizer, split, steps=5, batch_size=4)
#
#         # Assert
#         actual = (len(history["loss"]), len(history["grad_norm"]))
#         self.assertEqual(expected, actual)
#
#     def test_when_the_clip_norm_is_set_then_the_recorded_norm_is_the_one_before_clipping(
#         self,
#     ) -> None:
#         # Arrange
#         (split,) = make_reversal_splits([8], seed=0)
#         unclipped_model, unclipped_optimizer = make_setup()
#         clipped_model, clipped_optimizer = make_setup()
#         expected = train_encoder_decoder(
#             unclipped_model, unclipped_optimizer, split, steps=1, batch_size=4
#         )["grad_norm"]
#
#         # Act
#         actual = train_encoder_decoder(
#             clipped_model,
#             clipped_optimizer,
#             split,
#             steps=1,
#             batch_size=4,
#             clip_norm=1e-3,
#         )["grad_norm"]
#
#         # Assert
#         self.assertAlmostEqual(expected[0], actual[0], places=4)
#
#     def test_when_a_validation_split_is_given_then_it_is_scored_every_eval_every_steps(
#         self,
#     ) -> None:
#         # Arrange
#         train, validation = make_reversal_splits([8, 4], seed=0)
#         model, optimizer = make_setup(attention=True)
#         expected = [2, 4]
#
#         # Act
#         history = train_encoder_decoder(
#             model,
#             optimizer,
#             train,
#             steps=4,
#             batch_size=4,
#             validation_split=validation,
#             eval_every=2,
#         )
#
#         # Assert
#         self.assertEqual(expected, history["validation_step"])
#         self.assertEqual(2, len(history["validation_exact_match"]))
#
#     def test_when_the_seed_is_the_same_then_the_losses_are_the_same(self) -> None:
#         # Arrange
#         (split,) = make_reversal_splits([8], seed=0)
#         first_model, first_optimizer = make_setup()
#         second_model, second_optimizer = make_setup()
#         expected = train_encoder_decoder(
#             first_model, first_optimizer, split, steps=3, batch_size=4, seed=1
#         )["loss"]
#
#         # Act
#         actual = train_encoder_decoder(
#             second_model, second_optimizer, split, steps=3, batch_size=4, seed=1
#         )["loss"]
#
#         # Assert
#         self.assertEqual(expected, actual)
#
#     def test_when_no_validation_split_is_given_then_nothing_is_scored(self) -> None:
#         # Arrange
#         (split,) = make_reversal_splits([8], seed=0)
#         model, optimizer = make_setup()
#
#         # Act
#         history = train_encoder_decoder(
#             model, optimizer, split, steps=2, batch_size=4, eval_every=1
#         )
#
#         # Assert
#         self.assertEqual([], history["validation_step"])
#
#
# if __name__ == "__main__":
#     unittest.main()
