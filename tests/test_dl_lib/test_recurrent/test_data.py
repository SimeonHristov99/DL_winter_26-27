# import os
# import tempfile
# import unittest
#
# import numpy as np
# import torch
#
# from dl_lib.recurrent.data import (
#     CHANNELS,
#     N_CLASSES,
#     _standardize,
#     calculate_majority_class_macro_f1,
#     load_group,
#     make_har_splits,
#     split_subjects,
# )
#
# TRAIN_SUBJECTS = (1, 3, 5, 6, 7, 8)
# TEST_SUBJECTS = (2, 4)
# WINDOWS_PER_SUBJECT = 4
# STEPS = 128
# STANDARDIZATION_TOLERANCE = 1e-4
# SHIFTED_MEAN = 100.0
# SHIFT_FLOOR = 50.0
# DEFAULT_VALIDATION_SUBJECTS = 5
#
#
# def _write_group(
#     root: str, group: str, subjects: tuple[int, ...], offset: float
# ) -> None:
#     """Write a tiny UCI HAR group folder with every signal, label and participant file.
#
#     :param str root: The folder that will hold the group folder.
#     :param str group: Either `"train"` or `"test"`.
#     :param tuple[int, ...] subjects: The participant ids, each given `WINDOWS_PER_SUBJECT` windows.
#     :param float offset: The mean of the random signals.
#     """
#     folder = os.path.join(root, group)
#     os.makedirs(os.path.join(folder, "signals"))
#     subject_ids = np.repeat(subjects, WINDOWS_PER_SUBJECT)
#     count = len(subject_ids)
#     generator = np.random.default_rng(len(group))
#     for channel in CHANNELS:
#         values = offset + generator.normal(size=(count, STEPS))
#         np.savetxt(os.path.join(folder, "signals", f"{channel}_{group}.txt"), values)
#     labels = np.arange(count) % 6 + 1
#     np.savetxt(os.path.join(folder, f"y_{group}.txt"), labels, fmt="%d")
#     np.savetxt(os.path.join(folder, f"subject_{group}.txt"), subject_ids, fmt="%d")
#
#
# def _make_har_root(test_case: unittest.TestCase) -> str:
#     """Write a tiny HAR dataset into a temporary folder that is removed after the test.
#
#     :param unittest.TestCase test_case: The test that owns the folder's lifetime.
#     :return str: The dataset root.
#     """
#     directory = tempfile.TemporaryDirectory()
#     test_case.addCleanup(directory.cleanup)
#     _write_group(directory.name, "train", TRAIN_SUBJECTS, offset=5.0)
#     _write_group(directory.name, "test", TEST_SUBJECTS, offset=5.0)
#     return directory.name
#
#
# class TestLoadGroup(unittest.TestCase):
#     def test_when_loaded_then_the_inputs_have_128_steps_of_6_channels(self) -> None:
#         # Given
#         root = _make_har_root(self)
#         expected_shape = (len(TRAIN_SUBJECTS) * WINDOWS_PER_SUBJECT, 128, 6)
#
#         # When
#         inputs, _, _ = load_group(root, "train")
#
#         # Then
#         self.assertEqual(tuple(inputs.shape), expected_shape)
#
#     def test_when_loaded_then_labels_are_zero_based(self) -> None:
#         # Given
#         root = _make_har_root(self)
#         expected_labels = list(range(6))
#
#         # When
#         _, labels, _ = load_group(root, "test")
#         actual_labels = sorted(set(labels.tolist()))
#
#         # Then
#         self.assertEqual(actual_labels, expected_labels)
#
#     def test_when_loaded_then_every_window_has_its_participant_id(self) -> None:
#         # Given
#         root = _make_har_root(self)
#         expected_subjects = [2] * 4 + [4] * 4
#
#         # When
#         _, _, subjects = load_group(root, "test")
#         actual_subjects = subjects.tolist()
#
#         # Then
#         self.assertEqual(actual_subjects, expected_subjects)
#
#     def test_when_loaded_then_channels_are_stacked_in_the_documented_order(
#         self,
#     ) -> None:
#         # Given
#         root = _make_har_root(self)
#         path = os.path.join(root, "test", "signals", "body_gyro_z_test.txt")
#         np.savetxt(path, np.full((8, STEPS), 9.0))
#         expected_constant_channels = [5]
#
#         # When
#         inputs, _, _ = load_group(root, "test")
#         actual_constant_channels = [
#             channel
#             for channel in range(len(CHANNELS))
#             if bool((inputs[:, :, channel] == 9.0).all())
#         ]
#
#         # Then
#         self.assertEqual(actual_constant_channels, expected_constant_channels)
#
#
# class TestSplitSubjects(unittest.TestCase):
#     def test_when_split_then_validation_has_the_requested_participants(self) -> None:
#         # Given
#         subjects = torch.tensor(TRAIN_SUBJECTS).repeat_interleave(3)
#         expected_sizes = (4, 2)
#
#         # When
#         train_ids, validation_ids = split_subjects(subjects, n_validation=2, seed=0)
#         actual_sizes = (len(train_ids), len(validation_ids))
#
#         # Then
#         self.assertEqual(actual_sizes, expected_sizes)
#
#     def test_when_split_then_the_two_groups_share_no_participant(self) -> None:
#         # Given
#         subjects = torch.tensor(TRAIN_SUBJECTS).repeat_interleave(3)
#         expected_shared_ids: set[int] = set()
#
#         # When
#         train_ids, validation_ids = split_subjects(subjects, n_validation=2, seed=0)
#         actual_shared_ids = set(train_ids) & set(validation_ids)
#
#         # Then
#         self.assertEqual(actual_shared_ids, expected_shared_ids)
#
#     def test_when_split_then_the_two_groups_together_cover_every_participant(
#         self,
#     ) -> None:
#         # Given
#         subjects = torch.tensor(TRAIN_SUBJECTS).repeat_interleave(3)
#         expected_ids = set(TRAIN_SUBJECTS)
#
#         # When
#         train_ids, validation_ids = split_subjects(subjects, n_validation=2, seed=0)
#         actual_ids = set(train_ids) | set(validation_ids)
#
#         # Then
#         self.assertEqual(actual_ids, expected_ids)
#
#     def test_when_the_seed_is_the_same_then_the_split_is_the_same(self) -> None:
#         # Given
#         subjects = torch.tensor(TRAIN_SUBJECTS).repeat_interleave(3)
#         expected_split = split_subjects(subjects, n_validation=2, seed=3)
#
#         # When
#         actual_split = split_subjects(subjects, n_validation=2, seed=3)
#
#         # Then
#         self.assertEqual(actual_split, expected_split)
#
#     def test_when_the_seeds_differ_then_some_seed_picks_other_participants(
#         self,
#     ) -> None:
#         # Given
#         subjects = torch.tensor(TRAIN_SUBJECTS).repeat_interleave(3)
#         expected_minimum_groups = 1
#
#         # When
#         distinct_validation_groups = {
#             tuple(split_subjects(subjects, n_validation=2, seed=seed)[1])
#             for seed in range(6)
#         }
#         actual_group_count = len(distinct_validation_groups)
#
#         # Then
#         self.assertGreater(actual_group_count, expected_minimum_groups)
#
#
# class TestStandardize(unittest.TestCase):
#     def test_when_called_then_each_channel_is_shifted_by_its_mean_and_scaled_by_its_std(
#         self,
#     ) -> None:
#         # Given
#         inputs = torch.tensor([[[3.0, 10.0], [5.0, 20.0]]])
#         mean = torch.tensor([1.0, 10.0])
#         std = torch.tensor([2.0, 5.0])
#         expected_inputs = torch.tensor([[[1.0, 0.0], [2.0, 2.0]]])
#
#         # When
#         actual_inputs = _standardize(inputs, mean, std)
#
#         # Then
#         self.assertTrue(torch.equal(actual_inputs, expected_inputs))
#
#
# class TestMakeHarSplits(unittest.TestCase):
#     def test_when_built_then_no_participant_is_in_two_splits(self) -> None:
#         # Given
#         root = _make_har_root(self)
#         expected_duplicate_count = 0
#
#         # When
#         _, subjects = make_har_splits(root, seed=0, n_validation_subjects=2)
#         participant_ids = [
#             participant
#             for ids in (subjects["train"], subjects["validation"], subjects["test"])
#             for participant in ids
#         ]
#         actual_duplicate_count = len(participant_ids) - len(set(participant_ids))
#
#         # Then
#         self.assertEqual(actual_duplicate_count, expected_duplicate_count)
#
#     def test_when_built_then_the_official_test_participants_are_the_test_split(
#         self,
#     ) -> None:
#         # Given
#         root = _make_har_root(self)
#         expected_participants = sorted(TEST_SUBJECTS)
#
#         # When
#         _, subjects = make_har_splits(root, n_validation_subjects=2)
#         actual_participants = subjects["test"]
#
#         # Then
#         self.assertEqual(actual_participants, expected_participants)
#
#     def test_when_built_then_the_test_split_has_every_window_of_the_test_participants(
#         self,
#     ) -> None:
#         # Given
#         root = _make_har_root(self)
#         expected_windows = len(TEST_SUBJECTS) * WINDOWS_PER_SUBJECT
#
#         # When
#         splits, _ = make_har_splits(root, n_validation_subjects=2)
#         actual_windows = len(splits["test"][1])
#
#         # Then
#         self.assertEqual(actual_windows, expected_windows)
#
#     def test_when_built_then_validation_windows_belong_to_the_validation_participants(
#         self,
#     ) -> None:
#         # Given
#         root = _make_har_root(self)
#         expected_windows = 2 * WINDOWS_PER_SUBJECT
#
#         # When
#         splits, _ = make_har_splits(root, n_validation_subjects=2)
#         actual_windows = len(splits["validation"][1])
#
#         # Then
#         self.assertEqual(actual_windows, expected_windows)
#
#     def test_when_built_then_the_train_inputs_have_zero_mean_per_channel(self) -> None:
#         # Given
#         root = _make_har_root(self)
#         expected_means = torch.zeros(6)
#
#         # When
#         splits, _ = make_har_splits(root, n_validation_subjects=2)
#         actual_means = splits["train"][0].mean(dim=(0, 1))
#
#         # Then
#         torch.testing.assert_close(
#             actual_means, expected_means, atol=STANDARDIZATION_TOLERANCE, rtol=0
#         )
#
#     def test_when_built_then_the_train_inputs_have_unit_std_per_channel(self) -> None:
#         # Given
#         root = _make_har_root(self)
#         expected_stds = torch.ones(6)
#
#         # When
#         splits, _ = make_har_splits(root, n_validation_subjects=2)
#         actual_stds = splits["train"][0].std(dim=(0, 1))
#
#         # Then
#         torch.testing.assert_close(
#             actual_stds, expected_stds, atol=STANDARDIZATION_TOLERANCE, rtol=0
#         )
#
#     def test_when_the_test_distribution_is_shifted_then_it_is_not_renormalized(
#         self,
#     ) -> None:
#         # Given
#         root = _make_har_root(self)
#         shifted = os.path.join(root, "test", "signals", "total_acc_x_test.txt")
#         np.savetxt(
#             shifted, SHIFTED_MEAN + np.random.default_rng(0).normal(size=(8, STEPS))
#         )
#         expected_floor = SHIFT_FLOOR
#
#         # When
#         splits, _ = make_har_splits(root, n_validation_subjects=2)
#         actual_test_mean = float(splits["test"][0][:, :, 0].mean())
#
#         # Then
#         self.assertGreater(actual_test_mean, expected_floor)
#
#     def test_when_the_seed_is_the_same_then_the_splits_are_reproducible(self) -> None:
#         # Given
#         root = _make_har_root(self)
#         expected_splits, _ = make_har_splits(root, seed=1, n_validation_subjects=2)
#
#         # When
#         actual_splits, _ = make_har_splits(root, seed=1, n_validation_subjects=2)
#
#         # Then
#         self.assertTrue(
#             torch.equal(
#                 actual_splits["validation"][0], expected_splits["validation"][0]
#             )
#         )
#
#     def test_when_the_validation_count_is_omitted_then_five_participants_are_set_aside(
#         self,
#     ) -> None:
#         # Given
#         root = _make_har_root(self)
#         expected_count = DEFAULT_VALIDATION_SUBJECTS
#
#         # When
#         _, subjects = make_har_splits(root)
#         actual_count = len(subjects["validation"])
#
#         # Then
#         self.assertEqual(actual_count, expected_count)
#
#     def test_when_the_root_is_omitted_then_the_windows_are_read_from_data_uci_har(
#         self,
#     ) -> None:
#         # Given
#         root = _make_har_root(self)
#         working_directory = tempfile.TemporaryDirectory()
#         self.addCleanup(working_directory.cleanup)
#         os.makedirs(os.path.join(working_directory.name, "DATA"))
#         os.symlink(root, os.path.join(working_directory.name, "DATA", "uci_har"))
#         previous_directory = os.getcwd()
#         self.addCleanup(os.chdir, previous_directory)
#         expected_participants = sorted(TEST_SUBJECTS)
#
#         # When
#         os.chdir(working_directory.name)
#         _, subjects = make_har_splits(n_validation_subjects=2)
#         actual_participants = subjects["test"]
#
#         # Then
#         self.assertEqual(actual_participants, expected_participants)
#
#
# class TestCalculateMajorityClassMacroF1(unittest.TestCase):
#     def test_when_the_classes_are_balanced_then_the_score_is_one_third_over_the_classes(
#         self,
#     ) -> None:
#         # Given
#         labels = torch.tensor([0, 1, 2, 3, 4, 5] * 4)
#         expected_score = (2 * (1 / 6) / (1 + 1 / 6)) / 6
#
#         # When
#         actual_score = calculate_majority_class_macro_f1(labels, labels)
#
#         # Then
#         self.assertAlmostEqual(actual_score, expected_score)
#
#     def test_when_the_majority_class_is_more_common_then_the_score_is_higher(self) -> None:
#         # Given
#         balanced = torch.tensor([0, 1, 2, 3, 4, 5] * 4)
#         skewed = torch.tensor([0] * 19 + [1, 2, 3, 4, 5])
#         expected_score_ceiling = calculate_majority_class_macro_f1(balanced, balanced)
#
#         # When
#         actual_score = calculate_majority_class_macro_f1(skewed, skewed)
#
#         # Then
#         self.assertGreater(actual_score, expected_score_ceiling)
#
#     def test_when_scored_on_other_labels_then_the_training_majority_is_predicted(
#         self,
#     ) -> None:
#         # Given
#         train_labels = torch.tensor([2, 2, 2, 0])
#         labels = torch.tensor([2, 2, 1, 0])
#         expected_score = (2 * 0.5 / 1.5) / 6
#
#         # When
#         actual_score = calculate_majority_class_macro_f1(train_labels, labels)
#
#         # Then
#         self.assertAlmostEqual(actual_score, expected_score)
#
#     def test_when_the_class_count_is_omitted_then_the_score_averages_over_every_activity(
#         self,
#     ) -> None:
#         # Given
#         labels = torch.tensor([0, 0, 1, 2])
#         expected_score = calculate_majority_class_macro_f1(
#             labels, labels, n_classes=N_CLASSES
#         )
#
#         # When
#         actual_score = calculate_majority_class_macro_f1(labels, labels)
#
#         # Then
#         self.assertAlmostEqual(actual_score, expected_score)
#
#     def test_when_the_class_count_is_given_then_the_score_averages_over_that_many_classes(
#         self,
#     ) -> None:
#         # Given
#         labels = torch.tensor([0, 0, 1, 2])
#         expected_score = (2 * 0.5 / 1.5) / 3
#
#         # When
#         actual_score = calculate_majority_class_macro_f1(labels, labels, n_classes=3)
#
#         # Then
#         self.assertAlmostEqual(actual_score, expected_score)
