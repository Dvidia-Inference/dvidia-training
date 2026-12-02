import os
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase, skipUnless

import numpy as np

from dvidia_training.tidy_table_native import NativeTable, PreparedTable


ASSETS = os.environ.get("DVIDIA_TIDY_NATIVE_ASSETS")
SWAP = {"A": "center", "B": "left", "C": "right"}
JITTER = {"A": [.003, -.002], "B": [-.001, .002], "C": [.002, .001]}
GOAL = {"A": ["left"], "B": ["center"], "C": ["right"]}


@skipUnless(ASSETS, "requires pinned PiPER assets and graphics")
class PreparedTableTests(TestCase):
    def test_fresh_state_and_observation_after_previous_episode_moved(self):
        with NativeTable(ASSETS, SWAP, offsets_xy=JITTER) as cold:
            self.assertEqual(cold.observe(), SWAP)
            start_pixels = cold.last_frame.copy()
            start_qpos = cold.data.qpos.copy()
            start_score = cold.score(GOAL)
            cold_move = cold.move("A", "buffer")
            cold.observe()
            end_pixels = cold.last_frame.copy()
            end_qpos = cold.data.qpos.copy()
        with PreparedTable(ASSETS) as session:
            for _ in range(2):
                with session.episode(ASSETS, SWAP, offsets_xy=JITTER) as warm:
                    self.assertIsNone(warm.last_frame)
                    self.assertEqual(warm.observe(), SWAP)
                    np.testing.assert_array_equal(warm.last_frame, start_pixels)
                    np.testing.assert_array_equal(warm.data.qpos, start_qpos)
                    self.assertEqual(warm.score(GOAL), start_score)
                    move = warm.move("A", "buffer")
                    for key in ("verified", "reason", "control_steps", "first_motion_sim_s",
                                "critical_contact_native_ticks", "phases", "peak_lift_m"):
                        self.assertEqual(move[key], cold_move[key], key)
                    warm.observe()
                    np.testing.assert_array_equal(warm.last_frame, end_pixels)
                    np.testing.assert_array_equal(warm.data.qpos, end_qpos)
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    warm.observe()

    def test_session_ownership_and_failed_episode_cleanup(self):
        def open_episode(assets):
            with session.episode(assets, SWAP):
                pass
        with PreparedTable(ASSETS) as session:
            with self.assertRaisesRegex(ValueError, "different asset"):
                open_episode(".")
            with ThreadPoolExecutor(max_workers=1) as pool:
                with self.assertRaisesRegex(RuntimeError, "thread"):
                    pool.submit(open_episode, ASSETS).result()
            with self.assertRaisesRegex(ValueError, "deliberate interruption"):
                with session.episode(ASSETS, SWAP):
                    with self.assertRaisesRegex(RuntimeError, "active"):
                        open_episode(ASSETS)
                    with self.assertRaisesRegex(RuntimeError, "current episode"):
                        session.close()
                    raise ValueError("deliberate interruption")
            open_episode(ASSETS)
        session.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            open_episode(ASSETS)
