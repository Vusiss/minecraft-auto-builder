from __future__ import annotations

from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback


class VecNormalizeCheckpointCallback(BaseCallback):
    """Saves VecNormalize running stats alongside every model checkpoint."""

    def __init__(self, save_freq: int, save_path: str, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            self.training_env.save(self.save_path)
            if self.verbose:
                print(f"VecNormalize stats saved → {self.save_path}")
        return True


class EpisodeStatsCallback(BaseCallback):
    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._ep_rewards: list[float] = []
        self._ep_placed:  list[float] = []
        self._ep_steps:   list[int]   = []
        self._ep_step_buf = 0
        self._ep_rew_buf  = 0.0

    def _on_step(self) -> bool:
        self._ep_step_buf += 1
        self._ep_rew_buf  += float(self.locals["rewards"][0])

        aim = float(self.locals["infos"][0].get("aim_on_target", 0.0))
        self.logger.record("episode/aim_on_target", aim)

        if self.locals["dones"][0]:
            info     = self.locals["infos"][0]
            placed   = info.get("placed", 0)
            total    = info.get("total",  1)
            progress = placed / max(total, 1)

            ep_reward = self._ep_rew_buf
            ep_steps  = self._ep_step_buf
            self._ep_rew_buf  = 0.0
            self._ep_step_buf = 0

            self._ep_rewards.append(ep_reward)
            self._ep_placed.append(progress)
            self._ep_steps.append(ep_steps)

            self.logger.record("episode/reward",   ep_reward)
            self.logger.record("episode/progress", progress)
            self.logger.record("episode/placed",   placed)
            self.logger.record("episode/steps",    ep_steps)

            n = len(self._ep_rewards)
            if n % 10 == 0:
                last10_rew = sum(self._ep_rewards[-10:]) / 10
                last10_prg = sum(self._ep_placed[-10:])  / 10
                print(
                    f"  [ep {n:>5}]  "
                    f"reward_10ep={last10_rew:+7.2f}  "
                    f"progress_10ep={last10_prg*100:5.1f}%"
                )

        return True
