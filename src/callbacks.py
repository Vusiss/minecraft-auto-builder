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
    """Statystyki epizodów ze WSZYSTKICH środowisk wektorowych.

    record_mean zamiast record: record nadpisuje wartość, więc do TensorBoard
    trafiał punktowy sample z ostatniego kroku (i tylko z env 0) zamiast
    średniej po krokach/epizodach między dumpami.
    """

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._ep_rewards: list[float] = []
        self._ep_placed:  list[float] = []
        self._rew_bufs:  list[float] | None = None
        self._step_bufs: list[int]   | None = None

    def _on_step(self) -> bool:
        rewards = self.locals["rewards"]
        dones   = self.locals["dones"]
        infos   = self.locals["infos"]

        if self._rew_bufs is None:
            self._rew_bufs  = [0.0] * len(rewards)
            self._step_bufs = [0]   * len(rewards)

        for i, info in enumerate(infos):
            self._rew_bufs[i]  += float(rewards[i])
            self._step_bufs[i] += 1

            if "aim_on_target" in info:
                self.logger.record_mean(
                    "episode/aim_on_target", float(info["aim_on_target"])
                )

            if not dones[i]:
                continue

            placed   = info.get("placed", 0)
            total    = info.get("total",  1)
            progress = placed / max(total, 1)

            ep_reward = self._rew_bufs[i]
            ep_steps  = self._step_bufs[i]
            self._rew_bufs[i]  = 0.0
            self._step_bufs[i] = 0

            self._ep_rewards.append(ep_reward)
            self._ep_placed.append(progress)

            self.logger.record_mean("episode/reward",   ep_reward)
            self.logger.record_mean("episode/progress", progress)
            self.logger.record_mean("episode/placed",   float(placed))
            self.logger.record_mean("episode/steps",    float(ep_steps))
            # Przy puli wielostrukturowej: postęp per budowla pokazuje, czy
            # polityka generalizuje, czy uczy się tylko najłatwiejszych.
            structure = info.get("structure")
            if structure:
                self.logger.record_mean(f"progress_by_structure/{structure}", progress)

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
