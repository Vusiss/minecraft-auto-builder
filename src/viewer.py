from __future__ import annotations

import numpy as np
import pygame


class Viewer:
    def __init__(
        self,
        width: int = 320,
        height: int = 180,
        scale: int = 3,
        title: str = "Craftground — agent preview",
    ):
        self.w = width * scale
        self.h = height * scale
        self.scale = scale
        self._closed = False

        pygame.init()
        self.screen = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()

    def show(self, frame: np.ndarray, fps_limit: int = 60) -> bool:
        if self._closed:
            return False

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._closed = True
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self._closed = True
                return False

        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

        surf = pygame.surfarray.make_surface(frame.transpose(1, 0, 2))
        if self.scale != 1:
            surf = pygame.transform.scale(surf, (self.w, self.h))

        self.screen.blit(surf, (0, 0))
        pygame.display.flip()
        self.clock.tick(fps_limit)
        return True

    def close(self) -> None:
        if not self._closed:
            pygame.quit()
            self._closed = True

    def __enter__(self) -> Viewer:
        return self

    def __exit__(self, *_) -> None:
        self.close()
