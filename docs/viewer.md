# viewer

Pygame-based frame renderer for craftground observations.

**File:** `src/viewer.py`

---

## Overview

Provides the `Viewer` class — a lightweight wrapper around a pygame window that displays single numpy RGB frames. Intended to be called once per `env.step()` to render the agent's point-of-view in real time.

Supports use as a context manager so the window is always closed cleanly even if the loop raises an exception.

---

## `Viewer`

```python
class Viewer
```

### Constructor

```python
Viewer(
    width: int = 320,
    height: int = 180,
    scale: int = 3,
    title: str = "Craftground — agent preview",
)
```

Opens a pygame window immediately. The actual window size is `width * scale` × `height * scale` pixels.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `width` | `int` | `320` | Frame width in pixels before scaling |
| `height` | `int` | `180` | Frame height in pixels before scaling |
| `scale` | `int` | `3` | Integer upscale factor applied to every frame |
| `title` | `str` | `"Craftground — agent preview"` | Window title bar text |

**Example — matching default craftground resolution at 3× zoom:**

```python
viewer = Viewer(width=320, height=180, scale=3)
```

---

### Methods

#### `show`

```python
def show(self, frame: np.ndarray, fps_limit: int = 60) -> bool
```

Renders one frame and pumps the pygame event queue.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `frame` | `np.ndarray` | — | RGB image with shape `(H, W, 3)`, dtype `uint8` or `float32` |
| `fps_limit` | `int` | `60` | Maximum frames per second; passed to `pygame.time.Clock.tick` |

**Returns:** `True` if the window is still open, `False` if it has been closed.

The window closes (and `False` is returned) when:
- The user clicks the × button (`pygame.QUIT`)
- The user presses **Escape**
- `close()` was already called

If `frame.dtype` is not `uint8`, values are clipped to `[0, 255]` and cast before rendering. The frame is transposed from `(H, W, 3)` to the `(W, H, 3)` layout required by `pygame.surfarray`.

**Typical render loop:**

```python
running = True
while running:
    obs, reward, done, truncated, info = env.step(action)
    running = viewer.show(obs["pov"])
```

#### `close`

```python
def close(self) -> None
```

Shuts down pygame and marks the viewer as closed. Safe to call multiple times — subsequent calls are no-ops.

---

### Context manager

`Viewer` implements `__enter__` and `__exit__`, so it can be used with `with`:

```python
with Viewer(scale=3) as viewer:
    running = True
    while running:
        obs, *_ = env.step(action)
        running = viewer.show(obs["pov"])
```

`close()` is called automatically when the `with` block exits, regardless of whether it exits normally or via an exception.

---

## Usage from `tools/viewer.py`

`tools/viewer.py` imports `Viewer` directly from `src/`:

```python
from viewer import Viewer
```

The standalone script (`python tools/viewer.py [structure]`) wraps `Viewer` in a loop that also loads the structure inventory and runs the craftground environment. `Viewer` itself has no dependency on craftground and can be used independently in any training or evaluation script.
