# viewer

`src/viewer.py` — a small pygame window for watching the agent during inference.
Used by [learning_env](learning_env.md) when `viewer=True`. No craftground dependency.

## `Viewer(width=320, height=180, scale=3, title=...)`

Opens a window of `width*scale` x `height*scale` pixels.

| Method | Behaviour |
|--------|-----------|
| `show(frame, fps_limit=60) -> bool` | Render one `(H, W, 3)` RGB frame (uint8 or float, clipped/cast as needed) and pump events. Returns `False` once the window is closed (× button, Escape, or after `close()`). |
| `close()` | Quit pygame; safe to call repeatedly. |

Also a context manager (`with Viewer() as v:`), so the window always closes cleanly.
