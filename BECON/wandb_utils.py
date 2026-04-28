import os

try:
    import wandb
except Exception:  # pragma: no cover - optional dependency fallback
    wandb = None


class DisabledWandbRun:
    def __init__(self, reason):
        self.reason = reason

    def log(self, *_args, **_kwargs):
        return None

    def finish(self, *_args, **_kwargs):
        return None

    def save(self, *_args, **_kwargs):
        return None


def init_wandb_run(project, name, config=None):
    if wandb is None:
        print("W&B is not installed; continuing without remote logging.")
        return DisabledWandbRun("wandb not installed")

    init_kwargs = {
        "project": project,
        "name": name,
    }
    if config is not None:
        init_kwargs["config"] = config

    mode = os.getenv("WANDB_MODE")
    if mode:
        init_kwargs["mode"] = mode

    try:
        return wandb.init(**init_kwargs)
    except Exception as exc:
        print(
            "W&B init failed; continuing without remote logging. "
            "Set `WANDB_MODE=disabled` to silence this or run `wandb login --relogin` to fix auth."
        )
        print(f"W&B error: {exc}")
        return DisabledWandbRun(str(exc))
