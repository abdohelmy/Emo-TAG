"""Launch M-TAG training and SFT baselines for audio emotion recognition."""
from importlib import import_module

from emote.compat import EXPORT_MODULES

__all__ = list(EXPORT_MODULES)


def __getattr__(name):
    module = EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"emote.{module}"), name)


def __dir__():
    return sorted(set(globals()) | set(EXPORT_MODULES))


if __name__ == "__main__":
    from emote.training import main

    main()
