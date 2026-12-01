"""Allow ``python -m wecam`` to use the canonical CLI controller."""

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
