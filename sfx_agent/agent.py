from __future__ import annotations

if __package__:
    from .cli import main
    from .pipeline import SFXAgent
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sfx_agent.cli import main
    from sfx_agent.pipeline import SFXAgent

__all__ = ["SFXAgent", "main"]


if __name__ == "__main__":
    main()
