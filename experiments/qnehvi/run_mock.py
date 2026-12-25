"""Convenience entry point for explicitly mock-only qNEHVI runs."""
from .run import main

if __name__ == "__main__":
    import sys
    sys.argv.append("--mock")
    main()
