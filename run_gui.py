#!/usr/bin/env python3
"""GUI entry point for Ball Trajectory Tracker.

Run this script to launch the graphical user interface:
    python run_gui.py

Or make it executable and run directly:
    chmod +x run_gui.py
    ./run_gui.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def main() -> int:
    """Main entry point."""
    try:
        from gui.app import run_app
        return run_app()
    except ImportError as e:
        print(f"Error: Missing dependencies. Please install requirements:")
        print(f"  pip install -r requirements.txt")
        print(f"\nDetails: {e}")
        return 1
    except Exception as e:
        print(f"Error starting application: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
