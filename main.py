"""Application entry point: `uvicorn main:app --reload --port 8000`."""
import os
import sys

# Allow `uvicorn main:app` from the project root regardless of CWD layout.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.app import app

__all__ = ["app"]
