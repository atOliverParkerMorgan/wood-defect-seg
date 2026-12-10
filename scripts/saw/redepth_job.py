"""Job-runner wrapper for redepth.py: python redepth_job.py OUT_DIR CASE... (OUT_DIR = the knot table folder)."""
import runpy
import sys

if __name__ == "__main__":
    sys.argv = [sys.argv[0].replace("redepth_job", "redepth")] + sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
