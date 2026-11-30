import os

# glum, scikit-learn, tabmat and torch each bundle their own libomp, and with
# several threads they deadlock (as in CI). Must be set before they are imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
