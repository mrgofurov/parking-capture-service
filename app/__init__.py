# Smart Parking Capture Service
import os

# torch (YOLO) and Paddle (plate OCR) share the GNU OpenMP runtime. With its
# default "active" wait, torch's idle worker threads keep spinning on the CPU
# after every YOLO call, and the PaddleOCR call that follows ran ~35x slower
# (15 ms alone, 550 ms in the pipeline). Passive waiting brought a whole
# frame from ~670 ms to ~150 ms. It is read when OpenMP loads, so it is set
# here, before anything imports torch; an explicit env value still wins.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
