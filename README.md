# Object Detection and Tracking

Real-time detection (YOLOv8 or Faster R-CNN) + tracking (SORT or Deep SORT) with OpenCV.

## Setup (Windows PowerShell, VS Code)
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt

## Run
python main.py                                   # webcam, YOLO + SORT
python main.py --source videos\test.mp4          # video file
python main.py --tracker deepsort                # Deep SORT
python main.py --detector frcnn                  # Faster R-CNN
python main.py --classes person car --save       # filter classes, save output

Keys: q quit | p pause | t trails | s screenshot
