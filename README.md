Overview:
This project is an AI-based football match analysis tool that detects and tracks players, determines their team color using K-Means clustering, detects the ball, and visualizes player trails and movement across the field. It uses YOLOv8 for object detection and SORT for tracking, all within a Streamlit web interface.

Features:

Player Detection: YOLOv8 detects and locates all players in each frame.

Team Color Classification: K-Means clustering determines team color (BLUE / RED / UNKNOWN).

Ball Detection: Detects football using YOLOv8 pre-trained model (class 32: sports ball).

Tracking & Trails: Uses SORT algorithm to assign IDs and draw player trails.

Movement Counter: Counts players crossing the midline (Left→Right and Right→Left).

Live Statistics: Displays real-time team counts and movement updates.

Streamlit Interface: Simple UI for uploading and analyzing match videos.

Tech Stack:
Frontend: Streamlit (Python)
Object Detection: YOLOv8 (Ultralytics)
Tracking: SORT (Simple Online and Realtime Tracking)
Color Clustering: K-Means (scikit-learn)
Video Processing: OpenCV
Numerical Processing: NumPy

Installation Steps:

Clone the repository
git clone https://github.com/kathir1406/Footfall_Counter_AI_Assignment.git

cd Footfall_Counter_AI_Assignment

Create a virtual environment
python -m venv venv
source venv/bin/activate (for Linux/Mac)
venv\Scripts\activate (for Windows)

Install dependencies
pip install -r requirements.txt
or manually install:
pip install streamlit opencv-python numpy ultralytics scikit-learn filterpy

Running the Application:
streamlit run app.py
Open the browser and go to http://localhost:8501

Usage Instructions:

Launch the Streamlit app.

Upload a football match video (.mp4, .mkv, .mov, .avi).

The system will:

Detect players and ball using YOLOv8

Identify teams using color clustering

Track movements and draw trails

Display player movement counts and team data

View the annotated video output in real time.

Output Visualization:

Blue boxes = BLUE team

Red boxes = RED/WHITE team

Yellow boxes = Unknown/Mixed team

Ball = Yellow circle with “BALL” label

Trails show player movement paths

Counts and statistics displayed on screen

Project Structure:
Footfall_Counter_AI_Assignment/
│
├── app.py Main Streamlit application
├── sort.py SORT tracker implementation
├── yolov8n.pt Pre-trained YOLOv8 weights
├── .gitignore
├── requirements.txt (Optional) dependencies
└── README.txt Project description

Core Logic Summary:
Team Color Detection:
Uses K-Means clustering on cropped player images to determine dominant color (blue, red, or unknown).

Tracking:
SORT algorithm assigns persistent IDs to players across frames.

Ball Detection:
Uses YOLOv8 class 32 (sports ball) to detect the football and mark it with a circle.

Future Enhancements:

Add a YOLO model fine-tuned for football datasets

Add ball trajectory prediction

Generate match analytics (possession %, heatmaps, etc.)

Export processed video with overlays

Contributors:
