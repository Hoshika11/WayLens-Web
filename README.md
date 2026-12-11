# WayLens AI – Real-Time Scene Understanding for Assistive Intelligence

WayLens AI is a browser-based assistive application designed to help users understand their surroundings through real-time object detection, obstacle identification, text recognition, and voice-based feedback.

The application uses a live camera feed and JavaScript-based AI libraries to identify objects, describe their positions, detect potential obstacles, and read visible text aloud.

## Features

- **Real-Time Object Detection:** Identifies objects in the camera feed using TensorFlow.js and the COCO-SSD model.
- **Position Classification:** Classifies detected objects as LEFT, CENTER, or RIGHT.
- **Obstacle Analysis:** Identifies potential obstacles directly ahead and generates alerts.
- **Scene Description:** Converts detected objects and their positions into natural-language descriptions.
- **Optical Character Recognition (OCR):** Extracts visible text using Tesseract.js.
- **Text-to-Speech:** Provides spoken feedback using the Web Speech API.
- **Visual Detection Overlay:** Displays bounding boxes and object confidence scores.
- **Camera Controls:** Allows users to start and stop camera access.

## Technologies Used

| Technology | Purpose |
|---|---|
| HTML5 | Application structure |
| CSS3 | Styling and responsive interface |
| JavaScript | Application logic and interaction |
| TensorFlow.js | Browser-based machine learning |
| COCO-SSD | Object detection |
| Tesseract.js | Text recognition |
| Canvas API | Bounding-box visualization |
| Web Speech API | Text-to-speech feedback |
| MediaDevices API | Live camera access |

## Project Structure

```text
WayLens-Web/
├── index.html
├── style.css
├── app.js
└── README.md
```

## How to Run Locally

1. Clone this repository:

```bash
git clone https://github.com/Hoshika11/WayLens-Web.git
```

2. Navigate to the project directory:

```bash
cd WayLens-Web
```

3. Start a local development server:

```bash
py -m http.server 8000
```

4. Open the following address in your browser:

```text
http://localhost:8000
```

5. Allow camera access and click the Start button to begin.

**Note:** An internet connection is required to load the external JavaScript libraries. Camera access requires localhost or a secure HTTPS connection.

## Privacy

The application processes camera frames in the browser for its detection and recognition features. It does not intentionally store camera frames.

## Project Objective

The objective of WayLens AI is to explore how computer vision, OCR, and speech technologies can be integrated into an accessible, real-time assistive application.

---

**Developed by Hoshika V**  
[GitHub Profile](https://github.com/Hoshika11)
