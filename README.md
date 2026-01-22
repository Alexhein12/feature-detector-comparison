# Feature Detector Comparison

This project compares several classical feature detectors and descriptors used in computer vision.
It was developed as part of a university assignment for a Computer Vision course and focuses on the behavior of different methods under image transformations such as rotation and Gaussian blur.

---

## Overview

The project evaluates the following feature detectors and descriptors:

* FAST (Features from Accelerated Segment Test)
* BRIEF (Binary Robust Independent Elementary Features)
* ORB (Oriented FAST and Rotated BRIEF)
* SURF (optional, via the mahotas library)

The comparison is based on the following criteria:

* Number of detected keypoints
* Detection time
* Robustness to rotation
* Robustness to blur

All experiments are executed automatically and the results are visualized and saved to disk.

---

## Project Structure

```
feature-detector-comparison/
├── main.py          # Main experiment script
├── README.md        # Project documentation
├── results/         # Generated images, charts and CSV statistics
└── .venv/           # Python virtual environment (not uploaded to GitHub)
```

---

## Python Version

The project was developed and tested using:

```
Python 3.12
```

Using Python 3.10 or newer is recommended.

---

## Required Images

The following images must be placed in the project root directory (the same directory as `main.py`):

```
House.jpg
book.jpg
Cat.jpeg
```

These images are required for all experiments.
If any of them are missing, the program will terminate with an error message.

---

## Installation

It is recommended to use a virtual environment.
Install the required dependencies using pip:

```bash
pip install numpy matplotlib imageio mahotas
pip install opencv-contrib-python
```

Notes:

* `opencv-contrib-python` is required for FAST, BRIEF and ORB
* BRIEF is part of OpenCV’s contrib modules and is not included in `opencv-python`
* The `mahotas` package is optional and only required for SURF
* If `mahotas` is not installed, SURF experiments are skipped automatically

---

## Running the Program

Run the script from the project root directory:

```bash
python main.py
```

The script performs the following steps:

1. Baseline feature detection on all input images
2. Rotation invariance tests using House.jpg
3. Blur robustness tests using House.jpg
4. Saving of all visualizations and statistics

---

## Output

All generated results are stored in the `results/` directory.
This includes:

* PNG images visualizing detected keypoints
* A CSV file containing detection statistics
* A comparison chart summarizing the performance of all detectors

Example output files:

* `fast_House.png`
* `orb_rotation_House.png`
* `experiment_statistics_with_surf.csv`
* `comparison_summary_with_surf.png`

---

## Optional Components

BRIEF requires the OpenCV contrib package.
If `opencv-contrib-python` is not installed, BRIEF experiments are skipped automatically.

SURF is not included in OpenCV by default and requires the `mahotas` library.
If it is not installed, SURF experiments are skipped while all other experiments continue to run normally.

---

## Context

This project was created for educational purposes to analyze and compare classical feature detection algorithms, with a focus on robustness and performance trade-offs.

---

## Status

The project is complete, reproducible and suitable for university submission as well as for use as a public GitHub portfolio project.
