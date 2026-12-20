# Purrception

Make a face at your webcam and a cat copies you. MediaPipe tracks one face on your computer. OpenCV shows your mirrored preview and the matching cat side by side.

| Open your mouth | Smirk | Close your eyes and smile | Squint |
| :---: | :---: | :---: | :---: |
| <img src="assets/cat-tongue.jpeg" width="150" alt="Tongue out"> | <img src="assets/cat-smirk.png" width="150" alt="Smirking cat"> | <img src="assets/cat-content.png" width="150" alt="Content cat"> | <img src="assets/cat-glare.jpeg" width="150" alt="Glaring cat"> |

Hold a pose briefly. Relax your face or step away and the cat window goes blank. Press **Q** or **Esc** to quit.

## Start on Windows

Install [Python 3.13](https://www.python.org/downloads/windows/) and open PowerShell in the folder containing `main.py`. Paste these three lines the first time.

```powershell
# Create a separate Python environment for this project
python -m venv .venv

# Install the libraries
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Start Purrception
.\.venv\Scripts\python.exe main.py
```

The first launch downloads the face model into `assets`. Allow camera access when prompted. **Next time, run only the last line.**

<details>
<summary>Camera trouble?</summary>

Close other apps using the camera and check the lens cover. Run either command from the same folder.

```powershell
# Check the pictures and face model without using the camera
.\.venv\Scripts\python.exe main.py --check

# Try a second camera
.\.venv\Scripts\python.exe main.py --camera 1
```

</details>

## How it works

In [main.py](main.py), `detect_face` finds points around your eyes and mouth. `select_reaction` compares the gaps between your lips and eyelids and checks how high each mouth corner sits. An open mouth triggers the tongue picture. The app doesn't detect your tongue or guess your mood.

`ReactionFilter` waits 0.18 seconds before switching cats so a quick blink usually passes unnoticed. To change a picture, edit `CAT_FILES` near the top of the file.
