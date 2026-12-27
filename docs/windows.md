# Use the app on a Windows PC with a webcam

Free. Everything runs on the PC itself. No server, no account, and no picture leaves the PC.
Written on a Mac and installed and started on one Windows laptop on 26 Dec 2026, with the older folder layout.

## You need
- Windows 10 or 11, 64 bit, with 8 GB of memory or more and about 5 GB of free disk space.
- A **Full HD webcam (1920x1080) with autofocus**, on a stand, looking straight down. With 1280x720 the small print on the capacitors was not read.
- Internet for the installation only.

## Install once
1. Copy `capacitor-qc-windows.zip` to the PC (USB stick or Google Drive).
2. Right-click it, choose **Extract All**, and extract to `C:\capacitor-qc`. A short folder name matters: Windows has trouble with long ones.
3. Double-click `windows\INSTALL.bat`. If Windows shows a blue warning, choose **More info**, then **Run anyway**: the file is not signed.
4. If it had to install Python, close the window and double-click `windows\INSTALL.bat` again.
5. Wait for **READY**.

## Use
1. Double-click `windows\START.bat`. The page http://127.0.0.1:8000 opens after 20 seconds.
2. Only the table or the belt may be in view, no floor and no shoes. **+** cuts the edges away.
3. Press **Start checking**.
4. Close the black window to stop.

A second webcam: open a command window in the folder and type `windows\START.bat --source webcam:1`.

## If something is wrong
| What you see | What to do |
|---|---|
| No webcam found | Close Teams, Zoom and the Camera app. Windows Settings, Privacy & security, Camera: allow desktop apps |
| Labels stay Amber | More light, webcam nearer, focus. The window says at the start which picture size the webcam gives |
| The picture is slow | The PC has no strong graphics chip. Move the items slower |

## Make the zip (on the Mac)
```bash
mkdir -p release && rm -f release/capacitor-qc-windows.zip && git archive --format=zip -o release/capacitor-qc-windows.zip HEAD backend frontend config samples requirements.txt windows docs/windows.md && zip -q release/capacitor-qc-windows.zip models/lids.pt models/rating.pt
```
