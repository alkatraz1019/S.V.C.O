# 📖 S.V.C.O — Idiot-Proof User Manual (EN)

> **If you can click, you can use it.** If you can't click, ask your mom.

---

## 1. What is it?
S.V.C.O is a **neural network that watches your hand via webcam and does stuff** (e.g., fist → pause, peace → volume up). Built from scratch in NumPy, no cheating with pre-made libs.

---

## 2. Requirements (before you break everything)

- **Windows 10/11**
- **Python 3.11 or 3.13**
- **Webcam** (laptop one is fine)
- 2 minutes patience

**Quick check** (paste in PowerShell):
```powershell
python --version
# should say Python 3.11.x or 3.13.x
```

If `Python not found` → install from https://www.python.org/downloads/ → check **Add python.exe to PATH**.

---

## 3. Installation — 3 commands and done

Open **PowerShell** in `S.V.C.O` folder (right-click → Open in Terminal) and paste:

```powershell
pip install -e ".[dev]"
```

Wait until done (green/yellow = ok, red = call support).

**Test it works:**
```powershell
python -m pytest tests -q
# should say 13 passed
```

---

## 4. First run WITHOUT training (demo with random weights)

Just to check camera works:

```powershell
python -m svco.main run --model gesture.npz
```

- If not trained yet: `Warning: model not loaded, using random weights` → **normal**
- Window `S.V.C.O - Gesture` opens → you see yourself + `fist 0.34`
- Press **`q`** to close (don't click X, press q)

If `Failed to open camera 0` → try `--device 1`:
```powershell
python -m svco.main run --device 1
```

---

## 5. Train the network — the real game

### 5.1 Create dataset (handmade, like cookies)

1. Create folder `data` inside `S.V.C.O`
2. Inside `data`, create **one folder per gesture**. Example:
   ```
   data/
     fist/   → fist photos
     open/   → open hand
     peace/  → two fingers ✌️
   ```
   Any names, letters only (no spaces).

3. **Collect photos:**
   - Quick script to snap 100 per gesture:
     ```powershell
     python -c "import cv2, pathlib; cap=cv2.VideoCapture(0); pathlib.Path('data/fist').mkdir(parents=True, exist_ok=True); c=0
     while c<100:
         ok, f=cap.read()
         if ok: cv2.imwrite(f'data/fist/{c}.jpg', f); c+=1
         cv2.imshow('press q to stop', f)
         if cv2.waitKey(100) & 0xFF == ord('q'): break
     cap.release(); cv2.destroyAllWindows()"
     ```
   - Or drag .jpg/.png manually (min **50 per gesture**, better 150, good light, hand centered).

**GOLDEN RULE:** same background/light for train and real use, or network gets dumb.

### 5.2 Start training

```powershell
python -m svco.main train --data data --epochs 20 --out gesture.npz
```

You'll see:
```
Classes: ['fist', 'open', 'peace'] | train=240 val=60
epoch 1/20 loss=1.09 acc=0.34 val_loss=1.05 val_acc=0.40
...
epoch 20/20 loss=0.12 acc=0.96 val_loss=0.18 val_acc=0.93
Model saved to gesture.npz
```

- `loss` decreasing = good
- `acc` rising to 0.90+ = great
- If `acc` stuck at 0.33 with 3 classes → bad photos, redo

**Time:** ~1-3 min on CPU for 300 photos 64x64.

---

## 6. Use trained network

```powershell
python -m svco.main run --model gesture.npz --classes classes.txt
```

Now:
- `peace 0.92` green on top → 92% confidence
- If stable 1 sec → `ACTION: peace` blue + action executes

**Tweak params:**
```powershell
python -m svco.main run --threshold 0.5 --cooldown 0.5
# lower threshold = more sensitive (more false positives)
# lower cooldown = faster actions (but spam)
```

---

## 7. Bind gestures to REAL actions

Default prints `[ACTION] gesture: fist`. To do useful stuff, edit `src/svco/main.py` or use `--command`:

```powershell
# Example: fist opens notepad
python -m svco.main run --command notepad.exe
```

Ideas:
- `fist` → `SendKeys('{MEDIA_PLAY_PAUSE}')` (play/pause Spotify)
- `peace` → volume up
- `open` → screenshot

Edit in `src/svco/main.py`:
```python
mapper.register("fist", lambda: subprocess.Popen(["powershell", "-c", "..."]))
```

---

## 8. Troubleshooting — read before crying

| Problem | Idiot-proof fix |
|---|---|
| `No module named cv2` | `pip install opencv-python` |
| Black camera | Try `--device 1` or `--device 2`, close Zoom/Teams hogging camera |
| `Dataset empty` | Photos inside `data/fist/`? Not directly in `data/` |
| `No classes found` | `data` empty → create subfolders |
| Accuracy 33% | Too few photos / different light / hand not centered → redo dataset |
| Window won't close | Press `q` with window focused, not `Esc` |
| `mypy` / `black` errors | Ignore, dev-only, not for you |

---

## 9. Folder structure (don't touch if clueless)

```
S.V.C.O/
  src/svco/        → network code (don't touch)
  data/            → YOUR dataset (create it)
  gesture.npz      → trained weights
  classes.txt      → gesture names
  tests/           → auto tests
  docs/            → API.md, ARCHITECTURE.md
  USER_MANUAL_EN.md → this file
```

---

## 10. Help
- See `docs/API.md` for tech details
- Run `python -m svco.main --help`
- If all fails: delete `gesture.npz` + `classes.txt` and restart at §5

**Done. Go show off with your hand. ✌️**
