# S.V.C.O — Rete Neurale Gesture da Zero

> **CNN NumPy da zero + webcam → gesture → azioni.** Nessuna libreria di hand-tracking (no MediaPipe).

[![mypy strict](https://img.shields.io/badge/mypy-strict-success)](pyproject.toml)
[![tests](https://img.shields.io/badge/tests-13%20passed-success)](tests/)
[![python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)

[📖 Manuale Idiota IT](USER_MANUAL.md) · [📖 Idiot-Proof EN](USER_MANUAL_EN.md) · [🔧 API](docs/API.md) · [🏗️ Architettura](docs/ARCHITECTURE.md) · [📊 Coverage](docs/COVERAGE.md)

---

## 30 Secondi per Partire

```powershell
pip install -e ".[dev]"
python -m svco.main run --model gesture.npz   # demo (pesi random se non allenata, q per uscire)
```

---

## Architettura (TL;DR)

```
Camera BGR → FramePreprocessor (64x64 gray, [-1,1]) → CNN 16→32→64 + Dense → softmax → (label, conf) → smoothing + threshold → Mapper → azione
```

Dettagli in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Dataset & Training

```
data/
  fist/   # 50-150 foto pugno
  open/   # mano aperta
  peace/  # ✌️
```

```powershell
python -m svco.main train --data data --epochs 20 --out gesture.npz
# Classi: ['fist','open','peace'] | train=240 val=60
# epoch 20/20 loss=0.12 acc=0.96 val_loss=0.18 val_acc=0.93

python -m svco.main run --model gesture.npz --classes classes.txt --threshold 0.7 --cooldown 1.0
```

---

## API Rapida

```python
from svco import GestureNet, FramePreprocessor, GestureActionMapper, CameraProcessor

pre = FramePreprocessor(size=64)
net = GestureNet(num_classes=3, img_size=64)
net.load("gesture.npz")

mapper = GestureActionMapper(cooldown=1.0)
mapper.register("fist", lambda: print("pausa!"))
mapper.register_command("peace", ["notepad.exe"])

CameraProcessor(net, pre, mapper, ["fist","open","peace"]).run()  # q per uscire
```

API completa: [docs/API.md](docs/API.md)

---

## Validazione

```powershell
pytest tests -q                          # 13 passed
pytest --doctest-modules src/svco -v     # 34 doctest passed
mypy --strict src --python-version 3.13  # Success: no issues in 12 files
black --check src tests                  # 14 files ok
ruff check src tests                     # All checks passed
```

Coverage doc: [docs/COVERAGE.md](docs/COVERAGE.md) — **100% simboli pubblici documentati (Google style)**

---

## Struttura

```
src/svco/
  activations.py    # relu, softmax, sigmoid
  layers.py         # Dense, Conv2D, ReLU, MaxPool, Flatten (backprop manuale)
  losses.py         # cross_entropy + accuracy
  optimizers.py     # SGD, Adam
  model.py          # Sequential + save/load
  preprocessing.py  # FramePreprocessor
  dataset.py        # GestureDataset + train_val_split
  gesture_model.py  # build_gesture_net + Trainer
  actions.py        # GestureActionMapper
  camera.py         # CameraProcessor (threshold+smoothing)
  main.py           # CLI train/run
```

---

## FAQ

**Perché da zero?** Vincolo progetto + didattica. Solo `numpy` + `opencv-python` per capture.

**Quante foto servono?** Min 50/gesto, meglio 150, luce/sfondo consistenti, mano centrata.

**Posso aggiungere gesti?** Sì — aggiungi cartella `data/nuovo_gesto/`, riallena.

---

## Licenza
MIT — fai ciò che vuoi, ma non lamentarti se la mano viene riconosciuta come piede.
