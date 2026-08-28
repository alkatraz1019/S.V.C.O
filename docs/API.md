# S.V.C.O — API Reference

> Tutte le API sono documentate con **Google-style docstring** e verificate con `mypy --strict`, `pytest --doctest-modules`.

## Indice
- [svco.activations](#svcoactivations)
- [svco.layers](#svcolayers)
- [svco.losses](#svcolosses)
- [svco.optimizers](#svcooptimizers)
- [svco.model](#svcomodel)
- [svco.preprocessing](#svcoprocessing)
- [svco.dataset](#svcodataset)
- [svco.gesture_model](#svcogesture_model)
- [svco.actions](#svcoactions)
- [svco.camera](#svcocamera)
- [svco.main (CLI)](#svcomain)

---

## svco.activations
Funzioni pure NumPy.

| Funzione | Firma | Descrizione |
|---|---|---|
| `relu` | `(x: NDArray[float64]) -> NDArray[float64]` | ReLU element-wise |
| `relu_backward` | `(dout, cache) -> NDArray[float64]` | Gradiente ReLU |
| `softmax` | `(x: (N,C)) -> (N,C)` | Softmax stabile per riga |
| `sigmoid` | `(x) -> (0,1)` | Sigmoide con clipping |

**Esempio**
```python
from svco.activations import relu, softmax
import numpy as np
relu(np.array([[-1.0, 2.0]]))  # array([[0., 2.]])
softmax(np.array([[1.0, 2.0, 3.0]])).sum()  # 1.0
```

---

## svco.layers
Tutti ereditano da `Layer` (forward/backward/params_and_grads).

| Classe | Params | Descrizione |
|---|---|---|
| `Dense(in, out)` | `weights (in,out)`, `bias (out,)` | Fully-connected He init |
| `ReLU()` | — | Attivazione |
| `Flatten()` | — | `(N,C,H,W) → (N, C*H*W)` |
| `Conv2D(in_ch, out_ch, k, stride, padding)` | `weights (out,in,k,k)` | Convoluzione 2D manuale |
| `MaxPool2D(k, stride)` | — | Max pooling con mask |

**Esempio**
```python
from svco.layers import Conv2D, ReLU, MaxPool2D, Flatten, Dense
from svco.model import Sequential
model = Sequential([Conv2D(1,16,5,padding=2), ReLU(), MaxPool2D(2,2), Flatten(), Dense(1024, 3)])
```

---

## svco.losses

| Funzione | Firma | Returns |
|---|---|---|
| `cross_entropy_loss(probs, y_true)` | `(N,C), (N,)` | `(loss: float, dlogits: (N,C))` |
| `accuracy(probs, y_true)` | `(N,C), (N,)` | `float in [0,1]` |

---

## svco.optimizers

| Classe | Attributi chiave |
|---|---|
| `SGD(lr=0.01, momentum=0.9)` | `velocity: dict[int, array]` |
| `Adam(lr=0.001, beta1=0.9, beta2=0.999)` | `m, v, t` |

Metodo: `step(param_id, param, grad)` — aggiorna in-place.

---

## svco.model

### `Sequential(layers=[])`
| Metodo | Descrizione |
|---|---|
| `add(layer)` | Aggiunge layer |
| `forward(x)` | Logits |
| `predict_proba(x)` | Softmax |
| `predict(x)` | Argmax |
| `compute_loss_and_grad(x, y)` | Forward+loss+backward → `(loss, acc)` |
| `params_and_grads()` | Lista `(param, grad)` |
| `save(path)` / `load(path)` | `.npz` |

---

## svco.preprocessing

### `FramePreprocessor(size=64, normalize=True)`
| Metodo | Input | Output |
|---|---|---|
| `process(frame)` | BGR `(H,W,3)` uint8 | `(1,1,size,size)` float64 |
| `process_batch(frames)` | `list[BGR]` | `(N,1,size,size)` |
| `augment(img)` | `(N,1,H,W)` | `(N,1,H,W)` + flip/rotazione/rumore |

Pipeline: `BGR → gray → resize INTER_AREA → GaussianBlur(5,5) → /255 → (x-0.5)/0.5`

---

## svco.dataset

### `GestureDataset(root, preprocessor, classes)`
| Metodo | Descrizione |
|---|---|
| `from_directory(root, pre)` | Scansiona sottocartelle → classi ordinate |
| `load()` | `(X: (N,1,H,W), y: (N,))` mescolati |
| `class_to_idx(name)` / `idx_to_class(idx)` | Mapping |
| `train_val_split(x, y, val_ratio=0.2)` | Split sequenziale |

Struttura attesa:
```
data/
  fist/  -> *.jpg
  open/
  peace/
```

---

## svco.gesture_model

### `build_gesture_net(num_classes, img_size=64) -> Sequential`
Architettura:
```
Conv16@5x5 ReLU MaxPool → Conv32@3x3 ReLU MaxPool → Conv64@3x3 ReLU MaxPool → Flatten → Dense128 ReLU → Dense num_classes
```

### `TrainerConfig(epochs=20, batch_size=32, lr=0.001, augment=True)`

### `GestureNet(num_classes, img_size=64, model=None, class_names=None)`
| Metodo | Descrizione |
|---|---|
| `fit(x_train, y_train, x_val, y_val, config)` | Training Adam → `history` dict |
| `predict(x)` | `(N,)` indici |
| `predict_proba(x)` | `(N,C)` |
| `save(path)` / `load(path)` | Pesi |

---

## svco.actions

### `GestureActionMapper(mapping={}, cooldown=1.0)`
| Metodo | Descrizione |
|---|---|
| `register(gesture, callable)` | `gesto → funzione` |
| `register_command(gesture, ["exe", "arg"])` | `gesto → Popen` |
| `trigger(gesture)` | Esegue se non in cooldown → `bool` |
| `default_mapping()` | Dict descrizioni |

Cooldown: blocca trigger ripetuti < `cooldown` secondi + anti-rimbalzo su stesso gesto.

---

## svco.camera

### `CameraProcessor(gesture_net, preprocessor, mapper, class_names, device=0, threshold=0.7, smoothing=5)`
| Metodo | Descrizione |
|---|---|
| `predict_frame(frame)` | `BGR → (label, conf)` |
| `run()` | Loop bloccante OpenCV (`q` per uscire) |
| `run_async()` | Versione async con `run_in_executor` |

Smoothing: votazione a maggioranza su finestra `smoothing` (serve ≥2/3 per stabilizzare). Threshold: ignora predizioni < soglia.

---

## svco.main

### CLI

```bash
python -m svco.main train --data data --out gesture.npz --size 64 --epochs 20 --batch-size 32 --lr 0.001
python -m svco.main run --model gesture.npz --classes classes.txt --size 64 --device 0 --threshold 0.7 --cooldown 1.0 --command echo ciao
```

| Comando | Argomento | Default | Descrizione |
|---|---|---|---|
| `train` | `--data` | *required* | Cartella dataset |
| | `--out` | `gesture.npz` | File pesi output |
| `run` | `--model` | `gesture.npz` | File pesi |
| | `--classes` | `classes.txt` | File mapping classi |
| | `--threshold` | `0.7` | Soglia confidenza |
| | `--cooldown` | `1.0` | Secondi anti-spam |
