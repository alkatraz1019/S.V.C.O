# S.V.C.O — Architettura

## Panoramica
```
Fotocamera (OpenCV VideoCapture)
    ↓ BGR frame (H,W,3) uint8
FramePreprocessor (grayscale → 64x64 → normalize [-1,1])
    ↓ (1,1,64,64) float64
GestureNet / Sequential CNN (NumPy da zero)
    ↓ (1, C) logits → softmax → (label, conf)
CameraProcessor (threshold 0.7 + smoothing 5 + cooldown)
    ↓ gesto stabilizzato
GestureActionMapper (gesto → callable / Popen)
    ↓ azione (print, comando shell, volume, screenshot...)
```

## Perché da zero?
Vincolo: **nessuna libreria di hand-tracking** (no MediaPipe, no pre-trained). Solo `numpy` per math + `opencv-python` per capture/resize. Tutta la CNN è codice proprietario con backprop manuale → didattico, auditabile, portabile.

## Diagramma layer
```
Input 64x64x1
  │
  ├─ Conv2D 1→16 k5 p2  → (16,64,64)  ReLU
  ├─ MaxPool 2x2        → (16,32,32)
  ├─ Conv2D 16→32 k3 p1 → (32,32,32)  ReLU
  ├─ MaxPool 2x2        → (32,16,16)
  ├─ Conv2D 32→64 k3 p1 → (64,16,16)  ReLU
  ├─ MaxPool 2x2        → (64,8,8)
  ├─ Flatten            → (4096,)
  ├─ Dense 4096→128     ReLU
  └─ Dense 128→C        → logits → Softmax
```
Parametri: ~570k (conv ~20k + dense ~540k). Inferenza <10ms su CPU moderna per singolo frame.

## Flusso dati dettagliato

### 1. Preprocessing (`preprocessing.py`)
- `cvtColor BGR→GRAY` — riduce 3 canali a 1 (mano = forma, non colore)
- `resize 64x64 INTER_AREA` — compromesso velocità/accuratezza
- `GaussianBlur 5x5` — riduce rumore camera
- Normalize `(x/255 - 0.5)/0.5` → `[-1,1]` — stabilizza training

### 2. CNN (`layers.py` + `gesture_model.py`)
- **Conv2D**: implementazione naive con loop (didattica, non ottimizzata con im2col). Padding preserva dimensione, stride gestito.
- **ReLU / MaxPool**: forward salva cache/mask per backward.
- **Backward**: ogni layer implementa `backward(dout) → dx` e popola `d_weights/d_bias`.
- **Loss**: cross-entropy con `softmax` stabile (`x - max`).

### 3. Training (`gesture_model.py:fit`)
```
for epoch:
  permute train
  for batch:
    logits = forward(batch)
    loss, dlogits = cross_entropy(softmax(logits), y)
    backward(dlogits)  # popola gradienti
    for pid, (param, grad) in enumerate(params_and_grads()):
      Adam.step(pid, param, grad)
  valuta su validation
```

### 4. Inferenza live (`camera.py`)
- `predict_frame` → `preprocess → predict_proba → argmax → conf`
- **Threshold** (0.7): scarta predizioni incerte
- **Smoothing** (5): votazione maggioranza su ultimi 5 frame → serve ≥4/5 per trigger (evita flickering)
- **Cooldown** (1.0s): evita spam azioni
- Overlay OpenCV: `label conf` + `ACTION: gesto`

## Decisioni tecniche (ADR)

| Decisione | Alternativa scartata | Motivo |
|---|---|---|
| NumPy da zero | PyTorch/TensorFlow | Vincolo + trasparenza didattica |
| 64x64 grayscale | 224x224 RGB | 10x più veloce, mano non necessita colore |
| 3 conv + 1 dense | ResNet/MobileNet | Overkill per 3-5 gesture, training in minuti |
| Adam lr=0.001 | SGD | Converge più stabile su dataset piccolo |
| He init | Xavier | Ottimale per ReLU |
| Loop conv naive | im2col/col2im | Chiarezza > performance (dataset piccolo) |

## Limiti noti
- Conv naive lento su batch grandi (>32) — per dataset >10k immagini considerare ottimizzazione im2col o PyTorch
- No augmentation integrata in `fit` (metodo `augment` esiste ma non chiamato) — aggiungere in futuro
- No hand detection/crop — assume mano centrata; per robustezza aggiungere crop automatico (ma violerebbe vincolo se con libreria esterna → implementare da zero con skin detection)
- Training CPU-only

## Estensioni future
- [ ] ROI detection da zero (threshold skin + bounding box)
- [ ] Data augmentation nel training loop
- [ ] Export ONNX / quantizzazione
- [ ] Async + WebSocket per controllo remoto
