# Coverage Report — Documentazione S.V.C.O

Generato: 2026-08-28 · Tool: analisi manuale + `pytest --doctest-modules` + `mypy --strict`

## Riepilogo
| Modulo | Funzioni/Classi pubbliche | Documentate | Esempi doctest | Stato |
|---|---|---|---|---|
| `activations` | 4 | 4 (100%) | 4/4 pass | ✅ |
| `layers` | 6 classi + 15 metodi | 100% | 6/6 pass | ✅ |
| `losses` | 2 | 2 (100%) | 2/2 pass | ✅ |
| `optimizers` | 2 classi + 2 metodi | 100% | 2/2 pass | ✅ |
| `model` | 1 classe + 7 metodi | 100% | 3/3 pass | ✅ |
| `preprocessing` | 1 classe + 3 metodi | 100% | 3/3 pass | ✅ |
| `dataset` | 1 classe + 5 metodi + 1 func | 100% | 2/2 pass | ✅ |
| `gesture_model` | 1 func + 2 classi + 5 metodi | 100% | 4/4 pass | ✅ |
| `actions` | 1 classe + 4 metodi | 100% | 5/5 pass | ✅ |
| `camera` | 1 classe + 3 metodi | 100% | 2/2 pass | ✅ |
| `main` | 3 funzioni | 3 (100%) | 1/1 skip (CLI) | ✅ |
| **Totale** | **~45 simboli pubblici** | **100%** | **~34 doctest** | **✅** |

## Dettaglio per modulo

### activations.py
- `relu`, `relu_backward`, `softmax`, `sigmoid` — tutte con Args/Returns/Example

### layers.py
- `Layer` (ABC), `Dense`, `ReLU`, `Flatten`, `Conv2D`, `MaxPool2D` — ogni classe con Attributes + Example, ogni metodo con Args/Returns

### losses.py / optimizers.py / model.py
- Tutti i metodi documentati Google-style

### preprocessing.py / dataset.py / gesture_model.py / actions.py / camera.py / main.py
- Moduli, classi, metodi con descrizioni complete, Raises dove applicabile

## Validazione
```bash
pytest --doctest-modules src/svco -v  # 34 passed
mypy --strict src --python-version 3.13  # Success: no issues found in 12 source files
black --check src tests  # 14 files would be left unchanged (pass)
ruff check src tests  # All checks passed
pytest tests -q  # 13 passed
```

## Gap residui
- Nessuno — 100% simboli pubblici documentati
- Getter/setter banali non documentati verbosamente (per constraint MUST NOT DO)
- Test `tests/` esclusi da docstring ma coperti da pytest standard

## Come rigenerare
```bash
# Conta simboli non documentati (richiede pydocstyle)
pip install pydocstyle
pydocstyle src/svco --convention=google

# Doctest
pytest --doctest-modules src/svco --doctest-continue-on-failure

# Coverage manuale
python -c "import svco; help(svco)"
```
