# 📖 S.V.C.O — Manuale Utente per Idioti (IT)

> **Se sai cliccare, sai usarlo.** Se non sai cliccare, chiedi a tua madre.

---

## 1. Cos'è?
S.V.C.O è una **rete neurale che guarda la tua mano dalla webcam e fa cose** (es. pugno → pausa, peace → alza volume). Tutto fatto da zero, senza trucchetti.

---

## 2. Cosa ti serve (prima di rompere tutto)

- **Windows 10/11**
- **Python 3.11 o 3.13** (già installato nel PC del lab)
- **Webcam** (quella del portatile va benissimo)
- 2 minuti di pazienza

**Verifica rapida** (copia-incolla in PowerShell):
```powershell
python --version
# deve dire Python 3.11.x o 3.13.x
```

Se dice `Python non trovato` → installa da https://www.python.org/downloads/ → spunta **Add python.exe to PATH**.

---

## 3. Installazione — 3 comandi e sei a posto

Apri **PowerShell** nella cartella `S.V.C.O` (click destro → Apri nel terminale) e incolla:

```powershell
pip install -e ".[dev]"
```

Aspetta che finisca (scritte verdi/gialle = ok, rosse = chiama l'assistenza).

**Test che tutto funziona:**
```powershell
python -m pytest tests -q
# deve dire 13 passed
```

---

## 4. Primo avvio SENZA allenamento (demo con pesi a caso)

Serve solo per vedere se la camera parte:

```powershell
python -m svco.main run --model gesture.npz
```

- Se non hai ancora allenato, vedrai `Warning: modello non caricato, uso pesi random` → **normale**
- Si apre finestra `S.V.C.O - Gesture` → vedi te stesso + scritta `fist 0.34`
- Premi **`q`** per chiudere (non chiudere con X, premi q)

Se dice `Impossibile aprire camera 0` → prova `--device 1`:
```powershell
python -m svco.main run --device 1
```

---

## 5. Allenare la rete — il vero gioco

### 5.1 Crea il dataset (fatto a mano, come i biscotti)

1. Crea cartella `data` dentro `S.V.C.O`
2. Dentro `data`, crea **una cartella per gesto**. Esempio:
   ```
   data/
     fist/   → foto di pugno
     open/   → mano aperta
     peace/  → due dita ✌️
   ```
   Nomi a piacere, ma usa solo lettere (no spazi).

3. **Raccogli foto:**
   - Script rapido per scattare 100 foto per gesto:
     ```powershell
     # Per ogni gesto, cambia nome cartella
     python -c "import cv2, pathlib; cap=cv2.VideoCapture(0); pathlib.Path('data/fist').mkdir(parents=True, exist_ok=True); c=0
     while c<100:
         ok, f=cap.read()
         if ok: cv2.imwrite(f'data/fist/{c}.jpg', f); c+=1
         cv2.imshow('premi q per stop', f)
         if cv2.waitKey(100) & 0xFF == ord('q'): break
     cap.release(); cv2.destroyAllWindows()"
     ```
   - Oppure trascina manualmente foto .jpg/.png (minimo **50 per gesto**, meglio 150, luce buona, mano centrata).

**REGOLA D'ORO:** stesso sfondo/luce per train e uso reale, altrimenti la rete diventa scema.

### 5.2 Lancia l'allenamento

```powershell
python -m svco.main train --data data --epochs 20 --out gesture.npz
```

Cosa vedrai:
```
Classi: ['fist', 'open', 'peace'] | train=240 val=60
epoch 1/20 loss=1.09 acc=0.34 val_loss=1.05 val_acc=0.40
...
epoch 20/20 loss=0.12 acc=0.96 val_loss=0.18 val_acc=0.93
Modello salvato in gesture.npz
```

- `loss` che scende = bene
- `acc` che sale verso 0.90+ = ottimo
- Se `acc` resta 0.33 con 3 classi → foto di merda, rifalle

**Tempo:** ~1-3 minuti su CPU per 300 foto 64x64.

---

## 6. Usare la rete allenata

```powershell
python -m svco.main run --model gesture.npz --classes classes.txt
```

Ora vedrai:
- `peace 0.92` verde in alto → gesto riconosciuto con 92% confidenza
- Se resta 1 secondo → `ACTION: peace` blu + esecuzione azione (vedi sotto)

**Parametri utili:**
```powershell
python -m svco.main run --threshold 0.5 --cooldown 0.5
# threshold basso = più sensibile (ma più falsi)
# cooldown basso = azioni più rapide (ma spam)
```

---

## 7. Collegare gesti ad azioni VERE

Di default stampa `[AZIONE] gesto rilevato: fist`. Per fare cose utili, modifica `src/svco/main.py` o usa `--command`:

```powershell
# Esempio: quando fai "fist", apre notepad
python -m svco.main run --command notepad.exe

# Esempio manuale in Python
# in src/svco/main.py, cerca:
mapper.register("fist", lambda: print("pausa/play"))
# sostituisci con:
# mapper.register("fist", lambda: subprocess.Popen(["powershell", "-c", "(New-Object -comObject WScript.Shell).SendKeys('{MEDIA_PLAY_PAUSE}')"]))
```

Idee rapide:
- `fist` → `SendKeys('{MEDIA_PLAY_PAUSE}')` (play/pausa Spotify)
- `peace` → alza volume
- `open` → screenshot

---

## 8. Problemi? Leggi qui prima di piangere

| Problema | Soluzione idiota-proof |
|---|---|
| `No module named cv2` | `pip install opencv-python` |
| Camera nera | Prova `--device 1` o `--device 2`, chiudi Zoom/Teams che la occupano |
| `Dataset vuoto` | Hai messo foto dentro `data/fist/`? Non dentro `data/` direttamente |
| `Nessuna classe trovata` | Cartella `data` vuota → crea sottocartelle |
| Accuratezza 33% | Foto troppo poche / luce diversa / mano non centrata → rifai dataset |
| Finestra non si chiude | Premi `q` con finestra selezionata, non `Esc` |
| `mypy` / `black` errori | Ignora, sono per sviluppatori, non per te |

---

## 9. Struttura cartelle (non toccare se non sai cosa fai)

```
S.V.C.O/
  src/svco/        → codice rete (non toccare)
  data/            → TUO dataset (crealo tu)
  gesture.npz      → pesi allenati
  classes.txt      → nomi gesti
  tests/           → test automatici
  docs/            → API.md, ARCHITECTURE.md
  USER_MANUAL.md   → questo file
```

---

## 10. Contatti & aiuto
- Apri `docs/API.md` per dettagli tecnici
- Lancia `python -m svco.main --help` per opzioni
- Se tutto fallisce: cancella `gesture.npz` e `classes.txt` e riparti da §5

**Fatto. Ora vai a fare il figo con la mano. ✌️**
