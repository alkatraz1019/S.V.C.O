"""CLI S.V.C.O: train e run da terminale.

Comandi::

    python -m svco.main train --data data --epochs 20 --out gesture.npz
    python -m svco.main run --model gesture.npz --classes classes.txt

Example:
    >>> import argparse  # doctest: +SKIP
    >>> _ = argparse.ArgumentParser()  # doctest: +SKIP
"""

from __future__ import annotations

import argparse
from pathlib import Path

from svco.actions import GestureActionMapper
from svco.camera import CameraProcessor
from svco.dataset import GestureDataset, train_val_split
from svco.gesture_model import GestureNet, TrainerConfig
from svco.preprocessing import FramePreprocessor


def train_cmd(args: argparse.Namespace) -> None:
    """Esegue training da cartella dataset.

    Args:
        args: Namespace con ``data``, ``out``, ``size``, ``epochs``,
            ``batch_size``, ``lr``.

    Raises:
        ValueError: Se dataset vuoto o classi mancanti.
    """
    pre = FramePreprocessor(size=args.size)
    ds = GestureDataset.from_directory(Path(args.data), pre)
    x, y = ds.load()
    (x_train, y_train), (x_val, y_val) = train_val_split(x, y, val_ratio=0.2)
    print(f"Classi: {ds.classes} | train={len(y_train)} val={len(y_val)}")
    net = GestureNet(num_classes=len(ds.classes), img_size=args.size)
    net.class_names = ds.classes
    cfg = TrainerConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    net.fit(x_train, y_train, x_val, y_val, cfg)
    net.save(args.out)
    print(f"Modello salvato in {args.out}")
    Path("classes.txt").write_text("\n".join(ds.classes), encoding="utf-8")


def run_cmd(args: argparse.Namespace) -> None:
    """Avvia camera e inferenza live.

    Args:
        args: Namespace con ``model``, ``classes``, ``size``, ``device``,
            ``threshold``, ``cooldown``, ``command``.

    Raises:
        RuntimeError: Se camera non disponibile.
    """
    classes = (
        Path(args.classes).read_text(encoding="utf-8").splitlines()
        if Path(args.classes).exists()
        else ["fist", "open", "peace"]
    )
    pre = FramePreprocessor(size=args.size)
    net = GestureNet(num_classes=len(classes), img_size=args.size)
    net.class_names = classes
    try:
        net.load(args.model)
        print(f"Modello caricato da {args.model}")
    except Exception as e:
        print(f"Warning: modello non caricato ({e}), uso pesi random per demo")

    mapper = GestureActionMapper(cooldown=args.cooldown)

    def _action_factory(gesture: str):  # type: ignore[no-untyped-def]
        return lambda: print(f"[AZIONE] gesto rilevato: {gesture}")

    for g in classes:
        mapper.register(g, _action_factory(g))
    if args.command:
        mapper.register_command(classes[0], args.command)
    processor = CameraProcessor(
        gesture_net=net,
        preprocessor=pre,
        mapper=mapper,
        class_names=classes,
        device=args.device,
        threshold=args.threshold,
    )
    processor.run()


def main() -> None:
    """Entry point CLI.

    Parsa ``sys.argv`` e dispatcha a ``train`` o ``run``.

    Example:
        >>> from svco.main import main  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(
        prog="svco", description="S.V.C.O - Rete neurale gesture da zero"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_train = sub.add_parser("train", help="Allena la rete")
    p_train.add_argument("--data", required=True, help="Cartella dataset (sottocartelle = classi)")
    p_train.add_argument("--out", default="gesture.npz", help="File output pesi")
    p_train.add_argument("--size", type=int, default=64)
    p_train.add_argument("--epochs", type=int, default=20)
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--lr", type=float, default=0.001)
    p_train.set_defaults(func=train_cmd)

    p_run = sub.add_parser("run", help="Avvia camera + riconoscimento")
    p_run.add_argument("--model", default="gesture.npz")
    p_run.add_argument("--classes", default="classes.txt")
    p_run.add_argument("--size", type=int, default=64)
    p_run.add_argument("--device", type=int, default=0)
    p_run.add_argument("--threshold", type=float, default=0.7)
    p_run.add_argument("--cooldown", type=float, default=1.0)
    p_run.add_argument("--command", nargs="*", default=None, help="Comando da eseguire su gesto")
    p_run.set_defaults(func=run_cmd)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
