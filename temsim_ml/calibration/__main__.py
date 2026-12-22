"""``python -m temsim_ml.calibration simulate|noise|reconstruct|evaluate FOLDER`` (see the package docstring)."""

from __future__ import annotations

import argparse
import dataclasses
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m temsim_ml.calibration", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("simulate", help="abTEM-Bild mit bekannten N/O erzeugen (braucht abTEM)")
    p.add_argument("folder")
    from .simulate import Settings
    for field in dataclasses.fields(Settings):
        if field.name == "detector_mrad":
            p.add_argument("--detector-mrad", type=float, nargs=2, default=list(field.default))
        else:
            p.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=field.default)

    p = sub.add_parser("noise", help="Rohbild und Target aus dem abTEM-Bild neu erzeugen (anderes Rauschen)")
    p.add_argument("folder")
    p.add_argument("--noise-ratio", type=float)
    p.add_argument("--contrast", type=float)
    p.add_argument("--gauss-px", type=float)
    p.add_argument("--jitter-A", type=float)
    p.add_argument("--seed", type=int)

    p = sub.add_parser("reconstruct", help="Stickstoff-Validierung auf dem Bild")
    p.add_argument("folder")
    p.add_argument("--device", default="")
    p.add_argument("--model", default="", help="ML-Modell (leer: das neueste globale)")
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument("--patience", type=int, default=200)
    p.add_argument("--radius-A", type=float, default=5.0)
    p.add_argument("--reference-nm", type=float, default=2.0)
    p.add_argument("--output", default="", help="Jobordner (Standard: FOLDER/rekonstruktion)")

    p = sub.add_parser("evaluate", help="Ergebnis mit der Wahrheit vergleichen: Test und Kalibrierung")
    p.add_argument("folder")
    p.add_argument("--output", default="", help="Jobordner der Rekonstruktion (Standard: FOLDER/rekonstruktion)")

    args = parser.parse_args(argv)
    if args.command == "simulate":
        from . import simulate
        values = {f.name: getattr(args, f.name) for f in dataclasses.fields(Settings)}
        values["detector_mrad"] = tuple(values["detector_mrad"])
        simulate.run(args.folder, Settings(**values))
    elif args.command == "noise":
        from . import simulate
        simulate.renoise(args.folder, **{k: v for k, v in (("noise_ratio", args.noise_ratio),
                                                           ("contrast", args.contrast), ("gauss_px", args.gauss_px),
                                                           ("jitter_A", args.jitter_A), ("seed", args.seed))
                                         if v is not None})
    elif args.command == "reconstruct":
        from . import evaluate
        state = evaluate.reconstruct(args.folder, output=args.output, device=args.device, model=args.model,
                                     max_steps=args.max_steps, patience=args.patience, radius_A=args.radius_A,
                                     reference_nm=args.reference_nm)
        print(state)
    else:
        from . import evaluate
        report = evaluate.evaluate(args.folder, output=args.output)
        print(evaluate.text(report))
        from . import picture
        print(picture.reconstruction(args.folder, report["result"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
