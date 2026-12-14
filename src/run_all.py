"""Run the per-subject pipeline for all included subjects (in parallel).

    uv run python -m src.run_all              # all included subjects, one at a time
    uv run python -m src.run_all --subjects 002 003
    uv run python -m src.run_all --force      # ignore cached results

Each subject logs to ``results/logs/sub-XXX.log``; subjects whose outputs were
made by the current ``pipeline.PIPELINE_VERSION`` are skipped.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback

# Decision: limit BLAS threads per worker (only matters with --jobs > 1).
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "4")

from joblib import Parallel, delayed  # noqa: E402

from . import config as cfg  # noqa: E402

LOG_ROOT = cfg.FIG_ROOT.parent / "logs"


def _run_one(subject: str, figures: bool) -> tuple[str, str]:
    from . import pipeline  # import inside the worker process

    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_ROOT / f"sub-{subject}.log", "w") as fh:
        def log(msg):
            print(msg, file=fh, flush=True)

        try:
            r = pipeline.run_subject(subject, figures=figures, log=log)
            return subject, f"ok ({r['runtime_s']} s)"
        except Exception:  # keep going with the other subjects, report at the end
            log(traceback.format_exc())
            return subject, "FAILED: " + traceback.format_exc().strip().splitlines()[-1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="*", default=None)
    # Decision: sequential by default. Rationale: 3 parallel subjects (~3 GB
    # each, data on a USB drive) froze a 16 GB MacBook Air (watchdog reset).
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)

    from . import pipeline

    subjects = args.subjects or cfg.subject_list()
    todo = [s for s in subjects if args.force or not pipeline.is_done(s)]
    print(f"{len(subjects)} subjects, {len(subjects) - len(todo)} cached, running {len(todo)}", flush=True)
    out = Parallel(n_jobs=args.jobs, verbose=0, return_as="generator_unordered")(
        delayed(_run_one)(s, not args.no_figures) for s in todo
    )
    failed = []
    for subject, status in out:
        print(f"sub-{subject}: {status}", flush=True)
        if status.startswith("FAILED"):
            failed.append(subject)
    print("failed:", failed or "none", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
