"""CLI entrypoint for MedDeID-VN."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError
from pydicom import dcmread

from meddeid_vn import __version__
from meddeid_vn.audit import JsonlAuditSink, export_batch_report, process_dicom_file
from meddeid_vn.config import load_profile
from meddeid_vn.crypto import InvalidProjectKeyError, load_project_key
from meddeid_vn.pixel import (
    OcrEngine,
    OcrEngineConfigError,
    OcrMode,
    build_ocr_engine_from_env,
    resolve_ocr_mode_for_modality,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meddeid-vn",
        description="Multi-layer, fail-closed DICOM de-identification CLI (2D modalities).",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print package version and exit.",
    )
    subparsers = parser.add_subparsers(dest="command")

    check_parser = subparsers.add_parser(
        "check-profile",
        help="Validate a YAML whitelist de-identification profile.",
    )
    check_parser.add_argument("profile_path", help="Path to YAML profile file.")

    run_parser = subparsers.add_parser(
        "run",
        help="Run fail-closed Stages 1-6 on a DICOM file or directory.",
    )
    run_parser.add_argument("--input", required=True, help="Input DICOM file or directory.")
    run_parser.add_argument(
        "--profile",
        default="profiles/vn_strict_v1.yaml",
        help="Path to YAML whitelist profile.",
    )
    run_parser.add_argument("--output-dir", required=True, help="Directory for clean DICOMs.")
    run_parser.add_argument(
        "--quarantine-dir",
        required=True,
        help="Directory for PHI-free quarantine manifests.",
    )
    run_parser.add_argument(
        "--audit-log",
        required=True,
        help="Path to append-only PHI-free JSONL audit log.",
    )
    run_parser.add_argument(
        "--report",
        default="",
        help="Optional path for aggregate PHI-free JSON batch summary.",
    )
    run_parser.add_argument(
        "--ocr",
        choices=("rapidocr", "hybrid_onnx", "noop"),
        default=None,
        help="OCR engine backend (defaults to MEDDEID_OCR_MODE or rapidocr).",
    )
    run_parser.add_argument(
        "--onnx-model",
        default="",
        help="Path to ONNX burn-in detector model for hybrid_onnx mode.",
    )
    run_parser.add_argument(
        "--strict-full-image",
        action="store_true",
        help="Scan full 2D image instead of default border/US-peripheral ROIs.",
    )
    run_parser.add_argument(
        "--run-dciodvfy",
        action="store_true",
        help="Run dciodvfy validation if installed on PATH.",
    )
    return parser


def _collect_inputs(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.rglob("*") if p.is_file())
    return []


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version:
        print(f"meddeid-vn {__version__}")
        return 0

    if args.command == "check-profile":
        try:
            profile = load_profile(args.profile_path)
        except (OSError, ValueError, ValidationError) as exc:
            print(f"ERROR: invalid profile ({exc})")
            return 1
        print(f"OK: {profile.profile_id}@{profile.version} ({profile.mode})")
        return 0

    if args.command == "run":
        try:
            profile = load_profile(args.profile)
            key = load_project_key()
        except (OSError, ValueError, ValidationError, InvalidProjectKeyError) as exc:
            print(f"ERROR: {exc}")
            return 1

        inputs = _collect_inputs(Path(args.input))
        if not inputs:
            print("ERROR: no input files found")
            return 1

        raw_mode = (
            args.ocr if args.ocr is not None else os.environ.get("MEDDEID_OCR_MODE", "rapidocr")
        )
        env_onnx = os.environ.get("MEDDEID_ONNX_MODEL_PATH", "")
        raw_onnx = (args.onnx_model or env_onnx).strip() or None
        file_modalities: list[tuple[Path, str | None]] = []
        for path in inputs:
            modality: str | None = None
            try:
                hdr = dcmread(path, stop_before_pixels=True)
                modality = str(hdr.get("Modality", "")).strip().upper() or None
            except Exception:
                modality = None
            file_modalities.append((path, modality))

        engine_cache: dict[OcrMode, OcrEngine] = {}
        try:
            resolved_plan: list[tuple[Path, OcrMode]] = [
                (
                    path,
                    resolve_ocr_mode_for_modality(
                        raw_mode,
                        raw_onnx,
                        modality=modality,
                    ),
                )
                for path, modality in file_modalities
            ]
            for _path, resolved_mode in resolved_plan:
                if resolved_mode not in engine_cache:
                    engine, _ = build_ocr_engine_from_env(
                        mode=resolved_mode,
                        onnx_model_path=raw_onnx,
                    )
                    engine_cache[resolved_mode] = engine
        except OcrEngineConfigError as exc:
            print(f"ERROR: {exc}")
            return 1

        sink = JsonlAuditSink(args.audit_log)
        results = [
            process_dicom_file(
                input_path=path,
                output_dir=args.output_dir,
                quarantine_dir=args.quarantine_dir,
                audit_sink=sink,
                key=key,
                profile=profile,
                ocr_engine=engine_cache[resolved_mode],
                strict_full_image=args.strict_full_image,
                run_dciodvfy=args.run_dciodvfy,
            )
            for path, resolved_mode in resolved_plan
        ]
        profile_version = f"{profile.profile_id}@{profile.version}"
        clean_n = sum(1 for r in results if r.status.value == "CLEAN")
        quarantine_n = len(results) - clean_n
        if args.report:
            export_batch_report(results, args.report, profile_version)
        print(
            f"DONE: total={len(results)} clean={clean_n} quarantine={quarantine_n} "
            f"profile={profile_version}"
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
