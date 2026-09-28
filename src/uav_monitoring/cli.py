"""Command-line interface for batch processing and the live dashboard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .config import PipelineConfig, SimulationConfig
from .pipeline import VideoPipeline


def _class_ids(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "classes must be comma-separated numeric IDs, for example 0,2,7"
        ) from exc
    if not result:
        raise argparse.ArgumentTypeError("at least one class ID is required")
    return result


def _add_vision_arguments(
    parser: argparse.ArgumentParser, *, hfov: float, vfov: float
) -> None:
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO weights or name")
    parser.add_argument(
        "--tracker",
        default="botsort_reid.yaml",
        help="tracker YAML (default: packaged BoT-SORT with ReID)",
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--device", help="inference device, e.g. cpu, 0, or cuda:0")
    parser.add_argument(
        "--classes", type=_class_ids, help="optional comma-separated class IDs"
    )
    parser.add_argument("--hfov", type=float, default=hfov, help="horizontal FOV")
    parser.add_argument("--vfov", type=float, default=vfov, help="vertical FOV")


def _add_output_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-jsonl", type=Path)
    parser.add_argument("--output-video", type=Path)


def _add_pipeline_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--video", required=True, type=Path, help="input video file")
    parser.add_argument(
        "--telemetry",
        type=Path,
        default=Path("data/telemetry/simulated.csv"),
        help="timestamped telemetry CSV",
    )
    _add_vision_arguments(parser, hfov=78.0, vfov=64.0)
    parser.add_argument(
        "--max-sync-gap",
        type=float,
        help="reject telemetry farther than this many seconds",
    )
    parser.add_argument("--frame-stride", type=int, default=1)
    _add_output_arguments(parser)


def _add_server_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--log-level",
        choices=("critical", "error", "warning", "info", "debug", "trace"),
        default="info",
    )


def _config(args: argparse.Namespace, *, realtime: bool) -> PipelineConfig:
    return PipelineConfig(
        video_path=args.video,
        telemetry_path=args.telemetry,
        model=args.model,
        tracker=args.tracker,
        confidence=args.confidence,
        iou=args.iou,
        device=args.device,
        classes=args.classes,
        horizontal_fov_deg=args.hfov,
        vertical_fov_deg=args.vfov,
        max_sync_gap_s=args.max_sync_gap,
        frame_stride=args.frame_stride,
        output_jsonl=args.output_jsonl,
        output_video=args.output_video,
        show=getattr(args, "show", False),
        realtime=realtime,
    )


def _run(args: argparse.Namespace) -> int:
    config = _config(args, realtime=args.realtime)

    def print_targets(record: dict[str, Any], _jpeg: bytes | None) -> None:
        if args.quiet:
            return
        for target in record["targets"]:
            print(json.dumps(target, ensure_ascii=False, allow_nan=False))

    summary = VideoPipeline(config).run(on_frame=print_targets)
    print(json.dumps({"summary": summary.as_dict()}, indent=2))
    return 0


def _serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "FastAPI/Uvicorn dependencies are missing; run `pip install -e .`."
        ) from exc

    from .api import MonitoringState, create_app
    from .runtime import make_pipeline_worker

    config = _config(args, realtime=not args.no_realtime)
    # Validate paths synchronously so a typo fails before the server starts.
    config.validate()
    state = MonitoringState()
    app = create_app(state=state, worker=make_pipeline_worker(config, state))
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def _simulation_config(args: argparse.Namespace) -> SimulationConfig:
    return SimulationConfig(
        camera_topic=args.camera_topic,
        mavsdk_address=args.mavsdk_address,
        model=args.model,
        tracker=args.tracker,
        confidence=args.confidence,
        iou=args.iou,
        device=args.device,
        classes=args.classes,
        horizontal_fov_deg=args.hfov,
        vertical_fov_deg=args.vfov,
        max_sync_gap_s=args.max_sync_gap,
        telemetry_rate_hz=args.telemetry_rate,
        connection_timeout_s=args.connection_timeout,
        camera_timeout_s=args.camera_timeout,
        output_jsonl=args.output_jsonl,
        output_video=args.output_video,
        output_fps=args.output_fps,
        show=args.show,
    )


def _serve_simulation(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "FastAPI/Uvicorn dependencies are missing; install the project first."
        ) from exc

    from .api import MonitoringState, create_app
    from .runtime import make_monitoring_worker
    from .simulation_pipeline import SimulationPipeline

    config = _simulation_config(args)
    config.validate()
    state = MonitoringState()
    pipeline = SimulationPipeline(config)
    app = create_app(
        state=state, worker=make_monitoring_worker(pipeline, state)
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="uav-monitor",
        description="Ground-station UAV detection, BoT-SORT, and geolocation MVP",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="process a recorded video")
    _add_pipeline_arguments(run)
    run.set_defaults(
        output_jsonl=Path("runs/targets.jsonl"),
        output_video=Path("runs/annotated.mp4"),
    )
    run.add_argument("--show", action="store_true", help="show an OpenCV window")
    run.add_argument(
        "--realtime", action="store_true", help="pace processing to source FPS"
    )
    run.add_argument("--quiet", action="store_true", help="do not print targets")
    run.set_defaults(handler=_run)

    serve = subparsers.add_parser("serve", help="run API and browser dashboard")
    _add_pipeline_arguments(serve)
    serve.set_defaults(output_jsonl=Path("runs/targets.jsonl"))
    _add_server_arguments(serve)
    serve.add_argument(
        "--no-realtime",
        action="store_true",
        help="process as quickly as possible instead of source speed",
    )
    serve.set_defaults(handler=_serve)

    simulation = subparsers.add_parser(
        "serve-sim", help="run dashboard from PX4 SITL and Gazebo inputs"
    )
    _add_vision_arguments(simulation, hfov=99.7, vfov=83.3)
    _add_output_arguments(simulation)
    _add_server_arguments(simulation)
    simulation.add_argument(
        "--camera-topic",
        default="auto",
        help="Gazebo image topic, or 'auto' to discover the x500 camera",
    )
    simulation.add_argument(
        "--mavsdk-address", default="udpin://0.0.0.0:14540"
    )
    simulation.add_argument("--telemetry-rate", type=float, default=20.0)
    simulation.add_argument("--max-sync-gap", type=float, default=0.5)
    simulation.add_argument("--connection-timeout", type=float, default=30.0)
    simulation.add_argument("--camera-timeout", type=float, default=30.0)
    simulation.add_argument("--output-fps", type=float, default=30.0)
    simulation.add_argument("--show", action="store_true")
    simulation.set_defaults(
        output_jsonl=Path("runs/simulation-targets.jsonl"),
        handler=_serve_simulation,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
