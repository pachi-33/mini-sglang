#!/usr/bin/env python3
"""Trace Nsight Systems CUDA activity back to an exact Python source stack.

Nsight Systems 2024.6 stores Python-on-CUDA backtraces as JSON payloads in
NVTX_EVENTS.  This script joins those payloads to CUDA API calls and GPU
kernels without requiring sqlite3's optional JSON1 extension.
"""

from __future__ import annotations

import argparse
import html
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterable


PYTHON_CUDA_KEY = "Python Backtrace on CUDA"
PYTHON_PERIODIC_KEY = "Python Periodic Sampling"
SERIALIZED_ID_SHIFT = 24
SERIALIZED_ID_MASK = 0xFFFFFF
PYTHON_CUDA_LIKE = f'%"{PYTHON_CUDA_KEY}"%'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect an Nsight Systems SQLite export and follow CUDA APIs or "
            "GPU kernels back to Python file:line call stacks."
        )
    )
    parser.add_argument("database", type=Path, help="SQLite exported with --include-json=true")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="root used to identify the nearest project-owned Python frame",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    summary = subparsers.add_parser("summary", help="show trace coverage and top linked APIs/kernels")
    summary.add_argument("--top", type=positive_int, default=10, help="number of top rows (default: 10)")
    summary.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    kernel = subparsers.add_parser("kernel", help="start at a GPU kernel and print its Python stack")
    add_query_options(kernel)
    kernel.add_argument("--name", help="case-insensitive substring of short or demangled kernel name")
    kernel.add_argument("--device", type=nonnegative_int, help="CUDA deviceId filter")

    api = subparsers.add_parser("api", help="start at a CUDA API call and print its Python stack")
    add_query_options(api)
    api.add_argument("--name", help="case-insensitive substring of CUDA API name")

    return parser.parse_args()


def positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def nonnegative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return value


def add_query_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--api", help="case-insensitive CUDA API substring filter")
    parser.add_argument("--pid", type=positive_int, help="OS process ID filter")
    parser.add_argument("--limit", type=positive_int, default=5, help="maximum matches (default: 5)")
    parser.add_argument("--offset", type=nonnegative_int, default=0, help="skip this many matches")
    parser.add_argument(
        "--sort",
        choices=("start", "duration"),
        default="duration",
        help="sort chronologically or longest duration first (default: duration)",
    )
    parser.add_argument("--full-kernel-name", action="store_true", help="do not abbreviate demangled names")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")


def open_database(path: Path) -> sqlite3.Connection:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def require_schema(connection: sqlite3.Connection) -> None:
    required = {
        "StringIds",
        "NVTX_EVENTS",
        "CUPTI_ACTIVITY_KIND_RUNTIME",
        "CUPTI_ACTIVITY_KIND_KERNEL",
    }
    present = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    missing = sorted(required - present)
    if missing:
        raise RuntimeError("not a compatible Nsight Systems CUDA export; missing: " + ", ".join(missing))


def pid_from_serialized_id(value: int) -> int:
    return (int(value) >> SERIALIZED_ID_SHIFT) & SERIALIZED_ID_MASK


def load_strings(connection: sqlite3.Connection) -> dict[int, str]:
    return {
        int(row[0]): html.unescape(row[1]) if row[1] is not None else ""
        for row in connection.execute("SELECT id, value FROM StringIds")
    }


def decode_python_stack(json_text: str, strings: dict[int, str]) -> dict[str, Any] | None:
    try:
        root = json.loads(json_text)
    except (TypeError, json.JSONDecodeError):
        return None
    payload = root.get(PYTHON_CUDA_KEY)
    if not isinstance(payload, dict):
        return None

    frames: list[dict[str, Any]] = []
    for frame in payload.get("Frames", []):
        if not isinstance(frame, dict):
            continue
        file_id = frame.get("File")
        function_id = frame.get("Function")
        frames.append(
            {
                "file": strings.get(file_id, f"<StringId {file_id}>") if file_id is not None else "<unknown>",
                "line": frame.get("Line"),
                "function": (
                    strings.get(function_id, f"<StringId {function_id}>")
                    if function_id is not None
                    else "<unknown>"
                ),
            }
        )
    return {
        "thread_state": payload.get("Thread state"),
        "thread_state_id": payload.get("Thread state ID"),
        # Nsight exports the leaf/innermost frame first.
        "frames_leaf_to_root": frames,
    }


def is_within_project(filename: str, project_root: Path) -> bool:
    if not filename.startswith("/"):
        return False
    try:
        Path(filename).resolve().relative_to(project_root.resolve())
        return True
    except ValueError:
        return False


def nearest_project_frame(stack: dict[str, Any], project_root: Path) -> dict[str, Any] | None:
    for frame in stack["frames_leaf_to_root"]:
        if is_within_project(frame["file"], project_root):
            return frame
    return None


def process_names(connection: sqlite3.Connection) -> dict[int, str]:
    try:
        return {
            int(row[0]): html.unescape(row[1])
            for row in connection.execute("SELECT pid, name FROM PROCESSES WHERE pid IS NOT NULL")
        }
    except sqlite3.OperationalError:
        return {}


PID_EQUAL_SQL = """
    ((r.globalTid >> 24) & 16777215) = ((k.globalPid >> 24) & 16777215)
"""


def summary_data(connection: sqlite3.Connection, top: int) -> dict[str, Any]:
    scalar = lambda sql, parameters=(): connection.execute(sql, parameters).fetchone()[0]
    total_kernels = scalar("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL")
    total_apis = scalar("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME")
    cuda_backtraces = scalar(
        "SELECT COUNT(*) FROM NVTX_EVENTS WHERE jsonText LIKE ?", (PYTHON_CUDA_LIKE,)
    )
    periodic_samples = scalar(
        "SELECT COUNT(*) FROM NVTX_EVENTS WHERE jsonText LIKE ?",
        (f'%"{PYTHON_PERIODIC_KEY}"%',),
    )
    exact_api_matches = scalar(
        """
        SELECT COUNT(*)
        FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
        JOIN NVTX_EVENTS AS n ON n.globalTid = r.globalTid AND n.start = r.start
        WHERE n.jsonText LIKE ?
        """,
        (PYTHON_CUDA_LIKE,),
    )
    linked_kernels = scalar(
        f"""
        SELECT COUNT(*)
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS r
          ON r.correlationId = k.correlationId AND {PID_EQUAL_SQL}
        JOIN NVTX_EVENTS AS n ON n.globalTid = r.globalTid AND n.start = r.start
        WHERE n.jsonText LIKE ?
        """,
        (PYTHON_CUDA_LIKE,),
    )
    unlinked_kernels = total_kernels - linked_kernels
    coverage_percent = (100.0 * linked_kernels / total_kernels) if total_kernels else 0.0

    names = process_names(connection)
    process_rows = connection.execute(
        """
        SELECT ((r.globalTid >> 24) & 16777215) AS pid, COUNT(*) AS count
        FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
        JOIN NVTX_EVENTS AS n ON n.globalTid = r.globalTid AND n.start = r.start
        WHERE n.jsonText LIKE ?
        GROUP BY pid ORDER BY count DESC
        """,
        (PYTHON_CUDA_LIKE,),
    ).fetchall()
    processes = [
        {"pid": int(row["pid"]), "name": names.get(int(row["pid"]), "<unknown>"), "backtraces": row["count"]}
        for row in process_rows
    ]

    api_rows = connection.execute(
        """
        SELECT s.value AS name, COUNT(*) AS count
        FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
        JOIN NVTX_EVENTS AS n ON n.globalTid = r.globalTid AND n.start = r.start
        LEFT JOIN StringIds AS s ON s.id = r.nameId
        WHERE n.jsonText LIKE ?
        GROUP BY s.value ORDER BY count DESC LIMIT ?
        """,
        (PYTHON_CUDA_LIKE, top),
    ).fetchall()

    kernel_rows = connection.execute(
        f"""
        SELECT COALESCE(short_name.value, demangled_name.value, '<unknown>') AS name,
               COUNT(*) AS count,
               SUM(k.end - k.start) AS total_ns
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS r
          ON r.correlationId = k.correlationId AND {PID_EQUAL_SQL}
        JOIN NVTX_EVENTS AS n ON n.globalTid = r.globalTid AND n.start = r.start
        LEFT JOIN StringIds AS short_name ON short_name.id = k.shortName
        LEFT JOIN StringIds AS demangled_name ON demangled_name.id = k.demangledName
        WHERE n.jsonText LIKE ?
        GROUP BY name ORDER BY total_ns DESC LIMIT ?
        """,
        (PYTHON_CUDA_LIKE, top),
    ).fetchall()

    return {
        "counts": {
            "gpu_kernels": total_kernels,
            "cuda_api_records": total_apis,
            "python_cuda_backtraces": cuda_backtraces,
            "python_periodic_samples": periodic_samples,
            "exact_api_backtrace_matches": exact_api_matches,
            "kernels_linked_to_python": linked_kernels,
            "gpu_kernels_without_python": unlinked_kernels,
            "kernel_link_coverage_percent": round(coverage_percent, 3),
        },
        "processes": processes,
        "top_cuda_apis": [{"name": html.unescape(row["name"] or "<unknown>"), "count": row["count"]} for row in api_rows],
        "top_kernels_by_gpu_time": [
            {
                "name": html.unescape(row["name"] or "<unknown>"),
                "count": row["count"],
                "total_ns": row["total_ns"],
            }
            for row in kernel_rows
        ],
    }


def kernel_matches(connection: sqlite3.Connection, args: argparse.Namespace) -> Iterable[sqlite3.Row]:
    conditions = ["n.jsonText LIKE ?"]
    parameters: list[Any] = [PYTHON_CUDA_LIKE]
    if args.name:
        conditions.append(
            "(LOWER(COALESCE(short_name.value, '')) LIKE ? OR LOWER(COALESCE(demangled_name.value, '')) LIKE ?)"
        )
        needle = f"%{args.name.lower()}%"
        parameters.extend((needle, needle))
    if args.api:
        conditions.append("LOWER(COALESCE(api_name.value, '')) LIKE ?")
        parameters.append(f"%{args.api.lower()}%")
    if args.pid is not None:
        conditions.append("((r.globalTid >> 24) & 16777215) = ?")
        parameters.append(args.pid)
    if args.device is not None:
        conditions.append("k.deviceId = ?")
        parameters.append(args.device)
    order = "(k.end - k.start) DESC, k.start" if args.sort == "duration" else "k.start"
    parameters.extend((args.limit, args.offset))
    return connection.execute(
        f"""
        SELECT k.rowid AS kernel_rowid, k.start AS kernel_start, k.end AS kernel_end,
               k.deviceId, k.streamId, k.correlationId, k.globalPid,
               short_name.value AS short_name, demangled_name.value AS demangled_name,
               r.rowid AS runtime_rowid, r.start AS api_start, r.end AS api_end,
               r.globalTid, r.callchainId, api_name.value AS api_name,
               n.rowid AS nvtx_rowid, n.jsonText
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS r
          ON r.correlationId = k.correlationId AND {PID_EQUAL_SQL}
        JOIN NVTX_EVENTS AS n ON n.globalTid = r.globalTid AND n.start = r.start
        LEFT JOIN StringIds AS short_name ON short_name.id = k.shortName
        LEFT JOIN StringIds AS demangled_name ON demangled_name.id = k.demangledName
        LEFT JOIN StringIds AS api_name ON api_name.id = r.nameId
        WHERE {' AND '.join(conditions)}
        ORDER BY {order} LIMIT ? OFFSET ?
        """,
        parameters,
    )


def api_matches(connection: sqlite3.Connection, args: argparse.Namespace) -> Iterable[sqlite3.Row]:
    api_filter = args.name or args.api
    conditions = ["n.jsonText LIKE ?"]
    parameters: list[Any] = [PYTHON_CUDA_LIKE]
    if api_filter:
        conditions.append("LOWER(COALESCE(api_name.value, '')) LIKE ?")
        parameters.append(f"%{api_filter.lower()}%")
    if args.pid is not None:
        conditions.append("((r.globalTid >> 24) & 16777215) = ?")
        parameters.append(args.pid)
    order = "(r.end - r.start) DESC, r.start" if args.sort == "duration" else "r.start"
    parameters.extend((args.limit, args.offset))
    return connection.execute(
        f"""
        SELECT r.rowid AS runtime_rowid, r.start AS api_start, r.end AS api_end,
               r.globalTid, r.correlationId, r.callchainId, api_name.value AS api_name,
               n.rowid AS nvtx_rowid, n.jsonText,
               k.rowid AS kernel_rowid, k.start AS kernel_start, k.end AS kernel_end,
               k.deviceId, k.streamId, k.globalPid,
               short_name.value AS short_name, demangled_name.value AS demangled_name
        FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
        JOIN NVTX_EVENTS AS n ON n.globalTid = r.globalTid AND n.start = r.start
        LEFT JOIN StringIds AS api_name ON api_name.id = r.nameId
        LEFT JOIN CUPTI_ACTIVITY_KIND_KERNEL AS k
          ON k.correlationId = r.correlationId AND {PID_EQUAL_SQL}
        LEFT JOIN StringIds AS short_name ON short_name.id = k.shortName
        LEFT JOIN StringIds AS demangled_name ON demangled_name.id = k.demangledName
        WHERE {' AND '.join(conditions)}
        ORDER BY {order} LIMIT ? OFFSET ?
        """,
        parameters,
    )


def unlinked_kernel_diagnostics(
    connection: sqlite3.Connection,
    args: argparse.Namespace,
    strings: dict[int, str],
) -> list[dict[str, Any]]:
    """Explain matching kernels whose correlated API has no Python payload."""
    conditions: list[str] = []
    parameters: list[Any] = []
    if args.name:
        conditions.append(
            "(LOWER(COALESCE(short_name.value, '')) LIKE ? OR LOWER(COALESCE(demangled_name.value, '')) LIKE ?)"
        )
        needle = f"%{args.name.lower()}%"
        parameters.extend((needle, needle))
    if args.pid is not None:
        conditions.append("((k.globalPid >> 24) & 16777215) = ?")
        parameters.append(args.pid)
    if args.device is not None:
        conditions.append("k.deviceId = ?")
        parameters.append(args.device)

    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    candidate_rows = connection.execute(
        f"""
        SELECT k.rowid, k.correlationId, k.globalPid
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
        LEFT JOIN StringIds AS short_name ON short_name.id = k.shortName
        LEFT JOIN StringIds AS demangled_name ON demangled_name.id = k.demangledName
        {where}
        """,
        parameters,
    ).fetchall()
    candidates: dict[tuple[int, int], set[int]] = {}
    for row in candidate_rows:
        key = (pid_from_serialized_id(row["globalPid"]), row["correlationId"])
        candidates.setdefault(key, set()).add(row["rowid"])
    if not candidates:
        return []

    exact_triggers = {
        (row[0], row[1])
        for row in connection.execute(
            "SELECT globalTid, start FROM NVTX_EVENTS WHERE jsonText LIKE ?",
            (PYTHON_CUDA_LIKE,),
        )
    }
    linked_keys: set[tuple[int, int]] = set()
    api_rows_by_key: dict[tuple[int, int], list[tuple[str, bool]]] = {}
    for row in connection.execute(
        "SELECT globalTid, start, correlationId, nameId, callchainId FROM CUPTI_ACTIVITY_KIND_RUNTIME"
    ):
        key = (pid_from_serialized_id(row["globalTid"]), row["correlationId"])
        if key not in candidates:
            continue
        if (row["globalTid"], row["start"]) in exact_triggers:
            linked_keys.add(key)
        name = html.unescape(strings.get(row["nameId"], "<unknown>"))
        if args.api and args.api.lower() not in name.lower():
            continue
        api_rows_by_key.setdefault(key, []).append((name, row["callchainId"] is not None))

    grouped: dict[str, dict[str, set[int]]] = {}
    for key, kernel_rowids in candidates.items():
        if key in linked_keys:
            continue
        api_rows = api_rows_by_key.get(key) or [("<no correlated CUDA API>", False)]
        for api_name, has_callchain in api_rows:
            group = grouped.setdefault(api_name, {"all": set(), "native": set()})
            group["all"].update(kernel_rowids)
            if has_callchain:
                group["native"].update(kernel_rowids)

    results = [
        {
            "api_name": api_name,
            "kernel_count": len(rowids["all"]),
            "kernels_with_native_callchain": len(rowids["native"]),
        }
        for api_name, rowids in grouped.items()
    ]
    return sorted(results, key=lambda item: item["kernel_count"], reverse=True)[:8]


def row_to_match(
    row: sqlite3.Row,
    strings: dict[int, str],
    project_root: Path,
) -> dict[str, Any] | None:
    stack = decode_python_stack(row["jsonText"], strings)
    if stack is None:
        return None
    pid = pid_from_serialized_id(row["globalTid"])
    stack["nearest_project_frame"] = nearest_project_frame(stack, project_root)
    result: dict[str, Any] = {
        "process": {"pid": pid, "global_tid": row["globalTid"]},
        "cuda_api": {
            "rowid": row["runtime_rowid"],
            "name": html.unescape(row["api_name"] or "<unknown>"),
            "start_ns": row["api_start"],
            "end_ns": row["api_end"],
            "duration_ns": row["api_end"] - row["api_start"],
            "correlation_id": row["correlationId"],
            "native_callchain_id": row["callchainId"],
        },
        "python_backtrace": {
            **stack,
            "nvtx_rowid": row["nvtx_rowid"],
            "trigger_start_ns": row["api_start"],
            "api_start_delta_ns": 0,
            "match": "exact globalTid + start",
        },
    }
    if row["kernel_rowid"] is not None:
        result["gpu_kernel"] = {
            "rowid": row["kernel_rowid"],
            "short_name": html.unescape(row["short_name"] or "<unknown>"),
            "demangled_name": html.unescape(row["demangled_name"] or row["short_name"] or "<unknown>"),
            "start_ns": row["kernel_start"],
            "end_ns": row["kernel_end"],
            "duration_ns": row["kernel_end"] - row["kernel_start"],
            "device_id": row["deviceId"],
            "stream_id": row["streamId"],
        }
    return result


def ns_string(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.3f} ms"
    if value >= 1_000:
        return f"{value / 1_000:.3f} us"
    return f"{value} ns"


def clip(text: str, width: int = 140) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


def frame_text(frame: dict[str, Any]) -> str:
    line = frame.get("line")
    suffix = f":{line}" if line is not None else ""
    return f"{frame['file']}{suffix} in {frame['function']}()"


def print_summary(data: dict[str, Any]) -> None:
    counts = data["counts"]
    print("Trace coverage")
    for label, key in (
        ("GPU kernel records", "gpu_kernels"),
        ("CUDA API records", "cuda_api_records"),
        ("Python-on-CUDA backtraces", "python_cuda_backtraces"),
        ("Periodic Python samples", "python_periodic_samples"),
        ("Backtraces exactly matched to APIs", "exact_api_backtrace_matches"),
        ("GPU kernels linked through APIs to Python", "kernels_linked_to_python"),
        ("GPU kernels without an exact Python stack", "gpu_kernels_without_python"),
    ):
        print(f"  {label:43} {counts[key]}")
    print(f"  {'Kernel-to-Python coverage':43} {counts['kernel_link_coverage_percent']:.3f}%")
    print("\nProcesses with Python-on-CUDA backtraces")
    for process in data["processes"]:
        print(f"  PID {process['pid']:<8} {process['backtraces']:>8}  {process['name']}")
    print("\nTop captured CUDA APIs")
    for row in data["top_cuda_apis"]:
        print(f"  {row['count']:>8}  {row['name']}")
    print("\nTop linked kernels by total GPU time")
    for row in data["top_kernels_by_gpu_time"]:
        print(f"  {ns_string(row['total_ns']):>12}  {row['count']:>6}x  {clip(row['name'], 110)}")


def print_match(index: int, match: dict[str, Any], full_kernel_name: bool) -> None:
    api = match["cuda_api"]
    process = match["process"]
    kernel = match.get("gpu_kernel")
    print(f"[{index}] PID {process['pid']}  CUDA API row {api['rowid']}")
    if kernel:
        shown_name = kernel["demangled_name"] if full_kernel_name else kernel["short_name"]
        if not shown_name or shown_name == "<unknown>":
            shown_name = kernel["demangled_name"]
        print(
            f"    GPU {kernel['device_id']} stream {kernel['stream_id']} | "
            f"kernel {ns_string(kernel['duration_ns'])} | row {kernel['rowid']}"
        )
        print(f"    kernel: {shown_name if full_kernel_name else clip(shown_name)}")
    print(
        f"    CUDA API: {api['name']} | {ns_string(api['duration_ns'])} | "
        f"correlationId={api['correlation_id']} | callchainId={api['native_callchain_id']}"
    )
    python = match["python_backtrace"]
    print(
        "    Python trigger: exact globalTid + start "
        f"(NVTX row {python['nvtx_rowid']}, delta={python['api_start_delta_ns']} ns)"
    )
    nearest = python["nearest_project_frame"]
    if nearest:
        print(f"    nearest project frame: {frame_text(nearest)}")
    else:
        print("    nearest project frame: <none in configured project root>")
    print("    Python stack (caller -> CUDA API):")
    frames = list(reversed(python["frames_leaf_to_root"]))
    for frame_index, frame in enumerate(frames):
        print(f"      {frame_index:02d}  {frame_text(frame)}")


def run() -> int:
    args = parse_args()
    try:
        connection = open_database(args.database)
        require_schema(connection)
    except (FileNotFoundError, sqlite3.Error, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    with connection:
        if args.command == "summary":
            data = summary_data(connection, args.top)
            if args.json:
                print(json.dumps(data, ensure_ascii=False, indent=2))
            else:
                print_summary(data)
            if data["counts"]["python_cuda_backtraces"] == 0:
                print(
                    "\nNo Python-on-CUDA payloads found. Re-export with: "
                    "nsys export --type=sqlite --include-json=true ...",
                    file=sys.stderr,
                )
                return 1
            return 0

        strings = load_strings(connection)
        rows = kernel_matches(connection, args) if args.command == "kernel" else api_matches(connection, args)
        matches = [
            match
            for row in rows
            if (match := row_to_match(row, strings, args.project_root)) is not None
        ]
        if args.json:
            print(json.dumps(matches, ensure_ascii=False, indent=2))
        else:
            for index, match in enumerate(matches, 1):
                if index > 1:
                    print()
                print_match(index, match, args.full_kernel_name)
        if not matches:
            diagnostics: list[dict[str, Any]] = []
            if args.command == "kernel":
                diagnostics = unlinked_kernel_diagnostics(connection, args, strings)
                if diagnostics:
                    print(
                        "Matching GPU kernels exist, but their CUDA API has no exact "
                        "Python-on-CUDA payload:",
                        file=sys.stderr,
                    )
                    for diagnostic in diagnostics:
                        print(
                            f"  {diagnostic['kernel_count']} kernel(s) via "
                            f"{diagnostic['api_name']}; "
                            f"native callchain present for "
                            f"{diagnostic['kernels_with_native_callchain']}",
                            file=sys.stderr,
                        )
            if diagnostics:
                print(
                    "Exact attribution is unavailable for these API records; the tool will not "
                    "substitute a nearby periodic Python sample.",
                    file=sys.stderr,
                )
            else:
                print(
                    "No exact CUDA/Python stack matches found for the selected filters. "
                    "Run the summary command and confirm the database was exported with --include-json=true.",
                    file=sys.stderr,
                )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
