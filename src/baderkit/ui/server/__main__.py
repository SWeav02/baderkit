# -*- coding: utf-8 -*-
"""CLI entrypoint for launching the BaderKit local sidecar server."""

import argparse

from .app import run_server


def main() -> None:
    parser = argparse.ArgumentParser(description="BaderKit local GUI sidecar server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--token", default=None)
    parser.add_argument("--max-ram", type=float, default=1536.0, dest="max_ram_mb")
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--ready-json", action="store_true", dest="print_ready_json")
    args = parser.parse_args()
    run_server(
        host=args.host,
        port=args.port,
        token=args.token,
        max_ram_mb=args.max_ram_mb,
        open_browser=args.open_browser,
        print_ready_json=args.print_ready_json,
    )


if __name__ == "__main__":
    main()
