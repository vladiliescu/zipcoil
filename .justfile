default:
    @just --list

check:
    uv run ruff check . && uv run ty check .