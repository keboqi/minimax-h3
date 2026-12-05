"""Shared formatting for file sizes and counted items in status messages."""


def format_bytes(num_bytes: int) -> str:
    if num_bytes >= (1 << 30):
        return f"{num_bytes / (1 << 30):.2f} GB"
    if num_bytes >= (1 << 20):
        return f"{num_bytes / (1 << 20):.1f} MB"
    if num_bytes >= (1 << 10):
        return f"{num_bytes / (1 << 10):.0f} KB"
    return f"{num_bytes} B"


def plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"
