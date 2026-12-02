pattern = "sub[ _-]?ro|s[uo]?b+[ _-]?r[aiou]{0,2}g"

def find_values(
    tables: dict[str, list[str]], pattern: str, max_rows: int
) -> tuple[list[tuple[str, str, int, str]], list[tuple[str, str]]]:
    """Scan every table. Returns (matches, tables that failed with the reason)."""
    hits: list[tuple[str, str, int, str]] = []
    failed: list[tuple[str, str]] = []
    for i, (full_name, cols) in enumerate(tables.items(), start=1):
        try:
            hits += scan_table(full_name=full_name, string_cols=cols, pattern=pattern, max_rows=max_rows)
        except Exception as e:
            failed.append((full_name, str(e)[:200]))
        if i % 50 == 0:
            print(f"scanned {i} of {len(tables)} tables, {len(hits)} matching columns so far, {len(failed)} failed")
    return hits, failed
