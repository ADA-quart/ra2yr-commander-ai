"""v23 (P4): cap the parser's 'unknown TypeClass' spam at the first 20."""
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "ra2" / "state_parser.cpp"
src = SRC.read_text()

a = 'eprintf("unknown TypeClass: {}", static_cast<int>(t));'
assert src.count(a) == 1, "unknown TypeClass anchor"
src = src.replace(
    a,
    "static int s_unknown = 0; if (++s_unknown <= 20) { "
    'eprintf("unknown TypeClass: {}", static_cast<int>(t)); }')

SRC.write_text(src)
print("poc v23 applied (unknown-TypeClass capped at 20)")
