"""Minimal RA2/YR MIX reader for original-game data extraction.

This is intentionally a data reader, not a game engine: it only exposes the
raw files needed to build the Tensor Core rule table.  The encrypted branch
uses the Westwood public key from the original MIX format and Blowfish ECB.
"""
from __future__ import annotations

import base64
import binascii
import re
import struct
from dataclasses import dataclass
from pathlib import Path

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes


PUBKEY = "AihRvNoIbTn85FZRYNZRcT+i6KpU+maCsEqr3Q5q+LDB5tH7Tz2qQ38V"


def crc32_ts(name: str) -> int:
    """CRC32 with the TS/RA2 four-byte padding convention."""
    raw = name.upper().encode("ascii")
    n = len(raw)
    rounded = (n // 4) * 4
    padded = bytearray(raw)
    if n != rounded:
        pad = 4 - n % 4
        padded.append(n - rounded)
        for _ in range(1, pad):
            padded.append(raw[rounded])
    return binascii.crc32(bytes(padded)) & 0xFFFFFFFF


def load_xcc_names(path: str | Path) -> dict[int, str]:
    """Parse RA2YR_ReSource's generated xcc_names.hpp table."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    out: dict[int, str] = {}
    for h, name in re.findall(r'\{0x([0-9A-Fa-f]+),\s*"([^"]*)"\}', text):
        out[int(h, 16)] = name
    return out


def _blowfish_key(key_source: bytes) -> bytes:
    der = base64.b64decode(PUBKEY + "==")
    if der[0] != 2:
        raise ValueError("unexpected Westwood public key encoding")
    mlen = der[1]
    modulus = int.from_bytes(der[2:2 + mlen], "big")
    a = (modulus.bit_length() - 1 - 1) // 8
    nchunk = a + 1
    pre_len = (55 // a + 1) * nchunk
    out = bytearray()
    for off in range(0, min(pre_len, len(key_source)), nchunk):
        chunk = key_source[off:off + nchunk]
        if len(chunk) != nchunk:
            break
        n = int.from_bytes(chunk, "little")
        r = pow(n, 0x10001, modulus)
        out.extend(r.to_bytes(nchunk, "little")[:a])
    return bytes(out[:56])


def _bf_decrypt(key: bytes, data: bytes) -> bytes:
    if len(data) % 8:
        raise ValueError("encrypted MIX block is not 8-byte aligned")
    cipher = Cipher(algorithms.Blowfish(key), modes.ECB())
    dec = cipher.decryptor()
    return dec.update(data) + dec.finalize()


@dataclass(frozen=True)
class MixEntry:
    id: int
    offset: int
    size: int


class MixFile:
    def __init__(self, path: str | Path, names: dict[int, str] | None = None):
        self.path = Path(path)
        self.data = self.path.read_bytes()
        self.names = names or {}
        self.entries: list[MixEntry] = []
        self.data_start = 0
        self.encrypted = False
        self._parse()

    def _parse(self) -> None:
        data = self.data
        if len(data) < 10:
            raise ValueError("MIX file too small")
        first = struct.unpack_from("<H", data, 0)[0]
        if first == 0:
            flags = struct.unpack_from("<H", data, 2)[0]
            if flags & 2:
                self.encrypted = True
                key_source = data[4:84]
                key = _blowfish_key(key_source)
                enc_off = 84
                first_block = _bf_decrypt(key, data[enc_off:enc_off + 8])
                count, body_size = struct.unpack_from("<hi", first_block, 0)
                if count <= 0 or count > 65535:
                    raise ValueError(f"invalid encrypted MIX count {count}")
                total = 6 + count * 12
                padded = (total + 7) // 8 * 8
                enc = data[enc_off:enc_off + padded]
                plain = _bf_decrypt(key, enc)
                index_off = 6
                self.data_start = enc_off + padded
            else:
                count, body_size = struct.unpack_from("<hi", data, 4)
                index_off = 10
                self.data_start = index_off + count * 12
        else:
            count, body_size = struct.unpack_from("<hi", data, 0)
            index_off = 6
            self.data_start = index_off + count * 12
        if count <= 0 or count > 65535:
            raise ValueError(f"invalid MIX count {count}")
        if self.data_start + body_size > len(self.data):
            # Some mods pad/truncate the body; still expose the index and let
            # extract() report per-entry bounds.
            pass
        self.entries = []
        for i in range(count):
            eid, off, size = struct.unpack_from(
                "<Iii", data if not self.encrypted else plain,
                index_off + i * 12)
            self.entries.append(MixEntry(eid, off, size))
        self.body_size = body_size

    def name_of(self, entry: MixEntry) -> str | None:
        return self.names.get(entry.id)

    def list_named(self) -> list[tuple[str, MixEntry]]:
        out = []
        for e in self.entries:
            n = self.name_of(e)
            if n:
                out.append((n, e))
        return out

    def extract(self, entry: MixEntry) -> bytes:
        start = self.data_start + entry.offset
        end = start + entry.size
        if entry.offset < 0 or entry.size < 0 or end > len(self.data):
            raise ValueError(f"entry out of bounds: {entry}")
        return self.data[start:end]

    def extract_name(self, name: str) -> bytes:
        want = name.upper()
        for e in self.entries:
            n = self.name_of(e)
            if n and n.upper() == want:
                return self.extract(e)
        raise KeyError(name)

