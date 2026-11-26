"""Diagnose WebSocket handshake against the ra2yrcpp instrumentation service."""
import asyncio
import sys

import aiohttp


async def probe(urls):
    async with aiohttp.ClientSession() as s:
        for url in urls:
            try:
                async with s.ws_connect(url, timeout=aiohttp.ClientTimeout(total=4)) as ws:
                    print("OK   ", url, "protocol=", ws.protocol, "subprotocol=", ws.ws_protocol)
            except Exception as e:
                print("ERR  ", url, type(e).__name__, str(e)[:200])


if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "14521"
    urls = [
        f"http://127.0.0.1:{port}",
        f"ws://127.0.0.1:{port}",
        f"http://127.0.0.1:{port}/",
    ]
    asyncio.run(probe(urls))
