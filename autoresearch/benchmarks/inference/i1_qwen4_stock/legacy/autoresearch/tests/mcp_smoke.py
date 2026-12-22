"""Exercise the tool via the MCP stdio transport, without PH."""

import asyncio
import json
import sys
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    script = (
        Path(__file__).resolve().parents[1]
        / "benchmarks/inference/i1_qwen4_stock/market.py"
    )
    params = StdioServerParameters(command=sys.executable, args=["-B", str(script)])
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            assert "get_daily_bar" in [
                t.name for t in (await session.list_tools()).tools
            ]
            answer = await session.call_tool(
                "get_daily_bar", {"symbol": "NVDA", "date": "2025-10-31"}
            )
            assert json.loads(answer.content[0].text)["close"] == 202.49
            print("PASS: MCP get_daily_bar via stdio")


if __name__ == "__main__":
    asyncio.run(main())
