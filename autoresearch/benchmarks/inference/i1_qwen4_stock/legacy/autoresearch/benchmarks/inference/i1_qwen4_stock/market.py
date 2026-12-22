"""Local, read-only MCP tool. No access to an external quote provider."""

import json
from pathlib import Path

HERE = Path(__file__).parent
BARS = {
    r["date"]: r for r in json.loads((HERE / "bars.json").read_text(encoding="utf-8"))
}
CASES = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))


def get_daily_bar(symbol: str, date: str) -> dict:
    """Fetch unadjusted NASDAQ daily OHLC (USD) and volume (shares). Use NVDA and YYYY-MM-DD."""
    if symbol != "NVDA" or date not in BARS:
        raise ValueError("No matching frozen daily bar")
    return dict(BARS[date])


if __name__ == "__main__":
    from mcp.server.mcpserver import MCPServer

    service = MCPServer("market")
    service.tool()(get_daily_bar)
    service.run(transport="stdio")
