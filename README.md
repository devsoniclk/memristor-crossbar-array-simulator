# memristor-crossbar-array-simulator

Crossbar array simulator for analog compute in memory.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>

## Features

- Non-linear device dynamics and window functions
- Vectorized Kirchhoff mesh solver for wordline and bitline parasitics
- Differential weight mapping and quantization
- Access selectors (1R, 1S1R, 1T1R) and sneak path analysis
- Stdio MCP server interface

## Usage

```bash
uv sync --all-extras
uv run pytest
uv run memristor-sim audit
```

## License

MIT
