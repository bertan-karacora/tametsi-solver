# Tametsi Solver

Small tool for solving Tametsi puzzles. It takes screenshots as input and outputs the next solution step. It uses template matching to detect the puzzle state and a SAT solver to find a solution that satisfies the puzzle constraints.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate

pip install opencv-python numpy python-sat
```

Requires additional steps to make the template matching work.

1. Take a screenshot (a PNG of the game window).
   
   ![screenshot_example.png](docs/screenshot_example.png)

2. Run

    ```bash
    python solve.py learn screenshot.png
    ```

    It saves a picture called `tametsi_glyphs.png` with every symbol it doesn't recognize yet.

    ![tametsi_glyphs.png](docs/tametsi_glyphs.png)

    Open it and answer the prompts in the terminal, one label per symbol:

    - a plain number, like `3` (this covers cell clues, row/column hints and the numbers in the top right)
    - `qmark` for the `?` on a revealed cell
    - `none` for anything that should be ignored
    - `topo-square8` for the topology symbol in the top right. The other options are `topo-hex`, `topo-square4` and `topo-r2.3`, where 2.3 is how many cell spacings away a neighbor can be.

    If a new digit or symbol shows up in a later puzzle, just run `learn` on that screenshot again.

## Usage

Each time you want a hint:

```bash
python solve.py next screenshot.png
```

You get a list of safe cells and mines (with pixel positions) and one suggested move. It also writes `tametsi_result.png` (green = safe, red = mine, yellow ring = the suggestion) and `tametsi_scan.png`, which shows what the script thought it saw. Have a look at that one if an answer seems off.

![tametsi_scan.png](docs/tametsi_scan.png)

![tametsi_result.png](docs/tametsi_result.png)

Only vision:

```bash
python solve.py scan screenshot.png
```

Only solve:

```bash
python solve.py solve tametsi_board.json
```

Puzzle state is represented as JSON. Example:

```json
{
  "cells": [
    {
      "id": 0,
      "x": ...,
      "y": ...,
      "state": "hidden|revealed|flagged",
      "clue": null | {
            "kind": "count|connected|separated"
            "n": 2
      },
      "neighbors": [...],
    },
    ...
  ],
  "extra": [
    {
        "cells": [...],
        "n": 3,
        "kind": "count",
    }
  ]
}
```
