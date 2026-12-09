import sys
from pathlib import Path

from tally.harness import run

run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
