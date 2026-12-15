from pathlib import Path
from sys import argv

from infra.app import build_app, context_from_args

build_app(str(Path(__file__).parent / "cdk.out"), context=context_from_args(argv[1:])).synth()
