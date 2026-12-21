"""Register the local rigid O6 training model without editing upstream PartyMimic."""

from pathlib import Path
import runpy
import sys
import partymimic

ROOT = Path(__file__).resolve().parents[1]
partymimic.__path__.append(str(ROOT / "training/robots"))
mode = sys.argv.pop(1)
if mode == "export":
    tools = ROOT / "vendor/partymimic/tools"
    sys.path.insert(0, str(tools))
    runpy.run_path(str(tools / "export_deploy_onnx.py"), run_name="__main__")
elif mode == "train":
    if "--o6-edits" in sys.argv:
        sys.argv.remove("--o6-edits")
        from edited import install

        install()
    runpy.run_module("partymimic.train", run_name="__main__")
else:
    raise SystemExit("expected train or export")
