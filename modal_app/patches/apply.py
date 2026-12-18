"""Source patches applied to vllm-omni's Cosmos3 Sim package at image build time.

Each patch is an exact (old, new) replacement and fails the build if the
upstream text moved, so a silent no-op is impossible.

    python apply.py <path to vllm_omni/diffusion/models/cosmos3_nano_sim_bimanual>
"""

import sys
from pathlib import Path

PATCHES = [
    (
        "transformer_cosmos3_nano_sim_bimanual.py",
        # Online FP8/NVFP4 quantization creates *_scale parameters at load time;
        # they are computed from the BF16 weights, never read from the checkpoint.
        "        required = {name for name, _ in self.named_parameters()}\n",
        "        required = {\n"
        "            name\n"
        "            for name, _ in self.named_parameters()\n"
        "            if not name.endswith((\"weight_scale\", \"input_scale\", \"weight_scale_2\"))\n"
        "        }\n",
    ),
]


def main(root: str) -> None:
    for fname, old, new in PATCHES:
        path = Path(root) / fname
        src = path.read_text()
        if src.count(old) != 1:
            raise SystemExit(f"patch target not found exactly once in {path}")
        path.write_text(src.replace(old, new))
        print("patched", path)


if __name__ == "__main__":
    main(sys.argv[1])
