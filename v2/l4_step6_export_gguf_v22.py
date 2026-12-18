#!/usr/bin/env python3
"""Export the final v2.2 merged model to GGUF (Q8_0, Q5_K_M, Q4_K_M) using llama.cpp on L4."""
from __future__ import annotations

import json
import sys

sys.path.insert(0, "/content/v2")
import l4_step3_boost_and_gguf as m  # noqa: E402

if __name__ == "__main__":
    m.BOOST_DIR = "/content/v2/out/v22"
    res = m.export_gguf("/content/v2/out/v22/merged_final")
    with open("/content/v2/out/v22/gguf_export.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("=== GGUF EXPORT DONE ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)
