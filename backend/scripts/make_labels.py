"""Generate initial TriMask-RVW pseudo-label GeoTIFF from transplanting-period 5-band imagery."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from training.dataset import sanitize_image
from training.trimask import generate_trimask_from_stack


def main() -> None:
    p = argparse.ArgumentParser(description="Generate TriMask-RVW pseudo-label GeoTIFF (APD-DL v2.2)")
    p.add_argument("--input-tif", required=True, help="5-band transplanting-period GeoTIFF (B2,B3,B4,B8,B11)")
    p.add_argument("--output-tif", required=True, help="Output uint8 GeoTIFF path (0/1/2)")
    p.add_argument("--green-idx", type=int, default=1)
    p.add_argument("--red-idx", type=int, default=2)
    p.add_argument("--nir-idx", type=int, default=3)
    p.add_argument("--swir-idx", type=int, default=4)
    p.add_argument("--no-region-b-upgrade", action="store_true", help="Keep Region B strictly Uncertain")
    args = p.parse_args()

    import rasterio

    with rasterio.open(args.input_tif) as src:
        img = sanitize_image(src.read())
        profile = src.profile.copy()

    label = generate_trimask_from_stack(
        img,
        band_indices={
            "green": args.green_idx,
            "red": args.red_idx,
            "nir": args.nir_idx,
            "swir": args.swir_idx,
        },
        allow_region_b_upgrade=not args.no_region_b_upgrade,
    )

    profile.update(count=1, dtype="uint8", nodata=None, compress="lzw")
    out_path = Path(args.output_tif)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(label, 1)

    print(
        f"Saved {out_path}: non_rice={np.mean(label==0)*100:.2f}%, "
        f"rice={np.mean(label==1)*100:.2f}%, uncertain={np.mean(label==2)*100:.2f}%"
    )


if __name__ == "__main__":
    main()
