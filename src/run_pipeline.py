"""Single CLI entrypoint to run the full FloodSense AI data, GIS, and ML pipeline."""

from __future__ import annotations

import argparse
import logging

from src.preprocessing import run_preprocessing
from src.realtime_map import build_india_villages_layer, build_indofloods_catchments_layer
from src.train_models import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FloodSense AI end-to-end pipeline.")
    parser.add_argument(
        "--refresh-env",
        action="store_true",
        help="Re-download and re-extract NASA POWER, Copernicus DEM, ESA WorldCover, and GeoNames data.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.info("Step 1/4: Preprocessing & GIS feature integration...")
    run_preprocessing(force_refresh_env=args.refresh_env)

    logging.info("Step 2/4: Spatial validation, 6-model training, SHAP & GeoJSON export...")
    results = train_and_evaluate()

    logging.info("Step 3/4: Building GeoNames village-level GIS susceptibility layer...")
    build_india_villages_layer(force_refresh=args.refresh_env)

    logging.info("Step 4/4: Building INDOFLOODS drainage catchment GIS layer...")
    build_indofloods_catchments_layer(force_refresh=args.refresh_env)

    logging.info("Pipeline complete. Primary model: %s", results["primary_model"])


if __name__ == "__main__":
    main()
