# Urban Growth Modeller

Monthly built-up and vegetation indicators for any city, from open Sentinel-2 and Sentinel-1 data,
published as COGs, GeoParquet and a STAC catalog. Demo cities: Mumbai, Dubai, Nairobi.

Status: in development.

## Quick start (Windows, Miniforge Prompt)

    conda env create -f environment.yml
    conda activate ugm
    pip install -e .
    pytest
    python -m ugm.search --city mumbai --month 2025-01
