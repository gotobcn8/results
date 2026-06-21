#!/usr/bin/env python3

from __future__ import annotations

from pathlib import PurePosixPath, Path
import shutil
from modelscope.hub.api import HubApi
from modelscope.hub.file_download import dataset_file_download
from modelscope.hub.snapshot_download import fetch_repo_files
from modelscope import dataset_snapshot_download

DATASET_ID = [
    # "wormbaby1/va_lingbot_wan_merged",
    # 'wormbaby1/coef2000_merged',
    # 'wormbaby1/motion_align_merged',
    # 'wormbaby1/motiontoken_merged_v3_eval',
    # 'wormbaby1/reunified_merged'
    # 'wormbaby1/dest_8_8_merged',
    # 'wormbaby1/dest_8_8_merged',
    # 'wormbaby1/vafromva2500',
    # 'wormbaby1/unified_dest_motion_merged',
    # 'wormbaby1/unified_dest_motion2500_merged',
    # 'wormbaby1/unified_dest_motion2500',
    # 'wormbaby1/unified_motion_dest_16_2000',
    # 'wormbaby1/results_unified_clean20k',
    # 'wormbaby1/results_unified_clean16k',
    # 'wormbaby1/fastwam_robotwin_step_010000_metrics',
    # 'wormbaby1/fastwam16k17kjoint-16',
    # 'wormbaby1/fastwam18k19k-19',
    # 'wormbaby1/4Dfastwam_20k-20',
    # 'wormbaby1/4Dfastwam_21k22k-22'
    # 'wormbaby1/4Dfastwam_23k-23',
    # 'wormbaby1/4Dfastwam_24k-24',
    # 'wormbaby1/4Dfastwam_26k-26',
    # 'wormbaby1/4Dfastwam_25k-25',
    # 'wormbaby1/4Dfastwam_final-29',
    # 'wormbaby1/results_unified_clean16k_random',
    # 'wormbaby1/results_unified_clean20k_random',
    'wormbaby1/results_lingbot_va_clean20k'
    # "wormbaby1/ta_lingbot_wan_merged",
    # "wormbaby1/fromva500_merged",
]

REVISION = "master"
RESULTS_DIR = Path(__file__).resolve().parent
CACHE_DIR = RESULTS_DIR / ".modelscope_cache"


def is_metrics_file(remote_path: str) -> bool:
    parts = PurePosixPath(remote_path).parts
    return "metrics" in parts


def main(refresh:bool = True) -> None:
    

    
    api = HubApi()
    api.login('ms-cd5a34e5-fe12-42d5-8edc-550f00f3b04f')
    for did in DATASET_ID:
        OUTPUT_DIR = RESULTS_DIR / "metrics" / did.replace("/", "___")
        if refresh:
            if OUTPUT_DIR.exists():
                shutil.rmtree(OUTPUT_DIR)
            if CACHE_DIR.exists():
                shutil.rmtree(CACHE_DIR)

        CACHE_DIR.mkdir(exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        download_path = dataset_snapshot_download(
            dataset_id=did,
            local_dir=OUTPUT_DIR,
            cache_dir=CACHE_DIR,
            allow_patterns='*/metrics/*',
        )
        print(f"Files were downloaded: {download_path}")

if __name__ == "__main__":
    main()
