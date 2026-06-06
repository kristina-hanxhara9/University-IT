# Helper functions for loading the dataset and the YAML config.
# Imported by the scripts so we don't repeat ourselves.

import os
import pandas as pd
import yaml

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "sic_code_results.csv")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "config_uk.yaml")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

# CV settings (used by evaluation scripts)
RANDOM_STATE = 42
N_SPLITS = 5


def load_config():
    # Read the YAML config file
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    return cfg


def channels():
    # Return the list of channel names in the order they appear in the YAML
    cfg = load_config()
    return list(cfg["channels"].keys())


def load_dataset():
    # Read the CSV with the 300 labelled companies
    df = pd.read_csv(DATA_PATH, dtype=str)
    df = df.fillna("")
    df["company_name"] = df["company_name"].str.strip()
    df["sic_codes"] = df["sic_codes"].str.replace(" ", "")
    df["channel"] = df["channel"].str.strip()
    df = df.reset_index(drop=True)
    return df


def sic_list(sic_codes_field):
    # Split semicolon-separated SIC codes into a list
    if not sic_codes_field:
        return []
    codes = sic_codes_field.split(";")
    codes = [c for c in codes if c != ""]
    return codes