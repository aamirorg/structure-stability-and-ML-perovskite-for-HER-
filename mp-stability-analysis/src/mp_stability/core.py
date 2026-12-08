import os
import math
import requests
import pandas as pd
import numpy as np
from pymatgen.core import Composition

class StabilityAnalyzer:
    def __init__(self, api_key, output_dir="./stability_out"):
        if not api_key or api_key == "PASTE_YOUR_KEY_HERE":
            raise ValueError("Please provide a valid Materials Project API Key.")
        self.api_key = api_key
        self.base_url = "https://api.materialsproject.org/materials/summary/"
        self.headers = {"X-API-KEY": self.api_key}
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.df = None

    def fetch_chemsys(self, cs, fields, limit=1000):
        rows, skip = [], 0
        while True:
            r = requests.get(
                self.base_url, 
                headers=self.headers, 
                params={"chemsys": cs, "_fields": fields, "_limit": limit, "_skip": skip}
            )
            r.raise_for_status()
            data = r.json().get("data", [])
            rows += data
            if len(data) < limit:
                break
            skip += limit
        return rows

    def run_phase_extraction(self, chemsys_list, fields):
        all_rows = []
        for cs in chemsys_list:
            got = self.fetch_chemsys(cs, fields)
            all_rows += got
        
        self.df = pd.DataFrame(all_rows)
        if len(self.df) == 0:
            raise ValueError("No data returned. Check API key/network connections.")
            
        self.df["spacegroup"] = self.df["symmetry"].apply(
            lambda s: s.get("symbol") if isinstance(s, dict) else None
        )
        self.df = self.df.drop(columns=["symmetry"]).drop_duplicates("material_id")
        self._add_fractional_compositions()
        return self.df

    def _add_fractional_compositions(self):
        def _fc(f):
            try:
                return Composition(f).fractional_composition
            except Exception:
                return None
        self.df["_fc"] = self.df.formula_pretty.apply(_fc)

    def find_best_phase(self, formula):
        if self.df is None:
            raise ValueError("No phase data loaded. Please run run_phase_extraction first.")
        t = Composition(formula).fractional_composition
        m = self.df[self.df["_fc"].apply(lambda c: c is not None and c == t)]
        return m.sort_values("energy_above_hull").iloc[0] if len(m) else None
