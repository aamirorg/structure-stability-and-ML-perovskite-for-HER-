# Materials Project Stability Analysis

A lightweight Python library to extract phase details, calculate Goldschmidt tolerance factors, and evaluate the thermodynamic stability of mixed-metal oxides relative to aqueous and reaction species.

## Installation

Clone the repository and install in editable mode:
```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/mp-stability-analysis.git
cd mp-stability-analysis
pip install -e .
```

## Usage Example

```python
from mp_stability import StabilityAnalyzer

analyzer = StabilityAnalyzer(api_key="YOUR_MP_API_KEY")

chemsys_list = ["La-Co-O", "Sr-Co-O"]
fields = "material_id,formula_pretty,chemsys,energy_above_hull,formation_energy_per_atom,is_stable,nsites,symmetry"

# Extract and clean dataset
df = analyzer.run_phase_extraction(chemsys_list, fields)
print(f"Loaded {len(df)} phases!")
