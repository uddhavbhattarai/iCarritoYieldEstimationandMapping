# iCarrito Yield Estimation and Mapping

## Description

This project provides a comprehensive solution for agricultural yield estimation and mapping from harvest data collected by instrumented picking carts (iCarritos). The system processes raw harvest data through a three-step pipeline to generate detailed yield maps and seasonal yield estimates for agricultural fields.

The workflow consists of three main processing steps:
1. **Data Processing and Yield Distribution Estimation** - Cleans and processes raw harvest data
2. **Yield Map Generation at Specified Resolution** - Creates detailed yield maps at desired field resolution
3. **Seasonal Yield Map Generation** - Aggregates data to produce complete seasonal yield maps

![Processing Steps Overview](images/flow_diagram.png)

## Installation

### Prerequisites
- Python 3.8 or higher
- Git

### Setup
1. Clone the repository:
```bash
git clone <repository-url>
cd iCarritoYieldEstimationandMapping
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

### Dependencies

- `tensorflow==2.17.0`
- `scikit-learn==1.7.2`
- `pandas==2.3.2`
- `numpy==2.3.3`
- `matplotlib==3.10.6`
- `shapely==2.1.1`
- `papermill==2.6.0`

## Usage

### Step 1: Data Processing and Yield Distribution Estimation

**Purpose**: Filters out non-picking data, performs cart row assignment, resolves occupancy violations, processes mass data, and estimates yield distribution. Includes steps 1 to 6.1 in manuscript.

**Input**:
- Raw harvest data files from iCarritos
- Field maps

**Output**:
- Initial yield distribution estimates at 1 ft resolution
- Harvested trays per cart

**Usage**:
```bash
# For single day processing
jupyter notebook notebooks/Step1:GetYieldDistributionMapBothFields.ipynb

# For multiple harvest days (automated)
python notebooks/RunAll_Step1_GetYieldDistributionMap.py
```

### Step 2: Yield Map Generation at Specified Resolution

**Purpose**: Generates detailed yield maps at desired field resolution using processed data from Step 1. Includes steps 6.2 in manuscript.

**Input**:
- Processed data from Step 1
- Field maps
- Desired grid resolution parameters

**Output**:
- Yield estimates per grid cell

**Usage**:
```bash
# For single day processing
jupyter notebook notebooks/Step2:GetYieldDataSpecifiedGridResolutionBothFields.ipynb

# For multiple harvest days (automated)  
python notebooks/RunAll_Step2_YieldDataSpecifiedGridResolution.py
```

### Step 3: Seasonal Yield Map Generation

**Purpose**: Aggregates yield data from multiple harvest days to generate comprehensive seasonal yield maps.

**Input**:
- Yield maps from Step 2 for multiple harvest days
- Field maps

**Output**:
- Complete seasonal yield maps

**Usage**:
```bash
jupyter notebook notebooks/Step3:GetAccumulativeYieldBothFields.ipynb
```


### Automated Processing

The `RunAll_*.py` scripts enable automated processing of multiple harvest days:

- **`RunAll_Step1_GetYieldDistributionMap.py`**: Processes raw data for all available harvest days
- **`RunAll_Step2_YieldDataSpecifiedGridResolution.py`**: Generates yield maps for all processed days


### Configuration

Key parameters can be configured in the scripts:
- `FIELD_NAME`: Choose between "SantaMaria" or "Salinas" fields
- `data_root`: Path to the harvest data directory
- Grid resolution parameters for yield mapping
- Filtering thresholds for data processing

## Project Structure

```
├── datasets/                 # Input data directory
├── notebooks/               # Jupyter notebooks for each processing step
│   ├── Step1:GetYieldDistributionMapBothFields.ipynb
│   ├── Step2:GetYieldDataSpecifiedGridResolutionBothFields.ipynb  
│   ├── Step3:GetAccumulativeYieldBothFields.ipynb
│   ├── RunAll_Step1_GetYieldDistributionMap.py
│   └── RunAll_Step2_YieldDataSpecifiedGridResolution.py
├── results/                 # Output data and maps
├── utils/                   # Utility modules
│   ├── dataFileRead.py      # Data loading utilities
│   ├── dataFiltering.py     # Filtering algorithms
│   ├── occupancyResolution.py # Spatial conflict resolution
│   ├── pathResolution.py    # Path processing utilities
│   ├── processMass.py       # Mass data processing
│   ├── yieldnn2025.py       # Neural network utilities
│   └── mass_imu_0210-1657.keras # Pre-trained mass estimation model
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Results

### Seasonal Yield Estimates
![Seasonal Yield Estimates Table](images/results_table_tray_count.png)

![Seasonal Yield Estimates Scatter Plot](images/results_scatter_tray_count.png)
### Seasonal Yield Maps

![Seasonal Yield Maps](images/results_seasonal_yieldmap.png)
