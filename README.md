[README.txt](https://github.com/user-attachments/files/23857624/README.txt)
Real-time Solar Burst Detection and Classification Using SDR based
Digital Signal Processing and LSTM Networks

## Description

This project implements an advanced machine learning pipeline for time-series classification of solar burst events using Bidirectional Long Short-Term Memory (Bi-LSTM) networks. The system predicts solar burst types (Type I, II, III, IV, V) from historical observations of key features such as frequency, signal strength, and duration based on radio astronomy data.

The pipeline is production-ready and features automated data validation, advanced feature engineering, class imbalance handling, and comprehensive uncertainty estimation for scientific applications.

---

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Output](#output)
- [Advanced Features](#advanced-features)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)

---

## Features

### Advanced Architecture
- Bidirectional LSTM for capturing temporal dependencies in both directions
- CNN-LSTM Hybrid option for enhanced spatial-temporal feature extraction
- Attention Mechanisms for focusing on important time steps
- Monte Carlo Dropout for epistemic uncertainty estimation

### Robust Data Processing
- RobustScaler to minimize outlier impact
- Automated data quality checks and temporal consistency analysis
- Intelligent handling of missing values
- Sequence padding and batching for variable-length inputs

### Feature Engineering
- **Rolling Statistics**: Moving averages and standard deviations
- **Lag Features**: Historical value patterns
- **Domain-Specific Features**: 
  - Signal Power (Signal_Strength²)
  - Frequency Bandwidth
  - Temporal derivatives

### Class Imbalance Handling
- Automatic calculation of class weights
- Balanced training for rare solar burst types
- Stratified cross-validation

### Comprehensive Evaluation
- Detailed classification metrics (Precision, Recall, F1-Score)
- Confusion matrices with visualization
- Training history plots
- Interactive HTML reports with Plotly
- TensorBoard integration

### Production Ready
- Model serialization and versioning
- Easy deployment utilities
- Metadata tracking
- Reproducible results

---

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:

git clone https://github.com/yourusername/solar-burst-classifier.git
cd solar-burst-classifier

2. Create a virtual environment (recommended):

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

3. Install required dependencies:

pip install tensorflow pandas numpy matplotlib seaborn scikit-learn plotly

**Optional dependencies:**

pip install shap  # For model explainability (experimental)

---

## Project Structure

```
solar-burst-classifier/
│
├── Major_project.py              # Main pipeline script
├── solar_burst_data.csv          # Input data file (or auto-generated)
├── requirements.txt              # Python dependencies
├── README.md                     # This file
│
└── solar_burst_output/           # Generated output directory
    │
    ├── models/                   # Saved model artifacts
    │   ├── best_model.keras      # Trained model weights
    │   ├── scaler.pkl            # Feature scaler
    │   ├── mappings.json         # Class label mappings
    │   └── metadata.json         # Training metadata
    │
    ├── plots/                    # Visualization outputs
    │   ├── training_history.png
    │   ├── confusion_matrix.png
    │   └── *.html                # Interactive plots
    │
    ├── logs/                     # Training logs
    │   └── tensorboard/          # TensorBoard logs
    │
    └── model_report_*.html       # Comprehensive HTML report
```

---

## Usage

### 1. Data Preparation

The pipeline expects a CSV file named `solar_burst_data.csv` with the following structure:

| Column Name | Type | Description |
|------------|------|-------------|
| `Timestamp` | datetime | Temporal ordering of observations |
| `Frequency` | float | Observation frequency (MHz) |
| `Signal_Strength` | float | Signal intensity (dB) |
| `Signal_Duration` | float | Burst duration (seconds) |
| `Frequency_Drift_Rate` | float | Rate of frequency change (MHz/s) |
| `Burst_Type` | int | Target class (1-5 for Type I-V) |

**Example data:**

Timestamp,Frequency,Signal_Strength,Signal_Duration,Frequency_Drift_Rate,Burst_Type
2024-01-01 10:00:00,150.5,75.2,3.4,2.1,3
2024-01-01 10:05:00,148.3,82.1,2.8,1.9,3

> **Note:** If solar_burst_data.csv is not found, the pipeline automatically generates 10,000 synthetic samples for testing purposes.

### 2. Running the Pipeline

Execute the complete pipeline:

python Major_project.py

The pipeline will:
1. Load and validate data
2. Perform feature engineering
3. Create time-series sequences
4. Train the Bi-LSTM model
5. Evaluate performance
6. Generate comprehensive reports
7. Save all artifacts

### 3. Configuration

Modify the configuration in the main() function:

pipeline = SolarBurstPipeline()
results = pipeline.run_complete_pipeline(
    data_path='solar_burst_data.csv',
    perform_cv=True,              # Enable time-series cross-validation
    optimize_hyperparams=False,   # Enable hyperparameter optimization
    save_artifacts=True           # Save model and artifacts
)

**Configuration Options:**
- perform_cv: Run k-fold time-series cross-validation
- optimize_hyperparams: Enable automated hyperparameter tuning
- save_artifacts: Save model weights and preprocessing objects

### 4. Customizing Model Hyperparameters

Adjust the model architecture via the ModelConfig dataclass:

@dataclass
class ModelConfig:
    look_back_steps: int = 25              # Sequence length
    lstm_units: List[int] = [128, 64]      # LSTM layer sizes
    dense_units: List[int] = [64, 32]      # Dense layer sizes
    dropout_rate: float = 0.3              # Dropout probability
    epochs: int = 50                       # Training epochs
    batch_size: int = 32                   # Batch size
    learning_rate: float = 0.001           # Adam learning rate
    use_bidirectional: bool = True         # Use Bi-LSTM
    use_attention: bool = False            # Add attention layer
    use_cnn_features: bool = False         # Add CNN layers

**Quick Tuning Guide:**
- Increase lstm_units for more complex patterns (requires more data)
- Adjust look_back_steps to capture longer temporal dependencies
- Enable use_attention for interpretable time-step importance
- Enable use_cnn_features for local pattern detection

### 5. Deployment and Prediction

Load a trained model and make predictions on new data:

from pathlib import Path
import pandas as pd
from Major_project import SolarBurstLSTMClassifier

# Load the trained model
MODEL_DIR = Path('solar_burst_output/models')
classifier = SolarBurstLSTMClassifier.load_trained_model(MODEL_DIR)

# Prepare new observation data
new_data = pd.DataFrame({
    'Timestamp': ['2024-12-01 12:00:00', '2024-12-01 12:05:00'],
    'Frequency': [152.3, 151.8],
    'Signal_Strength': [78.5, 80.2],
    'Signal_Duration': [3.1, 2.9],
    'Frequency_Drift_Rate': [2.3, 2.1]
})

# Make prediction with uncertainty estimation
prediction = classifier.predict_future_advanced(
    recent_data=new_data,
    n_mc_samples=50,        # Number of Monte Carlo samples
    use_mc_dropout=True     # Enable uncertainty estimation
)

# Access results
print(f"Predicted Burst Type: {prediction['predicted_class']}")
print(f"Confidence: {prediction['confidence']:.2%}")
print(f"Epistemic Uncertainty: {prediction['epistemic_uncertainty']:.4f}")

**Prediction Output:**

{
    'predicted_class': 'Type_III',
    'confidence': 0.87,
    'epistemic_uncertainty': 0.0234,
    'probabilities': {
        'Type_I': 0.02,
        'Type_II': 0.05,
        'Type_III': 0.87,
        'Type_IV': 0.04,
        'Type_V': 0.02
    }
}

---

## Model Architecture

The default architecture consists of:

```
Input Layer (features × look_back_steps)
    ↓
Bidirectional LSTM (128 units)
    ↓
Dropout (0.3)
    ↓
Bidirectional LSTM (64 units)
    ↓
Dropout (0.3)
    ↓
Dense (64 units, ReLU)
    ↓
Dropout (0.3)
    ↓
Dense (32 units, ReLU)
    ↓
Output Layer (5 units, Softmax)
```

**Key Components:**
- **Bidirectional LSTM**: Processes sequences in both forward and backward directions
- **Dropout Layers**: Prevent overfitting and enable uncertainty estimation
- **Dense Layers**: Learn high-level feature representations
- **Softmax Output**: Multi-class probability distribution

---

## Output

### Generated Reports

1. **HTML Report** (`model_report_*.html`):
   - Training history visualization
   - Confusion matrix heatmap
   - Classification metrics table
   - Model architecture summary
   - Uncertainty analysis plots

2. **Static Plots** (`plots/`):
   - `training_history.png`: Loss and accuracy curves
   - `confusion_matrix.png`: Prediction error analysis
   - Interactive Plotly visualizations

3. **Model Artifacts** (`models/`):
   - `best_model.keras`: Trained model weights
   - `scaler.pkl`: Feature scaling parameters
   - `mappings.json`: Class encoding mappings
   - `metadata.json`: Training configuration and metrics

### Performance Metrics

The pipeline reports:
- **Accuracy**: Overall classification accuracy
- **Precision**: Per-class precision scores
- **Recall**: Per-class recall scores
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed error analysis
- **ROC-AUC**: Area under the ROC curve (if applicable)

---

## Advanced Features

### Monte Carlo Dropout Uncertainty

Estimates prediction uncertainty by performing multiple forward passes with dropout enabled:

prediction = classifier.predict_future_advanced(
    recent_data=new_data,
    n_mc_samples=100,  # More samples = better uncertainty estimate
    use_mc_dropout=True
)

### Time-Series Cross-Validation

Preserves temporal order during validation:

results = pipeline.run_complete_pipeline(
    data_path='solar_burst_data.csv',
    perform_cv=True,  # Enables TimeSeriesSplit validation
    save_artifacts=True
)

### Feature Importance Analysis

Analyze which features contribute most to predictions (requires SHAP):

# Experimental feature - uncomment SHAP imports
pipeline.analyze_feature_importance(X_test, y_test)

---

## Contributing

Contributions are welcome. For major changes:

1. Fork the repository
2. Create your feature branch (git checkout -b feature/AmazingFeature)
3. Commit your changes (git commit -m 'Add some AmazingFeature')
4. Push to the branch (git push origin feature/AmazingFeature)
5. Open a Pull Request


---

## License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## Acknowledgments

- Solar burst data characteristics based on radio astronomy research
- LSTM architecture inspired by sequence modeling best practices
- Uncertainty quantification methods from Bayesian deep learning literature
- Thanks to my teammates

---

## Contact

For questions or support, please open an issue on GitHub or contact the maintainers.

---

**Solar Burst LSTM Classifier** - A time-series classification system for solar physics research.
