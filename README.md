# ML Ensemble Methods

A comprehensive implementation of ensemble learning techniques: Bagging, Boosting (XGBoost, LightGBM), and Stacking for classification tasks.

## Project Structure

```
ml-ensemble-methods/
├── src/
│   ├── data_loader.py
│   ├── bagging.py
│   ├── boosting.py
│   ├── stacking.py
│   ├── evaluate.py
│   ├── train.py
│   └── visualize.py
├── tests/
│   ├── test_bagging.py
│   └── test_stacking.py
├── config/config.yaml
├── data/dataset.csv
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/mrU7711/ml-ensemble-methods.git
cd ml-ensemble-methods
pip install -r requirements.txt
```

## Usage

```bash
python -m src.train --config config/config.yaml
```

## Results

| Method | Accuracy | F1 |
|--------|----------|----|
| Random Forest (Bagging) | 88.5% | 0.883 |
| XGBoost (Boosting) | 91.2% | 0.910 |
| Stacking | 92.0% | 0.918 |

## License

MIT License
