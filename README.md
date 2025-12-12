# LoanPredictionModel_ShodhAI
# Loan Approval Using Deep Learning & Reinforcement Learning

This project predicts loan approval and profitability using:
1. A Deep Learning (MLP) classifier
2. A Reinforcement Learning (CQL) agent trained on offline LendingClub data

## Project Structure
- `notebooks/` – EDA, preprocessing, model training
- `src/` – reusable modules (preprocessing, DL model, RL agent)
- `models/` – trained DL & RL models
- `data/processed` – preprocessed parquet dataset
- `data/rl_chunks` – RL environment data

## Setup

1. Create environment

2. Run eda.ipynb ---> This contains eda on sample from complete dataset, Sample is created in this notebook itself

3. Train DL model  ----> This model is Trained on same sample as EDA.

4. Run preprocessing_complete_dataset.ipynb ---->Complete dataset is used for RL model, For that chunking is done with other preprocessing in this notebook.

5. Train RL model


## Models
### Deep Learning (MLP)
- Predicts probability of full repayment
- AUC ~0.71
- Approves ~40–50% of loans (depends on threshold)

### Reinforcement Learning (CQL)
- Learns a profit-optimizing lending policy
- Approves ~22% of loans
- Achieves EPV ≈ +22.89 per loan decision

## Results Summary
- RL outperforms DL when optimizing for profit
- RL learns conservative, risk-aware lending
- Final models stored in `models/` directory

## How to Use
Import the saved models to approve or deny any new loan application.

