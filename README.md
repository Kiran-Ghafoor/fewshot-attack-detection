# Few-Shot Learning for Unknown Cyber Attack Detection

CS-451 Artificial Intelligence | Track A (Research and Development) | IIUI
Team: Kiran Ghafoor and Aadila Asif

Live demo: https://fewshot-attack-detection-dauuspdsrqqofxg6rwcvi4.streamlit.app/
Demo video: https://youtu.be/yP7TDMPw63o?si=ebHPVX9MT-OSB0lu

## Problem and research question

Normal intrusion detection models are trained on known attack types. When a new attack
appears, they usually label it as one of the known classes. This is worse when only a few
labelled examples exist.

Research question: How effectively can a few-shot learning approach classify known network
attack classes and reject previously unseen attack classes when only a limited number of
labelled traffic samples are available?

## What we built (development)

- Data pipeline for CIC-IDS2017: cleaning, leakage-safe train/validation/test split, scaling fitted on training data only
- Three models: Random Forest with few examples, Random Forest with full data, and a Prototypical Network with distance-based rejection
- Experiment runner: 1-shot, 5-shot and 10-shot settings, 5 random seeds each
- A saved model that runs without PyTorch (NumPy only) so it can be deployed
- A deployed Streamlit app with four tabs: Try the model, Threshold explorer, Experiments, Model summary

## Results summary (5-shot, mean over 5 seeds)

| Method | Macro-F1 | AUROC (unknown) | FAR (unknown accepted) |
| Random Forest, 5 examples per class | 0.844 | 0.848 | 0.793 |
| Prototypical Network + rejection | 0.975 | 0.866 | 0.598 |
| Random Forest, full training data | 0.998 | 0.955 | 0.106 |

The few-shot model classifies known attacks much better than a Random Forest with the same
few examples. Rejecting unknown attacks is only partly successful: many unknown attacks are
accepted as BENIGN or DoS Hulk. Full details are in the report and in the app (Experiments tab).

## Run the demo

    pip install -r requirements.txt
    streamlit run app/app.py

## Reproduce the experiments

1. Download MachineLearningCSV.zip from the CIC-IDS2017 page (see data/README.md).
2. Open the notebook in notebooks/ in Google Colab and set the data folder path.
3. Runtime, then Run all. Seeds used: 0, 1, 2, 3, 4.
Experiment libraries are listed in requirements-experiments.txt.

## Repository structure

    app/        deployed Streamlit app
    models/     saved model (model.npz) and feature list
    data/       data README and a small sample file for the demo
    notebooks/  full experiment notebook
    src/        reusable code (data preparation, model, experiment)
    reports/    figures and result tables

## Model summary

- Intended use: classroom research demo, not a real security system
- Training data: CIC-IDS2017. Known classes: BENIGN, DoS Hulk, PortScan, FTP-Patator, SSH-Patator. Unknown at test time: DDoS, DoS GoldenEye, Bot
- Method: Prototypical Network, rejection threshold = 95th percentile of validation distances
- Metrics: macro-F1, balanced accuracy, AUROC, false acceptance rate, false rejection rate
- Known limits: see below

## Limitations

- One dataset (2017, laboratory traffic) and classes capped at 10,000 flows
- Bot and SSH-Patator have few flows
- High false acceptance of unknown attacks (about 59 percent at 5 shots)
- Five seeds and three unknown classes only; no statistical test
- The sample file in the demo comes from the full dataset, so some rows were seen in training. Reported results come only from the held-out experiments.

## Team and contributions

[Keep the sentence that is TRUE and delete the other.]
- Most of the work was done together in joint sessions on one laptop.
| Member | Component areas led (data, modelling, evaluation, application) | What this member did |

| Kiran Ghafoor  [dataset inspection, preprocessing and split design, evaluation, report] |
| Aadila Asif  [Prototypical Network, rejection, application, plots] |

These planned roles come from our proposal. Edit them so they match what really happened.

## AI-use statement

Tool used: Claude (Anthropic).
Used for: drafting the code for the experiment cells and the Streamlit app, explaining errors and
concepts such as few-shot learning, AUROC and data leakage, and suggesting the repository structure.
What we did with the output: we ran and tested the code, checked results against each other, and
Written without AI assistance.

## Data and licence

See data/README.md. Dataset: CIC-IDS2017, Canadian Institute for Cybersecurity.
Citation: I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, "Toward generating a new intrusion
detection dataset and intrusion traffic characterization," ICISSP 2018.
