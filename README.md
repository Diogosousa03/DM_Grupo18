# ACDC Member Segmentation

Data Mining project, NOVA IMS, Fall Semester 2026-2027 | **Group 18:** Diogo Sousa, Francisco Figueiredo, Renata Castanheira

Amazing Creative Desk Coworking (ACDC) has members who use the space in very different ways. This project groups them into segments with unsupervised learning, so that ACDC can adapt its services and marketing to each one. It follows the CRISP-DM methodology.

## Result

The 15,000 members are divided into six segments, which combine how much each member is worth with how they use the space.

| Segment | Name | Members | Open contracts | Main characteristics |
|:---:|---|---:|---:|---|
| 0 | Low-value Inactive / Churned | 4,480 (29.9%) | 507 | Lowest revenue, shortest tenure and few services |
| 1 | Core Desk Regulars | 4,474 (29.8%) | 770 | Highest use of the plan, almost no meeting rooms or events |
| 2 | Meeting-Heavy Collaborators | 2,247 (15.0%) | 452 | Frequent use of meeting rooms, above-average revenue |
| 3 | Dormant / At-Risk High-Tenure | 1,808 (12.1%) | 1,592 | Longest tenure and high revenue, but about 80% no longer visit |
| 4 | High-Value Loyal Advocates | 1,128 (7.5%) | 371 | Most renewals, high revenue and many services |
| 5 | Event & Guest Power Users | 863 (5.8%) | 145 | Highest revenue per month, all use the event space |

**How the segments were built**

1. `DBSCAN` finds 171 multivariate outliers, which are left out while the clusters are formed.
2. K-Means, hierarchical clustering and a Self-Organizing Map (SOM) are compared in two perspectives. K-Means is chosen in both, with 3 value-based clusters and 4 behavioral clusters.
3. The 12 combinations of the two perspectives are merged with the Ward method into 6 segments ($R^2$ = 0.631, average silhouette = 0.319).
4. The outliers are assigned to the segment with the nearest centroid, so every member has one.

| Perspective | Features |
|---|---|
| Value-based | `revenue_per_month`, `tenure_months`, `n_renewals` |
| Behavioral | `utilization_rate`, `days_since_last_visit`, `addon_breadth`, `meeting_hours_per_visit`, `event_hours_per_visit` |

## Repository structure

```text
├── data/
│   ├── acdc_dataset.csv             Original data (15,465 rows, 31 columns, separated by ";")
│   └── interim/                     Datasets created by the notebooks (not in Git)
├── docs/                            EDA slides and images
├── notebooks/
│   ├── 1_EDA/                       Exploratory data analysis (Deliverable 1)
│   ├── 2_Pre-processing/            Sections 1 to 9, from the raw data to the final dataset
│   └── 3_Clustering/                Section 10, the segmentation (Deliverable 2)
├── bonus_2/                         Sections 11 and 12, bonus of Deliverable 2
├── GroupXX_EDA_Bonus_Code/          Interactive EDA dashboard, bonus of Deliverable 1
├── bonus/                           Another copy of the dashboard's app.py, without eda_utils.py
├── src/
│   ├── eda/                         Functions used in the EDA and in the dashboard
│   └── preprocessing/               Functions and feature lists used from Section 1 onwards
└── environment.yml                  Python environment
```

## Setup

[Conda](https://docs.conda.io/) is needed.

```bash
git clone https://github.com/Diogosousa03/DM_Grupo18.git
cd DM_Grupo18
conda env create -f environment.yml
conda activate dm_project
jupyter lab
```

If the environment already exists, update it with `conda env update -f environment.yml`.

## Running the notebooks

The notebooks already have their outputs, so they can be read without running them.

To run them, follow the order below. From Section 2 onwards, each notebook saves its result in `data/interim/` and the next ones read it. This folder is not in Git, so **the first run has to start in Section 2**.

| Order | Notebook | What it does |
|:---:|---|---|
| - | [Group18_EDA_Code](notebooks/1_EDA/Group18_EDA_Code.ipynb) | Data quality, distributions and ideas for new features. Independent of the others |
| 1 | [1_Introduction](notebooks/2_Pre-processing/1_Introduction.ipynb) | Introduction to the pre-processing |
| 2 | [2_DataCleaning](notebooks/2_Pre-processing/2_DataCleaning.ipynb) | Fixes types, categories, impossible values and duplicates (15,000 members left) |
| 3 | [3_MissingValuesTreatment](notebooks/2_Pre-processing/3_MissingValuesTreatment.ipynb) | Recovers or imputes the missing values |
| 4 | [4_OutliersTreatment](notebooks/2_Pre-processing/4_OutliersTreatment.ipynb) | Sets 2 extreme members aside and caps the long tails |
| 5 | [5_FeatureEngineering](notebooks/2_Pre-processing/5_FeatureEngineering.ipynb) | Creates 11 new features |
| 6 | [6_TransformationAndScaling](notebooks/2_Pre-processing/6_TransformationAndScaling.ipynb) | Applies the logarithm to the skewed variables and scales the data |
| 7 | [7_Encoding](notebooks/2_Pre-processing/7_Encoding.ipynb) | Encodes the categorical variables |
| 8 | [8_FeatureSelection](notebooks/2_Pre-processing/8_FeatureSelection.ipynb) | Chooses the features of each perspective |
| 9 | [9_FinalDataset](notebooks/2_Pre-processing/9_FinalDataset.ipynb) | Final checks and export, scaled and unscaled |
| 10 | [1_Clustering](notebooks/3_Clustering/1_Clustering.ipynb) | Creates, validates and describes the segments |
| 11 | [1_FinancialImpact](bonus_2/1_FinancialImpact.ipynb) | Bonus: customer lifetime value, ROI and investment plan |
| 12 | [2_FuzzyClustering](bonus_2/2_FuzzyClustering.ipynb) | Bonus: how certain the segment of each member is |

The final dataset, with the segment of each member in `final_cluster`, is saved in `data/interim/1_Clustering.pkl`.

## Bonus work

- **Financial Impact (Section 11):** retention is better than upsell in every segment. The recommendation is to start with the active members of Segments 4 and 3, which costs 14,400 euros and has a net benefit of 10,172 euros in the base scenario. In the pessimistic scenario the plan loses money, so a small test is suggested first.
- **Fuzzy Clustering (Section 12):** 94.7% of the members have their highest membership in the same segment as in Section 10. 47% are clearly in their segment and 27% are mixed, so for these the action is less certain.
- **Interactive EDA dashboard:** filters by plan, type of account, gender and age. To open it, from the root of the repository:

  ```bash
  streamlit run GroupXX_EDA_Bonus_Code/app.py
  ```
