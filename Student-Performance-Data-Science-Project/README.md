# Machine Learning Analysis: Student Performance & Customer Segmentation

A end-to-end data science notebook covering data cleaning, exploratory data analysis (EDA), regression modeling, and clustering, using two synthetic "dirty" datasets.

## Project Overview

The project is split into two parts:

1. **Student Performance (Supervised Learning)**: cleaning the data, exploring it, and comparing Linear, Ridge, and Lasso regression models.
2. **Customer Segmentation (Unsupervised Learning)**: cleaning, scaling, and grouping customers with K-Means clustering.

## What's Inside

### Data Preprocessing
- Column classification (quantitative vs. qualitative)
- Missing-value imputation (mean for numeric, mode for categorical)
- Label encoding for categorical features

### Exploratory Data Analysis
- Summary statistics (`describe()`)
- Feature distribution histograms
- Correlation heatmap
- Boxplots for outlier detection

### Regression Models
- Linear Regression
- Ridge Regression (alpha = 1.0)
- Lasso Regression (alpha = 0.1)
- Comparison using MSE and RMSE with an 80/20 train-test split

### Clustering
- Feature standardization with `StandardScaler`
- Elbow Method to choose the number of clusters
- K-Means with k = 3 and cluster visualization

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Jupyter Notebook

## Project Structure

```
fp/
├── final_project_.ipynb
├── data/
│   ├── student_performance_dirty.csv
│   └── customer_segmentation_dirty.csv
└── README.md
```

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/USERNAME/REPO_NAME.git
   cd REPO_NAME
   ```
2. Install the dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
3. Make sure the CSV files are inside the `data/` folder, and the notebook reads them with relative paths:
   ```python
   student_df = pd.read_csv("data/student_performance_dirty.csv")
   customer_df = pd.read_csv("data/customer_segmentation_dirty.csv")
   ```
4. Launch the notebook:
   ```bash
   jupyter notebook final_project_.ipynb
   ```

## Notes & Limitations

- The datasets are **synthetic**, so the results are for learning purposes and do not reflect real-world data.
- In the current version, the regression target is the last column (`Major`), which is categorical and label-encoded. A better setup would be to predict a continuous target such as `Exam_Score`, or use a classification model for `Major`.
- The clusters are visualized but not yet profiled (interpreting what each customer segment represents is a possible next step).

## Author

**Mohamed**: AI student at the Badr University in Assiut (BUA)
