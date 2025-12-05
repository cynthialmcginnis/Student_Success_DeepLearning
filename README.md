# Student Success Prediction using Deep Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1BI4upcpkWmhrca3VK5Q-r_N3h3thaHsC#scrollTo=3b5c1207)

A deep learning-based early-warning system for predicting student success in online learning environments using the Open University Learning Analytics Dataset (OULAD).

##  Overview

This project develops predictive models to identify students at risk of failing or withdrawing from online courses. By analyzing early engagement patterns and demographic data, the models enable timely interventions to support student success.

**Key Goal:** Predict student outcomes (Pass/Distinction vs. Fail/Withdraw) as early as possible in a course to recommend targeted support actions.

##  Key Features

- **Comprehensive Data Analysis**: Exploratory data analysis of student demographics, VLE activity, and assessment performance
- **Feature Engineering**: Extraction of meaningful features from clickstream data and early engagement metrics
- **Multiple Model Architectures**:
  - Logistic Regression (baseline)
  - Multi-Layer Perceptron (MLP) on tabular features
  - Gated Recurrent Unit (GRU) on temporal sequences
- **Student Success Recommender**: Prototype system for generating personalized support recommendations
- **Detailed Evaluation**: Performance comparison across models using accuracy, F1-scores, and ROC-AUC metrics

##  Dataset

The project uses the **Open University Learning Analytics Dataset (OULAD)**, containing anonymized data from 30,000+ distance-learning students:

> Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. Scientific Data, 4, 170171. https://doi.org/10.1038/sdata.2017.171

**Data includes:**
- Student demographics (age, education, disability status, etc.)
- Virtual Learning Environment (VLE) activity logs
- Assessment scores and submission patterns
- Final course outcomes

##  Model Architecture

### 1. MLP Tabular Model
- **Architecture**: 4-layer fully connected network
- **Input**: Engineered features from demographics and early VLE activity
- **Performance**: ~75% accuracy, 0.78 ROC-AUC

### 2. GRU Sequence Model
- **Architecture**: 2-layer GRU with attention-like pooling
- **Input**: Daily clickstream sequences
- **Performance**: ~66% accuracy, 0.79 ROC-AUC (best ranking ability)

### 3. Logistic Regression Baseline
- **Type**: Classical ML baseline
- **Performance**: ~70% accuracy, 0.77 ROC-AUC

##  Results

| Model | Accuracy | ROC-AUC | F1 (Non-Success) | F1 (Success) |
|-------|----------|---------|------------------|--------------|
| Majority Baseline | 0.594 | 0.50 | 0.75 | 0.00 |
| Logistic Regression | 0.70 | 0.77 | 0.74 | 0.65 |
| **MLP (Tabular)** | **0.75** | **0.78** | **0.76** | **0.74** |
| GRU (Sequence) | 0.66 | **0.79** | 0.67 | 0.67 |

**Key Findings:**
- The MLP model achieves the best overall classification performance
- The GRU model shows the highest ROC-AUC, indicating superior risk ranking
- All models significantly outperform the majority baseline
- Early behavioral data provides strong predictive signals

##  Getting Started

### Prerequisites

```bash
Python 3.9+
PyTorch
NumPy
Pandas
Scikit-learn
Matplotlib
Seaborn
```

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/student-success-prediction.git
cd student-success-prediction
```

2. Install dependencies:
```bash
pip install torch numpy pandas scikit-learn matplotlib seaborn
```

3. Download the OULAD dataset from the [UCI Machine Learning Repository](https://doi.org/10.24432/C5KK69)

### Usage

**Option 1: Run in Google Colab (Recommended)**

Click the badge at the top of this README to open the notebook directly in Google Colab.

**Option 2: Run Locally**

```bash
jupyter notebook DeepLearningProject__3_.ipynb
```

## 📁 Project Structure

```
├── DeepLearningProject__3_.ipynb    # Main notebook with complete analysis
├── README.md                         # This file
└── data/                            # OULAD dataset (not included)
    ├── studentInfo.csv
    ├── studentVle.csv
    └── ...
```

##  Workflow

1. **Environment Setup**: Import libraries and configure PyTorch
2. **Data Loading**: Load and merge OULAD tables
3. **Exploratory Data Analysis**: Visualize patterns in student data
4. **Feature Engineering**: Create tabular features and sequence representations
5. **Model Training**: Train MLP, GRU, and baseline models
6. **Evaluation**: Compare model performance across metrics
7. **Recommender System**: Generate personalized support recommendations
8. **Discussion**: Analyze results and discuss implications

##  Use Cases

- **Early Warning Systems**: Identify at-risk students before course deadlines
- **Personalized Support**: Recommend tutoring, study groups, or coaching
- **Resource Allocation**: Optimize advising resources based on predicted risk
- **Course Design**: Identify course elements that correlate with student success

##  Limitations

- Trained on a single course dataset; generalization to other contexts unknown
- Missing important factors (prior GPA, motivation, external life events)
- Model interpretability challenges with deep learning approaches
- Ethical considerations around algorithmic decision-making in education

##  Future Work

- Incorporate longitudinal data across multiple courses
- Add fairness analysis across demographic subgroups
- Implement explainability techniques (SHAP, attention visualization)
- Deploy real-time prediction system with weekly updates
- Conduct A/B testing to measure intervention effectiveness

##  References

- Chollet, F., & Watson, M. (2025). Deep Learning with Python, Third Edition. Manning.
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.
- Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. Scientific Data, 4, 170171.

##  License

This project is available under the MIT License. The OULAD dataset is provided under its own terms by The Open University.

##  Acknowledgments

- The Open University for providing the OULAD dataset
- UCI Machine Learning Repository for hosting the dataset
- PyTorch and scikit-learn communities for excellent tools

## 📧 Contact

For questions or collaboration opportunities, please open an issue or submit a pull request.

---

**Note**: This project is for educational and research purposes. Any deployment in real educational settings should include careful consideration of ethics, fairness, privacy, and human oversight.
