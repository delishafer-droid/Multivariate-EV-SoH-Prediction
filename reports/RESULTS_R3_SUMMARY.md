# Review 3 results summary (auto-generated)

Validation: leave-one-cell-out (grouped K-fold, K = number of cells), mean ± std over held-out cells. Classes: healthy ≥0.90, degraded 0.80-0.90, EOL <0.80; precision/recall/F1 are macro-averaged. Fixed, untuned hyperparameters; single random seed for the ANN.

## NASA - classification

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest (Gini) | 0.877 ± 0.061 | 0.878 ± 0.064 | 0.838 ± 0.061 | 0.836 ± 0.071 |
| Gaussian NB | 0.844 ± 0.160 | 0.879 ± 0.077 | 0.843 ± 0.122 | 0.831 ± 0.144 |
| Random Forest (Entropy) | 0.871 ± 0.057 | 0.868 ± 0.066 | 0.828 ± 0.059 | 0.825 ± 0.070 |
| ANN (MLP 32-16) | 0.874 ± 0.053 | 0.895 ± 0.042 | 0.826 ± 0.051 | 0.824 ± 0.065 |
| Decision Tree (Gini) | 0.862 ± 0.057 | 0.855 ± 0.061 | 0.833 ± 0.062 | 0.823 ± 0.066 |
| SVM RBF | 0.826 ± 0.072 | 0.855 ± 0.068 | 0.819 ± 0.061 | 0.801 ± 0.081 |
| PCA + SVM RBF | 0.826 ± 0.104 | 0.855 ± 0.088 | 0.822 ± 0.100 | 0.799 ± 0.121 |
| PCA + KNN | 0.828 ± 0.120 | 0.864 ± 0.057 | 0.805 ± 0.085 | 0.798 ± 0.096 |
| Decision Tree (Entropy) | 0.850 ± 0.055 | 0.818 ± 0.122 | 0.802 ± 0.097 | 0.784 ± 0.117 |
| SVM linear | 0.822 ± 0.144 | 0.856 ± 0.089 | 0.793 ± 0.147 | 0.773 ± 0.188 |
| KNN (k=5) | 0.814 ± 0.108 | 0.864 ± 0.054 | 0.780 ± 0.066 | 0.768 ± 0.076 |
| Bernoulli NB | 0.813 ± 0.090 | 0.835 ± 0.019 | 0.783 ± 0.059 | 0.763 ± 0.071 |
| SVM poly (deg 3) | 0.744 ± 0.285 | 0.852 ± 0.064 | 0.756 ± 0.246 | 0.716 ± 0.311 |
| SVM sigmoid | 0.749 ± 0.188 | 0.760 ± 0.160 | 0.735 ± 0.146 | 0.711 ± 0.173 |
| PCA + Random Forest | 0.754 ± 0.146 | 0.807 ± 0.077 | 0.738 ± 0.086 | 0.709 ± 0.106 |
| Perceptron | 0.759 ± 0.100 | 0.786 ± 0.088 | 0.713 ± 0.096 | 0.682 ± 0.101 |
| Multinomial NB | 0.753 ± 0.092 | 0.671 ± 0.221 | 0.675 ± 0.022 | 0.587 ± 0.058 |

## NASA - regression with Review 3 models (SoH)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| ANN regressor (MLP 32-16) | 0.0336 | 0.0412 | 0.796 |
| Decision Tree regressor | 0.0298 | 0.0380 | 0.853 |
| KNN regressor (k=5) | 0.0327 | 0.0398 | 0.826 |
| PCA + Linear Regression | 0.0293 | 0.0369 | 0.800 |

## CALCE - classification

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest (Gini) | 0.926 ± 0.032 | 0.929 ± 0.029 | 0.915 ± 0.053 | 0.917 ± 0.044 |
| Random Forest (Entropy) | 0.925 ± 0.033 | 0.928 ± 0.030 | 0.913 ± 0.053 | 0.915 ± 0.045 |
| Decision Tree (Gini) | 0.871 ± 0.082 | 0.901 ± 0.030 | 0.867 ± 0.079 | 0.859 ± 0.091 |
| Decision Tree (Entropy) | 0.861 ± 0.103 | 0.862 ± 0.093 | 0.864 ± 0.100 | 0.840 ± 0.137 |
| SVM poly (deg 3) | 0.824 ± 0.151 | 0.840 ± 0.123 | 0.804 ± 0.202 | 0.785 ± 0.211 |
| Bernoulli NB | 0.822 ± 0.061 | 0.813 ± 0.086 | 0.803 ± 0.101 | 0.783 ± 0.123 |
| PCA + Random Forest | 0.807 ± 0.164 | 0.808 ± 0.173 | 0.795 ± 0.207 | 0.774 ± 0.229 |
| SVM linear | 0.773 ± 0.167 | 0.732 ± 0.277 | 0.774 ± 0.224 | 0.737 ± 0.254 |
| Gaussian NB | 0.778 ± 0.182 | 0.736 ± 0.294 | 0.770 ± 0.236 | 0.735 ± 0.275 |
| SVM RBF | 0.772 ± 0.216 | 0.744 ± 0.304 | 0.745 ± 0.265 | 0.711 ± 0.308 |
| ANN (MLP 32-16) | 0.779 ± 0.217 | 0.734 ± 0.306 | 0.730 ± 0.269 | 0.709 ± 0.309 |
| PCA + SVM RBF | 0.763 ± 0.227 | 0.744 ± 0.302 | 0.736 ± 0.284 | 0.695 ± 0.329 |
| KNN (k=5) | 0.745 ± 0.247 | 0.714 ± 0.328 | 0.709 ± 0.278 | 0.691 ± 0.316 |
| PCA + KNN | 0.737 ± 0.241 | 0.714 ± 0.316 | 0.701 ± 0.280 | 0.681 ± 0.316 |
| Perceptron | 0.712 ± 0.158 | 0.660 ± 0.271 | 0.714 ± 0.211 | 0.660 ± 0.249 |
| SVM sigmoid | 0.649 ± 0.119 | 0.644 ± 0.122 | 0.697 ± 0.109 | 0.637 ± 0.136 |
| Multinomial NB | 0.507 ± 0.103 | 0.381 ± 0.184 | 0.379 ± 0.055 | 0.283 ± 0.081 |

## CALCE - regression with Review 3 models (SoH)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| ANN regressor (MLP 32-16) | 0.0180 | 0.0235 | 0.837 |
| Decision Tree regressor | 0.0114 | 0.0148 | 0.948 |
| KNN regressor (k=5) | 0.0224 | 0.0303 | 0.683 |
| PCA + Linear Regression | 0.0166 | 0.0247 | 0.854 |

## PCA - cumulative explained variance

|   PC |   calce |   nasa |
|-----:|--------:|-------:|
|    1 |   0.443 |  0.536 |
|    2 |   0.763 |  0.716 |
|    3 |   0.909 |  0.846 |
|    4 |   0.985 |  0.943 |
|    5 |   0.998 |  0.974 |
|    6 |   1     |  0.988 |
|    7 |   1     |  0.994 |
|    8 | nan     |  0.998 |
|    9 | nan     |  1     |
|   10 | nan     |  1     |
|   11 | nan     |  1     |

## PCA - loadings of PC1-PC3

|                     |    PC1 |    PC2 |    PC3 | dataset   |
|:--------------------|-------:|-------:|-------:|:----------|
| Mean disch. voltage |  0.388 |  0.143 |  0.019 | nasa      |
| Disch. voltage std  | -0.074 |  0.301 | -0.059 | nasa      |
| Mean disch. current |  0.362 |  0.153 |  0.024 | nasa      |
| Mean temp.          | -0.292 |  0.326 | -0.126 | nasa      |
| Max temp.           | -0.285 |  0.478 | -0.136 | nasa      |
| Temp. rise          | -0.305 |  0.427 | -0.115 | nasa      |
| Charge CC time      |  0.344 |  0.155 |  0.36  | nasa      |
| Charge CV time      | -0.341 |  0.034 |  0.439 | nasa      |
| Total charge time   | -0.097 |  0.166 |  0.788 | nasa      |
| Re                  | -0.31  | -0.398 |  0.051 | nasa      |
| Rct                 | -0.336 | -0.37  |  0.039 | nasa      |
| Mean disch. voltage | -0.427 | -0.166 |  0.585 | calce     |
| Disch. voltage std  |  0.353 |  0.175 |  0.459 | calce     |
| Mean disch. current |  0.467 | -0.179 | -0.485 | calce     |
| Charge CC time      | -0.252 | -0.571 | -0.141 | calce     |
| Charge CV time      | -0.215 |  0.594 | -0.172 | calce     |
| Total charge time   | -0.466 | -0.215 | -0.302 | calce     |
| Internal resistance | -0.385 |  0.429 | -0.264 | calce     |

## Cluster evaluation (internal metrics)

| dataset   | method              |   k |   inertia |   silhouette |   davies_bouldin |   calinski_harabasz |
|:----------|:--------------------|----:|----------:|-------------:|-----------------:|--------------------:|
| nasa      | K-Means             |   2 |   4302.06 |        0.356 |            1.149 |             397.009 |
| nasa      | Hierarchical (Ward) |   2 |    nan    |        0.34  |            1.19  |             366.062 |
| nasa      | K-Means             |   3 |   3491.32 |        0.298 |            1.332 |             317.712 |
| nasa      | Hierarchical (Ward) |   3 |    nan    |        0.335 |            1.208 |             296.69  |
| nasa      | K-Means             |   4 |   2786.41 |        0.346 |            0.929 |             318.267 |
| nasa      | Hierarchical (Ward) |   4 |    nan    |        0.34  |            0.912 |             301.096 |
| nasa      | K-Means             |   5 |   2091.54 |        0.378 |            0.874 |             369.909 |
| nasa      | Hierarchical (Ward) |   5 |    nan    |        0.349 |            0.908 |             329.684 |
| nasa      | K-Means             |   6 |   1715.58 |        0.393 |            0.834 |             387.817 |
| nasa      | Hierarchical (Ward) |   6 |    nan    |        0.36  |            0.883 |             351.246 |
| nasa      | K-Means             |   7 |   1409.99 |        0.4   |            0.841 |             415.322 |
| nasa      | Hierarchical (Ward) |   7 |    nan    |        0.354 |            0.864 |             362.098 |
| nasa      | K-Means             |   8 |   1183.66 |        0.412 |            0.872 |             440.542 |
| nasa      | Hierarchical (Ward) |   8 |    nan    |        0.366 |            0.918 |             385.411 |
| calce     | K-Means             |   2 |  17531.2  |        0.444 |            1.151 |            2203.86  |
| calce     | Hierarchical (Ward) |   2 |    nan    |        0.444 |            1.15  |            2202.94  |
| calce     | K-Means             |   3 |  13092.9  |        0.46  |            0.867 |            2138.2   |
| calce     | Hierarchical (Ward) |   3 |    nan    |        0.46  |            0.853 |            2127.4   |
| calce     | K-Means             |   4 |   9052.56 |        0.424 |            0.862 |            2642.95  |
| calce     | Hierarchical (Ward) |   4 |    nan    |        0.426 |            0.84  |            2449.44  |
| calce     | K-Means             |   5 |   7948.73 |        0.348 |            1.01  |            2392.66  |
| calce     | Hierarchical (Ward) |   5 |    nan    |        0.416 |            0.745 |            2280.97  |
| calce     | K-Means             |   6 |   6719.84 |        0.439 |            0.714 |            2406.56  |
| calce     | Hierarchical (Ward) |   6 |    nan    |        0.338 |            0.956 |            2291.67  |
| calce     | K-Means             |   7 |   5596.97 |        0.36  |            0.863 |            2537.87  |
| calce     | Hierarchical (Ward) |   7 |    nan    |        0.35  |            0.888 |            2356.96  |
| calce     | K-Means             |   8 |   4725.07 |        0.385 |            0.785 |            2679.09  |
| calce     | Hierarchical (Ward) |   8 |    nan    |        0.362 |            0.782 |            2474.92  |

## Cluster evaluation (external, k = 3)

| dataset   | method              |   k |   ARI_vs_health_class |   NMI_vs_health_class |   purity_vs_health_class |   ARI_vs_cell |   NMI_vs_cell |   purity_vs_cell |
|:----------|:--------------------|----:|----------------------:|----------------------:|-------------------------:|--------------:|--------------:|-----------------:|
| nasa      | K-Means             |   3 |                 0.471 |                 0.549 |                    0.747 |         0.131 |         0.201 |            0.437 |
| nasa      | Hierarchical (Ward) |   3 |                 0.362 |                 0.374 |                    0.664 |         0.26  |         0.362 |            0.508 |
| calce     | K-Means             |   3 |                 0.048 |                 0.035 |                    0.523 |         0.257 |         0.53  |            0.444 |
| calce     | Hierarchical (Ward) |   3 |                 0.044 |                 0.037 |                    0.523 |         0.259 |         0.546 |            0.452 |

## Decision tree: Gini vs entropy by depth (macro-F1)

|               |   entropy |   gini |
|:--------------|----------:|-------:|
| ('calce', 2)  |     0.872 |  0.866 |
| ('calce', 3)  |     0.844 |  0.847 |
| ('calce', 4)  |     0.865 |  0.854 |
| ('calce', 5)  |     0.851 |  0.86  |
| ('calce', 6)  |     0.84  |  0.859 |
| ('calce', 8)  |     0.845 |  0.862 |
| ('calce', 10) |     0.845 |  0.857 |
| ('calce', 15) |     0.845 |  0.857 |
| ('calce', 99) |     0.845 |  0.857 |
| ('nasa', 2)   |     0.842 |  0.778 |
| ('nasa', 3)   |     0.784 |  0.808 |
| ('nasa', 4)   |     0.784 |  0.823 |
| ('nasa', 5)   |     0.784 |  0.823 |
| ('nasa', 6)   |     0.784 |  0.823 |
| ('nasa', 8)   |     0.784 |  0.823 |
| ('nasa', 10)  |     0.784 |  0.823 |
| ('nasa', 15)  |     0.784 |  0.823 |
| ('nasa', 99)  |     0.784 |  0.823 |

## KNN: macro-F1 by k

|   k |   calce |   nasa |
|----:|--------:|-------:|
|   1 |   0.663 |  0.757 |
|   3 |   0.685 |  0.773 |
|   5 |   0.691 |  0.768 |
|   7 |   0.692 |  0.778 |
|  11 |   0.691 |  0.764 |
|  15 |   0.689 |  0.748 |
|  21 |   0.692 |  0.744 |
|  31 |   0.693 |  0.757 |

## Random forest (Gini) feature importance

|                     |     nasa |    calce |
|:--------------------|---------:|---------:|
| mean disch. V       |   0.2563 |   0.0684 |
| charge CC time      |   0.2038 |   0.3173 |
| cycle number        |   0.1506 |   0.2721 |
| Rct                 |   0.0899 | nan      |
| charge CV time      |   0.0757 |   0.0835 |
| mean disch. I       |   0.0753 |   0.0234 |
| Re                  |   0.0654 | nan      |
| temp rise           |   0.0273 | nan      |
| max temp            |   0.0189 | nan      |
| disch. V std        |   0.0159 |   0.0252 |
| mean temp           |   0.0121 | nan      |
| total charge time   |   0.0089 |   0.1613 |
| internal resistance | nan      |   0.0489 |