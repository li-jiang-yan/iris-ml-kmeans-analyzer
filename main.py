from sklearn import datasets
# from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import permutations
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

# Graph style settings
# sns.set_theme(style="darkgrid")

# Load dataset
iris = datasets.load_iris()
X = iris.data
y = iris.target

# Scale data
# X = StandardScaler().fit(X).transform(X)

# Determine optimal number of clusters
n_clusters_list = range(2, 8)
wcss_list = []
for n_clusters in n_clusters_list:
    kmeans = KMeans(n_clusters=n_clusters, random_state=0)
    kmeans.fit(X)
    wcss_list.append(kmeans.inertia_)

plt.plot(n_clusters_list, wcss_list)
plt.xlabel("number of clusters")
plt.ylabel("within cluster sum of squares (WCSS)")
plt.title("Plot of WCSS against number of clusters")
plt.show()

# Cluster data points based on 3 clusters
kmeans = KMeans(n_clusters=3, random_state=0)
y_pred = kmeans.fit_predict(X)

# The clustering indexes do not necessarily match the original labels. Permute the labels, seeing which permutation provides the best accuracy.
condlist = [y_pred == 0, y_pred == 1, y_pred == 2]
accuracy_best = 0
for choicelist in permutations(range(3), 3):
    y_pred_ = np.select(condlist, choicelist)
    if accuracy_score(y, y_pred_) > accuracy_best:
        accuracy_best = accuracy_score(y, y_pred_)
        choicelist_best = choicelist
y_pred = np.select(condlist, choicelist_best)

# Compute the confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(y, y_pred), display_labels=iris.target_names)
disp.plot()
plt.show()

# Get the model classification metrics (will only show after the confusion matrix display window is closed)
print(classification_report(y, y_pred, target_names=iris.target_names))
