from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

# Graph style settings
sns.set_theme(style="darkgrid")

# Load dataset
iris = datasets.load_iris()
X = iris.data
y = iris.target

# Scale data
X = StandardScaler().fit(X).transform(X)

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
