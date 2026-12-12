1. Clustering algorithms introduction
2. K-means
  - Basic idea, minimizing the Within Cluster Sum of Squares
  - Choosing a metric to minize
  - Algorithm explanation
    + Select K points randomly to be the initial clusters
    + Compute the nearest cluster to each point and assign the points to the given clusters
    + Compute the means (medians/modes) of the points in a cluster for each one. The means become the new cluster centroids
    + Repeat from step 2 until the points in the cluster stop changing
3. K-means optimizations
  - Repat K-means restart: Make several K-means each time selecting new random initial clusters and selecting the clusterings with the smallest WCSS
  - K-means++
    + Select a random point
    + Select the point which has maximal distance from the current cluster points (in the beginning from the first point)
    + Repeat until the k clusters are selected
4. Selecting the appropriate number of clusters
  - Elbow method
  - Silhouette score
5. Soft k-means
  - Similar to the K-means, but we are using a matrix to give a weight to each point for each cluster. (It is typically a softmax)
  - Recompute the cluster centers by averaging each cluster center to the average of all points weighted by the given cluster probability for a given one.
6. Hierarchical K-means
  - Aglomerative
    + Bottom up, combines the point groups by their similarity, as there are different similarity measures
    + Single Linkage: the similarity between 2 groups is assessed by the min distance between any 2 points from the first and second group.
    + Total Linkage: the dissimilarity is assessed by the max distance beteen any 2 points
    + Average Linkage: the similarity is assessed by the weighted average between the distance between each 2 points from both groups
  - Divisive
    + Separeate recursively by some "flat K-means"
  - Dendomgram
7. Evaluation metrics
  - Silhouette score
  - WCSS
  - Normalized Mutual information
  - Adjusted Rand index
  - Cluster purity
  - Gap statistics
  - V-measure
  - Fowlkes-Mallows Index (FMI)
  - Dunn index
  - Davies-Bouldin Index
  - And many others, evaluate which are worth mentioning (maybe mostly 5)
