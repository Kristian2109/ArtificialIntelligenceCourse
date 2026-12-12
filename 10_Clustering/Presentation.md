1. Clustering algorithms introduction
  - Unsupervised learning: no labeling, the model maps every example, but typically not "true" value is available to compare
    + Clustering
    + Dimensionality reduction
  - Local searching method
2. K-means
  - Basic idea, minimizing the Within Cluster Sum of Squares
  - Choosing a metric to minize (Euclidean distance)
  - Algorithm explanation
    + Select K points randomly to be the initial clusters
    + Compute the nearest cluster to each point and assign the points to the given clusters
    + Compute the means (medians/modes) of the points in a cluster for each one. The means become the new cluster centroids
    + Repeat from step 2 until the points in the cluster stop changing
  - Variants
    + Means
    + Medians
    + Medoids
3. K-means optimizations
  - Repat K-means restart: Make several K-means each time selecting new random initial clusters and selecting the clusterings with the smallest WCSS
  - Farthest point initialization
    + Select a random point
    + Compute the mini
    + Repeat until the k clusters are selected
  - K-means++
    + Select a random point, this is the initial cluster
    + Evaluate for each point the minimum distance to the selected cluster. This is weighted by the total distances of all points.
    + Select the next centroid based on the probability distribution formed in the prev step
    + Repeat until K points
4. Selecting the appropriate number of clusters
  - Elbow method
  - Silhouette score
5. Soft k-means (Gaussian mixtuer modeling)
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
