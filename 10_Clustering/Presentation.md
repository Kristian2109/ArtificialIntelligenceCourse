# Clustering

## 1. Clustering algorithms introduction

### Unsupervised learning

We have input data, but no target labels. The model tries to find structure in the data.

- **Clustering.** Group similar instances together. The output is a cluster for each instance.
- **Dimensionality reduction.** Represent each instance using fewer features while preserving useful information. For example, reduce 20 features to 2 so we can plot the data.

### What is a cluster?

A group of instances that are similar according to a chosen measure.

![Two customer clusters: few orders with high spending, and many orders with low spending.](images/customer-clusters.svg)


For distance-based methods, we usually want:

- **Small intra-cluster distances:** points within a cluster are close together.
- **Large inter-cluster distances:** different clusters are well separated.

### Connection to local search

K-means starts with an initial solution and repeatedly improves it. The solution contains the cluster assignments and their centers. The cost measures how far points are from their own centers.

Like hill climbing, it can stop at a local optimum. A different starting solution can produce a different result.

## 2. K-means

### Basic idea

Divide the data into $K$ clusters. Represent each cluster by its **centroid**, the mean of the points assigned to it.

- $N$ is the number of data points.
- $K$ is the number of clusters
- $C_k$ is the set of points assigned to cluster $k$.
- $\mu_k$ is the centroid of cluster $k$ (It does not have to be an actual data point)

### Optimization task?

The **within-cluster sum of squares (WCSS)**:

$$
J=\sum_{k=1}^{K}\sum_{x_i\in C_k}\lVert x_i-\mu_k\rVert^2.
$$

For each point, take its distance to its own centroid, square it, then add all these values. A smaller value means the points are closer to their centers overall.

For a point with $d$ features, Euclidean distance is:

$$
\lVert x_i-\mu_k\rVert=\sqrt{\sum_{j=1}^{d}(x_{ij}-\mu_{kj})^2}.
$$


### How does it work?

Select centers -> Assign points -> Update centers -> Repeat

1. **Initialize.** Select $K$ distinct data points randomly as the initial centroids.
2. **Assign.** Assign each point to its nearest centroid.  
$$ c_i=\arg\min_{k=1,\ldots,K}\lVert x_i-\mu_k\rVert^2 $$

3. **Update.** Replace each centroid with the mean of the points assigned to it.  
$$\mu_k=\frac{1}{|C_k|}\sum_{x_i\in C_k}x_i $$

4. **Repeat** steps 2 and 3 until no point changes its cluster.


### Example

![K-means with 48 points and two clusters.](images/kmeans-steps.svg)


The cost never increases during these two steps, but this does not guarantee the best possible clustering. The algorithm can settle at a local optimum.

### Stopping conditions

- When the assignments no longer change
- Maximum number of iterations
- When the centers move less than a small tolerance.


### Complexity
- With $N$ points, $K$ clusters and $d$ features, a standard iteration takes $O(NKd)$ time.
- For $T$ iterations, the total is $O(TNKd)$.

### Advantages and disadvantages

| Advantages | Disadvantages |
|---|---|
| **Simplicity**: Simple to implement and understand. | **Choice of K can be tricky.**  |
| **Efficient**: Usually needs relatively few iterations. | **Sensitive to the Initial centers**: The result depends on the initial centers. |
| **Explainability**: Each cluster has a representative center. | **Sensitive to outliers**: Outliers can pull the mean away from most points. |
|  | **Sensitive to the data shapes**: Can split or merge groups incorrectly when their shapes, sizes or densities differ greatly. |
|                                                   | **Curse of dimensionality**: With many features, distances between points become less distinguishable, making clusters harder to separate.                                                                                            |


### Example: initial centers

$K=3$. Two centers split the left group, while the third merges the two right groups.

![Initial centers and the resulting bad clustering. Crosses mark the centers.](images/kmeans-bad-initialization.png)

### Example: different shapes

$K=4$. K-means splits the long green group and assigns part of it to the thin orange group.

![Original groups with different shapes compared with the K-means result.](images/kmeans-shape-limitation.svg)


### Example: feature scaling

$K=2$. Without scaling, spending dominates the distances. After scaling both features to mean 0 and standard deviation 1, the clusters separate customers by order frequency.

![K-means on the same 60 customers, without and with feature scaling.](images/kmeans-feature-scaling.png)

### Variants

The choice of center depends on the cost we minimize.

| Algorithm | Cost within a cluster | Cluster center |
|---|---|---|
| **K-means** | Sum of squared Euclidean distances | Mean of the points |
| **K-medians** | Sum of Manhattan distances | Median of each feature separately |
| **K-medoids** | Sum of distances under the chosen distance measure | An actual point with the smallest total distance to the other points in the cluster |
| **K-modes** | Total number of mismatching categorical feature values | Most frequent value of each feature |


Changing the distance measure may also require changing the update step. The mean specifically minimizes squared Euclidean distances.

## 3. K-means optimizations

### Random restarts

Run K-means several times with different initial centers and keep the result with the smallest WCSS.

More restarts increase the chance of finding a good solution, but do not guarantee the global minimum. They also do not fix a mismatch between the cluster shapes and the K-means objective.

### Farthest-point initialization

Try to spread the initial centers across the data.

1. Select the first center randomly from the data points.
2. For each point, compute its distance to the **nearest center already selected**.
3. Select the point with the **largest** of these distances as the next center.
4. Repeat until $K$ centers have been selected, then run K-means.

The next center is the point least well represented by the current centers. An isolated outlier can therefore be selected very early.

### K-means++

Also spreads the initial centers, but selects each new center randomly with a preference for points far from the existing centers.

1. Select the first center uniformly at random from the data points.
2. For every point $x_i$, compute its squared distance to the nearest selected center:

   $$
   D_i^2=\min_{j=1,\ldots,m}\lVert x_i-\mu_j\rVert^2.
   $$

   Here, $m$ is the number of centers selected so far.

3. Sample the next center using these probabilities:

   $$
   P(\text{select }x_i)=\frac{D_i^2}{\sum_{r=1}^{N}D_r^2}.
   $$

4. Repeat until $K$ centers have been selected, then run the usual K-means assignment and update steps.


The farthest point is the most likely choice, but it is not guaranteed to be selected. 
K-means++ can also be combined with random restarts
[original K-means++ paper](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf).

![K-means++ selecting six initial centers, one step at a time.](images/kmeans-plus-plus-selection.png)

## 4. Selecting the appropriate number of clusters

### Elbow method

1. Run K-means for several values of $K$, using multiple restarts for each value.
2. Plot the best WCSS found against $K$.
3. Look for the point where adding another cluster gives a much smaller improvement.

![Elbow method: illustrative WCSS values with the elbow at K = 3.](images/kmeans-elbow.png)


### Silhouette score

Compare how close a point is to its own cluster with how close it is to other clusters.

- $a(i)$ is the average distance from point $i$ to the **other points in its own cluster**.
- For each other cluster, calculate the average distance from $i$ to its points. $b(i)$ is the **smallest** of those averages.

$$
s(i)=\frac{b(i)-a(i)}{\max\{a(i),b(i)\}}.
$$

| Value | Interpretation |
|---|---|
| Close to 1 | The point is close to its own cluster and far from the others. |
| Close to 0 | Its average distances to its own and the nearest other cluster are similar. |
| Negative | It is closer on average to another cluster, so its assignment may be poor. |

**Average $s(i)$ over all points to score the whole clustering.**

## 5. Soft K-means and Gaussian mixture modeling

### Hard and soft assignments

K-means assigns each point to exactly one cluster. Soft K-means gives each point a weight for every cluster.

| Point | Weight for cluster 1 | Weight for cluster 2 |
|---|---:|---:|
| A | 0.95 | 0.05 |
| B | 0.50 | 0.50 |
| C | 0.10 | 0.90 |

Point A mainly belongs to cluster 1. Point B is equally associated with both. Each row sums to 1.

These weights form an $N\times K$ matrix. The entry $r_{ik}$ is called the **responsibility** of cluster $k$ for point $i$.

### How do we compute the weights?

One version uses a softmax over negative squared distances:

$$
r_{ik}=\frac{\exp(-\beta\lVert x_i-\mu_k\rVert^2)}
{\sum_{j=1}^{K}\exp(-\beta\lVert x_i-\mu_j\rVert^2)}.
$$

A closer center receives a larger weight. The parameter $\beta>0$ controls how strongly distance affects the assignment.

- **Large $\beta$.** Most of the weight goes to the nearest center, approaching hard K-means when the nearest center is unique.
- **Small $\beta$.** The weights are more evenly distributed. As $\beta$ approaches 0, each weight approaches $1/K$.

### How do we update the centers?

Use a weighted mean of all points:

$$
\mu_k=\frac{\sum_{i=1}^{N}r_{ik}x_i}{\sum_{i=1}^{N}r_{ik}}.
$$

**Example.** Points 2 and 8 have weights 0.9 and 0.1 for cluster 1. Its new center is:

$$
\mu_1=\frac{0.9\cdot2+0.1\cdot8}{0.9+0.1}=2.6.
$$

Point 8 still affects the center, but much less than point 2. Repeat the weight and center updates until the changes are small.

### Connection to Gaussian mixture models

A **Gaussian mixture model (GMM)** represents the data with $K$ Gaussian distributions. Each component has a mean, a covariance describing its spread and shape, and a mixture weight describing its relative frequency.

The **Expectation-Maximization (EM)** algorithm alternates two steps:

1. **E-step.** Compute the probability that each component generated each point, using the current parameters.
2. **M-step.** Update the means, covariances and mixture weights using these responsibilities.

The softmax rule above corresponds to a restricted GMM with fixed equal mixture weights and fixed equal spherical covariances, where $\beta=1/(2\sigma^2)$. A general GMM can learn different spreads and elliptical shapes. Its objective is to increase the data likelihood. See [Gaussian mixture models](https://scikit-learn.org/stable/modules/mixture.html).

## 6. Hierarchical clustering

Hierarchical methods build a tree of nested clusters. We can inspect the tree and choose the final number of groups afterward.

- **Agglomerative:** bottom up, repeatedly merge clusters.
- **Divisive:** top down, repeatedly split clusters.

### Agglomerative clustering

1. Start with every point in its own cluster.
2. Find the two closest clusters and merge them.
3. Repeat until there is one cluster containing all points, or stop at a chosen number of clusters.

Building the full tree requires $N-1$ merges. A merge is not undone later.

### How do we measure distance between clusters?

Let $A$ and $B$ be two clusters, and $d(x,y)$ the distance between two points.

| Linkage | Distance between clusters | Effect |
|---|---|---|
| **Single linkage** | $\min_{x\in A,\,y\in B}d(x,y)$ | One close pair can connect two groups. Can form long chains. |
| **Complete linkage** | $\max_{x\in A,\,y\in B}d(x,y)$ | Uses the farthest pair. Tends to produce compact groups. |
| **Average linkage** | $\frac{1}{\lvert A\rvert\lvert B\rvert}\sum_{x\in A}\sum_{y\in B}d(x,y)$ | Uses all pairs across the two clusters. |

**Example.** Let $A=\{1,2\}$ and $B=\{5,8\}$. The four cross-cluster distances are 4, 7, 3 and 6.

- **Single linkage:** 3.
- **Complete linkage:** 7.
- **Average linkage:** $(4+7+3+6)/4=5$.

The same groups have different distances depending on the linkage. This can change which groups merge next.

### Divisive clustering and hierarchical K-means

1. Start with all points in one cluster.
2. Select a cluster to split. One option is the cluster with the largest WCSS.
3. Split it using K-means with a small $K$, often $K=2$.
4. Repeat until the desired number of clusters or another stopping condition is reached.

Using $K=2$ for each split is called **bisecting K-means**. Here, 2 is the number of children of each split, not necessarily the final number of clusters.

Hierarchical K-means is a divisive method. Agglomerative clustering uses merges and does not require running K-means.

### Dendrogram

A dendrogram shows the hierarchy. For agglomerative clustering, the leaves are individual points and each join represents a merge. The height of the join shows its linkage distance.

**Example.** With points 1, 2, 8, 10 and single linkage:

```text
Distance
   6          +-------------+
              |             |
   2          |         +---+---+
   1      +---+---+     |       |
   0      1       2     8      10
```

- Points 1 and 2 merge at distance 1.
- Points 8 and 10 merge at distance 2.
- The two groups merge at distance 6, the distance between points 2 and 8.

A horizontal cut between heights 2 and 6 gives two clusters: $\{1,2\}$ and $\{8,10\}$. A cut between 1 and 2 gives three clusters: $\{1,2\}$, $\{8\}$ and $\{10\}$.

## 7. Evaluation metrics

### What information do we have?

- **Internal evaluation.** Use the points and their cluster assignments. No true labels are needed.
- **External evaluation.** Compare cluster assignments with known labels, for example on a benchmark dataset. These labels are used for evaluation, not for fitting the clusters.

Five useful metrics are:

| Metric | Needs true labels? | What it measures | Better value |
|---|---|---|---|
| **WCSS** | No | Squared distances to the assigned centers | Lower, for the same $K$, data and feature scaling |
| **Silhouette score** | No | Closeness within clusters compared with separation from other clusters | Higher; range $[-1,1]$ |
| **Adjusted Rand Index (ARI)** | Yes | Agreement about which pairs belong together, adjusted for chance | Higher; 1 means identical partitions |
| **Normalized Mutual Information (NMI)** | Yes | Information shared by the clusters and the true classes | Higher; range $[0,1]$ |
| **Cluster purity** | Yes | Fraction of points belonging to their cluster's most common true class | Higher; maximum 1 |

WCSS and silhouette were explained above. The other three compare group membership, so renaming cluster 1 to cluster 2 does not change their scores.

### Adjusted Rand Index (ARI)

Consider every pair of points. Do the true labels and the predicted clusters agree on whether the two points belong together?

ARI adjusts this agreement by the agreement expected by chance.

- **1:** the partitions match perfectly, even if their label names differ.
- **Around 0:** agreement is close to chance under the adjustment model.
- **Negative:** agreement is lower than expected by chance.

**Example.** True labels $(A,A,B,B)$ and predicted clusters $(2,2,1,1)$ give ARI = 1. The names differ, but the same points are grouped together.

### Normalized Mutual Information (NMI)

How much does knowing a point's cluster tell us about its true class?

This uses the entropy idea from decision trees. If knowing the cluster greatly reduces uncertainty about the class, the two assignments share a lot of information.

- **1:** the partitions match perfectly.
- **0:** they share no information.
- NMI is not adjusted for chance. It can favor solutions with many clusters, especially on small datasets. See the [clustering evaluation documentation](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation).

### Cluster purity

Count the most common true class in each cluster, add those counts, and divide by the number of points.

$$
\operatorname{Purity}=\frac{1}{N}\sum_{k=1}^{K}\max_c|C_k\cap T_c|.
$$

Here, $T_c$ is the set of points whose true class is $c$.

| Cluster | True class A | True class B | Majority count |
|---|---:|---:|---:|
| 1 | 4 | 1 | 4 |
| 2 | 1 | 4 | 4 |

$$
\operatorname{Purity}=\frac{4+4}{10}=0.8.
$$

Purity is easy to interpret, but it rewards splitting clusters. If every point gets its own cluster, purity is 1. Use it together with other metrics.

### Other metrics

- **Davies-Bouldin index.** Compares cluster spread with the distance between centers. Lower is better.
- **Dunn index.** Compares the smallest separation between clusters with the largest cluster diameter. Higher is better.
- **Gap statistic.** Compares observed within-cluster dispersion with what we would expect from random reference datasets without cluster structure. It helps select $K$.
- **V-measure.** Combines homogeneity, whether each cluster contains one class, and completeness, whether each class stays in one cluster.
- **Fowlkes-Mallows Index (FMI).** Geometric mean of pairwise precision and recall: do points grouped together also share a true class?

### Source materials

- [Lecture: kMeans — Boris Velichkov](<09 kMeans.pdf>)
- [Lab 10: K-Means and Clustering](../../AI_FMI_course/docs/labs/lab10-kmeans.html)
