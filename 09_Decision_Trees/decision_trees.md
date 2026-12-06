# Decision trees

## 1. Initial example

**Will the borrower default?**

```mermaid
flowchart TD
    A([Age]) -->|"18–29"| S([Salary])
    A -->|"30+"| W([Net worth])
    S -->|"Below 30k"| D([Previously defaulted?])
    S -->|"30k or more"| N1[No default]
    D -->|Yes| Y1[Default]
    D -->|No| N2[No default]
    W -->|"Below 100k"| Y2[Default]
    W -->|"100k or more"| N3[No default]
```

## 2. Decision tree characteristics (ID3)

- Supervised learning technique for classification.
- Builds a set of `if-then` rules to predict a given class based on the input attributes values
- Captures non linear relationships

### How does it work?

Select attribute -> Split instances -> Check if class can be infered -> Repeat

- Select an attribute by which to split the data reaching a given node by using an appopriate metric (it will be explained)
- Each internal node tests an attribute ( node -> attribute)
- Each branch describes the rule by which the instances are splitted (branch -> rule)
- Only instances that satisfy all the rules on the path from the root reach a given node.
- Repeat recursively until the instances at a node all belong to one class or a stopping condition is reached. (leaf -> target class)
  - The node becomes a leaf. If several classes remain, predict the majority class at that leaf. 

## 3. Attribute selection
### How do we select the attribute to split on?

The goal is to find the split that best separates the classes.

```mermaid
flowchart TD
    P["Class 1 = 20, Class 2 = 30"] -->|"Attribute 1 = value 1"| L["Class 1 = 20, Class 2 = 0"]
    P -->|"Attribute 1 = value 2"| R["Class 1 = 0, Class 2 = 30"]
```

This is a perfect split. Each value of the attribute leads to a pure node. Most of the time, the split is imperfect.

### How do we evaluate which split is better?

Use **entropy**. It measures the uncertainty about the class of an instance at a node. For a fixed number of classes, uncertainty is greatest when the classes are equally frequent.

$$
H(S)=-\sum_{i=1}^{k}p_i\log_2 p_i
$$

Here, $p_i$ is the fraction of instances in node $S$ that belong to class $i$. Use $0\log_2 0=0$.

- $p_1=1,\ p_2=0 \implies H(S)=0$ bits. The outcome is certain.
- $p_1=p_2=1/2 \implies H(S)=1$ bit. This is the maximum uncertainty for two classes.

```mermaid
xychart-beta
    title "Entropy for two classes"
    x-axis "Probability of class 1" [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
    y-axis "Entropy (bits)" 0 --> 1
    line [0, 0.469, 0.722, 0.881, 0.971, 1, 0.971, 0.881, 0.722, 0.469, 0]
```

### Information gain

Information gain measures how much a split on a given attribute $A$ reduces uncertainty about the class.

$$
IG(S,A)=H(S)-H_{\text{after}}(S,A),\qquad
H_{\text{after}}(S,A)=\sum_j\frac{|S_j|}{|S|}H(S_j).
$$

$S_j$ contains the instances that follow branch $j$. The entropy after the split is the average entropy of the children, weighted by the number of instances in each child. Thus $H(S)\geq H_{\text{after}}(S,A)$.

Split on the attribute with the largest information gain.

**Example.** 12 students, 6 pass and 6 fail. Parent entropy = 1 bit.

| Candidate attribute | Yes (pass, fail) | No (pass, fail) | Errors with majority-class leaves | Weighted entropy after split | Information gain |
|---|---:|---:|---:|---:|---:|
| Attended revision session | (5, 1) | (1, 5) | 2 | 0.650 | 0.350 |
| Completed practice exam | (4, 0) | (2, 6) | 2 | 0.541 | **0.459** |

**ID3 split:** Completed practice exam.

## 4. Advantages and disadvantages
### Disadvantages

- **Overfitting.** A tree can fit the training data too closely by splitting on features that happen to separate the training examples by chance.

  | Attendance | Training cases (pass, fail) | Prediction |
  |---|---:|---|
  | High | (9, 1) | Pass |
  | High, student ID = 104 | (0, 1) | Fail |
  | High, student ID ≠ 104 | (9, 0) | Pass |

- **High variance.** Small changes in the training data can produce a different tree. 
  - Variance measures how much the prediction for the same input varies across training sets.
- **Continuous features.** Basic ID3 requires prespecified bins, such as $x<10$, $10\leq x<20$, and $x\geq20$.
- **Complexity.** Large trees are difficult to understand and interpret.

### Advantages
- Less preprocessing (doesn't require encoding the categorical features)
- Captures non-linear relationships
- Good interpretability

## 5. Pruning

Pruning reduces the complexity of the tree.

### Pre-pruning

Prevent the tree from growing too large. Possible stopping conditions include the following.

| Condition | Example |
|---|---|
| Minimum information gain | Stop if the best split gains less than 0.02 bits. |
| Minimum number of instances in a node | Stop if fewer than 10 instances reach the node. |
| Maximum depth | Stop at depth  5 |

### Post-pruning

Grow the tree first, then remove branches that contribute too little.

- **Reduced-error pruning.** 
  - Build a full tree
  - For an internal node replace this node with the majority predicted after the internal node (simpler tree)
  - If the simpler tree has same or fewer errors, remove the node from the tree
- **Cost-complexity pruning.** 
  - Remove the subtree whose removal increases training loss the least per leaf eliminated.

## 6. Types of decision trees

### ID3

- Uses information gain.
- No pruning
- Cannot handle missing values.
- Continuous features must first be converted to categories as part of the preprocessing

### C4.5

- **Gain ratio.** Divide information gain by the split information. If $q_j$ is the fraction of instances sent to branch $j$, then

  $$
  \operatorname{SplitInfo}(S,A)=-\sum_j q_j\log_2 q_j,\qquad
  GR(S,A)=\frac{IG(S,A)}{\operatorname{SplitInfo}(S,A)}.
  $$

  Split information measures how widely the split distributes the instances across branches. It penalizes fine-grained splits, such as one branch per student ID. C4.5 first screens candidate attributes for at least average information gain, then selects the highest gain ratio among eligible splits with positive split information.

  **Example.** 8 students, 4 pass and 4 fail.

  | Attribute | Branches (pass, fail) | Information gain | Split information | Gain ratio |
  |---|---|---:|---:|---:|
  | Student ID | 8 single-student branches | 1 | 3 | 0.333 |
  | Submitted project | Yes (4, 0), No (0, 4) | 1 | 1 | **1** |

- **Pre-pruning and post-pruning.** Minimum-case requirements can prevent a split. After growth, C4.5 can simplify a subtree using estimated error.
- **Missing values.** When a split attribute is missing, distribute the instance fractionally across branches in proportion to the observed branch frequencies among cases with known values at that node.
- **Continuous features.** Learn a threshold directly, splitting on $x\leq t$ and $x>t$.

### C5.0

- **Misclassification costs.** Assign a cost to each kind of error. In fraud detection, missing a fraudulent transaction can carry a higher cost than flagging a legitimate one.
- **Split criterion.** Uses gain ratio, as in C4.5.
- **Winnowing.** Test whether removing features preserves predictive performance. If it does, those features can be left out when building the model.
- **Boosting (optional).** Train a tree, give more weight to misclassified instances, then train another tree with the new weights. Combine the trees’ predictions.

### CART

- **Classification.** A common split criterion is the reduction in Gini impurity, where $G(S)=1-\sum_i p_i^2$.
- **Regression.** With squared-error loss, choose the split that most reduces the sum of squared errors. Each leaf predicts the mean target value of its training instances.
- **Pruning.** Uses cost-complexity pruning.
- **Structure.** Every split has exactly two children.

## 7. Ensemble methods

When a single model performs poorly on a classification or regression problem, one option is to combine multiple models.

### **Bagging.** 
Train multiple models independently on different bootstrap samples of the training data. Each sample is drawn with replacement. Combine predictions by voting for classification or averaging for regression.
### **Random forest.** 
Apply bagging to decision trees. At each split, consider a fresh random subset of features.
### **Boosting.** 
Train models in sequence. Each new model focuses on errors made by the ensemble so far. Examples include AdaBoost, gradient boosting, and XGBoost.
### **Stacking.** 
Use the predictions of different models as inputs to a new model. Train this final model on out-of-fold predictions, so each training row receives predictions from base models trained on other rows.
-  **Example.** Decision tree, k-nearest neighbors, and Naive Bayes predict the probability of passing. Logistic regression takes the three probabilities as inputs and predicts pass or fail.

---

## Corrections to the original notes

- **Initial tree.** Made the age, salary, and net-worth boundaries unambiguous. Interpreted the lower-left test as “Previously defaulted?” to distinguish the input from the outcome being predicted.
- **Nodes and branches.** Instances travel down branches. An internal node tests an attribute, and a leaf gives a prediction. A branch corresponds to an attribute value or test outcome.
- **Entropy and information gain.** Entropy depends on class proportions. The weights in the entropy after a split are the child-node proportions. Standardized the notation for the two quantities.
- **Overfitting.** A tree selects splits on features. Replaced “attributing weight to features” with the corresponding tree operation.
- **Pruning.** Reduced-error pruning compares validation errors. Cost-complexity pruning removes the subtree with the *smallest* increase in training loss per leaf eliminated.
- **C4.5.** Renamed “split ratio” to “split information” and added the information-gain screen used before comparing gain ratios.
- **C5.0.** Distinguished the costs of particular prediction errors from boosting’s instance weights. Boosting is optional. When used, it combines the resulting models.
- **CART and ensembles.** Distinguished classification from regression, specified random feature selection at each split in a random forest, and clarified how to train the final model in stacking.
- **Language.** Corrected spelling, articles, and subject–verb agreement throughout. Standardized terms including *threshold*, *misclassification*, *winnowing*, *ensemble methods*, *CART*, and *AdaBoost*.
