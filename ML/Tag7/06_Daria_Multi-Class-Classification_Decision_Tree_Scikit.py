# -*- coding: utf-8 -*-
"""
Created on Sun Dec 15 16:57:36 2024

@author: Daria, env: ml
"""
#  Multi-Class Classification using Decision Tree
# https://scikit-learn.org/stable/auto_examples/tree/plot_unveil_tree_structure.html

import numpy as np
from matplotlib import pyplot as plt

from sklearn import tree
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

#%% Data

iris = load_iris()
X = iris.data
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

#%% Decision Tree Classifier

# max_leaf_nodes: max number of leaf nodes
clf = DecisionTreeClassifier(max_leaf_nodes=3, random_state=0)
clf.fit(X_train, y_train)

#%% Tree structure

# Using the arrays, we can traverse the tree structure to compute various properties. 
# Below, we will compute the depth of each node and whether or not it is a leaf.

# Number of nodes
n_nodes = clf.tree_.node_count

# ID of the left/right child of node i or -1 if leaf node
children_left = clf.tree_.children_left
children_right = clf.tree_.children_right

# Feature used for splitting node i
feature = clf.tree_.feature

# Threshold value at node i
threshold = clf.tree_.threshold
print('Thresholds: ', threshold)

# The summary of the training samples that reached node i for output j and class k 
# (for regression tree, class is set to 1)
values = clf.tree_.value
print('Labels:\n', values)

node_depth = np.zeros(shape=n_nodes, dtype=np.int64)
is_leaves = np.zeros(shape=n_nodes, dtype=bool)

# Start with the root node id (0) and its depth (0)
stack = [(0, 0)]  

while len(stack) > 0:
    # `pop` ensures each node is only visited once
    node_id, depth = stack.pop()
    node_depth[node_id] = depth

    # If the left and right child of a node is not the same we have a split node
    is_split_node = children_left[node_id] != children_right[node_id]
    
    # If a split node, append left and right children and depth to `stack`
    # so we can loop through them    
    if is_split_node:
        stack.append((children_left[node_id], depth + 1))
        stack.append((children_right[node_id], depth + 1))
    else:
        is_leaves[node_id] = True

print('\n'
    "The binary tree structure has {n} nodes and has "
    "the following tree structure:\n".format(n=n_nodes)
)

for i in range(n_nodes):
    if is_leaves[i]:
        print(
            "{space}node={node} is a leaf node with value={value}.".format(
                space=node_depth[i] * "\t", node=i, value=np.around(values[i], 3)
            )
        )
    else:
        print(
            "{space}node={node} is a split node with value={value}: "
            "go to node {left} if X[:, {feature}] <= {threshold} "
            "else to node {right}.".format(
                space=node_depth[i] * "\t",
                node=i,
                left=children_left[i],
                feature=feature[i],
                threshold=threshold[i],
                right=children_right[i],
                value=np.around(values[i], 3),
            )
        )
        
#%% Diagramm
 
tree.plot_tree(clf, proportion=True)
plt.show()

"""
The tree_.value array is a 3D array of shape [n_nodes, n_classes, n_outputs] 
which provides the proportion of samples reaching a node for each class and for each output. 
Each node has a value array which is the proportion of weighted samples reaching this node 
for each output and class with respect to the parent node.

One could convert this to the absolute weighted number of samples reaching a node, by multiplying 
this number by tree_.weighted_n_node_samples[node_idx] for the given node. Note sample weights are
not used in this example, so the weighted number of samples is the number of samples reaching the 
node because each sample has a weight of 1 by default.

For example, in the above tree built on the iris dataset, the root node has value = [0.33, 0.304, 0.366] 
indicating there are 33% of class 0 samples, 30.4% of class 1 samples, and 36.6% of class 2 samples at 
the root node. One can convert this to the absolute number of samples by multiplying by the number of 
samples reaching the root node, which is tree_.weighted_n_node_samples[0]. Then the root node has 
value = [37, 34, 41], indicating there are 37 samples of class 0, 34 samples of class 1, and 41 samples 
of class 2 at the root node.

Traversing the tree, the samples are split and as a result, the value array reaching each node changes. 
The left child of the root node has value = [1., 0, 0] (or value = [37, 0, 0]) because all 37 samples in 
the left child node are from class 0.

Note: In this example, n_outputs=1, but the tree classifier can also handle multi-output problems. 
The value array at each node would just be a 2D array instead.
"""

values = clf.tree_.value


# Der Gini-Index ist ein Maß für die Ungleichverteilung der Klassen in einem Entscheidungsbaum. 
# Es wird verwendet, um zu bestimmen, wie die Daten an einem bestimmten Knoten aufgeteilt werden sollen.
# gini = 1 - (0,33*0,33 + 0,304*0,304 + 0,366*0,366) = 0,665

# %% Entscheidungsweg 

# wie der Entscheidungsbaum Entscheidungen trifft und 
# welche Regeln für eine bestimmte Vorhersage angewendet werden.

# decision_path: gibt die Indikatoren für die Knoten zurück, 
# die für jede Stichprobe durchlaufen werden.
node_indicator = clf.decision_path(X_test)

# apply: gibt die ID der Blattknoten zurück, denen jede Stichprobe zugeordnet wird.
leaf_id = clf.apply(X_test)

# Die ID der zu analysierenden Stichprobe
sample_id = 0
sample = X_test[sample_id].reshape(1, -1) # Umformung des Arrays 
y_pred_sample = clf.predict(sample) 
print(f"Prediction for test sample {sample_id}: {y_pred_sample}\n")

# Die Knoten, die von dieser Stichprobe durchlaufen wurden
node_index = node_indicator.indices[
    node_indicator.indptr[sample_id] : node_indicator.indptr[sample_id + 1]
]

print("Rules used to predict sample {id}:\n".format(id=sample_id))
for node_id in node_index:
    # Überspringe den Blattknoten, da er keine Entscheidung trifft
    if leaf_id[sample_id] == node_id:
        continue

    # Bestimme, ob der Wert des Features für die Stichprobe kleiner oder größer als der Schwellenwert ist
    if X_test[sample_id, feature[node_id]] <= threshold[node_id]:
        threshold_sign = "<="
    else:
        threshold_sign = ">"

    print(
        "decision node {node} : (X_test[{sample}, {feature}] = {value}) "
        "{inequality} {threshold})".format(
            node=node_id,
            sample=sample_id,
            feature=feature[node_id],
            value=X_test[sample_id, feature[node_id]],
            inequality=threshold_sign,
            threshold=threshold[node_id],
        )
    )       

# %% Identifizierung der Knoten in einem Entscheidungsbaum, 
# die von einer Gruppe der Stichproben gemeinsam durchlaufen werden.

# Die IDs der zu analysierenden Stichproben
sample_ids = [0, 1]

sample_1 = X_test[sample_ids[0]].reshape(1, -1) # Umformung des Arrays 
y_pred_sample_1 = clf.predict(sample_1) 
print(f"Prediction for test sample {sample_ids[0]}: {y_pred_sample_1}")
sample_2 = X_test[sample_ids[1]].reshape(1, -1) # Umformung des Arrays 
y_pred_sample_2 = clf.predict(sample_2) 
print(f"Prediction for test sample {sample_ids[1]}: {y_pred_sample_2}")

# Ermitteln der Knotenindikatoren
# node_indicator.toarray(): wandelt den Entscheidungsweg-Indikator in ein Array um.
# node_indicator.toarray()[sample_ids]: wählt die Indikator-Arrays der ausgewählten Stichproben aus.
# sum(axis=0): summiert die Indikatoren über die ausgewählten Stichproben hinweg.
# == len(sample_ids): überprüft, ob die Anzahl der durchlaufenen Knoten gleich der Anzahl der Stichproben ist.
# Es bedeutet, dass diese Knoten von allen ausgewählten Stichproben gemeinsam durchlaufen werden.
common_nodes = node_indicator.toarray()[sample_ids].sum(axis=0) == len(sample_ids)

# Ermitteln der gemeinsamen Knoten-IDs:
# np.arange(n_nodes): Erstellt ein Array von Knoten-IDs.
# [common_nodes]: Filtert die Knoten-IDs basierend auf der Bedingung, 
# dass sie von allen ausgewählten Stichproben gemeinsam durchlaufen werden.
common_node_id = np.arange(n_nodes)[common_nodes]

print(
    "\nThe following samples {samples} share the node(s) {nodes} in the tree.".format(
        samples=sample_ids, nodes=common_node_id
    )
)
print("This is {prop}% of all nodes.".format(prop=100 * len(common_node_id) / n_nodes))

# %%
        
