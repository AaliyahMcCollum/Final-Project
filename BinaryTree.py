#builds individual decision trees
#determines best places to split each node using Gini Impurity

from collections import Counter

#measures the best place to split decision tree 
def giniImpurity(y):
    count = Counter(y) #counts # of possible labels
    impurity = 1       #Impurest index
    for label in count:     
        pHatLabel = count[label] / len(y)   #probability = # of given label divided by all of instances
        impurity -= pHatLabel ** 2          #gini index = 1 - sum(pHat)^2
    return impurity

#splits data into left and right values given a treshold for decision tree nodes
def splitData(X, y, feature, value):
    leftIndex = X[feature] <= value         
    rightIndex = X[feature] > value
    return X[leftIndex], y[leftIndex], X[rightIndex], y[rightIndex]   

#uses Gini index to determine the best threshold to split decision tree nodes
def bestSplit (X, y, features):
    bestGain = 0                            #keeps track of best split
    bestFeature, bestValue = None, None     #feature to use for current split & value for threshold
    currImpurity = giniImpurity(y)          #holds gini impurity of current evaluated split

    #for all possible features of node, determine all possible split thresholds and their respective gain and 
    #return the best gain feature/ feature with least uncertainty for current node
    for feature in features:    
        values = X[feature].unique()
        for val in values:
            leftX, leftY, rightX, rightY = splitData(X, y, feature, val)
            if len(leftY) == 0 or len(rightY) == 0:
                continue
            p = float(len(leftY)) / len(y)
            gain = currImpurity - p * giniImpurity(leftY) - (1 - p) * giniImpurity(rightY)
            if gain > bestGain:
                bestGain, bestFeature, bestValue = gain, feature, val

    return bestFeature, bestValue

#Individual node of decision tree 
class BinaryTreeNode:
    def __init__ (self, feature=None, value=None,left=None, right=None, prediction=None):
        self.feature = feature          #X Col
        self.value = value              #X value
        self.left = left                #left node
        self.right = right              #right node
        self.prediction = prediction    #p hat (predicted y)

#Collection of decision nodes into decision tree
def buildTree(X, y, maxDepth, size, depth = 0, featureSet = None):
    #base case
    if len(set(y)) == 1 or depth >= maxDepth or len(X) <= size:
        prediction = Counter(y).most_common(1)[0][0]
        return BinaryTreeNode(prediction=prediction)
    
    #All X columns/ features
    features = featureSet if featureSet else X.columns

    #determine best split for nodes
    best_feat, best_val = bestSplit(X, y, features)
    
    #If there is no good split return most common label
    if best_feat is None:
        prediction = Counter(y).most_common(1)[0][0]
        return BinaryTreeNode(prediction=prediction)

    #Split tree nodes at best split threshold and build tree
    left_X, left_y, right_X, right_y = splitData(X, y, best_feat, best_val)
    left_branch = buildTree(left_X, left_y, maxDepth, size, depth + 1, featureSet)
    right_branch = buildTree(right_X, right_y, maxDepth, size, depth + 1, featureSet)
    
    return BinaryTreeNode(feature=best_feat, value=best_val, left=left_branch, right=right_branch)