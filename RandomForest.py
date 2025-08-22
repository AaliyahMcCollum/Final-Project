import random
from BinaryTree import buildTree
from collections import Counter
import numpy as np

#Machine Learning model used to classify if a comment is spam or not spam based off of the sum of predicted classifications
#of a collection of decision trees 

class RandomForest:
    #constructor 
    def __init__(self, numTrees=10, maxDepth=5, minSize=2, numFeatures=None):
        self.numTrees = numTrees            #num of decision trees used to train model
        self.maxDepth = maxDepth            #max depth level of each tree
        self.minSize = minSize              #minimum # of decision trees
        self.numFeatures = numFeatures      #num of features (X) 
        self.trees = []                     #collection of decision trees

    #Bootstrapping: Select random sub samples for each decision tree
    def bootstrapSample(self, X, y):
        numSamples = len(X)          
        indices = [random.randint(0, numSamples - 1) for _ in range(numSamples)]      
        return X.iloc[indices], y.iloc[indices]

    #use training data to randomly select features for each decision tree and trains random forest
    def train(self, X, y):
        for _ in range(self.numTrees):
            sampleX, sampleY = self.bootstrapSample(X, y)
            features = random.sample(list(X.columns), self.numFeatures or int(np.sqrt(X.shape[1])))
            tree = buildTree(sampleX, sampleY, self.maxDepth, self.minSize, featureSet=features)
            self.trees.append(tree)

    #Individual tree prediction of label
    def predictOne(self, x, tree):
        if tree.prediction is not None:
            return tree.prediction
        if x[tree.feature] <= tree.value:
            return self.predictOne(x, tree.left)
        else:
            return self.predictOne(x, tree.right)

    #gathers all predictions from decision trees and takes the most voted label
    def predict(self, X):
        predictions = []
        for _, row in X.iterrows():
            treePredictions = [self.predictOne(row, tree) for tree in self.trees]
            majority = Counter(treePredictions).most_common(1)[0][0]
            predictions.append(majority)
        return predictions