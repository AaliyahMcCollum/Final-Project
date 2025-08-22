
import pandas as pd
import matplotlib.pyplot as plt
from RandomForest import RandomForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.feature_extraction.text import HashingVectorizer

#env -n final-project
#conda activate final-project
#/opt/miniconda3/envs/final-project

#Helper function to count uppercase words in a string
def count_uppercase_words(text):
    return sum(1 for word in text.split() if word.isupper())

#Helper function to count # of digits in a username
def countNumbers(user):
    return sum(1 for number in user if number.isnumeric())

import re

#Helper function to count amount of links in a text
def count_links(text):
    #https:, .com, www., watch?v
    return len(re.findall(r'http[s]?://\S+|www\.\S+|\.com|\bwatch?v=\S+', text))


#load & clean dataset using pandas
dataBase = pd.read_csv('Youtube_Spam.csv')

#drop NaN values
dataBase['CLASS'] = pd.to_numeric(dataBase['CLASS'], errors='coerce')
dataBase = dataBase.dropna(subset =['CLASS'])

#convert class (y) to integer 1= spam 0= not spam
dataBase['CLASS'] = dataBase['CLASS'].astype(int)

#Drop unused columns
dataBase = dataBase.drop(columns=['DATE', 'COMMENT_ID'])


# #data visualization
# pie_chart = ['#ff9999', '#d3d3d3']

# #count of spam or not spam comments
# count_y = dataBase['CLASS'].map({1: 'Spam', 0: 'Not Spam'}).value_counts()    
# plt.pie(count_y, labels = count_y.index, colors= pie_chart, autopct='%1.1f%%', startangle=90)
# plt.title("Spam vs Non-Spam Comments")
# plt.axis('equal')
# plt.show()     

#HashingVectorizer maps the frequency of important/reoccuring words into a hashtable
#n_features = 20 means 20 words are taken and mapped as the most important
vectorizer = HashingVectorizer(n_features=20)

#.transform normalizes values of hashtable to be interpreted better by model
content = vectorizer.transform(dataBase['CONTENT'].fillna("")).toarray()

#new columns from features of existing instances
dataBase['UPPERCASE_COUNT'] = dataBase['CONTENT'].fillna("").apply(count_uppercase_words)
dataBase['LINK_COUNT'] = dataBase['CONTENT'].fillna("").apply(count_links)
dataBase['NUM_COUNT'] = dataBase['AUTHOR'].fillna("").apply(countNumbers)
newData = dataBase[['UPPERCASE_COUNT', 'LINK_COUNT', 'NUM_COUNT']].reset_index(drop=True)

# Combine features into one DataFrame representing all features used for evaluation
X = pd.concat([pd.DataFrame(content), dataBase['AUTHOR'], newData ], axis=1)

#Label
y = dataBase['CLASS']

#split data into training (80%) and test (20%) instances
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#pass to random forest model 
rf = RandomForest(numTrees=30, maxDepth=15, numFeatures=24)
rf.train(X_train, y_train)

# Predictions from test data
y_pred = rf.predict(X_test)

# Evaluate models performance using test labels compared to predicted labels

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix: ", cm)
print("Accuracy: ", accuracy_score(y_test, y_pred))
# disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Spam", "Spam"])
# disp.plot(cmap='Blues')
# plt.title("Confusion Matrix")
# plt.show()

# metrics = {
#     "Accuracy": accuracy_score(y_test, y_pred),
#     "Precision": precision_score(y_test, y_pred),
#     "Recall": recall_score(y_test, y_pred),
#     "F1 Score": f1_score(y_test, y_pred)
# }

# plt.bar(metrics.keys(), metrics.values(), color='skyblue')
# plt.ylim(0, 1)
# plt.title("Model Performance Metrics")
# plt.ylabel("Score")
# plt.show()
