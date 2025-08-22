With the rapid growth of technology and social media, there has been an increase in the amount of content being produced. In turn, the amount of engagement on a person’s content has increased as well. Specifically, comments are a consumer’s way to interact with the content of others. This has led to an increase in spam comments. These are used for various reasons, such as to advertise products, push agendas, or boost engagement. However, this negatively affects the experience of the user due to the lack of genuine interactions.
The dataset for this project comes from the UCI Machine Learning Repository, named YouTube Spam Collection dataset. It consists of 1,956 instances and three key features: 
-	Author (the user who posted the comment)
-	Data (when the comment was published)
-	Content (the text contained in the comment)

Each instance is labeled as either spam (1) or not spam (0). This dataset is imbalanced as the amount of not-spam comments outnumbers the amount of spam comments. This imbalance will affect the model’s performance but can be fixed by implementing techniques such as over and under-sampling to get more accurate predictions.
For classification, I will be using the Random Forest model. Naïve Bayes was also considered in this decision. However, Naïve Bayes will prioritize the content of the comment, whereas Random Forest considers all available features in its decision. For example, the author of a comment could be a deciding factor to determine if the comment is spam.
The programming language I will be using to implement this model is Python. In this program, I will use the following libraries: 
-	Pandas- Data Preprocessing
-	NumPy – Numerical Operations on Text Features
-	Matplotlib – Data Visualization
-	Random – Random Sampling in Decision Trees
-	Sklearning – Model Evaluation (not including RandomForestClassifier)


