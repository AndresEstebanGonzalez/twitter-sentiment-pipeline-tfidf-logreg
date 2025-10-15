#Import Pandas
import pandas as pd
#Import Split
from sklearn.model_selection import train_test_split
#Import Model
from sklearn.linear_model import LogisticRegression
#Import Pipeline
from sklearn.pipeline import Pipeline
#Import Metrics
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
#Import Preprocessing
from sklearn.preprocessing import FunctionTransformer
#Import Vectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

#Import data
DATA_PATH = "data/training.1600000.processed.noemoticon.csv"
df = pd.read_csv(DATA_PATH, encoding="latin-1", header=None)
#Keep only positive & negative samples
df = df[[0,5]]
df.columns = ["polarity", "text"]
df = df[df.polarity != 2]
df["polarity"] = df["polarity"].map({0:0, 4:1})

#Split data
X_train, X_test, y_train, y_test = train_test_split(df["text"], df["polarity"], test_size=0.2, random_state=1, stratify=df["polarity"])
#Clean text batch function
def clean_text_batch(texts):
    return [str(t).lower().strip() for t in texts]
#Pipeline
pipeline = Pipeline(steps=[
    ("cleaner", FunctionTransformer(clean_text_batch, validate=False)),
    ("vectorizer", TfidfVectorizer(max_features=5000, ngram_range=(1,2), lowercase=False)),
    ("model", LogisticRegression(max_iter=100, random_state=1, solver="liblinear"))
])

pipeline.fit(X_train, y_train)
pipeline_prediction = pipeline.predict(X_test)
print("Pipeline Accuracy:", accuracy_score(y_test, pipeline_prediction))
print(classification_report(y_test, pipeline_prediction))
print(confusion_matrix(y_test, pipeline_prediction))