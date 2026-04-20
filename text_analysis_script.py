import kagglehub
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
from textblob import TextBlob


# Download latest version
path = kagglehub.dataset_download("crowdflower/twitter-airline-sentiment")

print("Path to dataset files:", path)
# Load dataset
df = pd.read_csv("Tweets.csv")

# Clean text
df['clean_text'] = df['text'].astype(str)

# ======================
# WORD CLOUD
# ======================
text = " ".join(df['text'].astype(str))
wc = WordCloud(stopwords=set(STOPWORDS),
               background_color="white").generate(text)

plt.imshow(wc)
plt.axis("off")
plt.savefig("wordcloud.png")


# ======================
# SENTIMENT DISTRIBUTION
# ======================
df['airline_sentiment'].value_counts().plot(kind='bar')
plt.title("Sentiment Distribution")
plt.savefig("sentiment.png")

# ======================
# HEATMAP
# ======================
pivot = pd.crosstab(df['airline'], df['airline_sentiment'])

plt.figure()
sns.heatmap(pivot, annot=True, fmt='d')
plt.title("Airline vs Sentiment")
plt.savefig("heatmap.png")

# ======================
# DELAY TREND
# ======================
df['tweet_created'] = pd.to_datetime(df['tweet_created'])
df['hour'] = df['tweet_created'].dt.hour

delay_df = df[df['negativereason'].str.contains("delay", na=False)]

delay_df.groupby('hour').size().plot()
plt.title("Delay Complaints by Hour")
plt.savefig("delay_trend.png")

# ======================
# ISSUE TYPES
# ======================
df['negativereason'].value_counts().plot(kind='bar')
plt.title("Issue Types")
plt.savefig("issues.png")
