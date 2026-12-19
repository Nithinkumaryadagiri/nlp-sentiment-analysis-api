from src.sentiment import NaiveBayesSentiment
m=NaiveBayesSentiment().fit()
for t in ["I love this, excellent quality and fast delivery","terrible, broken and a waste of money","the box contains a cable and a manual"]:
    print(t,"->",m.predict(t))
print("API: from src.sentiment import serve; serve(8000)  then POST /sentiment {\"text\": \"...\"}")
