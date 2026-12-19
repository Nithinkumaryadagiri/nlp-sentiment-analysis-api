"""Sentiment analysis: Naive Bayes from scratch + JSON HTTP API."""
import math,re,collections,json
from http.server import BaseHTTPRequestHandler,HTTPServer
TRAIN=[("I love this product it is amazing and excellent","positive"),("great service very happy and satisfied","positive"),("fantastic quality best purchase ever","positive"),("wonderful experience highly recommend","positive"),("superb fast delivery and friendly support","positive"),("this is terrible awful and disappointing","negative"),("worst product broken and useless","negative"),("horrible service rude and slow","negative"),("very bad quality waste of money","negative"),("hate it poor performance and frustrating","negative"),("the package arrived on tuesday in a box","neutral"),("it has three buttons and a screen","neutral"),("the meeting is scheduled at noon tomorrow","neutral"),("this item is available in blue and black","neutral")]
def tokenize(text): return re.findall(r"[a-z]+",text.lower())
class NaiveBayesSentiment:
    def fit(self,data=TRAIN):
        self.classes=sorted({label for _,label in data}); self.counts={c:collections.Counter() for c in self.classes}; self.totals={c:0 for c in self.classes}; self.docs=collections.Counter(); vocab=set()
        for text,label in data:
            self.docs[label]+=1
            for tok in tokenize(text): self.counts[label][tok]+=1; self.totals[label]+=1; vocab.add(tok)
        self.vocab=vocab; self.n=sum(self.docs.values()); return self
    def predict(self,text):
        toks=tokenize(text); scores={}
        for c in self.classes:
            s=math.log(self.docs[c]/self.n)
            for tok in toks: s+=math.log((self.counts[c][tok]+1)/(self.totals[c]+len(self.vocab)))
            scores[c]=s
        best=max(scores,key=scores.get); mx=max(scores.values()); exps={c:math.exp(s-mx) for c,s in scores.items()}; tot=sum(exps.values())
        return {"label":best,"confidence":round(exps[best]/tot,4),"scores":{c:round(v/tot,4) for c,v in exps.items()}}
def make_handler(model):
    class H(BaseHTTPRequestHandler):
        def _send(self,obj,code=200):
            body=json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_GET(self): self._send({"status":"ok"}) if self.path=="/health" else self._send({"error":"not found"},404)
        def do_POST(self):
            if self.path!="/sentiment": return self._send({"error":"not found"},404)
            length=int(self.headers.get("Content-Length",0)); data=json.loads(self.rfile.read(length) or b"{}")
            if "text" not in data: return self._send({"error":"text required"},400)
            self._send(model.predict(data["text"]))
        def log_message(self,*a): pass
    return H
def serve(port=8000):
    HTTPServer(("127.0.0.1",port),make_handler(NaiveBayesSentiment().fit())).serve_forever()
