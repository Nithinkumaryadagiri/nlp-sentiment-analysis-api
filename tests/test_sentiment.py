import unittest,json,threading,urllib.request
from http.server import HTTPServer
from src.sentiment import NaiveBayesSentiment,make_handler,tokenize
class T(unittest.TestCase):
    def setUp(self): self.m=NaiveBayesSentiment().fit()
    def test_positive(self): self.assertEqual(self.m.predict("amazing excellent love it")["label"],"positive")
    def test_negative(self): self.assertEqual(self.m.predict("awful terrible broken")["label"],"negative")
    def test_tokenize(self): self.assertEqual(tokenize("Hello, World!"),["hello","world"])
    def test_api(self):
        srv=HTTPServer(("127.0.0.1",0),make_handler(self.m)); port=srv.server_address[1]
        threading.Thread(target=srv.serve_forever,daemon=True).start()
        req=urllib.request.Request(f"http://127.0.0.1:{port}/sentiment",data=json.dumps({"text":"great and wonderful"}).encode(),headers={"Content-Type":"application/json"})
        out=json.loads(urllib.request.urlopen(req).read()); srv.shutdown(); self.assertEqual(out["label"],"positive")
if __name__=="__main__": unittest.main()
