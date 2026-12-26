"""CPU HTTP fixture for exercising the production client and process lifecycle."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from social_jev.data import InferenceBatch
from social_jev.transformers import TransformersEngine

engine = TransformersEngine(sys.argv[1])
lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/v1/models":
            self.send_error(404)
            return
        models = [{"id": name, "max_model_len": engine.max_model_len} for name in sys.argv[3:]]
        body = json.dumps({"data": models}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with lock, torch.inference_mode():
            assert engine.model is not None
            batch = InferenceBatch.from_inputs(payload["input"], engine.pad_id)
            scores = engine.model(batch.to(engine.model.device)).squeeze(-1).float().tolist()
        data = [{"index": index, "data": [score]} for index, score in enumerate(scores)]
        body = json.dumps({"data": list(reversed(data))}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2])), Handler).serve_forever()
