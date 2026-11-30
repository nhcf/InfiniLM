"""Keep the actual frozen gateway's contract receipts in memory until shutdown."""
import contextvars
import json
import os
from pathlib import Path
import time
from infinilm.server import bounded_hash_gateway as gateway

request_id=contextvars.ContextVar("client_execution_id",default=None)
receipts=[]
original_contract=gateway.Gateway.contract
original_app=gateway.create_app

async def observed_contract(self,worker,body):
    started=time.monotonic_ns()
    try:
        r=await original_contract(self,worker,body)
    except BaseException as exc:
        receipts.append({"request_id":request_id.get(),"worker":worker,"started_ns":started,
                         "ended_ns":time.monotonic_ns(),"error":type(exc).__name__})
        raise
    receipt={k:r[k] for k in ("backend_instance_id","token_digest","prefix_digest","prompt_tokens","output_tokens",
                               "shared_tokens","kv_tokens","page_size","max_inflight","cache_policy","epoch")}
    receipt.update(request_id=request_id.get(),worker=worker,started_ns=started,ended_ns=time.monotonic_ns(),
                   build_identity_sha256=r["identity"]["build_identity_sha256"])
    receipts.append(receipt)
    return r

def observed_app(config):
    app=original_app(config)
    async def traced(scope,receive,send):
        if scope["type"]=="lifespan":
            try:
                return await app(scope,receive,send)
            finally:
                persist()
        if scope["type"]!="http" or scope.get("path")!="/v1/chat/completions":
            return await app(scope,receive,send)
        value=dict(scope.get("headers",())).get(b"x-request-id",b"").decode()
        token=request_id.set(value)
        try:
            return await app(scope,receive,send)
        finally:
            request_id.reset(token)
    return traced

def persist():
    path=Path(os.environ["TP2_CONTRACT_LOG"])
    path.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in receipts))

if __name__=="__main__":
    gateway.Gateway.contract=observed_contract
    gateway.create_app=observed_app
    try:
        gateway.main()
    finally:
        persist()
