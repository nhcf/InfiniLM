#!/usr/bin/env python3
"""Observe TP2 tensor layout and first prefill; remove the hook before timed requests."""
import ctypes,hashlib,json,os,runpy,struct,sys,time
from pathlib import Path
# Reserve the exact loopback listener before model loading. This prevents a
# short-lived client socket from taking the advertised port during startup.
import socket
import uvicorn
_host=sys.argv[sys.argv.index('--host')+1]
_port=int(sys.argv[sys.argv.index('--port')+1])
_listener=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
_listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
_listener.bind((_host,_port))
def _run_on_reserved_listener(app,host,port,**kwargs):
    if host!=_host or port!=_port:
        raise RuntimeError('Server tried to use a different reserved endpoint')
    config=uvicorn.Config(app,host=host,port=port,**kwargs)
    server=uvicorn.Server(config)
    try:
        server.run(sockets=[_listener])
        if not server.started:raise RuntimeError('Reserved HTTP listener failed to start')
    finally:
        _listener.close()
uvicorn.run=_run_on_reserved_listener
import torch
from _infinilm import InferEngine
from infinilm.llm.model_runner.model_runner import ModelRunner
out=Path(os.environ['A_EVIDENCE_DIR']);out.mkdir(parents=True,exist_ok=True)
maps={line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if '/libcudart.so' in line and Path(line.split()[-1]).is_file()}
assert len(maps)==1,maps
rt=ctypes.CDLL(next(iter(maps)))
def check(x):
 if x:raise RuntimeError(f'CUDA evidence copy failed: {x}')
def page(engine,block):
 before=ctypes.c_int();check(rt.cudaGetDevice(ctypes.byref(before))); result=[]
 try:
  for rank,layers in enumerate(InferEngine.get_kv_cache(engine)):
   t=layers[0];buf=ctypes.create_string_buffer(64);check(rt.cudaSetDevice(rank));check(rt.cudaDeviceSynchronize());check(rt.cudaMemcpy(buf,ctypes.c_void_p(t.data_ptr()+int(t.strides[1])*block*2),ctypes.c_size_t(64),2));result.append(hashlib.sha256(buf.raw).hexdigest())
 finally:check(rt.cudaSetDevice(before.value))
 return result
def meta(t):return {'shape':list(t.shape),'dtype':str(t.dtype),'index':t.device.index,'numel':t.numel()}
def layout(engine):
 model=Path(sys.argv[sys.argv.index('--model') + 1]);cfg=json.loads((model/'config.json').read_text());idx=json.loads((model/'model.safetensors.index.json').read_text())['weight_map'];ref={}
 for shard in sorted(set(idx.values())):
  with (model/shard).open('rb') as f:ref.update({k:v['shape'] for k,v in json.loads(f.read(struct.unpack('<Q',f.read(8))[0])).items() if k!='__metadata__'})
 params=InferEngine.state_dict(engine);cache=InferEngine.get_kv_cache(engine);assert len(params)==len(cache)==2
 ranks=[]
 for rank,(ps,kv) in enumerate(zip(params,cache)):
  p={k:meta(v) for k,v in ps.items()};k=[meta(v) for v in kv];assert set(p)==set(ref) and len(k)==cfg['num_hidden_layers']
  for t in k:assert t['shape']==[2,128,256,cfg['num_key_value_heads']//2,cfg['head_dim']] and t['index']==rank and 'BFLOAT16' in t['dtype'].upper()
  for key,t in p.items():
   shape=ref[key].copy()
   if key.endswith(('q_proj.weight','k_proj.weight','v_proj.weight','gate_proj.weight','up_proj.weight')):shape[0]//=2
   elif key.endswith(('o_proj.weight','down_proj.weight')):shape[1]//=2
   elif key in ('lm_head.weight','model.embed_tokens.weight') and t['shape']!=shape:shape[0]//=2
   assert t['shape']==shape and t['index']==rank and 'BFLOAT16' in t['dtype'].upper(),(rank,key,t,shape)
  ranks.append({'rank':rank,'parameters':p,'kv':k,'parameter_BF16_bytes':2*sum(v['numel'] for v in p.values()),'kv_BF16_bytes':2*sum(v['numel'] for v in k)})
 (out/'native_layout.json').write_text(json.dumps({'pid':os.getpid(),'core':__import__('_infinilm').__file__,'ranks':ranks},indent=2)+'\n')
orig=ModelRunner._model_forward;first=True
def observed(self,output):
 global first
 if first and output.is_prefill and output.scheduled_requests:
  layout(self.model_engine);block=output.scheduled_requests[0].block_table[0];before=page(self.model_engine,block);result=orig(self,output);after=page(self.model_engine,block)
  (out/'rank_forward.json').write_text(json.dumps({'requests':[r.request_id for r in output.scheduled_requests],'block':block,'rank_K_before':before,'rank_K_after':after,'time_ns':time.monotonic_ns()},indent=2)+'\n');first=False;ModelRunner._model_forward=orig;return result
 return orig(self,output)
ModelRunner._model_forward=observed
sys.argv=['infinilm.server.inference_server',*sys.argv[1:]];runpy.run_module('infinilm.server.inference_server',run_name='__main__')
