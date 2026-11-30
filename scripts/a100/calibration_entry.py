import os,runpy,sys
from pathlib import Path
import torch, _infinilm
from calibration_server import install
install(Path(os.environ['TP2_CALIBRATION_LOG']))
sys.argv=['infinilm.server.inference_server',*sys.argv[1:]]
runpy.run_module('infinilm.server.inference_server',run_name='__main__')
