from common import *
import math
side=int(sys.argv[1]);gpu=gpus[side];dr=A/str(side);os.chdir(dr)
assert os.environ['CUDA_VISIBLE_DEVICES']==str(gpu) and not (dr/'fit2').exists()
m=check()
from ultralytics import settings
settings.update(dict(weights_dir=str(clip.parent.parent),sync=False,wandb=False,mlflow=False,comet=False,clearml=False))

