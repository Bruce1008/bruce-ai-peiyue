"""skill 在哪、数据（乐器录音、听写模型、Python 库）放哪。数据默认放 skill 里的 data/，
想放别处：设环境变量 PEIYUE_DATA，或在 skill 文件夹里建 data_path.txt，写一行路径。"""
import os, sys
sys.dont_write_bytecode = True
SKILL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _data():
    f = f'{SKILL}/data_path.txt'
    p = os.environ.get('PEIYUE_DATA') or (open(f, encoding='utf-8').read().strip() if os.path.exists(f) else '')
    return os.path.expanduser(p) if p else f'{SKILL}/data'


DATA = _data()
PYLIB = f'{DATA}/pylib-{sys.version_info[0]}.{sys.version_info[1]}'
if os.path.isdir(PYLIB):
    sys.path.insert(1, PYLIB)
MODEL = f'{DATA}/models/ggml-large-v3-turbo-q5_0.bin'
MODEL_SIZE, MODEL_SHA = 574041195, '394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2'
