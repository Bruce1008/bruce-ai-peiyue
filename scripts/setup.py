"""第一次用，装好要用的东西：
    python3 setup.py            Python 库（约 100 MB）和常用乐器录音（约 270 MB）
    python3 setup.py --model    再加听写模型（574 MB）；有字幕 .srt 就不用
断了再跑一次，会接着下。ffmpeg、whisper-cpp 用 brew 装，这里不管。
"""
import sys, os, subprocess, hashlib, importlib.util
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import home

os.makedirs(home.DATA, exist_ok=True)
miss = [m for m in ('numpy', 'scipy', 'pyloudnorm', 'openpyxl') if importlib.util.find_spec(m) is None]
if miss:
    print('装 Python 库：' + ' '.join(miss), flush=True)
    cmd = [sys.executable, '-m', 'pip', 'install', '--quiet', '--disable-pip-version-check', '--target', home.PYLIB, *miss]
    if subprocess.run(cmd).returncode and subprocess.run(cmd + ['-i', 'https://pypi.tuna.tsinghua.edu.cn/simple']).returncode:
        raise SystemExit('Python 库没装上，看上面的报错')

here = os.path.dirname(os.path.abspath(__file__))
if subprocess.run([sys.executable, f'{here}/sampler.py']).returncode:
    sys.exit(1)

if '--model' in sys.argv:
    os.makedirs(os.path.dirname(home.MODEL), exist_ok=True)
    part, path = home.MODEL + '.part', 'ggerganov/whisper.cpp/resolve/main/' + os.path.basename(home.MODEL)
    if not (os.path.exists(home.MODEL) and os.path.getsize(home.MODEL) == home.MODEL_SIZE):
        for site in ('https://huggingface.co/', 'https://hf-mirror.com/') * 2:
            print('下载听写模型（574 MB）：' + site, flush=True)
            if subprocess.run(['curl', '-fL', '--connect-timeout', '20', '--speed-limit', '2000', '--speed-time', '40', '-C', '-', '-o', part, site + path]).returncode == 0:
                break
        else:
            raise SystemExit('听写模型没下完：再跑一次会接着下')
        h = hashlib.sha256()
        with open(part, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''):
                h.update(b)
        if h.hexdigest() != home.MODEL_SHA:
            os.remove(part)
            raise SystemExit('听写模型下坏了，已经删掉，再跑一次')
        os.rename(part, home.MODEL)
    print('听写模型就绪')
sys.exit(subprocess.run([sys.executable, f'{here}/peiyue.py', 'doctor']).returncode)
