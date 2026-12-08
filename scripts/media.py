"""读音视频文件"""
import json, subprocess, functools
import numpy as np


@functools.lru_cache(None)
def probe(path):
    """-> (有没有画面, 总时长)。封面图不算画面"""
    r = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type:stream_disposition=attached_pic:format=duration', '-of', 'json', path],
                                  capture_output=True, check=True).stdout)
    return any(s['codec_type'] == 'video' and not s.get('disposition', {}).get('attached_pic') for s in r['streams']), float(r['format']['duration'])


def decode(path, sr, ch, t0=0, t1=None, af=None):
    """-> (n, ch) float64。纯音频文件不能在 -i 前面跳转：m4a 会少掉开头 21 毫秒，口型就对不上了"""
    ss = ['-ss', str(t0)] if t0 else []
    video = probe(path)[0]
    cmd = ['ffmpeg', '-v', 'error', *(ss if video else []), '-i', path, *([] if video else ss), *(['-t', str(t1 - t0)] if t1 else []), '-vn', '-ac', str(ch), '-ar', str(sr),
           *(['-af', af] if af else []), '-f', 'f32le', '-']
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).astype(np.float64).reshape(-1, ch)
