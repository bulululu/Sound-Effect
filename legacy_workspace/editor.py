import subprocess
import json
import os


def load_index():
    with open('sound-index.json', 'r', encoding='utf-8') as f:
        return json.load(f)


def convert_to_wav(mp3_path, wav_path):
    cmd = [
        'ffmpeg', '-y', '-i', mp3_path,
        '-ar', '44100', '-ac', '2', wav_path
    ]
    result = subprocess.run(cmd, capture_output=True)
    return result.returncode == 0


def add_sound_effects():
    with open('config.json', 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    input_video = config['input_video']
    output_video = config['output_video']
    sound_effects = config['sound_effects']
    
    index = load_index()
    sound_map = {s['file']: s for s in index['sounds']}
    
    # 确保sounds目录存在
    os.makedirs('sounds', exist_ok=True)
    
    inputs = ['ffmpeg', '-y', '-i', input_video]
    temp_wavs = []
    
    filter_parts = []
    
    for i, effect in enumerate(sound_effects):
        sound_file = effect['file']
        
        # 查找音效文件
        mp3_path = None
        
        # 1. 先尝试 sound-library/分类/文件名
        if sound_file in sound_map:
            category = sound_map[sound_file]['category']
            cat_path = f'sound-library/{category}/{sound_file}'
            if os.path.exists(cat_path):
                mp3_path = cat_path
        
        # 2. 如果找不到，尝试 sound-library/文件名
        if not mp3_path or not os.path.exists(mp3_path):
            direct_path = f'sound-library/{sound_file}'
            if os.path.exists(direct_path):
                mp3_path = direct_path
        
        # 3. 如果已经是完整路径
        if not mp3_path or not os.path.exists(mp3_path):
            if os.path.exists(sound_file):
                mp3_path = sound_file
        
        # 处理音效
        if mp3_path and os.path.exists(mp3_path):
            wav_path = f'sounds/temp_{i}.wav'
            if convert_to_wav(mp3_path, wav_path):
                temp_wavs.append(wav_path)
                use_file = wav_path
            else:
                use_file = mp3_path
        else:
            use_file = sound_file
        
        inputs.extend(['-i', use_file])
        time_ms = int(effect['time'] * 1000)
        filter_parts.append(f'[{i+1}:a]adelay={time_ms}|{time_ms}[a{i+1}]')
    
    filter_complex = ';'.join(filter_parts)
    mix_inputs = ''.join([f'[a{i+1}]' for i in range(len(sound_effects))])
    filter_complex += f';{mix_inputs}[0:a]amix=inputs={len(sound_effects)+1}:dropout_transition=2[aout]'
    
    cmd = inputs + [
        '-filter_complex', filter_complex,
        '-map', '0:v', '-map', '[aout]',
        '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
        output_video
    ]
    
    print('正在添加音效到视频...')
    print('配置的音效：')
    for effect in sound_effects:
        print(f'  - {effect["name"]} at {effect["time"]}s')
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    # 清理临时文件
    for wav in temp_wavs:
        try:
            os.remove(wav)
        except:
            pass
    
    if result.returncode == 0:
        print(f'\n成功！输出视频：{output_video}')
    else:
        print('\n错误：')
        print(result.stderr)


if __name__ == '__main__':
    add_sound_effects()
