import subprocess
import json
import os

def load_config():
    with open('config.json', 'r', encoding='utf-8') as f:
        return json.load(f)

def extract_clips():
    config = load_config()
    input_video = config['input_video']
    sound_effects = config['sound_effects']
    
    clip_duration = 3.0  # 每个片段3秒
    
    for i, effect in enumerate(sound_effects):
        start_time = effect['time'] - clip_duration / 2
        if start_time < 0:
            start_time = 0
        
        output_file = f'videos/clip_{i+1}_{effect["name"]}.mp4'
        
        cmd = [
            'ffmpeg',
            '-y',
            '-ss', str(start_time),
            '-i', input_video,
            '-t', str(clip_duration),
            '-c:v', 'copy',
            '-c:a', 'copy',
            output_file
        ]
        
        print(f'正在剪取片段 {i+1}: {effect["name"]} (从 {start_time}s 开始)')
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f'  成功保存到: {output_file}')
        else:
            print(f'  错误:')
            print(result.stderr)
    
    print('\n所有片段剪取完成！')

if __name__ == '__main__':
    os.makedirs('videos', exist_ok=True)
    extract_clips()
