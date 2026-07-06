#!/usr/bin/env python3
"""
AI 音效生成脚本
使用 Stable Audio 3 模型生成自定义音效
"""

import os
import torch
import torchaudio
from einops import rearrange
from stable_audio_tools import get_pretrained_model
from stable_audio_tools.inference.generation import generate_diffusion_cond
import argparse


def generate_sound(prompt, duration=5, output_file="generated_sound.wav", steps=8, cfg_scale=1.0):
    """
    使用 Stable Audio 3 生成音效
    
    Args:
        prompt: 描述音效的文本提示
        duration: 音效时长（秒）
        output_file: 输出文件路径
        steps: 扩散步数
        cfg_scale: Classifier-free guidance scale
    
    Returns:
        生成的音频文件路径
    """
    print("=" * 60)
    print("🎵 AI 音效生成")
    print("=" * 60)
    print(f"提示词: {prompt}")
    print(f"时长: {duration}秒")
    print(f"输出文件: {output_file}")
    print()

    # 确定设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    model_half = device == "cuda"
    
    # 确保输出目录存在
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # 下载并加载模型
    print("正在加载模型...")
    try:
        model, model_config = get_pretrained_model("stabilityai/stable-audio-3-small-sfx")
    except Exception as e:
        print(f"错误: 无法加载模型 - {e}")
        print("\n提示: 请确保已安装依赖:")
        print("  pip install -r requirements.txt")
        return None
    
    sample_rate = model_config["sample_rate"]
    sample_size = model_config["sample_size"]
    
    model = model.to(device)
    if model_half:
        model = model.to(torch.float16)
    
    # 设置文本和时间条件
    conditioning = [{
        "prompt": prompt,
        "seconds_total": duration
    }]
    
    # 生成音频
    print("正在生成音频...")
    output = generate_diffusion_cond(
        model,
        steps=steps,
        cfg_scale=cfg_scale,
        conditioning=conditioning,
        sample_size=sample_size,
        sampler_type="dpmpp-3m-sde",
        device=device
    )
    
    # 重新排列音频批次为单个序列
    output = rearrange(output, "b d n -> d (b n)")
    
    # 峰值归一化、裁剪、转换为int16并保存到文件
    output = output.to(torch.float32).div(torch.max(torch.abs(output))).clamp(-1, 1).mul(32767).to(torch.int16).cpu()
    torchaudio.save(output_file, output, sample_rate)
    
    print(f"\n✅ 成功! 音效已保存到: {output_file}")
    print(f"   采样率: {sample_rate} Hz")
    print(f"   文件大小: {os.path.getsize(output_file) / 1024:.1f} KB")
    
    return output_file


def generate_and_add_to_library(prompt, duration=5, category="AI生成", filename=None):
    """
    生成音效并添加到音效库
    
    Args:
        prompt: 描述音效的文本提示
        duration: 音效时长（秒）
        category: 分类名称
        filename: 文件名（可选）
    
    Returns:
        生成的音效信息字典
    """
    if filename is None:
        # 从提示词生成文件名
        filename = prompt.replace(" ", "_").replace("/", "_").replace("\\", "_")[:50]
        if not filename.endswith(".wav"):
            filename += ".wav"
    
    # 生成音效
    output_dir = f"sound-library/{category}"
    output_file = f"{output_dir}/{filename}"
    
    result = generate_sound(prompt, duration, output_file)
    
    if result:
        sound_info = {
            "name": prompt,
            "file": f"{category}/{filename}",
            "duration": duration,
            "category": category,
            "source": "AI生成 (Stable Audio 3)"
        }
        return sound_info
    return None


def main():
    parser = argparse.ArgumentParser(description="使用 Stable Audio 3 生成 AI 音效")
    parser.add_argument("prompt", nargs="?", help="音效描述提示词")
    parser.add_argument("--duration", "-d", type=float, default=5, help="音效时长（秒）")
    parser.add_argument("--output", "-o", default="generated_sound.wav", help="输出文件路径")
    parser.add_argument("--steps", "-s", type=int, default=8, help="扩散步数")
    parser.add_argument("--cfg", "-c", type=float, default=1.0, help="CFG scale")
    parser.add_argument("--add-to-library", "-l", action="store_true", help="添加到音效库")
    parser.add_argument("--category", default="AI生成", help="音效库分类")
    
    args = parser.parse_args()
    
    if args.prompt is None:
        # 交互式模式
        print("🎵 AI 音效生成器")
        print("=" * 60)
        print()
        args.prompt = input("请输入音效描述（例如：数字翻动声、按钮点击声）: ").strip()
        if not args.prompt:
            print("错误: 请提供音效描述！")
            return
        
        duration_str = input(f"请输入音效时长（秒，默认{args.duration}）: ").strip()
        if duration_str:
            args.duration = float(duration_str)
        
        add_lib = input("添加到音效库？(y/n, 默认n): ").strip().lower()
        args.add_to_library = add_lib in ["y", "yes", "是"]
        
        if args.add_to_library:
            args.category = input(f"分类名称（默认{args.category}）: ").strip() or args.category
            filename = input("文件名（留空自动生成）: ").strip()
            if filename:
                args.output = filename
    
    if args.add_to_library:
        # 添加到音效库
        result = generate_and_add_to_library(
            args.prompt, 
            args.duration, 
            args.category,
            None if args.output == "generated_sound.wav" else os.path.basename(args.output)
        )
        if result:
            print()
            print("📋 音效信息:")
            print(f"  名称: {result['name']}")
            print(f"  文件: {result['file']}")
            print(f"  分类: {result['category']}")
            print(f"  来源: {result['source']}")
            print()
            print("提示: 你可以在 config.json 中使用这个音效！")
    else:
        # 普通生成
        generate_sound(
            args.prompt,
            args.duration,
            args.output,
            args.steps,
            args.cfg
        )


if __name__ == "__main__":
    main()
