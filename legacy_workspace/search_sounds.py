#!/usr/bin/env python3
import json
import os

def load_index():
    with open('sound-index.json', 'r', encoding='utf-8') as f:
        return json.load(f)

def search(keyword):
    index = load_index()
    results = []
    keyword = keyword.lower()
    
    for sound in index['sounds']:
        if (keyword in sound['description'].lower() or 
            keyword in sound['category'].lower()):
            results.append(sound)
    
    return results

def list_categories():
    index = load_index()
    cats = {}
    for sound in index['sounds']:
        cat = sound['category']
        cats[cat] = cats.get(cat, 0) + 1
    return cats

def main():
    print("="*60)
    print("🎵 音效搜索工具")
    print("="*60)
    
    cats = list_categories()
    print(f"\n📂 分类统计:")
    for cat, count in sorted(cats.items()):
        print(f"   {cat}: {count}个")
    
    while True:
        print("\n" + "-"*60)
        print("选项:")
        print("  1. 搜索音效")
        print("  2. 查看分类")
        print("  3. 查看全部音效")
        print("  q. 退出")
        
        choice = input("\n请选择 (1/2/3/q): ").strip().lower()
        
        if choice == 'q':
            break
        elif choice == '1':
            keyword = input("请输入搜索关键词: ").strip()
            if keyword:
                results = search(keyword)
                print(f"\n找到 {len(results)} 个结果:\n")
                for i, sound in enumerate(results[:20], 1):
                    print(f"{i:2d}. ID: {sound['id']}")
                    print(f"    文件: {sound['file']}")
                    print(f"    分类: {sound['category']}")
                    print(f"    描述: {sound['description'][:80]}\n")
                if len(results) > 20:
                    print(f"...还有 {len(results)-20} 个结果")
        elif choice == '2':
            cats = list_categories()
            print(f"\n📂 分类列表:")
            for cat, count in sorted(cats.items()):
                print(f"   {cat}: {count}个")
        elif choice == '3':
            index = load_index()
            print(f"\n📜 全部 {len(index['sounds'])} 个音效 (前50):\n")
            for i, sound in enumerate(index['sounds'][:50], 1):
                print(f"{i:3d}. ID:{sound['id']} | {sound['file']}")
                print(f"      {sound['category']} | {sound['description'][:60]}")
            if len(index['sounds']) > 50:
                print(f"\n...还有 {len(index['sounds'])-50} 个音效")

if __name__ == '__main__':
    main()

