#!/usr/bin/env python3
"""
将根目录下所有最深层的文件移动到根目录，并删除搬移后留下的空文件夹。
用法: python flatten.py <根目录路径>
"""

import os
import sys
import shutil
from pathlib import Path

def collect_deepest_files(root: Path):
    """递归收集所有“最深”文件（所在目录不再含子目录的文件）。"""
    deepest = []
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        if not dirnames:                       # 当前目录已无子目录
            deepest.extend(Path(dirpath) / f for f in filenames)
    return deepest

def unique_name(target: Path):
    """如果 target 已存在，返回一个不会冲突的新 Path。"""
    if not target.exists():
        return target
    stem, suffix = target.stem, target.suffix
    counter = 1
    while True:
        new_name = target.with_name(f"({counter}){stem}{suffix}")
        if not new_name.exists():
            return new_name
        counter += 1

def remove_empty_dirs(root: Path):
    """自底向上递归删除空目录。"""
    for dirpath, dirnames, _ in os.walk(root, topdown=False):
        dir_ = Path(dirpath)
        # 跳过根目录本身
        if dir_ == root:
            continue
        try:
            dir_.rmdir()          # 仅当目录为空时才会删除
        except OSError:
            pass                    # 非空或权限不足时忽略

def flatten(root: Path):
    root = root.resolve()

    # 1. 移动最深文件
    for file_path in collect_deepest_files(root):
        if file_path.parent == root:
            continue
        dest = unique_name(root / file_path.name)
        shutil.move(str(file_path), str(dest))
        print(f"MOVED: {file_path.relative_to(root)}  ->  {dest.name}")

    # 2. 清理空文件夹
    remove_empty_dirs(root)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("用法: python flatten.py <根目录路径>")
        sys.exit(1)
    flatten(Path(sys.argv[1]))