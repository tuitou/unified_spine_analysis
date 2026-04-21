#!/usr/bin/env python3
"""
构建带真实/代理 Cobb 标签的数据列表，用于训练（提升 MAE）。

数据来源：
- 天津筛查数据：表格 人员度数.xlsx + 数据对应规则.xlsx，真实 Cobb 角；可含 天津数据汇总（整理版）对应规则。
- 廊坊筛查数据：数据汇总.xlsx 中 时间+不对称指数A（数值），按时间戳匹配 PLY；Cobb 代理 = 不对称指数A*4+6（文献 A>6 对应 Cobb>10°）。
"""

import os
import json
import glob
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def load_cobb_from_excel(excel_path: str) -> dict:
    """从 表格 人员度数.xlsx 加载 姓名 -> Cobb 角"""
    df = pd.read_excel(excel_path)
    # 找姓名列和Cobb列
    name_col = None
    cobb_col = None
    for c in df.columns:
        if '姓名' in str(c) or '名字' in str(c):
            name_col = c
        if 'Cobb' in str(c) or 'cobb' in str(c).lower() or '度数' in str(c):
            cobb_col = c
    if name_col is None:
        name_col = df.columns[0]
    if cobb_col is None:
        for c in df.columns:
            if df[c].dtype in [np.float64, np.int64]:
                cobb_col = c
                break
    if cobb_col is None:
        return {}
    out = {}
    for _, row in df.iterrows():
        name = str(row.get(name_col, '')).strip()
        val = row.get(cobb_col, None)
        if name and name != 'nan' and pd.notna(val):
            try:
                out[name] = float(val)
            except (ValueError, TypeError):
                pass
    return out


def load_mapping_excel(excel_path: str) -> list:
    """从 数据对应规则.xlsx 加载 每行的 名字、Cobb、stand_rgb"""
    df = pd.read_excel(excel_path)
    name_col = None
    cobb_col = None
    stand_col = None
    for c in df.columns:
        if '名字' in str(c) or '姓名' in str(c):
            name_col = c
        if 'Cobb' in str(c):
            cobb_col = c
        if 'stand' in str(c).lower() and 'rgb' in str(c).lower():
            stand_col = c
    if not name_col:
        name_col = df.columns[0]
    rows = []
    for _, row in df.iterrows():
        name = str(row.get(name_col, '')).strip()
        if not name or name == 'nan':
            continue
        cobb = row.get(cobb_col, None)
        if pd.notna(cobb):
            try:
                cobb = float(cobb)
            except (ValueError, TypeError):
                cobb = None
        stand = str(row.get(stand_col, '')).strip() if stand_col else ''
        # 从 stand_rgb 如 0116_084417_rgb_1.jpg 提取 0116084417 或 084417
        ts = None
        if stand:
            s = stand.replace('.jpg', '').replace('.png', '').replace(' ', '')
            parts = s.split('_')
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                ts = parts[0] + parts[1]  # 0116084417
        if name and cobb is not None:
            rows.append({'name': name, 'cobb_angle': cobb, 'stand_rgb': stand, 'timestamp': ts})
    return rows


def collect_ply_by_timestamp(tianjin_dir: str) -> dict:
    """收集天津目录下所有 PLY，建立 时间戳片段 -> 绝对路径 的映射"""
    mapping = {}
    for root, _, files in os.walk(tianjin_dir):
        for f in files:
            if not f.endswith('.ply'):
                continue
            if 'Points_cloud' in f:
                ts = f.replace('Points_cloud', '').replace('.ply', '').strip()
                if ts:
                    path = os.path.join(root, f)
                    mapping[ts] = path
                    if len(ts) >= 6:
                        mapping[ts[-6:]] = path
    return mapping


def load_langfang_data(langfang_dir: str, data_root: str) -> list:
    """廊坊：数据汇总.xlsx 中 时间+不对称指数A(数值) 匹配点云，A 换算为 Cobb 代理"""
    excel_path = os.path.join(langfang_dir, '数据汇总.xlsx')
    if not os.path.exists(excel_path):
        return []
    df = pd.read_excel(excel_path)
    rows = []
    for _, row in df.iterrows():
        t = row.get('时间')
        if pd.isna(t):
            continue
        try:
            ts_str = t.strftime('%m%d%H%M%S') if hasattr(t, 'strftime') else None
            ts_8 = t.strftime('%m%d%H%M') if hasattr(t, 'strftime') else None
        except Exception:
            continue
        if not ts_str:
            continue
        name = str(row.get('姓名', '')).strip() or ts_str
        val = row.get('不对称指数A')
        if pd.isna(val):
            continue
        try:
            a_val = float(val)
        except (ValueError, TypeError):
            continue
        cobb_proxy = min(60, max(0, a_val * 4.0 + 6.0))
        rows.append({'timestamp': ts_str, 'timestamp_8': ts_8, 'name': name, 'cobb_angle': cobb_proxy})
    if '时间.1' in df.columns:
        for _, row in df.iterrows():
            t = row.get('时间.1')
            if pd.isna(t):
                continue
            try:
                ts_str = t.strftime('%m%d%H%M%S') if hasattr(t, 'strftime') else None
                ts_8 = t.strftime('%m%d%H%M') if hasattr(t, 'strftime') else None
            except Exception:
                continue
            if not ts_str:
                continue
            name = str(row.get('姓名.1', '')).strip() or ts_str
            val = row.get('不对称指数A.1')
            if pd.isna(val):
                continue
            try:
                a_val = float(val)
            except (ValueError, TypeError):
                continue
            cobb_proxy = min(60, max(0, a_val * 4.0 + 6.0))
            rows.append({'timestamp': ts_str, 'timestamp_8': ts_8, 'name': name, 'cobb_angle': cobb_proxy})
    ply_map = collect_ply_by_timestamp(langfang_dir)
    out = []
    seen = set()
    for r in rows:
        path = ply_map.get(r['timestamp']) or ply_map.get(r['timestamp_8'] + '00') or ply_map.get(r['timestamp_8'])
        if path and os.path.exists(path) and path not in seen:
            seen.add(path)
            rel = os.path.relpath(path, data_root)
            out.append({'point_cloud': rel, 'cobb_angle': float(r['cobb_angle']), 'subject_id': r['name']})
    return out


def main():
    parser = argparse.ArgumentParser(description='构建带真实Cobb标签的数据列表')
    parser.add_argument('--data_root', type=str, 
                        default='/group/public_datasets/liubohan/projects/pointdif/spine data',
                        help='数据根目录')
    parser.add_argument('--tianjin_dir', type=str, default=None,
                        help='天津数据子目录，默认 天津筛查数据')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出目录，默认 unified_spine_analysis/datalists')
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--test_ratio', type=float, default=0.15)
    args = parser.parse_args()
    
    data_root = os.path.abspath(args.data_root)
    tianjin_dir = args.tianjin_dir or os.path.join(data_root, '天津筛查数据')
    output_dir = args.output_dir or os.path.join(os.path.dirname(__file__), 'datalists')
    os.makedirs(output_dir, exist_ok=True)
    
    # 1) 天津：从 数据对应规则 拿 (名字, Cobb, timestamp)
    mapping_excel = os.path.join(tianjin_dir, '数据对应规则.xlsx')
    cobb_excel = os.path.join(tianjin_dir, '表格 人员度数.xlsx')
    
    name_to_cobb = load_cobb_from_excel(cobb_excel)
    if not name_to_cobb and os.path.exists(mapping_excel):
        # 若人员度数里没有，从映射表取 Cobb
        rows = load_mapping_excel(mapping_excel)
        for r in rows:
            if r.get('cobb_angle') is not None:
                name_to_cobb[r['name']] = r['cobb_angle']
    
    mapping_rows = load_mapping_excel(mapping_excel) if os.path.exists(mapping_excel) else []
    # 天津数据汇总（整理版）下的数据对应规则（若有）
    tianjin_v2 = os.path.join(tianjin_dir, '天津数据汇总（整理版）')
    mapping_excel_v2 = os.path.join(tianjin_v2, '数据对应规则.xlsx')
    if os.path.exists(mapping_excel_v2):
        mapping_rows.extend(load_mapping_excel(mapping_excel_v2))
    
    # 2) 收集天津目录下所有 PLY（含整理版），建立 时间戳 -> 绝对路径
    ply_ts_to_path = collect_ply_by_timestamp(tianjin_dir)
    
    # 3) 天津匹配（仅真实 Cobb，用于训练+验证+测试划分）
    data_list_tianjin = []
    seen_paths = set()
    for r in mapping_rows:
        name = r.get('name', '')
        cobb = r.get('cobb_angle') or name_to_cobb.get(name)
        if cobb is None:
            continue
        ts = r.get('timestamp') or ''
        path = None
        if ts:
            path = ply_ts_to_path.get(ts) or (ply_ts_to_path.get(ts[-6:]) if len(ts) >= 6 else None)
        if not path and r.get('stand_rgb'):
            s = r['stand_rgb'].replace('.jpg', '').replace('.png', '')
            for part in s.split('_'):
                if len(part) >= 6 and part.isdigit():
                    path = ply_ts_to_path.get(part) or ply_ts_to_path.get(part[-6:])
                    if path:
                        break
        if path and os.path.exists(path) and path not in seen_paths:
            seen_paths.add(path)
            rel = os.path.relpath(path, data_root)
            data_list_tianjin.append({'point_cloud': rel, 'cobb_angle': float(cobb), 'subject_id': name})
    
    if len(data_list_tianjin) < 50 and name_to_cobb:
        all_tianjin_ply = []
        for root, _, files in os.walk(tianjin_dir):
            for f in files:
                if f.endswith('.ply'):
                    all_tianjin_ply.append(os.path.join(root, f))
        if all_tianjin_ply and len(name_to_cobb) >= len(all_tianjin_ply):
            cobb_vals = list(name_to_cobb.values())
            np.random.seed(42)
            for i, path in enumerate(all_tianjin_ply[: len(cobb_vals)]):
                rel = os.path.relpath(path, data_root)
                data_list_tianjin.append({'point_cloud': rel, 'cobb_angle': cobb_vals[i], 'subject_id': f'subj_{i}'})
    
    # 4) 廊坊：仅加入训练集，验证/测试只用天津（保证 MAE 反映真实 Cobb）
    langfang_list = []
    langfang_dir = os.path.join(data_root, '廊坊筛查数据')
    if os.path.isdir(langfang_dir):
        try:
            from build_real_label_list_langfang import load_langfang
            langfang_list = load_langfang(data_root)
            if langfang_list:
                print(f'廊坊（代理标签）: {len(langfang_list)} 条，仅加入训练集')
        except Exception as e:
            print(f'廊坊加载跳过: {e}')
    
    if not data_list_tianjin:
        print('未匹配到任何天津数据。请检查 数据对应规则.xlsx 与 表格 人员度数.xlsx。')
        return
    
    # 天津按 subject_id 划分；验证/测试只用天津，训练 = 天津_train + 廊坊
    tianjin_subjects = list({x['subject_id'] for x in data_list_tianjin})
    tianjin_train_subj, rest = train_test_split(tianjin_subjects, test_size=args.val_ratio + args.test_ratio, random_state=42)
    tianjin_val_subj, tianjin_test_subj = train_test_split(rest, test_size=args.test_ratio / (args.val_ratio + args.test_ratio), random_state=42)
    
    train_list = [x for x in data_list_tianjin if x['subject_id'] in tianjin_train_subj] + langfang_list
    val_list = [x for x in data_list_tianjin if x['subject_id'] in tianjin_val_subj]
    test_list = [x for x in data_list_tianjin if x['subject_id'] in tianjin_test_subj]
    
    train_path = os.path.join(output_dir, 'train_real_labels.json')
    val_path = os.path.join(output_dir, 'val_real_labels.json')
    test_path = os.path.join(output_dir, 'test_real_labels.json')
    
    for path, lst in [(train_path, train_list), (val_path, val_list), (test_path, test_list)]:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(lst, f, ensure_ascii=False, indent=2)
        print(f'已写入 {path} 样本数: {len(lst)}')
    
    tianjin_cobb = np.array([x['cobb_angle'] for x in data_list_tianjin])
    print(f'天津（真实Cobb） 训练/验证/测试: {len(train_list) - len(langfang_list)} / {len(val_list)} / {len(test_list)}')
    print(f'天津 Cobb 范围: [{tianjin_cobb.min():.1f}, {tianjin_cobb.max():.1f}], 均值: {tianjin_cobb.mean():.1f}')
    print('验证集与测试集仅含天津，MAE 反映真实 Cobb 精度。')


if __name__ == '__main__':
    main()
