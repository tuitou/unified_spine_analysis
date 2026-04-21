#!/usr/bin/env python3
"""廊坊数据：从 数据汇总.xlsx 匹配点云与不对称指数A（作Cobb代理），输出可合并的列表"""

import os
import json
import pandas as pd


def collect_ply_by_timestamp(data_dir: str) -> dict:
    mapping = {}
    for root, _, files in os.walk(data_dir):
        for f in files:
            if not f.endswith('.ply'):
                continue
            if 'Points_cloud' in f:
                ts = f.replace('Points_cloud', '').replace('.ply', '').strip()
                if ts:
                    path = os.path.join(root, f)
                    mapping[ts] = path
                    if len(ts) >= 8:
                        mapping[ts[:8]] = path
    return mapping


def load_langfang(data_root: str) -> list:
    langfang_dir = os.path.join(data_root, '廊坊筛查数据')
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


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', default='/group/public_datasets/liubohan/projects/pointdif/spine data')
    p.add_argument('--output', default=None)
    args = p.parse_args()
    data_root = os.path.abspath(args.data_root)
    out = load_langfang(data_root)
    print(f'廊坊匹配: {len(out)} 条')
    if out:
        arr = [x['cobb_angle'] for x in out]
        print(f'Cobb代理 范围: [{min(arr):.1f}, {max(arr):.1f}]')
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f'已写: {args.output}')
