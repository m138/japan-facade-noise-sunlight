# -*- coding: utf-8 -*-
# Run the analyses for the seven cities in one pass and collect the aggregate output.
"""本研究 第17版：7都市で解析をまとめて実行し、返送する結果を results7 フォルダに集めます。
使い方（kit で）: python src/29_run7.py --res   … 第17版で追加した空間解像度の比較（31_resolution.py）だけを7都市で実行
  python src/29_run7.py
  既定：7都市すべてで 30_core7.py、東京・大阪以外の5都市で 20_joint・22_range・24_duration_sens・25_attenuation・28_openness。
  python src/29_run7.py --all   … 東京・大阪でも6つすべてを実行し直す
  python src/29_run7.py --core  … 30_core7.py だけ（7都市）
作業フォルダ（work_tokyo など）がない都市は飛ばして、その旨を表示します。途中で止まっても、もう一度実行すれば終わった分は飛ばします。
フォルダ：sunJ（7都市の *_sunJ.parquet）、plateauH（7都市の *_bldgH.parquet）、openH（*_openH.parquet）、facadeqc（*_facadeqc.parquet）。"""
import sys, os, subprocess, time, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
CITIES = [('tokyo', 'work_tokyo', '東京', 'muni'), ('osaka', 'work_osaka', '大阪', 'muni'), ('sapporo', 'work_sapporo', '札幌', 'mesh250'), ('sendai', 'work_sendai', '仙台', 'mesh250'),
          ('nagoya', 'work_nagoya', '名古屋', 'mesh250'), ('hiroshima', 'work_hiroshima', '広島', 'mesh250'), ('fukuoka', 'work_fukuoka', '福岡', 'mesh250')]
# 区（市区町村）が少ない5都市は、既定の標準誤差を250 m四方のクラスタにする（21_city7.py と同じ考え方）。30_core7.py は両方を出す。
PS, PH, PO, PQ = 'sunJ', 'plateauH', 'openH', 'facadeqc'
FN = {'tokyo': 'tokyo23'}   # 表のファイル名の頭（東京だけ tokyo23）
NEED = {'core7': [(PS, 'sunJ'), (PH, 'bldgH'), (PO, 'openH')], 'joint': [(PS, 'sunJ'), (PH, 'bldgH')], 'range': [(PS, 'sunJ'), (PH, 'bldgH')],
        'duration': [(PS, 'sunJ'), (PH, 'bldgH')], 'atten': [(PS, 'sunJ'), (PH, 'bldgH'), (PQ, 'facadeqc')], 'open': [(PS, 'sunJ'), (PH, 'bldgH'), (PO, 'openH')],
        'res': [(PS, 'sunJ'), (PH, 'bldgH'), (PO, 'openH')]}
def empty(f):   # 標本0件で終わった前回の出力は、やり直す
    t = open(f, encoding='utf-8', errors='replace').read(); return ('共通標本の住戸×年 0 ' in t) or ('分析の住戸×年 0 ' in t)
JOBS = [('core7', '30_core7.py', lambda w, lab: [w, PS, PH, PO, lab], 'core7_J.txt'),
        ('joint', '20_joint.py', lambda w, lab: [w, PS, PH], 'joint_J.txt'),
        ('range', '22_range.py', lambda w, lab: [w, PS, PH], 'range_J.txt'),
        ('duration', '24_duration_sens.py', lambda w, lab: [w, PS, lab, PH], 'duration_J.txt'),
        ('atten', '25_attenuation.py', lambda w, lab: [w, PS, PH, PQ], 'atten_J.txt'),
        ('open', '28_openness.py', lambda w, lab: [w, PS, PH, PO], 'open_J.txt'),
        ('res', '31_resolution.py', lambda w, lab: [w, PS, PH, PO, lab], 'res_J.txt')]
ALL, CORE, RES = '--all' in sys.argv, '--core' in sys.argv, '--res' in sys.argv
os.makedirs('results7', exist_ok=True); log = open('results7/run_log.txt', 'a', encoding='utf-8')
def L(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
for d in (PS, PH, PO, PQ):
    if not os.path.isdir(d): L('フォルダがありません:', d, '（README の手順0を確認してください）')
L('=== 29_run7.py 開始', ' '.join(sys.argv[1:]))
order = [j for j in JOBS if j[0] == 'res'] if RES else [j for j in JOBS if j[0] == 'core7'] + ([] if CORE else [j for j in JOBS if j[0] != 'core7'])
for name, script, args, outname in order:
    for key, w, lab, cl in CITIES:
        if name not in ('core7', 'res') and key in ('tokyo', 'osaka') and not ALL: continue
        dest = f'results7/{name}_{key}.txt'
        if os.path.exists(dest) and empty(dest): os.remove(dest); L('標本0件の前回の出力を消してやり直します:', dest)
        if os.path.exists(dest): L('済み', dest); continue
        if not os.path.isdir(w): L('作業フォルダがないので飛ばします:', w); continue
        miss = [os.path.join(d, f'{FN.get(key, key)}_{t}.parquet') for d, t in NEED[name] if not os.path.exists(os.path.join(d, f'{FN.get(key, key)}_{t}.parquet'))]
        if miss: L('表がないので飛ばします（README の手順0）:', '、'.join(miss)); continue
        env = dict(os.environ, J_CL=cl, PYTHONIOENCODING='utf-8'); t0 = time.time(); L('実行', script, lab)
        r = subprocess.run([PY, os.path.join(HERE, script)] + args(w, lab), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        if r.returncode == 0 and os.path.exists(f'{w}/{outname}') and os.path.getmtime(f'{w}/{outname}') >= t0 - 1:
            shutil.copy(f'{w}/{outname}', dest); L('  完了', dest, f'{(time.time()-t0)/60:.1f}分')
            if os.path.exists(f'results7/ERROR_{name}_{key}.txt'): os.remove(f'results7/ERROR_{name}_{key}.txt')
            if empty(dest): L('  注意：標本が0件でした。表の置き場所を確認してください:', dest)
        else:
            open(f'results7/ERROR_{name}_{key}.txt', 'w', encoding='utf-8').write(r.stdout[-6000:]); L('  エラー（results7/ERROR_' + f'{name}_{key}.txt に記録）')
L('=== 終了。results7 フォルダの txt をすべて返送してください（ZIPにまとめて可）。')
