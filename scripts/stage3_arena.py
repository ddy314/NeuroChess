"""Wait for V4 Stage 3, run resumable paired matches, then time the winning budget."""
import fcntl
import hashlib
import json
import os
import subprocess
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

from scripts import duel_stockfish as d

ROOT = d.ROOT
RUN = ROOT/'output/run-v4-medium-stage3'
OUT = ROOT/'output/v4-stage3-arena'
V3 = d.DEFAULT_PLAN
V4 = ROOT/'models/v4-medium-stage2-k4-int8.plan'
PLAN = OUT/'stage3-k4-int8.plan'
TRT = ROOT/'output/puct-10x-20261031/trt-deps'
PY = ROOT.parent/'ml_frontier/.venv/bin/python'
FENS = d.load_openings(d.DEFAULT_OPENINGS, 32)
TIMING = [r['fen'] for r in json.loads((ROOT/'output/v4-k4-sf8000-comparison/uci-timings.json').read_text())['v4']['positions']]


def save(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(path)


def status(phase, **kw):
    info = dict(phase=phase, updated=time.time(), **kw)
    save(OUT/'status.json', info)
    print(info, flush=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trt(module, *args):
    code = "import sys,runpy; sys.path.append('.venv/lib/python3.12/site-packages'); runpy.run_module(%r,run_name='__main__')" % module
    env = dict(os.environ, PYTHONPATH=f'{TRT}:{ROOT}')
    subprocess.run([PY,'-u','-c',code,*args], cwd=ROOT, env=env, check=True)


def best():
    rows = [json.loads(line) for line in (RUN/'validation.jsonl').read_text().splitlines()]
    assert rows[-1]['step']==6000
    options = [(r[field], r['step'], name) for r in rows for field,name in
               [('selection_score','best.pt'),('ema_selection_score','best-ema.pt')]
               if r['selection_mode']=='iron_gate' and np.isfinite(r[field])]
    score,step,name = min(options)
    return dict(score=score, step=step, checkpoint=name, sha256=digest(RUN/name))


@contextmanager
def engine(plan, budget):
    cmd = d.build_nc_cmd(d.DEFAULT_ENGINE,plan,budget,32,32768,d.DEFAULT_SYZYGY,2.) if plan else [str(d.DEFAULT_STOCKFISH)]
    e = chess.engine.SimpleEngine.popen_uci(cmd, timeout=max(120,budget/100))
    try:
        if not plan:
            e.configure({'Threads':1,'Hash':64,'Skill Level':20,'UCI_LimitStrength':False})
        yield e
    finally:
        e.quit()


def play(a,b,n,m,opponent,fen,i,cap=350):
    white = i%2==1
    board = chess.Board(fen)
    game = chess.pgn.Game()
    game.setup(board)
    names = ['Stage3',opponent] if white else [opponent,'Stage3']
    game.headers.update(Event=f'Stage3 {n} vs {opponent} {m}',Round=str(i),White=names[0],Black=names[1])
    node = game
    elapsed = []
    while not d.is_match_over(board) and board.ply()<cap:
        ours = board.turn==white
        start = time.perf_counter()
        res = (a if ours else b).play(board,chess.engine.Limit(nodes=n if ours else m),game=game)
        if ours:
            elapsed.append(time.perf_counter()-start)
        if res.move not in board.legal_moves:
            raise RuntimeError(f'Bad move at {board.fen()}')
        board.push(res.move)
        node = node.add_variation(res.move)
    result = game.headers['Result'] = d.match_result(board)
    score = .5 if result=='1/2-1/2' else float((result=='1-0')==white)
    return dict(game=i,pair=(i+1)//2,nc_white=white,fen=fen,result=result,nc_score=score,
                plies=board.ply(),seconds=elapsed,pgn=str(game))


def series(n,opponent,other,m):
    folder = OUT/f'nc{n}-{opponent}-{m}'
    folder.mkdir(exist_ok=True)
    records = {int(p.stem):json.loads(p.read_text()) for p in folder.glob('[0-9][0-9].json')}
    def report():
        summary = dict(**d.summarize(records,64), simulations=n, opponent=opponent, budget=m)
        save(folder/'summary.json',summary)
        status('match',**summary)
        return summary
    result = report()
    if len(records)<64:
        with engine(PLAN,n) as a, engine(other,m) as b:
            for i in range(1,65):
                if i in records:
                    continue
                rec = play(a,b,n,m,opponent,FENS[(i-1)//2],i)
                save(folder/f'{i:02}.json',rec)
                records[i] = rec
                result = report()
    assert len(records)==64
    (folder/'games.pgn').write_text(''.join(records[i]['pgn']+'\n\n' for i in range(1,65)))
    return result


def timing(plan,n):
    rows = []
    with engine(plan,n) as e:
        limit = chess.engine.Limit(nodes=n)
        e.play(chess.Board(TIMING[0]),limit,game=object())
        for fen in TIMING:
            start=time.perf_counter()
            r=e.play(chess.Board(fen),limit,game=object(),info=chess.engine.INFO_ALL)
            dt=time.perf_counter()-start
            if r.info.get('nodes')!=n:
                raise RuntimeError(f"Timing node mismatch {r.info.get('nodes')} vs {n}")
            rows.append(dict(fen=fen,seconds=dt,nodes=n,move=r.move.uci()))
    times=[r['seconds'] for r in rows]
    return dict(median=float(np.median(times)),p95=float(np.percentile(times,95)),positions=rows)


def schedule(match):
    results=[match(4096,'V3',V3,4096),match(4096,'V4-stage2',V4,4096),
             match(4096,'SF18',None,8000)]
    n=4096
    while True:
        r=match(n,'SF18',None,16000)
        assert r['games']==64
        results.append(r)
        if r['score']>.5:
            return n,results
        n*=2


def run():
    while True:
        s=json.loads((RUN/'status.json').read_text())
        if s['phase']=='completed' and s['step']==s['target_steps']==6000:
            break
        status('waiting',train_phase=s['phase'],step=s['step'],error=s.get('last_error'))
        time.sleep(30)
    choice=best()
    meta=OUT/'selection.json'
    if not meta.exists():
        status('export',**choice)
        trt('neurochess.export','--model',RUN/choice['checkpoint'],'--out',OUT,'--name',PLAN.stem,
            '--loops','4','--verify-export','--quant','int8')
        save(meta,dict(**choice,plan=digest(PLAN),v3=digest(V3),v4=digest(V4),openings=FENS))
    if json.loads(meta.read_text())!=dict(**choice,plan=digest(PLAN),v3=digest(V3),v4=digest(V4),openings=FENS):
        raise RuntimeError('Model or openings changed since export')
    n,matches=schedule(series)
    status('timing',winning_simulations=n)
    timings={}
    for label,plan,budget in [('Stage3',PLAN,n),('V3-same',V3,n),('V3-2048',V3,2048),('V3-4096',V3,4096)]:
        if label=='V3-4096' and n==4096:
            timings[label]=timings['V3-same']
        else:
            timings[label]=timing(plan,budget)
        save(OUT/'timings.json',timings)
    net={}
    for label,plan in [('Stage3',PLAN),('V3',V3)]:
        path=OUT/f'{label}-network.json'
        trt('scripts.eval_iron_gate','--gate',ROOT/'data/iron-gate-v4','--plan',plan,
            '--batch-size','32','--bench-batches','1,32','--bench-iters','100','--out-json',path)
        net[label]=json.loads(path.read_text())['results'][plan.name]['throughput']
    med={k:v['median'] for k,v in timings.items()}
    speedups={k:v/med['Stage3'] for k,v in med.items() if k!='Stage3'}
    save(OUT/'result.json',dict(selection=choice,matches=matches,winning_simulations=n,
         median_seconds=med,stage3_speedup_vs=speedups,network=net))
    lines=[f'Stage 3 在 {n} 次模拟下首次超过 50%，对 SF18 16000 得分率 {matches[-1]["score_pct"]:.2f}%。',
           f'每步中位用时 {med["Stage3"]:.4f} 秒。']
    for k,v in speedups.items():
        lines.append(f'{k} 用时 {med[k]:.4f} 秒，Stage 3 用时相对变化 {(1/v-1)*100:+.1f}%。')
    for r in matches:
        lines.append(f"{r['simulations']} 次模拟对 {r['opponent']} {r['budget']}，"
                     f"{r['wins']} 胜 {r['draws']} 和 {r['losses']} 负，得分率 {r['score_pct']:.2f}%。")
    for bs in ['1','32']:
        lines.append(f"纯网络批量 {bs}，Stage 3 中位数 {net['Stage3'][bs]['median_ms']} ms，"
                     f"V3 中位数 {net['V3'][bs]['median_ms']} ms。")
    (OUT/'report.md').write_text('\n\n'.join(lines)+'\n')
    status('completed',winning_simulations=n,median_seconds=med)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:
            run()
            break
        except Exception as exc:
            traceback.print_exc()
            status('retry',error=str(exc))
            time.sleep(120)
