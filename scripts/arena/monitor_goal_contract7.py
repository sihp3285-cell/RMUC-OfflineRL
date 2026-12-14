"""Read-only progress window; closing this window does not stop training."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'rm_runs/radar27_goal_contract7_aggressive_v2'
LABELS={'campaign_started':'训练任务已启动','teacher_development':'教师闭环验证','evaluating':'闭环验证',
 'ppo_sampling':'强化学习正在采集样本','qualified_for_independent_training':'资格通过',
 'collecting_demonstrations':'采集成功示范','bc_training':'显卡示范预训练','ppo_training':'显卡强化学习',
 'branch_stopped_at_gate':'该分支未过门槛，已停止','stopped_at_physical_gate':'执行验证未通过，等待修复',
 'campaign_complete':'本轮已结束','campaign_failed':'任务出错，请查看记录'}

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}


while True:
    os.system('clear');print('哨兵目标条件训练 · RTX 4060\n关闭这个窗口不会停止训练。\n',flush=True)
    r=read(ROOT/'progress.json');print('整体：','运行中' if (ROOT/'RUNNING').exists() else LABELS.get(r.get('status'),r.get('status','等待启动')))
    gates=read(ROOT/'branch_entry_gates.json')
    for kind,name in [('chase','追击'),('recovery','恢复')]:
        state=read(ROOT/kind/'progress.json');gate=gates.get(kind,{})
        print('\n'+name+'：'+LABELS.get(state.get('status'),state.get('status',LABELS.get(gate.get('status'),gate.get('status','等待检查')))))
        print('物理验证：',gate.get('physical_successes','-'),'/',gate.get('physical_total','-'))
        if state.get('course'):print('当前课程：',{'near':'多方向近程','mid':'中距离','far':'远距离'}.get(state['course'],state['course']))
        for key,title in [('completed','已完成'),('successful','成功'),('target','目标'),('epoch','轮次'),('steps','强化学习决策'),('budget','预算'),('actor_updates','策略更新')]:
            if key in state:print(title+'：',state[key])
    try:
        gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True,timeout=3)
        print('\n显卡：'+(gpu.stdout.strip() if gpu.returncode==0 else '此窗口无查询权限；训练器已独立验证CUDA'))
    except (OSError,subprocess.TimeoutExpired):pass
    print('\n记录目录：'+str(ROOT),flush=True);time.sleep(3)
