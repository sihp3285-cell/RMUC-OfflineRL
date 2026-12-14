"""Paired seed groups, physical failures retained, course coverage checked first."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
from pathlib import Path
import numpy as np
from rm_rl.continuous_tasks.common import write
from .evaluate import one


def collect(c,root,log):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);rows=[];pairs=[]
    courses=c.get('collection_courses',('near','mid','far') if c['kind']=='recovery' else ('retreat','turn','reacquire'))
    target=c['demo_trajectories']//2
    with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
        serial=0
        for course_index,course in enumerate(courses):
            quota=target//len(courses)+int(course_index<target%len(courses));course_pairs=[]
            course_attempt_budget=(c['demo_max_attempts']//2)//len(courses)
            for begin in range(0,course_attempt_budget,4):
                count=min(4,course_attempt_budget-begin,quota-len(course_pairs))
                if count<=0:break
                indices=list(range(serial,serial+count));serial+=count
                conditions=[dict(kind=c['kind'],seed=c['train_seed_start']+101*i,side=side,course=course)
                    for i in indices for side in ('red','blue')]
                futures={pool.submit(one,c,j,str(root/'episodes'),None,True):j for j in conditions}
                for future in as_completed(futures):
                    try:rows.append(future.result())
                    except Exception as exc:rows.append(dict(job=futures[future],success=False,error=repr(exc)))
                    write(root/'all_attempts.json',rows)
                    log(status='collecting_demonstrations',course=course,completed=len(rows),successful=sum(r['success'] for r in rows),target=c['demo_trajectories'])
                for i in indices:
                    pair=[r for r in rows if r['job']['seed']==c['train_seed_start']+101*i]
                    if len(pair)==2 and all(r['success'] for r in pair):course_pairs.append(pair)
            pairs.extend(course_pairs[:quota])
            if len(course_pairs)<quota:break
            log(status='teacher_course_qualified',course=course,paired_layouts=len(course_pairs))
    selected=[r for pair in pairs[:target] for r in pair];write(root/'selected.json',selected)
    coverage={course:dict(attempted=sum(r['job']['course']==course for r in rows),
        selected=sum(r['job']['course']==course for r in selected),
        actual_starts=[r['metrics']['actual_initial_xy'] for r in selected if r['job']['course']==course]) for course in courses}
    # Prevent success filtering from quietly removing an entire difficult course.
    missing=[k for k,v in coverage.items() if v['selected']<c['demo_trajectories']//5]
    span=np.ptp(np.asarray([r['metrics']['actual_initial_xy'] for r in selected]),axis=0).tolist() if selected else [0.,0.]
    coverage_pass=all(v>=2. for v in span)
    summary=dict(passed=len(selected)==c['demo_trajectories'] and not missing and coverage_pass,actual_xy_span_m=span,
        attempted=len(rows),selected=len(selected),
        failures=sum(not r['success'] for r in rows),coverage=coverage,missing_courses=missing)
    write(root/'summary.json',summary)
    if not summary['passed']:raise RuntimeError('Demonstration count/coverage gate failed; no PPO on unqualified routes')
    return selected
